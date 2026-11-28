"""Train independent gates together on each cached batch."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from explore_b.static.adaptive_data import cache_file
from explore_b.static.adaptive_models import VARIANTS, ScaleGate, edge_penalty, point_scale


@dataclass
class Example:
    x: torch.Tensor
    p: torch.Tensor
    gt: torch.Tensor
    index: torch.Tensor
    shape: tuple


def features(file):
    rgb = file["rgb"].transpose(2, 0, 1).astype(np.float32) / 255.
    return torch.from_numpy(np.concatenate((
        rgb, file["log_depth"][None], file["log_uncertainty"][None],
    )))


def read_examples(root, split, rows, pixels=None):
    rng = np.random.default_rng(2026)
    examples = []
    for row in rows:
        with np.load(cache_file(root, split, row), allow_pickle=False) as file:
            p = file["depth"]
            idx, gt = file["index"], file["gt"]
            if pixels is not None and len(idx) > pixels:
                keep = rng.choice(len(idx), size=pixels, replace=False)
                idx, gt = idx[keep], gt[keep]
            examples.append(Example(features(file), torch.from_numpy(p.ravel()[idx]),
                                    torch.from_numpy(gt.astype(np.float32)),
                                    torch.from_numpy(idx), p.shape))
    return examples


def fit_pairs(root, rows):
    for row in rows:
        with np.load(cache_file(root, "train", row), allow_pickle=False) as file:
            yield file["depth"].ravel()[file["index"]], file["gt"]


def pack(examples, device):
    x = torch.stack([e.x for e in examples]).to(device)
    p = pad_sequence([e.p for e in examples], batch_first=True, padding_value=1).to(device)
    gt = pad_sequence([e.gt for e in examples], batch_first=True, padding_value=1).to(device)
    idx = pad_sequence([e.index for e in examples], batch_first=True).to(device)
    hw = torch.tensor([e.shape for e in examples], device=device)
    h, w = hw[:, 0:1], hw[:, 1:2]
    xy = torch.stack(((idx % w + .5) * 2 / w - 1, (idx // w + .5) * 2 / h - 1), dim=-1)
    count = torch.tensor([len(e.p) for e in examples], device=device)
    valid = torch.arange(p.shape[1], device=device)[None] < count[:, None]
    return x, p, gt, xy, count, valid


def absrel(p, gt, count, valid, limit):
    return (((p.clamp(.001, limit) - gt).abs() / gt) * valid).sum(dim=1) / count


def model_loss(model, batch, limit, raw):
    x, p, gt, xy, count, valid = batch
    scale, _ = model(x)
    err = absrel(p * point_scale(scale, xy), gt, count, valid, limit)
    loss = err.mean()
    if model.variant != "multi_gate_no_penalty":
        loss = loss + (err - raw - .001).relu().mean()
    return loss + .05 * edge_penalty(scale, x)


def atomic_save(value, path):
    temporary = path.with_suffix(".part")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def batches(examples, indices, size, device):
    for start in range(0, len(indices), size):
        yield pack([examples[i] for i in indices[start:start + size]], device)


@torch.inference_mode()
def validate(models, examples, size, device, limit):
    summed = torch.zeros(len(models), device=device)
    for batch in batches(examples, range(len(examples)), size, device):
        x, p, gt, xy, count, valid = batch
        for index, model in enumerate(models.values()):
            scale, _ = model(x)
            summed[index] += absrel(p * point_scale(scale, xy), gt, count, valid, limit).sum()
    return (summed / len(examples)).tolist()


def train_joint(cfg, root, train, dev, bank, limit, device):
    models = {}
    for variant in VARIANTS:
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            models[f"{variant}_{seed}"] = ScaleGate(variant, bank).to(device)
    opt = torch.optim.AdamW((p for m in models.values() for p in m.parameters()),
                            lr=cfg["learning_rate"], weight_decay=.01)
    last_path = root / "training.pt"
    history = {name: [] for name in models}
    best = {}
    start_epoch = 0
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        start_epoch, history, best = last["epoch"], last["history"], last["best"]
        for name, model in models.items():
            model.load_state_dict(last["models"][name])
        opt.load_state_dict(last["optimizer"])
        del last
    size = cfg["batch_size"]
    patience = cfg.get("patience", 6)
    for epoch in range(start_epoch, cfg["epochs"]):
        active = {name: model for name, model in models.items()
                  if name not in best or epoch - best[name]["epoch"] < patience}
        if not active:
            break
        for model in active.values():
            model.train()
        # All variants see the same data order; seed-specific initialization is independent.
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(2026 + epoch)).tolist()
        training_loss = torch.zeros(len(active), device=device)
        for batch in batches(train, order, size, device):
            _, p, gt, _, count, valid = batch
            raw = absrel(p, gt, count, valid, limit)
            opt.zero_grad(set_to_none=True)
            losses = torch.stack([model_loss(model, batch, limit, raw) for model in active.values()])
            losses.sum().backward()
            opt.step()
            training_loss += losses.detach() * len(p)
        for model in active.values():
            model.eval()
        scores = validate(active, dev, size, device, limit)
        logged = []
        for (name, model), score, loss in zip(active.items(), scores,
                                              (training_loss / len(train)).tolist(), strict=True):
            if not np.isfinite(score) or not np.isfinite(loss):
                raise ValueError(f"Nonfinite training or validation score for {name}")
            history[name].append({"epoch": epoch + 1, "train_loss": loss, "val_abs_rel": score})
            if name not in best or score < best[name]["abs_rel"]:
                best[name] = {"epoch": epoch + 1, "abs_rel": score, "state": cpu_state(model)}
            logged.append(f"{name}={score:.5f}")
        atomic_save({"epoch": epoch + 1, "models": {k: cpu_state(m) for k, m in models.items()},
                     "optimizer": opt.state_dict(), "history": history, "best": best}, last_path)
        print(f"{root.name} epoch {epoch + 1}: {' '.join(logged)}", flush=True)
    folder = root / "checkpoints"
    folder.mkdir(exist_ok=True)
    for name, entry in best.items():
        path = folder / f"{name}.pt"
        atomic_save(entry["state"], path)
        models[name].load_state_dict(entry["state"])
        models[name].eval()
    return models, {name: {k: e[k] for k in ("epoch", "abs_rel")}
                    for name, e in best.items()}, history
