"""Shared-batch training for hard cost routers and spatial calibration ablations."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from explore_b.static.adaptive_models import ScaleGate, edge_penalty, point_scale, resize
from explore_b.static.adaptive_train import absrel, atomic_save, cpu_state, pack
from explore_b.static.routing_data import crop_cells_for_head

VARIANTS = ("risk_bi", "risk_multi", "soft_multi", "scale_target", "unet_soft", "unet_local")


class Router(nn.Module):
    def __init__(self, variant, bank):
        super().__init__()
        self.variant = variant
        self.spatial = variant.startswith("unet")
        self.risk = variant.startswith("risk")
        indices = [0, 2] if variant == "risk_bi" else range(len(bank))
        self.register_buffer("indices", torch.tensor(list(indices), dtype=torch.long))
        weights = [bank[i] for i in indices]
        self.gate = ScaleGate("unet_gate" if self.spatial else
                              "scale_regression" if variant == "scale_target" else "multi_gate", weights)
        if self.spatial or variant == "soft_multi":
            self.gate.head = nn.Conv2d(16, len(bank), 1) if self.spatial else nn.Linear(64, len(bank))
            nn.init.zeros_(self.gate.head.weight)
            nn.init.zeros_(self.gate.head.bias)
            with torch.no_grad():
                self.gate.head.bias[0] = math.log(49 * (len(bank) - 1))
        if self.risk:
            self.gate.head = nn.Linear(64, len(weights) - 1)
            nn.init.zeros_(self.gate.head.weight)
            nn.init.zeros_(self.gate.head.bias)

    def forward(self, x):
        if self.risk:
            cost = self.gate.head(self.gate.encoder(x))
            cost = F.pad(cost, (1, 0))
            choice = cost.argmin(dim=1)
            return self.gate.bank[choice], cost
        return self.gate(x)


def targets(labels, device, unit):
    return tuple(torch.as_tensor(a, device=device) for a in (
        ((labels.cost - labels.cost[:, :1]) / unit).astype(np.float32),
        ((labels.region - labels.region[:, :, :1]) / unit).astype(np.float32),
        labels.valid_cells, labels.log_scale.astype(np.float32)))


def training_loss(model, outputs, batch, raw, labels, crop, limit, cfg):
    scale, scores = outputs
    global_cost, local_cost, region_valid, log_scale = labels
    if model.risk:
        return F.mse_loss(scores[:, 1:], global_cost[:, model.indices[1:]])
    if model.variant == "scale_target":
        return F.mse_loss(torch.log(scale) / cfg["cost_unit"], log_scale / cfg["cost_unit"])
    x, p, gt, xy, count, valid = batch
    error = absrel(p * point_scale(scale, xy), gt, count, valid, limit)
    loss = error.mean() + (error - raw - .001).relu().mean() + .05 * edge_penalty(scale, x)
    if model.variant == "unet_local":
        logits = torch.log(scores.clamp_min(1e-8))
        relative = (logits[:, :1] - logits) / 5
        regional = F.grid_sample(relative, crop, padding_mode="border", align_corners=False)
        regional = regional.flatten(2).transpose(1, 2)
        per_cell = F.smooth_l1_loss(regional[:, :, 1:], local_cost[:, :, 1:],
                                    reduction="none").mean(dim=-1)
        loss = loss + cfg["region_loss_weight"] * cfg["cost_unit"] * (
            (per_cell * region_valid).sum() / region_valid.sum().clamp_min(1))
    return loss


def prepare_models(bank, seeds, device):
    models = {}
    for variant in VARIANTS:
        for seed in seeds:
            torch.manual_seed(seed)
            models[f"{variant}_{seed}"] = Router(variant, bank).to(device)
    return models


@torch.inference_mode()
def validate(models, labels, size, device, limit):
    sums = torch.zeros(len(models), device=device)
    examples = labels.examples
    costs = torch.as_tensor(labels.cost, device=device, dtype=torch.float32)
    for start in range(0, len(examples), size):
        x, p, gt, xy, count, valid = pack(examples[start:start + size], device)
        for i, model in enumerate(models.values()):
            scale, output = model(x)
            if model.risk:
                actions = model.indices[output.argmin(dim=1)]
                error = costs[start:start + len(x)].gather(1, actions[:, None])[:, 0]
            else:
                error = absrel(p * point_scale(scale, xy), gt, count, valid, limit)
            sums[i] += error.sum()
    return (sums / len(examples)).tolist()


def train(cfg, source_cfg, root, train_labels, dev_labels, bank, dataset, limit, device):
    models = prepare_models(bank, source_cfg["seeds"], device)
    optimizer = torch.optim.AdamW((p for m in models.values() for p in m.parameters()),
                                  lr=source_cfg["learning_rate"], weight_decay=.01)
    checkpoint = root / "training.pt"
    history = {name: [] for name in models}
    best = {}
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for name, model in models.items():
            model.load_state_dict(state["models"][name])
        optimizer.load_state_dict(state["optimizer"])
        start, history, best = state["epoch"], state["history"], state["best"]
    size = source_cfg["batch_size"]
    y = targets(train_labels, device, cfg["cost_unit"])
    for epoch in range(start, source_cfg["epochs"]):
        active = {k: m for k, m in models.items() if k not in best or epoch - best[k]["epoch"] < 6}
        if not active:
            break
        for model in active.values():
            model.train()
        order = torch.randperm(len(train_labels.examples),
                               generator=torch.Generator().manual_seed(2026 + epoch)).tolist()
        losses = torch.zeros(len(active), device=device)
        for offset in range(0, len(order), size):
            selected = order[offset:offset + size]
            device_ids = torch.tensor(selected, device=device)
            examples = [train_labels.examples[i] for i in selected]
            batch = pack(examples, device)
            x, p, gt, _, count, valid = batch
            raw = absrel(p, gt, count, valid, limit)
            crop = crop_cells_for_head([e.shape for e in examples], dataset, device)
            target = [a[device_ids] for a in y]
            optimizer.zero_grad(set_to_none=True)
            batch_losses = torch.stack([
                training_loss(model, model(x), batch, raw, target, crop, limit, cfg)
                for model in active.values()])
            batch_losses.sum().backward()
            optimizer.step()
            losses += batch_losses.detach() * len(selected)
        for model in active.values():
            model.eval()
        scores = validate(active, dev_labels, size, device, limit)
        for (name, model), score, loss in zip(active.items(), scores,
                                               (losses / len(order)).tolist(), strict=True):
            if not np.isfinite(score) or not np.isfinite(loss):
                raise ValueError(f"Nonfinite training or validation loss: {name}")
            history[name].append({"epoch": epoch + 1, "abs_rel": score, "train_loss": loss})
            if name not in best or score < best[name]["abs_rel"]:
                best[name] = {"epoch": epoch + 1, "abs_rel": score, "state": cpu_state(model)}
        atomic_save({"epoch": epoch + 1, "models": {k: cpu_state(m) for k, m in models.items()},
                     "optimizer": optimizer.state_dict(), "history": history, "best": best}, checkpoint)
        print(f"{dataset} epoch {epoch + 1}: {len(active)} active heads; "
              f"validation {min(scores):.6f}–{max(scores):.6f}", flush=True)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for name, model in models.items():
        atomic_save(best[name]["state"], checkpoints / f"{name}.pt")
        model.load_state_dict(best[name]["state"])
        model.eval()
    return models, history
