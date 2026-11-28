"""Fit a continuous image-level scale correction around a fixed dataset anchor."""
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from depth_project.io import write_json
from explore_b.static.adaptive_models import block
from explore_b.video.experiment_data import to_device
from explore_b.video.experiment_models import abs_rel
from explore_b.video.experiment_progress import progress, scalars
from explore_b.video.experiment_train import fit_gates, gate_batches, load, save

METHOD = "scale_residual"
RECIPE = "symmetric_log_residual_v2"
RUN_DIR = "scale_residual_plateau"
RESIDUAL_PENALTY = .01
STRENGTHS = (0., .25, .5, .75, 1.)
P95_LIMIT = .005


class ScaleResidual(nn.Module):
    def __init__(self, bank):
        super().__init__()
        anchor = bank[1]
        self.register_buffer("anchor", torch.tensor(anchor, dtype=torch.float32))
        # Mirror the largest original deviation so the anchor is interior even
        # when it was the smallest candidate. Bounds are symmetric in log space.
        span = max(abs(math.log(candidate / anchor)) for candidate in bank)
        self.register_buffer("span", torch.tensor(span, dtype=torch.float32))
        self.encoder = nn.Sequential(block(4, 16, 2), block(16, 32, 2), block(32, 64, 2))
        self.head = nn.Linear(64, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def correction(self, rgb, depth):
        valid = torch.isfinite(depth) & (depth > 0)
        features = torch.cat((rgb.float() / 255, depth.clamp_min(1e-6).log()), dim=1)
        features = torch.where(valid, features, 0.)
        encoded = self.encoder(F.avg_pool2d(features, 4))
        mask = F.adaptive_avg_pool2d(valid.float(), encoded.shape[-2:])
        pooled = (encoded * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1e-6)
        delta = self.head(pooled).tanh() * self.span
        return delta[:, :, None, None]

    def multiplier(self, rgb, depth, strength=1.):
        return self.anchor * (strength * self.correction(rgb, depth)).exp()

    def forward(self, rgb, depth):
        return (self.multiplier(rgb, depth),)

    def loss(self, batch):
        depth, gt = batch["depth"], batch["gt"]
        delta = self.correction(batch["rgb"], depth)
        errors = abs_rel(depth * self.anchor * delta.exp(), gt)
        valid = (gt > 0).flatten(1).any(1)
        costs = errors + RESIDUAL_PENALTY * delta.flatten(1).abs().mean(1)
        return (costs * valid).sum() / valid.sum().clamp_min(1)


def dev_groups(dev):
    """Reserve separate groups for epoch choice, strength choice and audit."""
    groups = sorted({row["group"] for row, _ in dev})
    if len(groups) < 3:
        raise ValueError("Residual calibration requires at least three distinct development groups")
    random.Random(419).shuffle(groups)
    first = max(1, len(groups) // 2)
    second = max(1, (len(groups) - first) // 2)
    roles = {group: label for label, pool in (
        ("select", groups[:first]), ("calibrate", groups[first:first + second]),
        ("audit", groups[first + second:])) for group in pool}
    return {label: [item for item in dev if roles[item[0]["group"]] == label]
            for label in ("select", "calibrate", "audit")}, roles


@torch.inference_mode()
def score(model, items, components, suppliers, args, label):
    scores, groups = [], []
    size = args.microbatch
    with gate_batches(items, components.gate_frame, size, suppliers) as batches:
        for index, batch in enumerate(progress(batches, desc=label, total=math.ceil(len(items) / size))):
            batch = to_device(batch, args.device)
            rgb, depth, gt = batch["rgb"], batch["depth"], batch["gt"]
            delta = model.correction(rgb, depth)
            valid = (gt > 0).flatten(1).any(1).tolist()
            values = torch.stack([abs_rel(depth * model.anchor * (alpha * delta).exp(), gt)
                                  for alpha in STRENGTHS], dim=1).cpu().tolist()
            for offset, (keep, errors) in enumerate(zip(valid, values, strict=True)):
                if keep:
                    groups.append(items[index * size + offset][0]["group"])
                    scores.append(errors)
    if not scores:
        raise ValueError(f"No valid ground truth in {label}")
    return np.asarray(scores, dtype=np.float64), np.asarray(groups)


def summarize(scores, groups, reps):
    _, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    draws = np.random.default_rng(419).integers(len(counts), size=(reps, len(counts)))
    totals = counts[draws].sum(axis=1)
    stats = []
    for alpha, err in zip(STRENGTHS, scores.T, strict=True):
        delta = err - scores[:, 0]
        bootstrap = np.bincount(index, weights=delta)[draws].sum(axis=1) / totals
        stats.append({"strength": alpha, "abs_rel": float(err.mean()),
                      "mean_delta": float(delta.mean()), "p95_delta": float(np.quantile(delta, .95)),
                      "worse_fraction": float((delta > 0).mean()),
                      "paired_group_ci95": np.quantile(bootstrap, [.025, .975]).tolist()})
    return stats


def fit_residual(train, dev, components, scale, args, identity, root, writer, suppliers):
    splits, roles = dev_groups(dev)
    optimization = dict(args.config["residual_optimization"])
    if args.lr < optimization["min_lr"]:
        raise ValueError("Residual learning rate must be at least the scheduler minimum")
    identity = dict(identity, method=RECIPE, dev_groups=roles, penalty=RESIDUAL_PENALTY,
                    optimization=optimization)
    raw_path, final = root / "gates_frozen.pt", root / "residual_frozen.pt"
    if final.exists():
        raise FileExistsError(f"Frozen residual already exists: {final}")
    model = ScaleResidual(scale["candidate_bank"])
    if not raw_path.exists():
        fit_gates(train, splits["select"], components, scale, args, identity, root,
                  writer=writer, suppliers=suppliers, models={METHOD: model}, optimization=optimization)
    elif not args.resume:
        raise FileExistsError(f"Use --resume to complete the residual audit: {raw_path}")
    state = load(raw_path)
    if state["identity"] != identity:
        raise ValueError("Residual audit configuration differs from checkpoint")
    model.load_state_dict(state["models"][METHOD])
    model.to(args.device).eval()
    calibration = summarize(*score(model, splits["calibrate"], components, suppliers, args,
                                   "Calibrate residual strength"), args.bootstrap)
    feasible = [i for i, stats in enumerate(calibration)
                if stats["p95_delta"] <= P95_LIMIT and stats["mean_delta"] <= 0.]
    chosen = min(feasible, key=lambda i: calibration[i]["mean_delta"])
    audit = summarize(*score(model, splits["audit"], components, suppliers, args,
                             "Audit residual on independent groups"), args.bootstrap)
    selected = audit[chosen]
    audit_passed = selected["paired_group_ci95"][1] < 0 and selected["p95_delta"] <= P95_LIMIT
    strength = STRENGTHS[chosen] if audit_passed else 0.
    receipt = {"epoch_selection": state["selection"][METHOD], "group_roles": roles,
               "p95_delta_limit": P95_LIMIT, "calibration": calibration,
               "proposed_strength": STRENGTHS[chosen], "audit": selected,
               "audit_fixed": audit[0], "strength": strength}
    write_json(root / "residual_selection.json", receipt)
    save(final, {"identity": identity, "model": state["models"][METHOD], "strength": strength,
                 "candidate_bank": scale["candidate_bank"], "selection": receipt})
    scalars(writer, "residual", {"calibration": calibration[chosen], "audit": selected,
                                 "strength": strength}, args.epochs)
    print({"residual_frozen": str(final), "strength": strength, "audit": selected}, flush=True)
