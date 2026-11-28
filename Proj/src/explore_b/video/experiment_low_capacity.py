"""Depth-only calibration with grouped validation and an excess-loss tail objective."""
from collections import Counter
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from depth_project.io import read_json, write_json
from explore_b.video.experiment_data import to_device
from explore_b.video.experiment_progress import progress, scalars
from explore_b.video.experiment_train import gate_batches, load, save

RECIPE = "depth_statistics_cvar_v1"
SPAN = math.log(1.10)
GRID = np.linspace(-SPAN, SPAN, 2 * math.ceil(SPAN / .001) + 1)
STRENGTHS = np.linspace(0., 1., 41)
MID = len(GRID) // 2
RISK_LIMIT = .005
VARIANTS = ("mean", "tail")
FEATURES = ("log_depth_p10", "log_depth_p50", "log_depth_p90", "log_depth_width",
            "fraction_below_1m", "fraction_above_4m")


def depth_features(depth, valid):
    """Compute descriptors from the frozen prediction and its canvas mask only."""
    d = depth.flatten(1)
    mask = valid.flatten(1).bool() & torch.isfinite(d) & (d > 0)
    count = mask.sum(1, keepdim=True)
    values = torch.where(mask, d.clamp_min(1e-6).log(), torch.inf).sort(dim=1).values
    index = (count - 1).clamp_min(0) * d.new_tensor([.1, .5, .9])
    quantiles = torch.lerp(values.gather(1, index.floor().long()),
                           values.gather(1, index.ceil().long()), index.frac())
    fractions = torch.cat(((mask & (d < 1)).sum(1, keepdim=True),
                           (mask & (d > 4)).sum(1, keepdim=True)), dim=1) / count.clamp_min(1)
    return torch.where(count > 0, torch.cat((quantiles, quantiles[:, 2:3] - quantiles[:, :1],
                                             fractions), dim=1), 0.)


def losses_on_grid(depth, gt, anchor):
    """Exact grid costs via sorted p/GT and prefix sums, without a pixel × grid tensor."""
    pred, gt = depth.flatten(1), gt.flatten(1)
    valid = torch.isfinite(gt) & (gt > 0)
    ratios = torch.where(valid, pred / gt.clamp_min(1e-6), torch.inf).sort(dim=1).values
    prefix = nn.functional.pad(torch.where(torch.isfinite(ratios), ratios, 0.).cumsum(1, dtype=torch.float64),
                               (1, 0))
    scales = torch.as_tensor(anchor * np.exp(GRID), device=depth.device, dtype=torch.float64)
    pivots = torch.searchsorted(ratios, scales.reciprocal().expand(len(depth), -1).contiguous())
    count = valid.sum(1, keepdim=True)
    cost = scales * (prefix[:, -1:] - 2 * prefix.gather(1, pivots)) + 2 * pivots - count
    return (cost / count.clamp_min(1)).clamp_min(0.).float(), count[:, 0] > 0


class LowCapacityGate(nn.Module):
    def __init__(self, anchor, mean, std, strength=1.):
        super().__init__()
        self.register_buffer("anchor", torch.as_tensor(anchor, dtype=torch.float32))
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))
        self.register_buffer("strength", torch.as_tensor(strength, dtype=torch.float32))
        self.head = nn.Linear(len(FEATURES), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def delta(self, features):
        standardized = ((features - self.mean) / self.std).clamp(-3., 3.)
        return self.head(standardized).squeeze(1).tanh() * SPAN

    def forward(self, depth, valid):
        delta = self.delta(depth_features(depth, valid))
        has_depth = (valid.bool() & torch.isfinite(depth) & (depth > 0)).flatten(1).any(1)
        delta = torch.where(has_depth, delta, 0.)
        return (self.anchor * (self.strength * delta).clamp(-SPAN, SPAN).exp()).reshape(-1, 1, 1, 1)


def load_low_capacity_gate(path, device="cpu"):
    return frozen_gate(load(Path(path)), device)


def frozen_gate(artifact, device):
    if artifact["recipe"] != RECIPE:
        raise ValueError("Unknown low-capacity gate recipe")
    model = LowCapacityGate(artifact["anchor"], artifact["mean"], artifact["std"], artifact["strength"])
    model.load_state_dict(artifact["model"])
    model.strength.fill_(artifact["strength"])
    return model.to(device).eval().requires_grad_(False)


def fusion_gate_artifacts(root, identity):
    artifact = load(root / "low_capacity_gate.pt")
    if any(artifact["identity"].get(key) != value for key, value in identity.items()):
        raise ValueError(f"Low-capacity gate was fitted on different inputs: {root}")
    fit = load(root / "fit_state.pt")
    mean = artifact["selection"]["gates"]["mean"]
    tail = artifact["selection"]["gates"]["tail"]
    mean_state = fit["snapshots"]["mean"][mean["epoch"] - 1]
    tail_state = fit["snapshots"]["tail"][tail["epoch"] - 1]
    if any(not torch.equal(value, tail_state[key]) for key, value in artifact["model"].items()):
        raise ValueError(f"Low-capacity checkpoint does not match its frozen selection: {root}")
    return {"low_capacity_mean": dict(artifact, model=mean_state, strength=mean["strength"]),
            "low_capacity_tail": artifact}


def group_weights(groups):
    counts = Counter(groups)
    return np.asarray([len(groups) / (len(counts) * counts[group]) for group in groups], dtype=np.float32)


def interpolate(curves, delta):
    x = ((delta + SPAN) * ((len(GRID) - 1) / (2 * SPAN))).clamp(0, len(GRID) - 1)
    left = x.floor().long().clamp_max(len(GRID) - 2)
    index = torch.arange(len(curves), device=curves.device)
    return torch.lerp(curves[index, left], curves[index, left + 1], x - left)


def tail_risk(delta_loss, weights, t):
    excess = (delta_loss - RISK_LIMIT).relu()
    return t + 20 * (weights * (excess - t).relu()).mean()


def frame_keys(items):
    return [(r["group"], r["sequence"], r["camera"], r["previous_id" if prev else "current_id"])
            for r, prev in items]


@torch.inference_mode()
def extract(items, root, components, suppliers, args, anchor):
    size = args.microbatch
    section = size * 128
    paths = []
    for start in progress(range(0, len(items), section), desc=f"Extract {root.name}", unit="block"):
        path = root / f"{start:07}.pt"
        paths.append(path)
        if path.exists():
            continue
        parts = []
        with gate_batches(items[start:start + section], components.gate_frame, size, suppliers, start) as stream:
            for batch in progress(stream, desc="Extract frames", total=math.ceil(min(section, len(items) - start) / size),
                                  leave=False):
                batch = to_device(batch, args.device)
                features = depth_features(batch["depth"], batch["valid"])
                costs, valid = losses_on_grid(batch["depth"], batch["gt"], anchor)
                parts.append((features.cpu(), costs.cpu(), valid.cpu()))
        save(path, {key: torch.cat(values) for key, values in zip(("features", "costs", "valid"),
                                                                  zip(*parts, strict=True), strict=True)})
    segments = [load(path) for path in paths]
    data = {key: torch.cat([part[key] for part in segments]) for key in ("features", "costs", "valid")}
    if len(data["valid"]) != len(items):
        raise ValueError("Feature table and manifest differ")
    return data


def fit_heads(table, groups, args, root, anchor, writer):
    valid = table["valid"]
    x, curves = table["features"][valid], table["costs"][valid]
    if len(x) == 0:
        raise ValueError("No supervised training frames")
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    models = {name: LowCapacityGate(anchor, mean, std) for name in VARIANTS}
    t = nn.Parameter(torch.zeros(()))
    optimizers = {name: torch.optim.AdamW([{"params": model.parameters()}] +
                  ([{"params": [t], "weight_decay": 0.}] if name == "tail" else []), lr=1e-3)
                  for name, model in models.items()}
    w = torch.from_numpy(group_weights(np.asarray(groups)[valid.numpy()]))
    snapshots = {name: [] for name in VARIANTS}
    path = root / "fit_state.pt"
    start = 0
    if path.exists():
        state = load(path)
        start, snapshots = state["epoch"], state["snapshots"]
        with torch.no_grad():
            t.copy_(state["t"])
        for name in VARIANTS:
            models[name].load_state_dict(snapshots[name][-1])
            optimizers[name].load_state_dict(state["optimizers"][name])
    for epoch in progress(range(start, 10), total=10, initial=start, desc="Fit statistical gates", unit="epoch"):
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(args.seed + epoch))
        totals = dict.fromkeys(VARIANTS, 0.)
        for index in order.split(256):
            for name, model in models.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                delta = model.delta(x[index])
                diff = interpolate(curves[index], delta) - curves[index, MID]
                loss = (w[index] * diff).mean() + .01 * (
                    delta.square().mean() + model.head.weight.square().sum())
                if name == "tail":
                    loss = loss + .25 * tail_risk(diff, w[index], t)
                loss.backward()
                params = list(model.parameters()) + ([t] if name == "tail" else [])
                nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    t.clamp_min_(0.)
                totals[name] += loss.item() * len(index)
        for name in VARIANTS:
            snapshots[name].append({key: val.detach().clone() for key, val in models[name].state_dict().items()})
        save(path, {"epoch": epoch + 1, "snapshots": snapshots, "t": t.detach(),
                    "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()}})
        metrics = {name: value / len(x) for name, value in totals.items()}
        scalars(writer, "low_capacity/train", {**metrics, "tail_threshold": t.item()}, epoch + 1)
        print({"epoch": epoch + 1, "frames_per_head": len(x), "loss": metrics}, flush=True)
    fixed = int((curves * w[:, None]).mean(0).argmin())
    return snapshots, mean, std, float(GRID[fixed])


def folds_for(groups, seed):
    counts = Counter(groups)
    names = sorted(counts)
    if len(names) < 3:
        raise ValueError("At least three development groups are required")
    np.random.default_rng(seed).shuffle(names)
    loads = [0, 0, 0]
    mapping = {}
    for group in sorted(names, key=lambda g: -counts[g]):
        fold = min(range(3), key=loads.__getitem__)
        mapping[group] = fold
        loads[fold] += counts[group]
    return mapping


def curve_values(curves, delta):
    x = np.clip((delta + SPAN) * (len(GRID) - 1) / (2 * SPAN), 0, len(GRID) - 1)
    left = np.minimum(x.astype(int), len(GRID) - 2)
    rows = np.arange(len(curves)).reshape((-1,) + (1,) * (np.ndim(x) - 1))
    return curves[rows, left] + (x - left) * (curves[rows, left + 1] - curves[rows, left])


@torch.inference_mode()
def corrections(snapshots, x, anchor, mean, std):
    result = {}
    model = LowCapacityGate(anchor, mean, std)
    for name, states in snapshots.items():
        rows = []
        for weights in states:
            model.load_state_dict(weights)
            rows.append(model.delta(x).numpy())
        result[name] = np.stack(rows)
    return result


def choose(curves, pred, include, refit, max_strength=1.):
    strengths = STRENGTHS if max_strength == 1. else np.linspace(0., 2., 81)
    curves = curves[include]
    base = curves[:, MID]
    selected = {}
    for name, epochs in pred.items():
        best, selection = 0., {"epoch": 1, "strength": 0.}
        for epoch, values in enumerate(epochs, 1):
            differences = curve_values(curves, values[include, None] * strengths) - base[:, None]
            means = differences.mean(0)
            eligible = np.flatnonzero(np.quantile(differences, .95, axis=0) <= RISK_LIMIT)
            index = eligible[means[eligible].argmin()]
            if means[index] < best - 1e-10:
                best = means[index]
                selection = {"epoch": epoch, "strength": float(strengths[index])}
        selected[name] = selection
    offsets = np.linspace(-.02, .02, 41)
    shifted = curve_values(curves, np.broadcast_to(offsets, (len(curves), len(offsets)))) - base[:, None]
    feasible = np.flatnonzero(np.quantile(shifted, .95, axis=0) <= RISK_LIMIT)
    best_offset = feasible[shifted.mean(0)[feasible].argmin()]
    offsets = {"anchor": 0., "refit": refit, "fixed_offset": float(offsets[best_offset])}
    strongest = min(offsets, key=lambda name: curve_values(curves, np.full(len(curves), offsets[name])).mean())
    return {"gates": selected, "offsets": offsets, "strongest_fixed": strongest}


def shuffle_within_groups(values, groups, seed):
    result = values.copy()
    rng = np.random.default_rng(seed)
    for group in sorted(set(groups)):
        indices = np.flatnonzero(groups == group)
        result[indices] = rng.permutation(values[indices])
    return result


def policy_values(selection, pred, groups, seed):
    policies = {name: np.full(len(groups), offset) for name, offset in selection["offsets"].items()}
    policies["strongest_fixed"] = policies[selection["strongest_fixed"]]
    for name, choice in selection["gates"].items():
        policies[name] = np.clip(pred[name][choice["epoch"] - 1] * choice["strength"], -SPAN, SPAN)
        policies[f"{name}_shuffled"] = shuffle_within_groups(policies[name], groups, seed)
    return policies


def frame_metrics(depth, gt, scales):
    """Evaluate B frames at B × K multipliers using the common video GT mask."""
    mask = torch.isfinite(gt) & (gt > 0)
    count = mask.flatten(1).sum(1)
    denom = count.clamp_min(1)
    metrics = []
    for scale in scales.T:
        pred = depth * scale[:, None, None, None]
        ratio = pred / gt.clamp_min(1e-6)
        correct = (ratio > 1 / 1.25) & (ratio < 1.25)
        metrics.append(torch.stack((
            torch.where(mask, (ratio - 1).abs(), 0).flatten(1).sum(1) / denom,
            (torch.where(mask, (pred - gt).square(), 0).flatten(1).sum(1) / denom).sqrt(),
            (mask & correct).flatten(1).sum(1) / denom,
        ), dim=1))
    return torch.stack(metrics, dim=1).masked_fill((count == 0)[:, None, None], torch.nan)


@torch.inference_mode()
def score_pixels(items, policies, root, components, suppliers, args, anchor):
    parts = []
    size = args.microbatch
    section = size * 128
    deltas = torch.from_numpy(np.column_stack(list(policies.values())).astype(np.float32))
    for start in progress(range(0, len(items), section), desc=f"Score {root.name}", unit="block"):
        path = root / f"{start:07}.pt"
        if not path.exists():
            values = []
            with gate_batches(items[start:start + section], components.gate_frame, size, suppliers, start) as stream:
                for index, batch in enumerate(stream):
                    data = to_device(batch, args.device)
                    depth, gt = data["depth"], data["gt"]
                    index = start + index * size
                    scale = (anchor * deltas[index:index + len(depth)].exp()).to(args.device)
                    values.append(frame_metrics(depth, gt, scale).cpu())
            save(path, torch.cat(values))
        parts.append(load(path))
    return np.asarray(torch.cat(parts))


def reports(scores, names, groups, seed, reps):
    valid = np.isfinite(scores[:, 0, 0])
    groups = groups[valid]
    scores = scores[valid]
    if not len(scores):
        raise ValueError("No valid frames to score")
    group_names, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(seed).integers(len(counts), size=(reps, len(counts)))
    draws_count = counts[draws].sum(1)
    baseline = scores[:, names.index("anchor"), 0]
    fixed = scores[:, names.index("strongest_fixed"), 0]
    outcomes = {}
    for i, name in enumerate(names):
        values = scores[:, i, :]
        delta, vs_fixed = values[:, 0] - baseline, values[:, 0] - fixed
        accum = np.bincount(index, weights=vs_fixed)
        ci = np.quantile(accum[draws].sum(1) / draws_count, [.025, .975]).tolist()
        grouped = np.stack([np.bincount(index, weights=v) / counts for v in values.T], axis=1)
        group_delta = np.bincount(index, weights=delta) / counts
        tail = np.sort(delta)[-max(1, math.ceil(len(delta) * .05)):]
        outcomes[name] = {
            "frame_mean": dict(zip(("abs_rel", "rmse", "delta1"), values.mean(0).astype(float).tolist())),
            "group_mean": dict(zip(("abs_rel", "rmse", "delta1"), grouped.mean(0).tolist())),
            "mean_delta_anchor": float(delta.mean()), "mean_delta_strongest_fixed": float(vs_fixed.mean()),
            "ci95_vs_strongest_fixed": ci, "worse_fraction": float((delta > 0).mean()),
            "p95_delta": float(np.quantile(delta, .95)), "worst_5_percent_mean": float(tail.mean()),
            "group_delta_anchor": dict(zip(group_names.tolist(), group_delta.tolist())),
        }
    for name in names:
        if f"{name}_shuffled" not in names:
            continue
        shuffled = scores[:, names.index(f"{name}_shuffled"), 0]
        difference = scores[:, names.index(name), 0] - shuffled
        sums = np.bincount(index, weights=difference)
        outcomes[name]["mean_delta_vs_shuffled"] = float(difference.mean())
        outcomes[name]["ci95_vs_shuffled"] = np.quantile(sums[draws].sum(1) / draws_count, [.025, .975]).tolist()
    return {"frames": len(scores), "missing_gt": int((~valid).sum()), "groups": len(counts), "policies": outcomes}


def write_frames(path, keys, folds, policies, scores, anchor):
    temporary = path.with_suffix(".tmp")
    names = list(policies)
    with temporary.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "sequence", "camera", "frame", "fold"] +
                        [f"{name}_{metric}" for name in names
                         for metric in ("multiplier", "abs_rel", "rmse", "delta1")])
        for index, key in enumerate(keys):
            row = list(key) + [folds.get(key[0], "")]
            for column, name in enumerate(names):
                row.append(anchor * math.exp(float(policies[name][index])))
                row.extend(float(v) if np.isfinite(v) else "" for v in scores[index, column])
            writer.writerow(row)
    temporary.replace(path)



def checked_tables(root, identity):
    reference = next(path for path in (root, *root.parents) if path.name.startswith("seed_"))
    source = reference.parent / "seed_2026"
    receipt = source / "identity.json"
    if receipt.exists():
        baseline = read_json(receipt)
        keys = ("protocol", "scale", "routes", "microbatch", "recipe")
        if all(baseline[key] == identity[key] for key in keys):
            return source / "tables"
    return root / "tables"


def run_low_capacity(rows, root, args, identity, scale, components, suppliers, writer):
    from explore_b.video.experiment_data import unique_frames

    root.mkdir(parents=True, exist_ok=True)
    identity = {**identity, "recipe": RECIPE, "routes": suppliers.ratios,
                "microbatch": args.microbatch, "bootstrap": args.bootstrap}
    max_strength = getattr(args, "max_strength", 1.)
    if max_strength == 2.:
        parent = read_json(root.parent / "identity.json")
        if any(parent[key] != identity[key] for key in ("protocol", "scale", "seed", "routes",
                                                        "microbatch", "recipe")):
            raise ValueError("Amplification must reuse the ordinary run's fitted head and data recipe")
        identity["max_strength"] = max_strength
    receipt = root / "identity.json"
    if receipt.exists() and (not args.resume or read_json(receipt) != identity):
        raise ValueError("Existing run requires --resume with an identical recipe and data")
    write_json(receipt, identity)
    defer = getattr(args, "defer_heldout", False)
    if (root / "summary.json").exists() or (defer and (root / "dev_selection.json").exists()
                                              and (root / "low_capacity_gate.pt").exists()
                                              and (root / "dev_frames.csv").exists()):
        print(f"Already complete: {root / 'summary.json'}", flush=True)
        return

    anchor = scale["scales"]["weighted_median"]
    train, dev = (unique_frames(rows[phase]) for phase in ("train", "dev"))
    print({"train_frames": len(train), "dev_frames": len(dev), "routes": suppliers.ratios}, flush=True)
    train_groups = [key[0] for key in frame_keys(train)]
    dev_keys = frame_keys(dev)
    dev_groups = np.asarray([key[0] for key in dev_keys])
    seed_root = root.parent if max_strength == 2. else root
    shared_tables = checked_tables(root, identity)
    train_table = extract(train, shared_tables / "train", components, suppliers, args, anchor)
    snapshots, mean, std, refit = fit_heads(train_table, train_groups, args, seed_root, anchor, writer)
    del train_table
    dev_table = extract(dev, shared_tables / "dev", components, suppliers, args, anchor)
    pred = corrections(snapshots, dev_table["features"], anchor, mean, std)
    costs, valid = dev_table["costs"].numpy(), dev_table["valid"].numpy()
    mapping = folds_for(dev_groups[valid], 2026)
    fold_ids = np.asarray([mapping.get(group, -1) for group in dev_groups])
    if any(not (valid & (fold_ids == fold)).any() for fold in range(3)):
        raise ValueError("Each outer fold must have valid GT")
    pooled = {}
    fold_choices = []
    for fold in range(3):
        selection = choose(costs, pred, valid & (fold_ids != fold), refit, max_strength)
        fold_choices.append(selection)
        mask = fold_ids == fold
        sub = policy_values(selection, {k: v[:, mask] for k, v in pred.items()}, dev_groups[mask], 2026)
        for name, values in sub.items():
            pooled.setdefault(name, np.zeros(len(dev)))[mask] = values
    selected = choose(costs, pred, valid, refit, max_strength)
    all_dev = policy_values(selected, pred, dev_groups, 2026)
    combined = {**pooled, **{f"locked_{k}": values for k, values in all_dev.items()}}
    exact = score_pixels(dev, combined, root / "pixels" / "dev", components, suppliers, args, anchor)
    dev_report = reports(exact[:, :len(pooled)], list(pooled), dev_groups, args.seed, args.bootstrap)
    locked_report = reports(exact[:, len(pooled):], list(all_dev), dev_groups, args.seed, args.bootstrap)
    primary = dev_report["policies"]["tail"]
    locked = locked_report["policies"]["tail"]
    strength = selected["gates"]["tail"]["strength"]
    checks = {"negative_delta_vs_strongest_fixed": primary["mean_delta_strongest_fixed"] < 0.,
              "ci_upper_negative": primary["ci95_vs_strongest_fixed"][1] < 0.,
              "oof_tail_limit": primary["p95_delta"] <= RISK_LIMIT,
              "locked_tail_limit": locked["p95_delta"] <= RISK_LIMIT,
              "nonzero_strength": strength > 0.}
    enabled = all(checks.values())
    weights = snapshots["tail"][selected["gates"]["tail"]["epoch"] - 1]
    interpolation = {}
    for column, (name, values) in enumerate(combined.items()):
        delta = np.abs(curve_values(costs, values)[valid] - exact[valid, column, 0])
        interpolation[name] = {"mae": float(delta.mean()), "max": float(delta.max())}
    frozen_path = root / "low_capacity_gate.pt"
    freeze = {"identity": identity, "recipe": RECIPE, "features": list(FEATURES), "anchor": anchor,
              "mean": mean, "std": std, "model": weights, "strength": strength if enabled else 0.,
              "checks": checks, "selection": selected}
    if not frozen_path.exists():
        save(frozen_path, freeze)
    else:
        prior = load(frozen_path)
        if any(prior[k] != freeze[k] for k in ("identity", "strength", "checks", "selection")):
            raise ValueError("Held-out policy was already locked with a different decision")
    write_json(root / "dev_selection.json", {"folds": mapping, "fold_choices": fold_choices,
                                            "selected": selected, "decision": checks, "enabled": enabled,
                                            "outer": dev_report, "locked": locked_report,
                                            "interpolation": interpolation})
    write_frames(root / "dev_frames.csv", dev_keys, mapping, combined, exact, anchor)
    print({"gate_locked": str(frozen_path), "enabled": enabled, "checks": checks}, flush=True)

    if defer:
        return
    test = unique_frames(rows["test"])
    test_keys = frame_keys(test)
    test_groups = np.asarray([key[0] for key in test_keys])
    test_table = extract(test, root / "tables" / "test", components, suppliers, args, anchor)
    test_pred = corrections(snapshots, test_table["features"], anchor, mean, std)
    policies = policy_values(selected, test_pred, test_groups, args.seed)
    policies["primary"] = policies["tail"] if enabled else policies["anchor"]
    exact = score_pixels(test, policies, root / "pixels" / "test", components, suppliers, args, anchor)
    report = reports(exact, list(policies), test_groups, args.seed, args.bootstrap)
    valid = test_table["valid"].numpy()
    for column, (name, values) in enumerate(policies.items()):
        delta = np.abs(curve_values(test_table["costs"].numpy(), values)[valid] - exact[valid, column, 0])
        report["policies"][name]["interpolation_mae"] = float(delta.mean())
        report["policies"][name]["interpolation_max"] = float(delta.max())
    write_frames(root / "heldout_frames.csv", test_keys, {}, policies, exact, anchor)
    write_json(root / "summary.json", {"identity": identity, "enabled": enabled, "strength": freeze["strength"],
                                      "dev_frames": len(dev), "train_frames": len(train),
                                      "held_out": report})
    scalars(writer, "low_capacity/heldout", {"strength": freeze["strength"],
            **report["policies"]["primary"]["frame_mean"]}, 10)
    print({"complete": str(root / "summary.json"), "enabled": enabled}, flush=True)


def evaluate_low_capacity_seeds(rows, args, shared, scale, components, exclusive):
    """Read each test batch once for all previously locked seeds and strength variants."""
    from depth_project.io import file_hash
    from explore_b.video.experiment_data import unique_frames
    from explore_b.video.experiment_progress import tensorboard
    from explore_b.video.experiment_routes import Suppliers

    dataset = args.experiment_root / args.dataset
    reference = dataset / "seed_2026"
    identities = {}
    variants = []
    for seed in args.config["seeds"]:
        for label, path in (("base", dataset / f"seed_{seed}"),
                            ("amplified", dataset / f"seed_{seed}" / "amplified")):
            frozen_path = path / "low_capacity_gate.pt"
            frozen = load(frozen_path)
            if (frozen["recipe"] != RECIPE or any(frozen["identity"][k] != shared[k]
                                                 for k in ("protocol", "scale")) or
                    frozen["identity"]["seed"] != seed):
                raise ValueError(f"Incompatible frozen gate: {frozen_path}")
            variants.append((f"seed_{seed}_{label}", path, frozen))
            identities[f"seed_{seed}_{label}"] = file_hash(frozen_path)
    ref = variants[0][2]["identity"]
    args.microbatch = ref["microbatch"]
    routes = ref["routes"]
    if args.route_weights is not None and args.route_weights != routes:
        raise ValueError("Joint evaluation must use the same supply routes as the original evaluation")
    anchor = scale["scales"]["weighted_median"]
    test = unique_frames(rows["test"])
    keys = frame_keys(test)
    groups = np.asarray([key[0] for key in keys])
    root = dataset / "seed_comparison"
    with exclusive(root / ".evaluate.lock"):
        manifest = {"models": identities, "routes": routes, "protocol": shared["protocol"],
                    "scale": shared["scale"], "reps": args.bootstrap}
        receipt = root / "identity.json"
        if receipt.exists() and (not args.resume or read_json(receipt) != manifest):
            raise ValueError("Existing joint evaluation requires --resume with identical inputs")
        write_json(receipt, manifest)
        if (root / "summary.json").exists():
            print(f"Already complete: {root / 'summary.json'}", flush=True)
            return
        with Suppliers(args, routes, gate=True) as supply:
            section = 128 * args.microbatch
            parts = [reference / "tables" / "test" / f"{start:07}.pt"
                     for start in range(0, len(test), section)]
            if all(path.is_file() for path in parts):
                x = torch.cat([load(path)["features"] for path in parts])
                if len(x) != len(test):
                    raise ValueError("Reference held-out features do not match the manifest")
            else:
                x = extract(test, root / "tables" / "test", components, supply, args, anchor)["features"]
            policies = {"raw": np.full(len(test), -math.log(anchor)), "anchor": np.zeros(len(test))}
            policies["strongest_fixed"] = policies["anchor"]
            for tag, path, frozen in variants:
                state_root = path.parent if tag.endswith("_amplified") else path
                state = load(state_root / "fit_state.pt")
                pred = corrections(state["snapshots"], x, anchor, frozen["mean"], frozen["std"])
                per_run = policy_values(frozen["selection"], pred, groups, 2026)
                for name, offsets in per_run.items():
                    if name not in ("anchor", "strongest_fixed"):
                        policies[f"{tag}_{name}"] = offsets
                policies[f"{tag}_primary"] = per_run["tail"] if frozen["strength"] > 0 else policies["anchor"]
            # Collapse equal policies (e.g. fixed-offset zero or primary == tail) before the GPU pass.
            unique = {}
            columns = []
            for name, offsets in policies.items():
                index = next((i for i, existing in enumerate(unique.values())
                              if np.array_equal(offsets, existing)), len(unique))
                if index == len(unique):
                    unique[name] = offsets
                columns.append(index)
            data = score_pixels(test, unique, root / "pixels", components, supply, args, anchor)[:, columns]
        report = reports(data, list(policies), groups, 2026, args.bootstrap)
        anchor_score = report["policies"]["anchor"]["frame_mean"]["abs_rel"]
        stability = {}
        for variant in ("base", "amplified"):
            for policy in ("mean", "tail", "primary"):
                per_seed = {str(seed): report["policies"][f"seed_{seed}_{variant}_{policy}"]["frame_mean"]["abs_rel"]
                            for seed in args.config["seeds"]}
                scores = list(per_seed.values())
                stability[f"{variant}_{policy}"] = {
                    "by_seed": per_seed, "mean": float(np.mean(scores)),
                    "sample_std": float(np.std(scores, ddof=1)), "range": [min(scores), max(scores)],
                    "mean_delta_anchor": float(np.mean(scores) - anchor_score),
                }
        write_frames(root / "heldout_frames.csv", keys, {}, policies, data, anchor)
        write_json(root / "summary.json", {"identity": manifest, "held_out": report,
                                          "seed_stability": stability, "strengths": {
                                              tag: {"mean": frozen["selection"]["gates"]["mean"]["strength"],
                                                    "tail": frozen["selection"]["gates"]["tail"]["strength"],
                                                    "deployed": frozen["strength"]}
                                              for tag, _, frozen in variants}})
        args.output_root = args.experiment_root
        with tensorboard(args, "evaluate-low-capacity-gates") as writer:
            scalars(writer, "joint_seed_evaluation", {name: row["frame_mean"]
                                                     for name, row in report["policies"].items()}, 0)
        print({"complete": str(root / "summary.json")}, flush=True)
