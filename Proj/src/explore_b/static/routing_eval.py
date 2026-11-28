"""Freeze split-specific thresholds and measure assignment gains on native depth."""
import cv2
import numpy as np
import torch

from depth_project.evaluation.metrics import boundary_score, depth_metrics
from depth_project.io import write_json
from explore_b.static.adaptive_data import cache_file, crop_bounds
from explore_b.static.adaptive_eval import paired_ci, resampling, summarize
from explore_b.static.adaptive_train import features
from explore_b.static.routing_data import scalar_curve
from explore_b.static.scale_routing import auc, calibration_error, descriptor, fit_ridge, predict


def fixed_grid(direct, bank):
    lo, hi = min(*direct.values(), *bank), max(bank)
    return np.unique([*direct.values(), *bank, *np.linspace(lo, hi, 101)])


@torch.inference_mode()
def infer_heads(source, split, rows, models, device, size, unit):
    scales = {name: [] for name in models}
    predicted_cost = {name: [] for name, model in models.items() if model.risk}
    stats = []
    for start in range(0, len(rows), size):
        images = []
        for row in rows[start:start + size]:
            with np.load(cache_file(source, split, row), allow_pickle=False) as file:
                images.append(features(file))
                stats.append(descriptor(file))
        inp = torch.stack(images).to(device)
        for name, model in models.items():
            scale, output = model(inp)
            scales[name].extend(scale.cpu().numpy())
            if model.risk:
                predicted_cost[name].extend(output.cpu().numpy() * unit)
    indices = {name: model.indices.cpu().numpy() for name, model in models.items() if model.risk}
    return ({name: np.asarray(values) for name, values in scales.items()},
            {name: (np.asarray(values), indices[name]) for name, values in predicted_cost.items()},
            np.asarray(stats))


def depths(source, split, row):
    with np.load(cache_file(source, split, row), allow_pickle=False) as file:
        native, index, gt = file["depth"], file["index"], file["gt"]
    return native, index, gt.astype(np.float64)


def score_grid(source, split, rows, grid, limit):
    errors = []
    for row in rows:
        p, index, gt = depths(source, split, row)
        scorer = calibration_error if len(grid) <= 4 else scalar_curve
        errors.append(scorer(p.ravel()[index].astype(np.float64), gt, grid, limit))
    return np.stack(errors)


def choose(cost, indices, default, margin):
    if not np.isfinite(cost).all():
        raise ValueError("Nonfinite action costs")
    return indices[(cost + margin * (indices != default)[None]).argmin(axis=1)]


def ridge_costs(ridge, stats):
    return {name: (predict(model["model"], stats[:, :model["channels"]])[:, model["choices"]],
                   np.array(model["choices"])) for name, model in ridge.items()}


def margins(costs, val_error, candidates):
    picked, metrics = {}, {}
    for name, (cost, indices) in costs.items():
        default = int(indices[val_error[:, indices].mean(axis=0).argmin()])
        options = []
        for margin in candidates:
            action = choose(cost, indices, default, margin)
            loss = float(val_error[np.arange(len(action)), action].mean())
            options.append({"margin": margin, "abs_rel": loss,
                            "action_counts": np.bincount(action, minlength=val_error.shape[1]).tolist()})
        picked[name] = {"default": default, "margin": min(options, key=lambda x: x["abs_rel"])["margin"]}
        metrics[name] = options
    return picked, metrics


def materialize_actions(scales, costs, policy, bank):
    action = {}
    for name, (score, indices) in costs.items():
        action[name] = choose(score, indices, 0, 0.)
        threshold = policy[name]
        action[name + "_margin"] = choose(score, indices, threshold["default"], threshold["margin"])
    scales.update({name: np.asarray(bank)[a] for name, a in action.items()})
    return action


def estimate_latent(cfg, source_cfg, dataset, root, source, rows, stats, val_cost, bank, limit):
    from explore_b.static.routing_features import latent_features

    def descriptors(split, cached=None):
        if cached is None:
            cached = []
            for row in rows[split]:
                with np.load(cache_file(source, split, row), allow_pickle=False) as file:
                    cached.append(descriptor(file))
        return np.column_stack((cached, latent_features(source_cfg, dataset, root, split, rows[split])))

    xt = descriptors("train")
    xd = descriptors("dev", stats)
    train_cost = score_grid(source, "train", rows["train"], np.asarray(bank), limit)
    heads = {}
    for kind, indices in (("bi", [0, 2]), ("multi", [0, 1, 2, 3])):
        variants = []
        for alpha in cfg["ridge_penalties"]:
            head = fit_ridge(xt, train_cost - train_cost[:, :1], alpha)
            action = choose(predict(head, xd)[:, indices], np.array(indices), 0, 0.)
            variants.append({"model": head, "choices": indices, "channels": xd.shape[1],
                             "penalty": alpha, "validation_abs_rel":
                             float(val_cost[np.arange(len(xd)), action].mean())})
        heads[f"latent_{kind}"] = min(variants, key=lambda r: r["validation_abs_rel"])
    return heads, xd


def average_scales(source, rows, split, dataset, scales):
    spatial = {name: values for name, values in scales.items() if values.ndim > 1}
    means = {name: [] for name in spatial}
    for i, row in enumerate(rows):
        with np.load(cache_file(source, split, row), allow_pickle=False) as file:
            h, w = file["depth"].shape
        y0, y1, x0, x1 = crop_bounds(dataset, (h, w))
        for name, values in spatial.items():
            crop = cv2.resize(values[i, 0], (w, h), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1]
            means[name].append(crop.mean(dtype=np.float64))
    return {**{k: v for k, v in scales.items() if v.ndim == 1},
            **{k: np.asarray(v) for k, v in means.items()}}


def assignment_audit(source, split, rows, proposals, means, limit, cfg, reps):
    """Preserve the scale histogram and compare the same image groups under reassignment."""
    perm = np.stack([np.random.default_rng(2026 + i).permutation(len(rows))
                     for i in range(cfg["shuffles"])])
    names = list(proposals)
    if not names:
        return {}
    values = np.stack([np.asarray(proposals[name], dtype=np.float64) for name in names])
    candidates = np.concatenate((values[:, :, None], np.broadcast_to(
        np.array([means[n] for n in names])[:, None, None], (*values.shape, 1)),
        values[:, perm.T]), axis=-1)
    results = []
    for i, row in enumerate(rows):
        native, index, gt = depths(source, split, row)
        pred = native.ravel()[index].astype(np.float64)
        current = candidates[:, i]
        unique, inverse = np.unique(current, return_inverse=True)
        results.append(scalar_curve(pred, gt, unique, limit)[inverse].reshape(current.shape))
    losses = np.asarray(results).transpose(1, 0, 2)
    groups = [{"group": row.group} for row in rows]
    return {name: {"own": record[:, 0], "matched": record[:, 1], "shuffled": record[:, 2:].mean(axis=1),
                   "shuffle_means": record[:, 2:].mean(axis=0).tolist(), "groups": groups}
            for name, record in zip(names, losses, strict=True)}


def audit_ci(record, reps):
    groups = resampling(record["groups"], reps)
    out = {}
    labels = lambda x: [{"abs_rel": float(v)} for v in x]
    own = labels(record["own"])
    for key in ("matched", "shuffled"):
        ref = labels(record[key])
        out[key] = {
            "abs_rel": float(record[key].mean()),
            "own_minus_control": float((record["own"] - record[key]).mean()),
            "paired_95ci": paired_ci(own, ref, ref, groups)["abs_rel_delta"],
        }
    return {**out, "shuffle_abs_rel_by_permutation": record["shuffle_means"]}


def has_signal(audit, reps, seeds):
    """Require the mean over seeds to improve with both predeclared controls."""
    for family in ("risk_bi", "risk_multi", "scale_target", "ridge_bi", "ridge_multi"):
        keys = [family] if family.startswith("ridge") else [f"{family}_{s}" for s in seeds]
        items = [audit[key] for key in keys]
        combined = {key: np.stack([item[key] for item in items]).mean(axis=0)
                    for key in ("own", "matched", "shuffled", "shuffle_means")}
        combined["groups"] = items[0]["groups"]
        evidence = audit_ci(combined, reps)
        if all(evidence[key]["paired_95ci"][1] < 0 for key in ("matched", "shuffled")):
            return True
    return False


def sparse_edges(pred, truth, valid):
    error, count = 0., 0
    for axis in (0, 1):
        pairs = np.take(valid, range(1, valid.shape[axis]), axis=axis) & np.take(
            valid, range(valid.shape[axis] - 1), axis=axis)
        err = np.abs(np.diff(pred, axis=axis) - np.diff(truth, axis=axis))
        error += err[pairs].sum()
        count += pairs.sum()
    return float(error / count) if count else 0., int(count)


def evaluate(source, root, dataset, split, rows, scales, matched, best, bank, actions, limit, reps):
    output = {}
    action_log = []
    dst = root / "scale_maps"
    if split == "test":
        dst.mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        native, index, gt = depths(source, split, row)
        h, w = native.shape
        y0, y1, x0, x1 = crop_bounds(dataset, native.shape)
        pred = native.ravel()[index].astype(np.float64)
        gt_grid = np.ones(native.shape, dtype=np.float64)
        mask = np.zeros(native.shape, dtype=bool)
        gt_grid.ravel()[index] = gt
        mask.ravel()[index] = True
        gt_log = np.log(gt_grid)
        fixed = {"raw": 1., "fixed_best": best, **{f"bank_{j}": v for j, v in enumerate(bank)}}
        fixed.update({f"{name}_matched": s for name, s in matched.items()})
        fixed.update({name: float(values[i]) for name, values in scales.items() if values.ndim == 1})
        fields = {name: values[i, 0] for name, values in scales.items() if values.ndim > 1}
        spatial = {}
        for name, field in fields.items():
            full = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
            mean = float(full[y0:y1, x0:x1].mean())
            spatial[name] = (full, mean)
            fixed[f"{name}_image_mean"] = mean
        for name, (multiplier, scalar) in {**{k: (s, s) for k, s in fixed.items()},
                                           **spatial}.items():
            is_spatial = name in fields
            used = multiplier.ravel()[index] if is_spatial else multiplier
            metric = depth_metrics(np.clip(pred * used, .001, limit), gt)
            if name == "raw" or name == "fixed_best" or is_spatial or name.endswith("_image_mean"):
                calibrated = np.clip(native.astype(np.float64) * multiplier, .001, limit)
                if dataset == "nyu":
                    metric["boundary_f1"] = boundary_score(calibrated, gt_grid, mask)["f1"]
                else:
                    err, count = sparse_edges(np.log(calibrated), gt_log, mask)
                    metric.update(sparse_edge_error=err, sparse_edge_pairs=count)
            if is_spatial:
                metric["spatial_scale_std"] = float(multiplier[y0:y1, x0:x1].std())
            output.setdefault(name, []).append({"id": row.id, "group": row.group,
                                                 "scale": scalar, **metric})
        costs = np.array([output[f"bank_{j}"][-1]["abs_rel"] for j in range(len(bank))])
        action_log.append({"id": row.id, "candidate_abs_rel": costs.tolist(), "oracle": int(costs.argmin()),
                           "actions": {name: int(a[i]) for name, a in actions.items()}})
        if split == "test":
            folder = dst / f"{row.id}.npz"
            tmp = folder.with_suffix(".part")
            with tmp.open("wb") as file:
                np.savez(file, native_hw=native.shape, **fields)
            tmp.replace(folder)
        if (i + 1) % 200 == 0:
            print(f"{dataset} {split}: native evaluation {i+1}/{len(rows)}", flush=True)
    metrics, cases = summarize(output, "fixed_best", reps)
    for name, values in output.items():
        if "sparse_edge_error" in values[0]:
            metrics[name]["sparse_edge_error"] = float(np.mean([r["sparse_edge_error"] for r in values]))
            metrics[name]["sparse_edge_pairs"] = sum(r["sparse_edge_pairs"] for r in values)
    write_json(root / f"{split}_per_image.json", output)
    write_json(root / f"{split}_actions.json", action_log)
    write_json(root / f"{split}_cases.json", cases)
    return metrics, action_log, output


def oracle_stats(scales, action_log, output, scores):
    cost = np.asarray([row["candidate_abs_rel"] for row in action_log])
    target = cost.argmin(axis=1)
    actual = target == 3
    losses = cost.min(axis=1)
    result = {"abs_rel": float(losses.mean()), "counts": np.bincount(target, minlength=cost.shape[1]).tolist(),
              "models": {}}
    for name in scales:
        record = {"gap_to_hard_oracle": float(np.mean([e["abs_rel"] for e in output[name]]) - losses.mean())}
        if name in action_log[0]["actions"]:
            chosen = np.asarray([r["actions"][name] for r in action_log])
            record["counts"] = np.bincount(chosen, minlength=cost.shape[1]).tolist()
            record["up_recall"] = float((chosen[actual] == 3).mean()) if actual.any() else None
            if name in scores:
                risk, indices = scores[name]
                if 3 in indices:
                    up = np.flatnonzero(indices == 3)[0]
                    rest = [j for j in range(len(indices)) if j != up]
                    record["up_auc"] = auc(actual, risk[:, rest].min(axis=1) - risk[:, up])
        result["models"][name] = record
    return result
