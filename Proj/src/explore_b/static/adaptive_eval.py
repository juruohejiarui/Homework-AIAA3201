"""Paired, native-resolution adaptive calibration evaluation and failure audit."""
from collections import Counter
import math
import time

import cv2
import numpy as np
import torch

from depth_project.evaluation.metrics import boundary_score, depth_metrics
from depth_project.io import write_json
from explore_b.static.adaptive_data import cache_file, crop_bounds
from explore_b.static.adaptive_models import resize
from explore_b.static.adaptive_train import features


@torch.inference_mode()
def evaluate(root, split, rows, direct, models, bank, dataset, device, batch_size, cache_root=None):
    limit = 10 if dataset == "nyu" else 80
    output = {name: [] for name in ("raw", *direct, *models)}
    spatial = [name for name, model in models.items() if model.spatial]
    output.update({name.replace("unet_gate", "unet_mean"): [] for name in spatial})
    oracles = {k: [] for k in ("bi_gate", "multi_gate")}
    map_folder = root / "scale_maps" / split
    if split == "test":
        map_folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        frames = []
        for row in batch:
            with np.load(cache_file(cache_root or root, split, row), allow_pickle=False) as f:
                frames.append((features(f), f["depth"], f["index"], f["gt"].astype(np.float64)))
        x = torch.stack([values[0] for values in frames]).to(device)
        inferred = {}
        for name, model in models.items():
            scale, weights = model(x)
            scale = scale.cpu().numpy()
            if not np.isfinite(scale).all() or np.any(scale < min(bank) - 1e-6) or np.any(scale > max(bank) + 1e-6):
                raise ValueError(f"{name} exceeded its trained multiplier bank")
            if weights is not None:
                if model.spatial:
                    weights = weights.mean(dim=(-2, -1))
                weights = weights.cpu().numpy()
            inferred[name] = (scale, weights)
        for i, (row, (_, depth, idx, gt)) in enumerate(zip(batch, frames, strict=True)):
            h, w = depth.shape
            p = depth.ravel()[idx].astype(np.float64)
            base = {"id": row.id, "group": row.group, "raw_median_ratio": float(np.median(p / gt)),
                    "median_gt_m": float(np.median(gt))}
            for name, scale in {"raw": 1., **direct}.items():
                output[name].append({**base, "scale": scale,
                                     **depth_metrics(np.clip(p * scale, .001, limit), gt)})
            if split == "dev":
                errors = [output["raw"][-1]["abs_rel"], output["direct_median"][-1]["abs_rel"],
                          depth_metrics(np.clip(p * bank[2], .001, limit), gt)["abs_rel"]]
                for label, n in (("bi_gate", 2), ("multi_gate", 3)):
                    winner = int(np.argmin(errors[:n]))
                    oracles[label].append({"id": row.id, "expert": winner, "abs_rel": errors[winner]})
            maps = {}
            if split == "test" and dataset == "nyu":
                dense_gt = np.full(depth.shape, np.nan)
                dense_gt.ravel()[idx] = gt
                mask = np.isfinite(dense_gt)
                output["raw"][-1]["boundary_f1"] = boundary_score(
                    np.clip(depth, .001, limit), dense_gt, mask)["f1"]
            for name, (scales, weights) in inferred.items():
                scale = scales[i]
                metrics = {}
                if name in spatial:
                    field = cv2.resize(scale[0], (w, h), interpolation=cv2.INTER_LINEAR)
                    y0, y1, x0, x1 = crop_bounds(dataset, depth.shape)
                    crop = field[y0:y1, x0:x1]
                    mean_scale = float(crop.mean())
                    applied = field.ravel()[idx].astype(np.float64)
                    metrics["spatial_scale_std"] = float(crop.std())
                    log_crop = np.log(crop)
                    metrics["mean_log_scale_gradient"] = float(sum(
                        np.abs(np.diff(log_crop, axis=axis)).mean() for axis in (0, 1)) / 2)
                    control = name.replace("unet_gate", "unet_mean")
                    output[control].append({**base, "scale": mean_scale,
                                            **depth_metrics(np.clip(p * mean_scale, .001, limit), gt)})
                    if split == "test" and dataset == "nyu":
                        metrics["boundary_f1"] = boundary_score(
                            np.clip(depth * field, .001, limit), dense_gt, mask)["f1"]
                        output[control][-1]["boundary_f1"] = boundary_score(
                            np.clip(depth * mean_scale, .001, limit), dense_gt, mask)["f1"]
                    maps[name] = scale[0]
                else:
                    mean_scale = applied = float(scale)
                if weights is not None:
                    metrics["branch_weights"] = weights[i].tolist()
                output[name].append({**base, "scale": mean_scale, **metrics,
                                     **depth_metrics(np.clip(p * applied, .001, limit), gt)})
            if split == "test":
                target = map_folder / f"{row.id}.npz"
                temp = target.with_suffix(".part")
                with temp.open("wb") as file:
                    np.savez(file, native_shape=np.asarray(depth.shape), **maps)
                temp.replace(target)
        done = min(start + batch_size, len(rows))
        if done // 200 != start // 200 or done == len(rows):
            print(f"{dataset} {split} evaluated {done}/{len(rows)}", flush=True)
    write_json(root / f"{split}_per_image.json", output)
    if split == "dev":
        write_json(root / "validation_oracle.json", {
            name: {"abs_rel": float(np.mean([r["abs_rel"] for r in items])),
                   "expert_counts": dict(Counter(str(r["expert"]) for r in items)), "rows": items}
            for name, items in oracles.items()
        })
    return output


def values(rows, key):
    return np.array([row[key] for row in rows], dtype=np.float64)


def summary(rows, raw):
    if [r["id"] for r in rows] != [r["id"] for r in raw]:
        raise ValueError("Mismatched paired scoring samples")
    delta = values(rows, "abs_rel") - values(raw, "abs_rel")
    positive = delta[delta > 0]
    result = {key: float(values(rows, key).mean()) for key in (
        "abs_rel", "rmse", "d1", "sq_rel", "rmse_log", "d2", "d3")}
    result.update(count=len(rows), worse_count=len(positive), worse_rate=float((delta > 0).mean()),
                  worse_005=float((delta > .005).mean()), p95_delta=float(np.quantile(delta, .95)),
                  p95_harmed=float(np.quantile(positive, .95)) if len(positive) else 0.,
                  worst5_mean=float(np.sort(delta)[-math.ceil(len(delta) * .05):].mean()),
                  multiplier_std=float(values(rows, "scale").std()))
    for key in ("boundary_f1", "spatial_scale_std", "mean_log_scale_gradient"):
        if key in rows[0]:
            result[key] = float(values(rows, key).mean())
    if "branch_weights" in rows[0]:
        weights = np.asarray([r["branch_weights"] for r in rows])
        result["branch_weights_mean"] = weights.mean(axis=0).tolist()
        result["dominant_branch_counts"] = np.bincount(weights.argmax(axis=1), minlength=weights.shape[1]).tolist()
    return result


def resampling(rows, reps):
    _, index = np.unique([r["group"] for r in rows], return_inverse=True)
    groups = 1 + index.max()
    rng = np.random.default_rng(2026)
    draws = rng.integers(groups, size=(reps, groups))
    count = np.bincount(index)
    return index, draws, count[draws].sum(axis=1)


def paired_ci(rows, ref, raw, resample):
    index, draws, denominators = resample
    loss = values(rows, "abs_rel")
    baseline = values(ref, "abs_rel")
    remaining = values(raw, "abs_rel")
    measures = {"abs_rel_delta": loss - baseline,
                "worse_rate_delta": (loss > remaining).astype(float) - (baseline > remaining)}
    return {key: np.quantile(np.bincount(index, weights=diff)[draws].sum(axis=1)
                             / denominators, [.025, .975]).tolist()
            for key, diff in measures.items()}


def summarize(output, direct_ref, reps):
    raw, ref = output["raw"], output[direct_ref]
    resample = resampling(raw, reps)
    result, audit = {}, {}
    raw_error = values(raw, "abs_rel")
    ref_delta = values(ref, "abs_rel") - raw_error
    for name, rows in output.items():
        result[name] = {**summary(rows, raw), "bootstrap_vs_raw": paired_ci(rows, raw, raw, resample),
                        "bootstrap_vs_direct": paired_ci(rows, ref, raw, resample)}
        delta = values(rows, "abs_rel") - raw_error
        rescued = np.flatnonzero((ref_delta > 0) & (delta <= 0))
        introduced = np.flatnonzero((ref_delta <= 0) & (delta > 0))
        audit[name] = {
            "rescued": [rows[i]["id"] for i in rescued[np.argsort(-ref_delta[rescued])]],
            "introduced": [rows[i]["id"] for i in introduced[np.argsort(-delta[introduced])]],
            "largest_regressions": [rows[i]["id"] for i in np.argsort(-delta)[:10] if delta[i] > 0],
        }
    if any(r["group"] == "bookstore_0001" for r in raw):
        for label, inside in (("bookstore", True), ("without_bookstore", False)):
            selected = [i for i, r in enumerate(raw) if (r["group"] == "bookstore_0001") == inside]
            for name, rows in output.items():
                result[name][label] = summary([rows[i] for i in selected], [raw[i] for i in selected])
    return result, audit


@torch.inference_mode()
def benchmark(root, row, models, multiplier, dataset, device):
    with np.load(cache_file(root, "test", row), allow_pickle=False) as f:
        depth = torch.from_numpy(f["depth"]).to(device)
        x = features(f)[None].to(device)
    on_cuda = device.type == "cuda"
    y0, y1, x0, x1 = crop_bounds(dataset, depth.shape)
    result = {}
    calls = {name: (model, False) for name, model in models.items()}
    calls.update({name.replace("unet_gate", "unet_mean"): (model, True)
                  for name, model in models.items() if model.spatial})
    calls["direct"] = (None, False)
    for name, (model, mean_map) in calls.items():
        def apply_scale():
            if model is None:
                return depth * multiplier
            scale, _ = model(x)
            if model.spatial:
                scale = resize(scale, depth.shape)[0, 0]
            if mean_map:
                scale = scale[y0:y1, x0:x1].mean()
            return depth * scale

        for _ in range(5):
            apply_scale()
        if on_cuda:
            torch.cuda.synchronize()
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(30):
            apply_scale()
        if on_cuda:
            torch.cuda.synchronize()
        millis = (time.perf_counter() - start) * 1000 / 30
        params = sum(p.numel() for p in model.parameters()) if model is not None else 0
        memory = (torch.cuda.max_memory_allocated() - initial + 4 * params) / 2**20 if on_cuda else None
        result[name] = {"ms": millis, "additional_peak_allocated_mib": memory, "parameters": params}
    return {"image": row.id, "native_hw": list(depth.shape),
            "scope": "batch-1 gate plus full-size multiplier application; inputs resident; 5 warmups, 30 timed",
            "measurements": result}
