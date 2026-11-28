"""Evaluate equal-weight seed ensembles from the canonical frozen predictions."""
import argparse
import fcntl
from pathlib import Path

import cv2
import numpy as np

from depth_project.evaluation.metrics import depth_metrics
from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT
from explore_b.static.adaptive_data import crop_bounds, dataset_spec
from explore_b.static.adaptive_eval import paired_ci, resampling, summarize
from explore_b.static.calibration_store import CONFIG, verify
from explore_b.static.nyu_mat import pinned
from explore_b.static.routing_eval import depths

OUTPUT = PROJECT / "outputs/explore_b/scale_calibration_ensemble"


def registry(frozen, seeds, rows):
    """Resolve trained families separately from derived test policies."""
    models = {}
    for phase, state in frozen["phases"].items():
        checkpoints = state["checkpoint_sha256"]
        families = sorted({key.rsplit("_", 1)[0] for key in checkpoints})
        for family in families:
            qualified = [f"{family}_{seed}" for seed in seeds]
            if not all(name in checkpoints for name in qualified):
                raise ValueError(f"Incomplete frozen seed set: {phase}/{family}")
            spatial = family.startswith("unet")
            derived = []
            if f"{phase}/{qualified[0]}_margin" in rows:
                derived.append((family + "_margin", [k + "_margin" for k in qualified]))
            if spatial:
                if phase == "adaptive":
                    derived.append(("unet_mean", [f"unet_mean_{s}" for s in seeds]))
                else:
                    derived.append((family + "_image_mean", [k + "_image_mean" for k in qualified]))
            for label, variants, is_field in [(family, qualified, spatial),
                                              *((k, v, False) for k, v in derived)]:
                members = [f"{phase}/{name}" for name in variants]
                if not all(name in rows for name in members):
                    raise ValueError(f"Missing held-out predictions for {phase}/{label}")
                models[f"{phase}/{label}_ensemble"] = {
                    "members": members, "spatial": is_field, "derived": label != family,
                    "checkpoint_sha256": {member: checkpoints[key]
                                          for member, key in zip(members, qualified, strict=True)},
                }
    return models


def multiplier(row, name, shape, maps, field):
    if not field:
        return float(row["scale"])
    values = maps[name]
    if values.ndim != 2 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"Invalid frozen scale map for {name}")
    return cv2.resize(values, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def score(pred, gt, factors, limit):
    """All members share pred, so averaging unclipped depths equals averaging multipliers."""
    return depth_metrics(np.clip(pred * np.mean(factors, axis=0, dtype=np.float64), .001, limit), gt)


def run(cfg, dataset, output):
    _, cohorts = dataset_spec(cfg, dataset)
    cohort = cohorts["test"]
    source = PROJECT / cfg["output"] / dataset
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(cfg, dataset, source, output, cohort)


def evaluate(cfg, dataset, source, output, cohort):
    frozen = verify(cfg, source)
    freeze_hash = file_hash(source / "frozen.json")
    original = read_json(source / "test.json")
    if original["frozen_sha256"] != freeze_hash:
        raise ValueError("Source metrics refer to another freeze")
    rows = read_json(source / "test_per_image.json")
    models = registry(frozen, cfg["seeds"], rows)
    raw_key, fixed_key = (cfg["comparison"][key] for key in ("raw", "reference"))
    expected = [row.id for row in cohort]
    receipt_path = source / "cache" / "test" / "identity.json"
    if read_json(receipt_path)["ids"] != expected or len(set(expected)) != len(expected):
        raise ValueError("Source cache test IDs do not match held-out cohort")
    for name in {raw_key, fixed_key, *(k for v in models.values() for k in v["members"])}:
        if [r["id"] for r in rows[name]] != expected:
            raise ValueError(f"Source test ID order changed for {name}")
    skipped = [key for key in rows if key.rsplit("/", 1)[-1] in
               {"raw", "fixed_best", *(f"bank_{i}" for i in range(4))}
               or key.startswith(("adaptive/direct_", "router/ridge_", "router/latent_"))
               if not key.endswith("_matched")]
    identity_path = output / "identity.json"
    pinned(identity_path, {
        "dataset": dataset, "count": len(cohort), "seeds": cfg["seeds"],
        "rule": "arithmetic mean of member depths before shared metric clipping",
        "source": str(source), "source_frozen_sha256": freeze_hash,
        "test_receipt_sha256": file_hash(receipt_path),
        "test_per_image_sha256": file_hash(source / "test_per_image.json"),
        "models": models, "single_fit_or_baselines": skipped,
    })
    result_path = output / "test.json"
    if result_path.exists():
        record = read_json(result_path)
        if (record["identity_sha256"] != file_hash(identity_path)
                or record["test_per_image_sha256"] != file_hash(output / "test_per_image.json")):
            raise ValueError("Ensemble result does not match its source")
        print(f"{dataset}: existing {len(models)} ensembles verified", flush=True)
        return

    result = {raw_key: rows[raw_key], fixed_key: rows[fixed_key]}
    result.update({name: [] for name in models})
    limit = 10 if dataset == "nyu" else 80
    member_mean = {name: [] for name in models}
    for i, row in enumerate(cohort):
        native, index, gt = depths(source, "test", row)
        pred = native.ravel()[index].astype(np.float64)
        with np.load(source / "scale_maps" / f"{row.id}.npz", allow_pickle=False) as maps:
            if tuple(maps["native_hw"]) != native.shape:
                raise ValueError(f"Scale map native shape changed for {row.id}")
            fields = {name: maps[name] for name in maps.files if name != "native_hw"}
        y0, y1, x0, x1 = crop_bounds(dataset, native.shape)
        for name, definition in models.items():
            is_field = definition["spatial"]
            factors, member_records = [], []
            for key in definition["members"]:
                record = rows[key][i]
                value = multiplier(record, key, native.shape, fields, is_field)
                factors.append(value)
                member_records.append(record)
                if i % 100 == 0:
                    used = value.ravel()[index] if is_field else value
                    check = np.mean(abs(np.clip(pred * used, .001, limit) - gt) / gt)
                    if not np.isclose(check, record["abs_rel"], rtol=0, atol=3e-7):
                        raise ValueError(f"Frozen prediction and reported AbsRel disagree: {key}/{row.id}")
            used = [value.ravel()[index] for value in factors] if is_field else factors
            mean_scale = float(np.mean([v[y0:y1, x0:x1].mean(dtype=np.float64)
                                       for v in factors])) if is_field else float(np.mean(factors))
            result[name].append({"id": row.id, "group": row.group, "scale": mean_scale,
                                 **score(pred, gt, used, limit)})
            member_mean[name].append({"abs_rel": float(np.mean([m["abs_rel"] for m in member_records]))})
        if (i + 1) % 200 == 0 or i + 1 == len(cohort):
            print(f"{dataset}: {i + 1}/{len(cohort)} held-out images", flush=True)

    reps = cfg["bootstrap_reps"]
    metrics, cases = summarize(
        {"raw": result[raw_key], **{k: v for k, v in result.items() if k != raw_key}},
        fixed_key, reps)
    metrics[raw_key] = metrics.pop("raw")
    cases[raw_key] = cases.pop("raw")
    groups = resampling(result[raw_key], reps)
    for name, model in models.items():
        metrics[name]["member_mean"] = {metric: float(np.mean([
            original["metrics"][key][metric] for key in model["members"]]))
            for metric in ("abs_rel", "rmse", "d1", "worse_rate")}
        metrics[name]["bootstrap_vs_member_mean"] = paired_ci(
            result[name], member_mean[name], result[raw_key], groups)["abs_rel_delta"]
    row_path = output / "test_per_image.json"
    write_json(row_path, result)
    write_json(output / "test_cases.json", cases)
    write_json(result_path, {
        "dataset": dataset, "count": len(cohort), "identity_sha256": file_hash(identity_path),
        "test_per_image_sha256": file_hash(row_path), "ensemble_count": len(models),
        "metrics": metrics,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cfg = read_json(args.config)
    for dataset in ("nyu", "kitti"):
        run(cfg, dataset, args.output / dataset)


if __name__ == "__main__":
    main()
