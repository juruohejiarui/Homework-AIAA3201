"""Fit and freeze a global KITTI Eigen depth scale, then score the held-out test."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
from itertools import batched
import json
from pathlib import Path
import time

import numpy as np
import torch

from depth_project.evaluation.metrics import depth_metrics
from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT
from explore_b.static.kitti_eigen import EIGEN_TEST, garg_mask, load_sample, sample
from explore_b.static.nyu_mat import pinned

METHODS = ("median", "log_bias")
TEST_COUNT = 697


def cohorts(path):
    with gzip.open(path, "rt") as stream:
        manifest = json.load(stream)
    splits = {name: defaultdict(list) for name in ("train", "dev", "test")}
    seen_ids, seen_drives = set(), {}
    for row in manifest["samples"]:
        split, drive = row["split"], row["drive"]
        if row["id"] in seen_ids or seen_drives.setdefault(drive, split) != split:
            raise ValueError(f'Duplicate ID or drive crossing splits: {row["id"]}')
        seen_ids.add(row["id"])
        splits[split][drive].append(row)
    counts = {name: sum(map(len, drives.values())) for name, drives in splits.items()}
    test_list = []
    for line in EIGEN_TEST.read_text().splitlines():
        folder, frame, side = line.split()
        test_list.append(sample(Path("."), folder, int(frame), {"l": 2, "r": 3}[side], "test")["id"])
    if (counts != manifest["counts"] or not all(counts.values()) or counts["test"] != TEST_COUNT
            or set(test_list) != {row["id"] for rows in splits["test"].values() for row in rows}
            or len(splits["test"]) != 28 or set(splits["test"]) != set(manifest["test_drives"])
            or manifest["test_list_sha256"] != file_hash(EIGEN_TEST)
            or manifest["crop"] != "Garg" or manifest["depth_bounds_m"] != [.001, 80]
            or manifest["depth_encoding"] != "raw_lidar_camera_z"):
        raise ValueError("The fixed KITTI Eigen protocol failed validation")
    return splits, counts


def subsample(drives, stride):
    """Keep every stride-th source frame, starting at each camera's first eligible frame."""
    if type(stride) is not int or stride < 1:
        raise ValueError("Frame stride must be a positive integer")
    selected = {}
    for drive, rows in drives.items():
        first_frame = {}
        frames = [int(Path(row["rgb"]).stem) for row in rows]
        for row, frame in zip(rows, frames, strict=True):
            camera = row["camera"]
            first_frame[camera] = min(first_frame.get(camera, frame), frame)
        selected[drive] = [
            row for row, frame in zip(rows, frames, strict=True)
            if (frame - first_frame[row["camera"]]) % stride == 0
        ]
    return selected


def load_group(rows):
    loaded = []
    for row in rows:
        rgb, depth = load_sample(row)
        mask = garg_mask(depth)
        loaded.append((rgb, mask, depth[mask]))
    return loaded


def evaluate_batch(model, loaded, scales):
    predictions = {}
    by_shape = defaultdict(list)
    for index, (rgb, _, truth) in enumerate(loaded):
        if truth.size:
            by_shape[rgb.shape].append(index)
    for indices in by_shape.values():
        images = np.stack([loaded[index][0].transpose(2, 0, 1) for index in indices])
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            depths = model.infer(model.model, torch.from_numpy(images).cuda())["depth"][:, 0]
            depths = depths.float().cpu().numpy()
        predictions.update(zip(indices, depths, strict=True))

    result = []
    for index, (_, mask, truth) in enumerate(loaded):
        if not truth.size:
            result.append({"empty_gt": True})
            continue
        depth = predictions[index]
        if depth.shape != mask.shape:
            raise ValueError("Prediction shape does not match native RGB")
        prediction = depth[mask].astype(np.float64)
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("Expected finite positive metric depth")
        if scales is None:
            ratio = truth / prediction
            result.append({"median_ratio": float(np.median(ratio)),
                           "mean_log_ratio": float(np.log(ratio).mean())})
        else:
            result.append({key: depth_metrics(np.clip(prediction * scale, .001, 80), truth)
                           for key, scale in scales.items()})
    return result


def process(split, drives, root, model, batch_size, scales=None):
    results = []
    started = time.monotonic()
    for drive, rows in drives.items():
        path = root / split / f"{drive}.json"
        ids = [row["id"] for row in rows]
        if path.exists():
            drive_output = read_json(path)
            if [row["id"] for row in drive_output] != ids:
                raise ValueError(f"Checkpoint IDs changed: {path}")
        else:
            batches = list(batched(rows, batch_size))
            values = []
            with ThreadPoolExecutor(max_workers=1) as cpu:
                ready = cpu.submit(load_group, batches[0])
                for offset in range(len(batches)):
                    loaded = ready.result()
                    if offset + 1 < len(batches):
                        ready = cpu.submit(load_group, batches[offset + 1])
                    values.extend(evaluate_batch(model, loaded, scales))
            drive_output = [{"id": key, **value} for key, value in zip(ids, values, strict=True)]
            if split == "test" and any(row.get("empty_gt") for row in drive_output):
                raise ValueError(f"Empty scoring mask in held-out drive {drive}")
            write_json(path, drive_output)
        results.extend(drive_output)
        print(f"{split}: {len(results)} images, {drive}, {time.monotonic() - started:.1f}s", flush=True)
    valid = [row for row in results if not row.get("empty_gt")]
    if not valid:
        raise ValueError(f"No usable GT in {split}")
    return valid, len(results) - len(valid)


def aggregate(rows, names):
    return {name: {key: float(np.mean([row[name][key] for row in rows]))
                   for key in rows[0][name]} for name in names}


def run(config):
    from depth_project.models.unidepth import UniDepthAdapter

    manifest = PROJECT / config["manifest"]
    weights = PROJECT / config["weights"]
    root = PROJECT / config["output"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        splits, original_counts = cohorts(manifest)
        for split in ("train", "dev"):
            splits[split] = subsample(splits[split], config.get("frame_stride", 1))
        sample_ids = {name: [row["id"] for rows in drives.values() for row in rows]
                      for name, drives in splits.items()}
        pinned(root / "sample_ids.json", sample_ids)
        counts = {name: len(ids) for name, ids in sample_ids.items()}
        print(f"Fixed cohorts: {counts}", flush=True)
        settings = {"config": config, "split_counts": counts, "input": "native RGB only",
                    "original_split_counts": original_counts,
                    "sample_ids_sha256": file_hash(root / "sample_ids.json"),
                    "precision": "float32", "interpolation": "bilinear",
                    "crop": "Garg", "gt": "raw LiDAR camera Z", "bounds_m": [.001, 80],
                    "aggregation": "per-image mean", "methods": list(METHODS),
                    "files": {name: file_hash(path) for name, path in {
                        "manifest": manifest, "weights": weights / "model.safetensors",
                        "model_config": weights / "config.json", "runner": Path(__file__),
                        "projection": Path(__file__).with_name("kitti_eigen.py"),
                        "adapter": PROJECT / "src/depth_project/models/unidepth.py",
                    }.items()}}
        pinned(root / "identity.json", settings)
        model = UniDepthAdapter(weights, fp32=True)
        model.model.resolution_level = config["resolution_level"]
        train, train_empty = process("train", splits["train"], root, model, config["batch_size"])
        scales = {"median": float(np.median([row["median_ratio"] for row in train])),
                  "log_bias": float(np.exp(np.mean([row["mean_log_ratio"] for row in train])))}
        if not all(np.isfinite(scale) and scale > 0 for scale in scales.values()):
            raise ValueError("Invalid train-fitted scales")
        candidates = {"raw": 1., **scales}
        dev, dev_empty = process("dev", splits["dev"], root, model, config["batch_size"], candidates)
        validation = aggregate(dev, candidates)
        selected = min(METHODS, key=lambda name: validation[name]["abs_rel"])
        selection = {"method": selected, "train_scales": scales, "validation": validation,
                     "selection_metric": "abs_rel", "train_images_scored": len(train),
                     "dev_images_scored": len(dev), "empty_gt": {"train": train_empty, "dev": dev_empty}}
        pinned(root / "selection.json", selection)
        frozen = {"method": selected, "scale": scales[selected],
                  "identity_sha256": file_hash(root / "identity.json"),
                  "selection_sha256": file_hash(root / "selection.json")}
        pinned(root / "frozen_scale.json", frozen)
        print(f"Frozen {selected} = {frozen['scale']:.10f}", flush=True)

        test_scales = {"raw": 1., "calibrated": frozen["scale"]}
        test, _ = process("test", splits["test"], root, model, config["batch_size"], test_scales)
        summary = {"count": len(test), "frozen_sha256": file_hash(root / "frozen_scale.json"),
                   **frozen, "metrics": aggregate(test, test_scales)}
        write_json(root / "test.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/explore_b/kitti_eigen_calibration.json")
    args = parser.parse_args()
    run(read_json(args.config))


if __name__ == "__main__":
    main()
