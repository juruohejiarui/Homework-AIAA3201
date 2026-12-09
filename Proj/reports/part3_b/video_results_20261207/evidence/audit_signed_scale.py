"""Estimate mean signed log depth error from cached frozen Raw predictions."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from depth_project.io import read_json, write_json
from explore_b.video.experiment_data import Components

STATIC = Path("outputs/explore_b/scale_calibration/nyu")
VIDEO = Path("outputs/explore_b/video_fusion")


def signed_error(depth, gt):
    if not (len(gt) and np.all(np.isfinite(depth) & (depth > 0))):
        raise ValueError("Invalid prediction or missing positive GT pixels")
    return float(np.log(np.divide(depth, gt, dtype=np.float64)).mean())


def static_records():
    metadata = read_json(STATIC / "image_metadata.json")
    for row in tqdm(metadata, desc="NYU MAT", ascii=True):
        with np.load(STATIC / "cache/test" / f"{row['id']}.npz") as cache:
            depth = cache["depth"].ravel()[cache["index"]]
            gt = cache["gt"]
        yield row["group"], signed_error(depth, gt)


def sample_video(rows, limit):
    groups = defaultdict(list)
    for row in rows:
        if row["gt"]:
            groups[row["group"]].append(row)
    for block in groups.values():
        ordered = sorted(block, key=lambda row: (row["sequence"], row["camera"], float(row["current_id"])))
        bins = min(len(ordered), limit)
        indices = (np.arange(bins) + .5) * len(ordered) / bins
        yield from (ordered[int(i)] for i in indices)


def video_records(dataset, rows, cache_root, config, limits, limit):
    components = Components(cache_root, Path(config["weights"]), limits, "cpu")
    sample = list(sample_video(rows, limit))

    def score(row):
        batch = components.gate_frame((row, False))
        depth = batch["depth"].numpy()
        gt = batch["gt"].numpy()
        keep = gt > 0
        if not keep.any():
            return row["group"], None
        return row["group"], signed_error(depth[keep], gt[keep])

    with ThreadPoolExecutor(max_workers=8) as executor:
        scored = list(tqdm(executor.map(score, sample), total=len(sample), desc=dataset, ascii=True))
    return scored


def summarize(records, scale):
    groups = defaultdict(list)
    for group, bias in records:
        if bias is not None:
            groups[group].append(bias)
    if set(groups) != {group for group, _ in records}:
        raise ValueError("At least one group has no measured bias")
    frame_means = np.array([np.mean(values) for _, values in sorted(groups.items())])
    counts = np.array([len(values) for _, values in sorted(groups.items())])
    rng = np.random.default_rng(20261209)
    draws = rng.integers(len(groups), size=(5000, len(groups)))
    logs = np.log(scale)

    def result(values, draws):
        interval = np.quantile(draws, [.025, .975])
        return {
            "raw_log_bias": float(values),
            "raw_log_ci": interval.tolist(),
            "raw_bias_percent": float(100 * np.expm1(values)),
            "raw_ci_percent": (100 * np.expm1(interval)).tolist(),
            "calibrated_bias_percent": float(100 * np.expm1(values + logs)),
            "calibrated_ci_percent": (100 * np.expm1(interval + logs)).tolist(),
        }

    all_sum = (frame_means * counts)[draws].sum(1)
    return {
        "selected": len(records),
        "scored": int(counts.sum()),
        "groups": len(groups),
        "groups_raw_above_gt": int((frame_means > 0).sum()),
        "groups_raw_below_gt": int((frame_means < 0).sum()),
        "group_log_percentiles_10_50_90": np.quantile(frame_means, [.1, .5, .9]).tolist(),
        "log_bias_scale": scale,
        "sample_image_equal": result(np.average(frame_means, weights=counts), all_sum / counts[draws].sum(1)),
        "group_equal": result(frame_means.mean(), frame_means[draws].mean(1)),
        "group_equal_without_pioneer": result(
            np.mean([np.mean(v) for k, v in groups.items() if "pioneer" not in k.lower()]),
            bootstrap_without_pioneer(groups),
        ) if any("pioneer" in k.lower() for k in groups) else None,
        "groups_detail": {
            key: {"images": len(values), "raw_log_bias": float(np.mean(values))}
            for key, values in sorted(groups.items())
        },
    }


def bootstrap_without_pioneer(groups):
    means = np.array([np.mean(v) for k, v in sorted(groups.items()) if "pioneer" not in k.lower()])
    draws = np.random.default_rng(20261209).integers(len(means), size=(5000, len(means)))
    return means[draws].mean(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = read_json(Path("configs/explore_b/unidepthv2_fusion_protocol.json"))
    limits = read_json(Path(config["training_config"]))["depth_limits"]
    manifest = read_json(Path(config["manifest"]))
    static_scale = read_json(STATIC / "direct_fit.json")["direct"]["log_bias"]
    report = {"nyu_mat": summarize(list(static_records()), static_scale)}
    for dataset in ("nyuv2", "tum"):
        rows = [r for r in manifest["samples"] if r["dataset"] == dataset and r["split"] == "test"]
        scale = read_json(VIDEO / dataset / "scales.json")["scales"]["log_bias"]
        observations = video_records(dataset, rows, args.cache_root, config, limits, 12)
        report[dataset] = summarize(observations, scale)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
