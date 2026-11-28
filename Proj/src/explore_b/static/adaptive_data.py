"""Frozen native depth and compact RGB/uncertainty cache for adaptive calibration."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import fcntl
from itertools import batched
from pathlib import Path
import time

import cv2
import h5py
import numpy as np
import torch

from depth_project.data.nyuv2 import load_standard_splits
from depth_project.io import file_hash, read_json
from depth_project.paths import PROJECT, THIRD_PARTY
from explore_b.static.kitti_calibration import cohorts, subsample
from explore_b.static.kitti_eigen import garg_mask, load_sample
from explore_b.static.nyu_mat import pinned

CONFIG = PROJECT / "configs/explore_b/scale_calibration.json"
ALIASES = {"bookstore_0000": "bookstore_0001", "bookstore_0002": "bookstore_0001",
           "living_room_0000": "bedroom_0010"}


@dataclass(frozen=True)
class Sample:
    id: str
    group: str
    source: int | dict


def dataset_spec(cfg, dataset):
    recipe = cfg["datasets"][dataset]
    ids = read_json(PROJECT / recipe["protocol"])
    if dataset == "nyu":
        official = load_standard_splits(PROJECT / recipe["official"])
        groups = {key: ALIASES.get(value, value) for key, value in ids["scenes"].items()}
        split_ids = {"train": ids["fit_ids"], "dev": ids["validation_ids"], "test": ids["test_ids"]}
        if (set(split_ids["test"]) != set(official["test"])
                or set(split_ids["train"] + split_ids["dev"]) != set(official["development"])):
            raise ValueError("NYU MAT IDs differ from the official split")
        rows = {split: [Sample(str(i), groups[str(i)], i) for i in items]
                for split, items in split_ids.items()}
        expected = (654, 141, 654)
        if sum(row.group == "bookstore_0001" for row in rows["test"]) != 11:
            raise ValueError("NYU bookstore sensitivity group changed")
    else:
        original, _ = cohorts(PROJECT / recipe["manifest"])
        drives = {split: subsample(items, 5) if split != "test" else items
                  for split, items in original.items()}
        rows = {split: [Sample(row["id"], row["drive"], row) for group in items.values() for row in group]
                for split, items in drives.items()}
        if {key: [row.id for row in value] for key, value in rows.items()} != ids:
            raise ValueError("KITTI stride-5 cohort IDs changed")
        expected = (9032, 1842, 697)
    if (tuple(map(len, rows.values())) != expected
            or len({row.id for seq in rows.values() for row in seq}) != sum(expected)
            or {r.group for r in rows["train"]} & {r.group for r in rows["dev"]}):
        raise ValueError(f"Invalid {dataset} cohort")
    return recipe, rows


def crop_bounds(dataset, shape):
    h, w = shape
    if dataset == "nyu":
        return 45, 471, 41, 601
    return (int(.40810811 * h), int(.99189189 * h),
            int(.03594771 * w), int(.96405229 * w))


def load_frame(row, dataset, source):
    if dataset == "nyu":
        i = row.source - 1
        rgb = source["images"][i].transpose(2, 1, 0)
        depth = source["depths"][i].T
        y0, y1, x0, x1 = crop_bounds(dataset, depth.shape)
        mask = np.zeros(depth.shape, dtype=bool)
        mask[y0:y1, x0:x1] = True
        mask &= np.isfinite(depth) & (depth > .001) & (depth < 10)
    else:
        rgb, depth = load_sample(row.source)
        mask = garg_mask(depth)
    indices = np.flatnonzero(mask).astype(np.int32)
    if not indices.size:
        raise ValueError(f"Empty scoring mask: {row.id}")
    return rgb, indices, depth[mask].astype(np.float32 if dataset == "nyu" else np.float64)


def cache_file(root, split, row):
    return root / "cache" / split / f"{row.id}.npz"


def cache_inputs(cfg, dataset, split, rows, root):
    recipe = cfg["datasets"][dataset]
    weights = PROJECT / recipe["weights"]
    identity_inputs = [weights / "model.safetensors", weights / "config.json",
                       PROJECT / recipe["protocol"], Path(__file__),
                       PROJECT / "src/depth_project/models/unidepth.py"]
    identity_inputs.extend(sorted((THIRD_PARTY / "UniDepth/unidepth/models").rglob("*.py")))
    for key in ("mat", "official", "manifest"):
        if key in recipe:
            identity_inputs.append(PROJECT / recipe[key])
    root.mkdir(parents=True, exist_ok=True)
    dst = root / "cache" / split
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pinned(dst / "identity.json", {
            "files": {str(p): file_hash(p) for p in identity_inputs},
            "ids": [row.id for row in rows], "canvas": recipe["canvas"],
            "batch": cfg["frontend_batch"] if dataset == "kitti" else 1,
            "level": cfg["resolution_level"], "precision": "FP32",
        })
        if all(cache_file(root, split, row).is_file() for row in rows):
            print(f"{dataset} {split} cache complete: {len(rows)}", flush=True)
            return
        from depth_project.models.unidepth import UniDepthAdapter

        model = UniDepthAdapter(weights, fp32=True)
        model.model.resolution_level = cfg["resolution_level"]
        start = time.monotonic()
        batch_size = cfg["frontend_batch"] if dataset == "kitti" else 1
        source_context = h5py.File(PROJECT / recipe["mat"]) if dataset == "nyu" else nullcontext()
        h, w = recipe["canvas"]
        # Keep the original batch membership on resume for numerically comparable FP32 output.
        active = [group for group in batched(rows, batch_size)
                  if any(not cache_file(root, split, row).is_file() for row in group)]
        with source_context as source, ThreadPoolExecutor(max_workers=1) as cpu:
            pending = cpu.submit(load_batch, active[0], dataset, source)
            count = sum(len(batch) for batch in active)
            finished = 0
            for i, batch in enumerate(active):
                frames = pending.result()
                if i + 1 < len(active):
                    pending = cpu.submit(load_batch, active[i + 1], dataset, source)
                shapes = defaultdict(list)
                for j, (rgb, _, _) in enumerate(frames):
                    shapes[rgb.shape].append(j)
                for subset in shapes.values():
                    images = np.stack([frames[j][0].transpose(2, 0, 1) for j in subset])
                    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                        result = model.infer(model.model, torch.from_numpy(images).cuda())
                        depth = result["depth"][:, 0].float().cpu().numpy()
                        uncertainty = result["confidence"][:, 0].float().cpu().numpy()
                    for j, p, u in zip(subset, depth, uncertainty, strict=True):
                        row = batch[j]
                        target = cache_file(root, split, row)
                        if target.exists():
                            continue
                        rgb, index, gt = frames[j]
                        if (p.shape != rgb.shape[:2] or u.shape != p.shape
                                or not np.isfinite(p).all() or not np.isfinite(u).all()
                                or (p <= 0).any() or (u <= 0).any()):
                            raise ValueError(f"Invalid frozen frontend output for {row.id}")
                        small_rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                        small_u = cv2.resize(np.log(u), (w, h), interpolation=cv2.INTER_AREA)
                        small_depth = cv2.resize(np.log(p), (w, h), interpolation=cv2.INTER_AREA)
                        temporary = target.with_suffix(".part")
                        with temporary.open("wb") as stream:
                            np.savez(stream, depth=p, rgb=small_rgb, log_depth=small_depth,
                                     log_uncertainty=small_u, index=index, gt=gt)
                        temporary.replace(target)
                finished += len(batch)
                if finished % 100 == 0 or finished == count:
                    print(f"{dataset} {split} cache {finished}/{count} "
                          f"{time.monotonic() - start:.0f}s", flush=True)


def load_batch(batch, dataset, source):
    return [load_frame(row, dataset, source) for row in batch]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", choices=("nyu", "kitti"), required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    _, cohorts = dataset_spec(cfg, args.dataset)
    root = PROJECT / cfg["output"] / args.dataset
    for split in ("train", "dev"):
        cache_inputs(cfg, args.dataset, split, cohorts[split], root)


if __name__ == "__main__":
    main()
