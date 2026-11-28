"""Manifest, frozen component inputs, and common canvas supervision."""
from collections import defaultdict
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from depth_project.data.video_frames import fit_depth, fit_image, read_frame
from depth_project.io import file_hash, read_json
from explore_b.video.component_cache import BAD_ARTIFACT, CANVAS, VideoCache
from explore_b.video.farneback import farneback

TEST_COUNTS = {"nyuv2": 42024, "tum": 46949}


def splits(path, dataset):
    manifest = read_json(path)
    result = defaultdict(list)
    groups, frames, ids = {}, {}, set()
    resolve = lru_cache(maxsize=250000)(lambda name: Path(name).resolve())
    for row in manifest["samples"]:
        if row["dataset"] != dataset:
            continue
        split = row["split"]
        if split not in ("train", "dev", "test") or row["id"] in ids:
            raise ValueError(f"Invalid split or duplicate sample: {row['id']}")
        ids.add(row["id"])
        if groups.setdefault(row["group"], split) != split:
            raise ValueError(f"Scene crosses splits: {row['group']}")
        for prefix in ("previous", "current"):
            path = resolve(row[f"{prefix}_rgb"])
            if frames.setdefault(path, split) != split:
                raise ValueError(f"Frame crosses splits: {path}")
            target = row["previous_gt" if prefix == "previous" else "gt"]
            if target and frames.setdefault(resolve(target), split) != split:
                raise ValueError(f"GT crosses splits: {target}")
        result[split].append(row)
    if not result["train"] or not result["dev"] or len(result["test"]) != TEST_COUNTS[dataset]:
        raise ValueError("Incomplete video protocol")
    if dataset == "tum" and len({r["sequence"] for r in result["test"]}) != 33:
        raise ValueError("Expected all 33 TUM validation recordings")
    return dict(result)


def unique_frames(rows):
    frames = {}
    for row in rows:
        for previous in (True, False):
            name = "previous" if previous else "current"
            key = (row["sequence"], row["camera"], row[f"{name}_id"])
            entry = (row, previous)
            old_row, old_prev = frames.setdefault(key, entry)
            old_name = "previous" if old_prev else "current"
            if old_row[f"{old_name}_rgb"] != row[f"{name}_rgb"]:
                raise ValueError(f"Conflicting RGB bindings: {key}")
    return list(frames.values())


def frame_target(gt, valid, limits):
    if gt is None:
        values = np.zeros(CANVAS, np.float32)
    else:
        gt = np.where(np.isfinite(gt) & (gt >= limits[0]) & (gt <= limits[1]), gt, 0)
        values = fit_depth(gt, CANVAS)
    return np.where(valid, values, 0)


def frame_data(frame, depth, limits):
    image, gt = frame
    canvas, valid = fit_image(image, CANVAS)
    return {"rgb": torch.from_numpy(canvas.transpose(2, 0, 1).copy()),
            "depth": torch.from_numpy(depth[None]), "valid": torch.from_numpy(valid[None]),
            "gt": torch.from_numpy(frame_target(gt, valid, limits)[None])}


def collate(items):
    return {key: torch.stack([item[key] for item in items]) for key in items[0]}


def to_device(data, device):
    return {key: value.to(device) for key, value in data.items()}


class Components:
    def __init__(self, root, weights, limits, device):
        self.cache = VideoCache(root, weights)
        self.weights = weights
        self.limits = limits
        self.device = device
        self.model = None
        self.gpu_seconds = 0.
        self.load_frame = lru_cache(maxsize=32)(self._load_frame)
        self.online_depth = lru_cache(maxsize=32)(self._online_depth)
        self.cached_depth = lru_cache(maxsize=32)(self._cached_depth)

    @staticmethod
    def _load_frame(rgb_path, gt_path, encoding):
        return read_frame({"current_rgb": rgb_path, "gt": gt_path, "depth_encoding": encoding})

    @staticmethod
    def frame_key(row, previous):
        prefix = "previous" if previous else "current"
        return row[f"{prefix}_rgb"], row["previous_gt" if previous else "gt"], row["depth_encoding"]

    def frame(self, row, previous):
        return self.load_frame(*self.frame_key(row, previous))

    def bindings(self, row):
        return (self.cache.depth.binding(row, True)[:2], self.cache.depth.binding(row)[:2],
                self.cache.flow.binding(row)[:2])

    def cache_available(self, row):
        return all(path.is_file() for path, _ in self.bindings(row))

    def _cached_depth(self, path, identity):
        return self.cache.depth.read_bound(path, identity)[0]["depth"]

    def _online_depth(self, path, gt_path, encoding):
        # Depth is cached by source path, with native RGB geometry.
        from depth_project.models.unidepth import UniDepthAdapter

        if self.model is None:
            with torch.cuda.device(self.device):
                self.model = UniDepthAdapter(self.weights, fp32=True)
        image, _ = self.load_frame(path, gt_path, encoding)
        with torch.cuda.device(self.device):
            start = time.perf_counter()
            depth = self.model.predict(image)
            self.gpu_seconds += time.perf_counter() - start
        return fit_image(depth, CANVAS)[0]

    def gate_frame(self, item, online=False):
        row, previous = item
        frame = self.frame(row, previous)
        if online:
            depth = self.online_depth(*self.frame_key(row, previous))
        else:
            depth = self.cached_depth(*self.cache.depth.binding(row, previous)[:2])
        return frame_data(frame, depth, self.limits)

    def flow(self, row, frames, allow_recompute=False):
        try:
            values = self.cache.flow.read(row)
            return values["forward"], values["backward"]
        except BAD_ARTIFACT:
            if not allow_recompute:
                raise
            # Keep the reference CPU flow implementation on the host for every route.
            return farneback(*(fit_image(image, CANVAS)[0] for image, _ in frames))

    def inputs(self, rows, online=False):
        pairs = []
        for row in rows:
            frames = [self.frame(row, previous) for previous in (True, False)]
            if online:
                depths = [self.online_depth(*self.frame_key(row, previous)) for previous in (True, False)]
            else:
                depths = [self.cached_depth(*self.cache.depth.binding(row, previous)[:2])
                          for previous in (True, False)]
            flow = self.flow(row, frames, allow_recompute=online)
            pairs.append(pair_data(frames, depths, flow, self.limits))
        return collate(pairs)

    def clear(self):
        self.load_frame.cache_clear()
        self.cached_depth.cache_clear()
        self.online_depth.cache_clear()


def pair_data(frames, depths, flow, limits):
    data = {key: torch.from_numpy(array) for key, array in zip(("forward", "backward"), flow)}
    for side, valid_key, frame, depth in zip(
            ("previous", "current"), ("previous_image_valid", "image_valid"), frames, depths):
        values = frame_data(frame, depth, limits)
        data.update({f"{side}_rgb": values["rgb"], f"{side}_depth": values["depth"],
                     f"{side}_gt": values["gt"], valid_key: values["valid"]})
    return data


def reverse(data):
    return {"current_rgb": data["previous_rgb"], "previous_rgb": data["current_rgb"],
            "current_depth": data["previous_depth"], "previous_depth": data["current_depth"],
            "current_gt": data["previous_gt"], "previous_gt": data["current_gt"],
            "image_valid": data["previous_image_valid"], "previous_image_valid": data["image_valid"],
            "forward": data["backward"], "backward": data["forward"]}


def provenance(manifest, components):
    return {"manifest": file_hash(manifest), "depth": components.cache.depth.spec,
            "flow": components.cache.flow.spec, "depth_limits": list(components.limits)}
