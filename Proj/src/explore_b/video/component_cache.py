"""Resumable FP32 components for the fixed NYU/TUM two-frame manifest."""
import argparse
from contextlib import ExitStack
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import time
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
from zlib import error as InvalidDeflate

import cv2
import numpy as np

from depth_project.data.nyu_h5 import read_h5
from depth_project.data.video_frames import fit_image
from depth_project.io import file_hash, read_json, read_rgb, write_json
from depth_project.paths import PROJECT
from explore_b.video.farneback import FARNEBACK_PARAMETERS, farneback

CACHE_ROOT = Path.home() / "Documents/ResourcesLow/cache/Homework-AIAA3201"
ACTIVE_ROOT = Path.home() / "Documents/Resources/cache/Homework-AIAA3201/explore_b/video"
CONFIG = PROJECT / "configs/explore_b/unidepthv2_fusion_protocol.json"
CANVAS = (384, 512)
LEGACY_FLOW_MAX_DELTA = 0.002
STORAGE = "fp32-npz-deflate-9"
STORAGE_MARKER = STORAGE.encode("ascii")
BAD_ARTIFACT = (FileNotFoundError, ValueError, BadZipFile, EOFError, KeyError, InvalidDeflate)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def recipe(kind, weights=None):
    result = {"schema": 1, "kind": kind, "canvas": list(CANVAS), "dtype": "float32",
              "geometry": "centered letterbox, linear resize, zero padding",
              "opencv": cv2.__version__,
              "rgb_readers": {name: file_hash(PROJECT / "src/depth_project" / path)
                              for name, path in {"h5": "data/nyu_h5.py", "png": "io.py",
                                                 "canvas": "data/video_frames.py"}.items()}}
    if kind == "flow":
        result.update(algorithm="farneback", parameters=list(FARNEBACK_PARAMETERS),
                      implementation=file_hash(Path(__file__).with_name("farneback.py")),
                      units="source-grid pixels", direction=["previous-to-current", "current-to-previous"])
    else:
        result.update(model="UniDepthV2 ViT-S/14", resolution_level=9, units="metres",
                      inputs="independent native RGB", weights={
                          name: file_hash(weights / name) for name in ("model.safetensors", "config.json")},
                      adapter=file_hash(PROJECT / "src/depth_project/models/unidepth.py"),
                      inference=file_hash(PROJECT / "third_party/UniDepth/unidepth/models/unidepthv2/unidepthv2.py"))
    return result


@lru_cache(maxsize=4096)
def source_identity(path, size, modified, changed):
    return {"path": str(path), "bytes": size, "mtime_ns": modified, "ctime_ns": changed,
            "sha256": file_hash(path)}


def source(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return source_identity(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def rgb(path):
    return read_h5(path, depth=False)[0] if Path(path).suffix == ".h5" else read_rgb(path)


def checked_arrays(path, fields, identity=None):
    with np.load(path, allow_pickle=False) as archive:
        expected = set(fields) | ({"identity"} if identity is not None else set())
        if set(archive.files) != expected:
            raise ValueError(f"Unexpected fields in {path}")
        if identity is not None and archive["identity"].item() != identity:
            raise ValueError(f"Cache identity changed for {path}")
        arrays = {key: archive[key] for key in fields}
    for key, shape in fields.items():
        value = arrays[key]
        if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} in {path}")
        if key == "depth" and not (np.min(value) >= 0 and np.max(value) > 0):
            raise ValueError(f"Invalid metric depth in {path}")
    return arrays


def packed_at_level9(path):
    with ZipFile(path) as archive:
        return archive.comment == STORAGE_MARKER and all(
            item.compress_type == ZIP_DEFLATED for item in archive.infolist())


@contextmanager
def exclusive(path, *, shared=False, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(lock, mode if wait else mode | fcntl.LOCK_NB)
        yield


class ComponentCache:
    def __init__(self, root, kind, spec):
        self.root = Path(root) / ("farneback" if kind == "flow" else "unidepthv2-vits14") / fingerprint(spec)
        self.kind = kind
        self.spec = spec
        self.fields = ({"forward": (2, *CANVAS), "backward": (2, *CANVAS)}
                       if kind == "flow" else {"depth": CANVAS})

    def binding(self, row, previous=False):
        prefixes = ("previous", "current") if self.kind == "flow" else (
            "previous" if previous else "current",)
        inputs = [source(row[f"{prefix}_rgb"]) for prefix in prefixes]
        identity = fingerprint(inputs)
        return self.root / row["dataset"] / identity[:2] / f"{identity}.npz", identity, inputs

    def read(self, row, previous=False):
        path, identity, _ = self.binding(row, previous)
        arrays, _ = self.read_bound(path, identity)
        return arrays

    def read_bound(self, path, identity):
        legacy_receipt = path.with_suffix(".legacy.json")
        if self.kind == "flow" and legacy_receipt.is_file() and not packed_at_level9(path):
            receipt = read_json(legacy_receipt)
            delta = receipt.get("online_max_delta_px", float("inf"))
            if (receipt["identity"] != identity or not 0 <= delta <= LEGACY_FLOW_MAX_DELTA
                    or receipt["sha256"] != file_hash(path)):
                raise ValueError(f"Invalid legacy flow receipt for {path}")
            return checked_arrays(path, self.fields), receipt
        return checked_arrays(path, self.fields, identity), None

    def write(self, path, identity, arrays):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        try:
            with BytesIO() as buffer:
                with ZipFile(buffer, "w", ZIP_DEFLATED, compresslevel=9) as archive:
                    archive.comment = STORAGE_MARKER
                    for key, value in {"identity": np.asarray(identity), **arrays}.items():
                        with archive.open(f"{key}.npy", "w", force_zip64=True) as member:
                            np.lib.format.write_array(member, value, allow_pickle=False)
                with buffer.getbuffer() as payload, temporary.open("wb") as stream:
                    stream.write(payload)
            checked_arrays(temporary, self.fields, identity)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path.stat().st_size


class VideoCache:
    """Read per-frame metre predictions and bidirectional source-grid flow."""
    def __init__(self, root=ACTIVE_ROOT, weights=None):
        weights = Path(weights or PROJECT / read_json(CONFIG)["weights"])
        self.depth = ComponentCache(root, "depth", recipe("depth", weights))
        self.flow = ComponentCache(root, "flow", recipe("flow"))

    def read(self, row, scale=1.0):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Expected a positive frozen scale")
        return {**self.flow.read(row),
                "previous_depth": self.depth.read(row, previous=True)["depth"] * np.float32(scale),
                "current_depth": self.depth.read(row)["depth"] * np.float32(scale)}


    def pair_data(self, row, scale=1.0):
        """Return unbatched tensors compatible with pair_geometry after collation."""
        import torch

        arrays = self.read(row, scale)
        for prefix, valid_key in (("current", "image_valid"), ("previous", "previous_image_valid")):
            image, valid = fit_image(rgb(row[f"{prefix}_rgb"]), CANVAS)
            arrays[f"{prefix}_rgb"] = np.ascontiguousarray(image.transpose(2, 0, 1))
            arrays[f"{prefix}_depth"] = arrays[f"{prefix}_depth"][None]
            arrays[valid_key] = valid[None]
        return {key: torch.from_numpy(array) for key, array in arrays.items()}


def manifest_items(manifest, kind):
    rows = read_json(manifest)["samples"]
    groups, counted = defaultdict(list), set()
    for row in rows:
        group = row["dataset"], row["split"], row["sequence"]
        for previous in ((True, False) if kind == "depth" else (False,)):
            key = (row["previous_rgb"] if previous else row["current_rgb"]) if kind == "depth" else (
                row["previous_rgb"], row["current_rgb"])
            if key not in counted:
                counted.add(key)
                groups[group].append((row, previous))
    return groups


def run(args):
    from explore_b.video.flow_cache import LegacyFarnebackCache, legacy_relative

    spec = recipe(args.kind, args.weights)
    cache = ComponentCache(args.root, args.kind, spec)
    groups = manifest_items(args.manifest, args.kind)
    expected = sum(len(items) for key, items in groups.items() if not args.dataset or key[0] == args.dataset)
    model = None
    remote = None
    legacy = None
    if args.kind == "flow" and not args.audit:
        legacy = LegacyFarnebackCache.available(args.project_cache)

    def handle(item):
        nonlocal model, remote
        row, previous = item
        path, identity, inputs = cache.binding(row, previous)
        receipt_path = path.with_suffix(".legacy.json")
        try:
            existing, receipt = cache.read_bound(path, identity)
            if receipt is None and packed_at_level9(path):
                return "present", path.stat().st_size
            if receipt is not None and receipt.get("storage") == STORAGE:
                return "legacy", path.stat().st_size
        except BAD_ARTIFACT:
            existing = None
            if args.audit:
                return "missing_or_invalid", 0
        else:
            if args.audit:
                return "needs_repack", path.stat().st_size
            if receipt is not None and legacy is not None and legacy.spec.get("storage") == STORAGE:
                candidate = legacy.artifact(legacy_relative(row, "flow/farneback"))
                try:
                    if path.samefile(candidate):
                        write_json(receipt_path, {**receipt, "storage": STORAGE})
                        return "legacy", path.stat().st_size
                except FileNotFoundError:
                    pass
        if shutil.disk_usage(cache.root).free < 25 * 2**30:
            raise OSError("Less than 25 GiB available on cache volume")
        if existing is not None:
            size = cache.write(path, identity, existing)
            receipt_path.unlink(missing_ok=True)
            return "repacked", size
        if args.kind == "flow":
            images = [fit_image(rgb(item["path"]), CANVAS)[0] for item in inputs]
            direct = farneback(*images)
            arrays = dict(zip(("forward", "backward"), direct))
            if legacy is not None and legacy.spec.get("storage") == STORAGE:
                try:
                    candidate = legacy.match(row, CANVAS, inputs)
                    if candidate is not None:
                        retained = checked_arrays(candidate, cache.fields)
                        max_delta = max(float(np.max(np.abs(arrays[key] - retained[key]))) for key in arrays)
                        if max_delta <= LEGACY_FLOW_MAX_DELTA:
                            if any(source(item["path"]) != item for item in inputs):
                                raise RuntimeError(f"RGB source changed during production: {row['id']}")
                            path.parent.mkdir(parents=True, exist_ok=True)
                            linked = path.with_suffix(".link")
                            linked.unlink(missing_ok=True)
                            os.link(candidate, linked)
                            write_json(path.with_suffix(".legacy.json"), {
                                "identity": identity, "sha256": file_hash(linked),
                                "online_max_delta_px": max_delta, "storage": STORAGE})
                            linked.replace(path)
                            cache.read(row, previous)
                            return "legacy", path.stat().st_size
                except FileNotFoundError:
                    # Historical links can be retired while this build is in progress.
                    pass
        elif args.ssh_depth:
            if remote is None:
                from explore_b.video.remote_depth import RemoteDepth
                remote = RemoteDepth(args.ssh_depth, spec)
                stack.callback(remote.close)
            depth = remote.predict_file(inputs[0]["path"])
            arrays = {"depth": fit_image(depth, CANVAS)[0]}
        else:
            if model is None:
                import torch
                from depth_project.models.unidepth import UniDepthAdapter
                torch.backends.cuda.matmul.allow_tf32 = False
                model = UniDepthAdapter(args.weights, fp32=True)
            depth = model.predict(rgb(inputs[0]["path"]))
            arrays = {"depth": fit_image(depth, CANVAS)[0]}
        if any(source(item["path"]) != item for item in inputs):
            raise RuntimeError(f"RGB source changed during production: {row['id']}")
        path.with_suffix(".legacy.json").unlink(missing_ok=True)
        size = cache.write(path, identity, arrays)
        return "computed", size

    if not args.audit:
        cache.root.mkdir(parents=True, exist_ok=True)
    lock = cache.root / ".build.lock"
    mode = "audit" if args.audit else "build"
    summary = defaultdict(Counter)
    started = time.monotonic()
    count = 0
    last_progress = started
    progress = f"progress.{args.dataset}.json" if args.dataset else "progress.json"
    if args.manifest.resolve() != (PROJECT / read_json(CONFIG)["manifest"]).resolve():
        progress = f"progress.{args.manifest.stem}.json"
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        if not args.audit:
            stack.enter_context(exclusive(lock, shared=bool(args.dataset)))
            recipe_path = cache.root / "recipe.json"
            if args.dataset:
                stack.enter_context(exclusive(cache.root / f".{args.dataset}.lock"))
            with exclusive(cache.root / ".recipe.lock", wait=True):
                storage_spec = {**spec, "storage": STORAGE}
                prior = read_json(recipe_path) if recipe_path.exists() else None
                if prior is None or prior == spec:
                    write_json(recipe_path, storage_spec)
                elif prior != storage_spec:
                    raise ValueError(f"Existing cache recipe changed: {recipe_path}")
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
        for (dataset, split, sequence), items in sorted(groups.items()):
            if args.dataset and dataset != args.dataset:
                continue
            if args.limit:
                items = items[:max(0, args.limit-count)]
            totals = Counter()
            batch_size = args.workers * 2
            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                results = pool.map(handle, batch) if args.workers > 1 else map(handle, batch)
                for status, size in results:
                    totals[status] += 1
                    totals["bytes"] += size
                now = time.monotonic()
                if not args.audit and now - last_progress >= 20:
                    partial = count + start + len(batch)
                    write_json(cache.root / progress, {
                        "processed": partial, "expected": expected, "splits": summary,
                        "in_progress": {"dataset": dataset, "split": split, "sequence": sequence, **totals}})
                    print(f"{args.kind} {dataset}/{split}/{sequence}: {partial}/{expected} artifacts", flush=True)
                    last_progress = now
            count += len(items)
            summary[f"{dataset}/{split}"].update(totals)
            print(json.dumps({"mode": mode, "kind": args.kind, "dataset": dataset, "split": split,
                              "sequence": sequence, "processed": count, "expected": expected,
                              "seconds": round(time.monotonic()-started, 1), **totals}), flush=True)
            if not args.audit:
                write_json(cache.root / progress,
                           {"processed": count, "expected": expected, "splits": summary})
            if args.limit and count >= args.limit:
                break
    report = {"mode": mode, "kind": args.kind, "storage": STORAGE, "processed": count, "expected": expected,
              "splits": summary, "elapsed_seconds": round(time.monotonic()-started, 1)}
    print(json.dumps(report), flush=True)
    if args.report:
        write_json(args.report, report)
    if any(value["missing_or_invalid"] or value["needs_repack"] for value in summary.values()):
        raise SystemExit(1)


def main():
    config = read_json(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("depth", "flow"))
    parser.add_argument("--project-cache", type=Path, default=CACHE_ROOT)
    parser.add_argument("--root", type=Path, default=ACTIVE_ROOT)
    parser.add_argument("--manifest", type=Path, default=PROJECT / config["manifest"])
    parser.add_argument("--weights", type=Path, default=PROJECT / config["weights"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ssh-depth", metavar="HOST")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--dataset", choices=("nyuv2", "tum"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0 or (args.kind == "depth" and not args.audit and args.workers != 1):
        parser.error("Use positive workers, nonnegative limit, and one GPU inference worker")
    if args.ssh_depth and (args.kind != "depth" or args.dataset != "tum" or args.audit):
        parser.error("Remote depth inference requires depth --dataset tum in build mode")
    run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Paused. Restart the same command to reuse committed cache files.", flush=True)
        raise SystemExit(130) from None
