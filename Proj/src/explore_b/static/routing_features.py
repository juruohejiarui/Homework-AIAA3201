"""On-demand pooled features from the same frozen UniDepthV2 forward."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import batched
from pathlib import Path

import h5py
import numpy as np
import torch

from depth_project.io import file_hash, read_rgb
from depth_project.models.unidepth import UniDepthAdapter
from depth_project.paths import PROJECT
from explore_b.static.nyu_mat import pinned


def rgb_batch(dataset, handle, rows):
    if dataset == "nyu":
        return [handle["images"][row.source - 1].transpose(2, 1, 0) for row in rows]
    return [read_rgb(row.source["rgb"]) for row in rows]


@torch.inference_mode()
def latent_features(source_cfg, dataset, root, split, rows):
    recipe = source_cfg["datasets"][dataset]
    dst = root / "latent" / split
    dst.mkdir(parents=True, exist_ok=True)
    size = 1 if dataset == "nyu" else source_cfg["frontend_batch"]
    weights = PROJECT / recipe["weights"]
    paths = [dst / f"{row.id}.npy" for row in rows]
    pinned(dst / "identity.json", {"ids": [r.id for r in rows], "batch": size,
                                   "level": source_cfg["resolution_level"],
                                   "weights": file_hash(weights / "model.safetensors"),
                                   "code": file_hash(Path(__file__)), "pooling": "mean over feature HW"})
    groups = [group for group in batched(zip(rows, paths, strict=True), size)
              if any(not path.exists() for _, path in group)]
    if groups:
        print(f"{dataset} {split}: extracting frozen descriptor for {len(groups)} batches", flush=True)
        model = UniDepthAdapter(weights, fp32=True)
        model.model.resolution_level = source_cfg["resolution_level"]
        context = h5py.File(PROJECT / recipe["mat"]) if dataset == "nyu" else nullcontext()
        with context as handle, ThreadPoolExecutor(max_workers=1) as cpu:
            pending = cpu.submit(rgb_batch, dataset, handle, [row for row, _ in groups[0]])
            for i, group in enumerate(groups):
                images = pending.result()
                if i + 1 < len(groups):
                    pending = cpu.submit(rgb_batch, dataset, handle, [row for row, _ in groups[i + 1]])
                by_shape = defaultdict(list)
                for j, image in enumerate(images):
                    by_shape[image.shape].append(j)
                for js in by_shape.values():
                    input_array = np.stack([images[j].transpose(2, 0, 1) for j in js])
                    with torch.autocast("cuda", enabled=False):
                        tensor = model.infer(model.model, torch.from_numpy(input_array).cuda())
                        feature = tensor["depth_features"].mean(dim=(-2, -1)).float().cpu().numpy()
                    for j, value in zip(js, feature, strict=True):
                        _, path = group[j]
                        if not np.isfinite(value).all():
                            raise ValueError(f"Nonfinite descriptor for {path}")
                        if not path.exists():
                            tmp = path.with_suffix(".part")
                            with tmp.open("wb") as stream:
                                np.save(stream, value, allow_pickle=False)
                            tmp.replace(path)
                if (i + 1) % 125 == 0 or i + 1 == len(groups):
                    print(f"{dataset} {split}: descriptor batches {i + 1}/{len(groups)}", flush=True)
        del model
        torch.cuda.empty_cache()
    return np.stack([np.load(path, allow_pickle=False) for path in paths])
