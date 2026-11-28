"""Score uncalibrated UniDepthV2 on the frozen 697-image KITTI Eigen test."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from depth_project.evaluation.metrics import depth_metrics
from depth_project.io import file_hash, read_json, write_json
from depth_project.models.unidepth import UniDepthAdapter
from depth_project.paths import PROJECT
from explore_b.static.kitti_eigen import garg_mask, load_sample


def run(config, upstream_crop=False):
    manifest_path = PROJECT / config["manifest"]
    weights = PROJECT / config["weights"]
    output = PROJECT / config["output"]
    levels = config["resolution_levels"]
    if upstream_crop:
        output = output / "upstream_crop"
        levels = {"upstream_default": None}
    with gzip.open(manifest_path, "rt") as stream:
        manifest = json.load(stream)
    rows = [row for row in manifest["samples"] if row["split"] == "test"]
    drives = {row["drive"] for row in rows}
    if (len(rows) != 697 or len({row["id"] for row in rows}) != 697
            or len(drives) != 28 or drives != set(manifest["test_drives"])
            or any(row["drive"] in drives and row["split"] != "test"
                   for row in manifest["samples"])
            or manifest["crop"] != "Garg" or manifest["depth_bounds_m"] != [.001, 80]
            or manifest["depth_encoding"] != "raw_lidar_camera_z"):
        raise ValueError("The fixed KITTI Eigen protocol failed validation")

    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "manifest_sha256": file_hash(manifest_path),
        "weights_sha256": file_hash(weights / "model.safetensors"),
        "model_config_sha256": file_hash(weights / "config.json"),
        "resolution_levels": levels,
        "precision": "float32",
        "interpolation": "bilinear",
        "input": "RGB only",
        "base_crop": "bottom-centred 352x1216" if upstream_crop else "native RGB",
        "aggregation": "per-image mean",
        "alignment": "none",
    }
    model = UniDepthAdapter(weights)
    results = {}
    paper = config["paper_table_vi"]
    for name, level in levels.items():
        if level is None:
            del model.model.resolution_level
        else:
            model.model.resolution_level = level
        scores = []
        for index, row in enumerate(rows, 1):
            rgb, depth = load_sample(row)
            if upstream_crop:
                height, width = depth.shape
                top, left = height - 352, (width - 1216) // 2
                if top < 0 or left < 0:
                    raise ValueError(f'Image smaller than upstream KITTI crop: {row["id"]}')
                rgb = rgb[top:top + 352, left:left + 1216]
                depth = depth[top:top + 352, left:left + 1216]
            mask = garg_mask(depth)
            prediction = model.predict(rgb)
            if prediction.shape != depth.shape or not np.isfinite(prediction).all() or not mask.any():
                raise ValueError(f'Invalid data for {row["id"]}')
            scores.append({"id": row["id"], **depth_metrics(
                np.clip(prediction[mask].astype(np.float64), .001, 80), depth[mask])})
            if index % 50 == 0 or index == len(rows):
                print(f"{name} {index}/{len(rows)}", flush=True)
        averages = {key: float(np.mean([row[key] for row in scores])) for key in paper}
        results[name] = {"count": len(rows), "metrics": averages,
                         "difference_from_paper": {key: averages[key] - paper[key] for key in paper}}
        write_json(output / f"{name}_per_image.json", scores)
        write_json(output / "metrics.json", {"identity": identity, "paper_table_vi": paper,
                                             "public_checkpoint_results": results})
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT / "configs/explore_b/kitti_eigen_reproduction.json")
    parser.add_argument("--upstream-crop", action="store_true",
                        help="Use the upstream KITTI dataset's 352x1216 crop before Garg")
    args = parser.parse_args()
    run(read_json(args.config), args.upstream_crop)


if __name__ == "__main__":
    main()
