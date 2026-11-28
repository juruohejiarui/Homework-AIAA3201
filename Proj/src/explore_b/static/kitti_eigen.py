"""Frozen single-image KITTI Eigen cohorts and camera-Z scoring inputs."""
import argparse
import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from depth_project.io import read_rgb, write_json, file_hash
from depth_project.paths import PROJECT

STORAGE = PROJECT / "storage/part3_b"
EIGEN_TEST = STORAGE / "kitti_eigen_test_files.txt"
DEFAULT_MANIFEST = STORAGE / "kitti_eigen_single_image.json.gz"
RAW = PROJECT / "data/kitti/raw"


def sample(raw, folder, frame, camera, split):
    sequence = Path(folder).name
    base = raw / folder
    calibration = base.parent
    name = f"{frame:010d}"
    return {
        "id": f"{sequence}:image_0{camera}:{name}",
        "drive": sequence,
        "split": split,
        "camera": camera,
        "rgb": str(base / f"image_0{camera}/data/{name}.png"),
        "lidar": str(base / f"velodyne_points/data/{name}.bin"),
        "camera_calibration": str(calibration / "calib_cam_to_cam.txt"),
        "lidar_calibration": str(calibration / "calib_velo_to_cam.txt"),
    }


def freeze(source, output, raw=RAW, eigen=EIGEN_TEST):
    test = []
    for line in eigen.read_text().splitlines():
        folder, frame, side = line.split()
        test.append(sample(raw, folder, int(frame), {"l": 2, "r": 3}[side], "test"))
    protected = {row["drive"] for row in test}
    if len(test) != 697 or len(protected) != 28 or len({r["id"] for r in test}) != 697:
        raise ValueError("Expected the fixed 697-image Eigen test over 28 drives")

    development = {}
    for row in source:
        if row["dataset"] != "kitti" or row["split"] not in ("train", "dev"):
            continue
        drive = row["sequence"]
        if drive in protected:
            raise ValueError(f"Eigen test drive in development: {drive}")
        candidate = sample(raw, f"{drive[:10]}/{drive}", int(row["current_id"]),
                           int(row["camera"][-1]), row["split"])
        old = development.setdefault(candidate["id"], candidate)
        if old != candidate:
            raise ValueError(f"Conflicting single-image sample {candidate['id']}")
    rows = list(development.values()) + test
    missing = {key: 0 for key in ("rgb", "lidar", "camera_calibration", "lidar_calibration")}
    qualified = []
    drives = {}
    for row in rows:
        previous = drives.setdefault(row["drive"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Drive crosses splits: {row['drive']}")
        absent = [key for key in missing if not Path(row[key]).is_file()]
        if absent and row["split"] == "test":
            raise FileNotFoundError((row["id"], absent))
        for key in absent:
            missing[key] += 1
        if not absent:
            qualified.append(row)
    counts = dict(Counter(row["split"] for row in qualified))
    if set(counts) != {"train", "dev", "test"}:
        raise ValueError("Missing KITTI fit, validation or test cohort")
    manifest = {"schema": 1, "dataset": "kitti_eigen_single_image",
                "test_list_sha256": file_hash(eigen), "test_drives": sorted(protected),
                "counts": counts, "missing_development_inputs": missing,
                "depth_encoding": "raw_lidar_camera_z", "crop": "Garg",
                "depth_bounds_m": [0.001, 80], "samples": qualified}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as target, gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(manifest, separators=(",", ":")).encode())
    temporary.replace(output)
    return manifest


@lru_cache(maxsize=32)
def calibration(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        key, _, values = line.partition(":")
        try:
            result[key] = np.array([float(value) for value in values.split()])
        except ValueError:
            continue
    return result


def load_sample(row):
    """Load native RGB and audited single-scan, nearest-camera-Z LiDAR GT."""
    rgb = read_rgb(row["rgb"])
    camera = calibration(row["camera_calibration"])
    velo = calibration(row["lidar_calibration"])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = velo["R"].reshape(3, 3), velo["T"]
    rectified = np.eye(4)
    rectified[:3, :3] = camera["R_rect_00"].reshape(3, 3)
    points = np.fromfile(row["lidar"], np.float32).reshape(-1, 4).astype(np.float64)
    points = points[points[:, 0] >= 0]
    points[:, 3] = 1
    projection = camera[f'P_rect_0{row["camera"]}'].reshape(3, 4) @ rectified @ transform
    coordinates = (projection @ points.T).T
    coordinates = coordinates[coordinates[:, 2] > 0]
    pixels = np.round(coordinates[:, :2] / coordinates[:, 2:3]).astype(int) - 1
    height, width = rgb.shape[:2]
    x, y = pixels.T
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    depth = np.full((height, width), np.inf)
    np.minimum.at(depth, (y[valid], x[valid]), coordinates[valid, 2])
    depth[~np.isfinite(depth)] = 0
    return rgb, depth


def garg_mask(depth):
    height, width = depth.shape
    crop = np.zeros_like(depth, dtype=bool)
    crop[int(.40810811 * height):int(.99189189 * height),
         int(.03594771 * width):int(.96405229 * width)] = True
    return crop & np.isfinite(depth) & (depth > .001) & (depth < 80)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--inspect", action="store_true", help="Decode and verify the 697 test samples")
    args = parser.parse_args()
    with gzip.open(args.manifest, "rt") as stream:
        data = json.load(stream)
    if args.inspect:
        tested = 0
        for row in data["samples"]:
            if row["split"] == "test":
                _, depth = load_sample(row)
                if not garg_mask(depth).any():
                    raise ValueError(f'Empty scoring mask for {row["id"]}')
                tested += 1
        if tested != 697:
            raise ValueError(f"Expected 697 Eigen test images, got {tested}")
    print(json.dumps({key: data[key] for key in ("counts", "missing_development_inputs", "crop")}, indent=2))


if __name__ == "__main__":
    main()
