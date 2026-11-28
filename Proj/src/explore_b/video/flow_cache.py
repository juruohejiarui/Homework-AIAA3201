"""Active Farneback reader plus source checks for retained historical flow."""
from functools import lru_cache
from pathlib import Path

from depth_project.io import read_json
from explore_b.video.component_cache import (
    ACTIVE_ROOT, BAD_ARTIFACT, ComponentCache, checked_arrays, recipe,
)

LOCAL_CACHE = ACTIVE_ROOT


def job_name(row):
    prefix = "nyuv2_h5" if row["dataset"] == "nyuv2" else row["dataset"]
    return f"{prefix}__{row['sequence']}"


def legacy_relative(row, kind, previous=False):
    dataset, sequence, camera = (row[key] for key in ("dataset", "sequence", "camera"))
    frame = row["previous_id" if previous else "current_id"]
    if any(not s or s in (".", "..") or any(c in s for c in "/\\:\0")
           for s in (sequence, camera, frame)):
        raise ValueError("Unsafe legacy component identity")
    root = Path(kind) / dataset
    if dataset == "kitti" and camera in ("image_02", "image_03"):
        directory = root / sequence[:10] / sequence / camera / "data"
    elif dataset == "nyuv2" and camera == "h5_rgb":
        directory = root / "h5" / sequence / "rgb"
    elif dataset == "tum" and camera == "rgb":
        directory = root / "sequences" / sequence / "rgb"
    else:
        raise ValueError(f"Unsupported legacy component {dataset}/{camera}")
    return directory / f"{frame}.npz"


class FarnebackCache:
    def __init__(self, root=LOCAL_CACHE):
        self.cache = ComponentCache(root, "flow", recipe("flow"))

    def read(self, row, canvas):
        if list(canvas) != self.cache.spec["canvas"]:
            raise ValueError("Farneback cache canvas does not match the requested canvas")
        try:
            arrays = self.cache.read(row)
        except FileNotFoundError:
            return None
        return arrays["forward"], arrays["backward"]


class LegacyFarnebackCache:
    def __init__(self, root, relocated=None):
        self.root = root
        self.relocated = relocated
        self.spec = read_json(root / "recipe.json")
        if ("farneback" not in self.spec["flows"] or self.spec["precision"]["flow"] != "fp32"
                or self.spec["schema"] != 4 or self.spec["id"] != "glob"):
            raise ValueError("Unknown historical Farneback recipe")

    @classmethod
    def available(cls, project_cache):
        old = project_cache / "explore_a/glob"
        history = project_cache / "history/shared"
        if (old / "recipe.json").is_file():
            return cls(old, relocated=history)
        if (history / "recipe.json").is_file():
            return cls(history)
        return None

    def artifact(self, relative):
        if self.relocated is not None:
            moved = self.relocated / relative
            if moved.is_file() and not moved.is_symlink():
                return moved
        return self.root / relative

    @lru_cache(maxsize=24)
    def sources(self, name):
        directory = Path("jobs") / name
        job = read_json(self.artifact(directory / "job.json"))
        source = read_json(self.artifact(directory / "sources.json"))
        path = self.artifact(directory / "local.complete.json")
        receipt = read_json(path)
        if (job["recipe"] != "glob" or receipt["recipe"] != job["recipe"]
                or receipt["job"] != name or set(receipt["sizes"]) != set(job["outputs"])):
            raise ValueError(f"Conflicting provenance: {directory}")
        return {row["id"]: row for row in job["rows"]}, source, receipt["sizes"], path.stat().st_mtime_ns

    def match(self, row, canvas, inputs):
        if list(canvas) != self.spec["data"]["canvas_indoor"]:
            return None
        relative = legacy_relative(row, "flow/farneback")
        path = self.artifact(relative)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            rows, sources, sizes, completed = self.sources(job_name(row))
            fixed = rows[row["id"]]
            if any(fixed[k] != row[k] for k in ("dataset", "sequence", "camera", "previous_id", "current_id")):
                return None
            if any(Path(sources[fixed[f"{prefix}_rgb"]]["source"]).resolve() != Path(item["path"])
                   or sources[fixed[f"{prefix}_rgb"]]["bytes"] != item["bytes"]
                   or item["mtime_ns"] > completed
                   for prefix, item in zip(("previous", "current"), inputs)):
                return None
            if path.stat().st_size != sizes[str(relative)]:
                return None
            checked_arrays(path, {"forward": (2, *canvas), "backward": (2, *canvas)})
        except BAD_ARTIFACT:
            return None
        return path
