"""Read-only payload and provenance audit of quarantined historical cache files."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from depth_project.data.video_frames import fit_image
from depth_project.io import read_json, write_json
from explore_b.video.cache_migration import records, safe, source_matches
from explore_b.video.component_cache import (
    BAD_ARTIFACT, CACHE_ROOT, LEGACY_FLOW_MAX_DELTA, checked_arrays, rgb,
)
from explore_b.video.farneback import farneback
from explore_b.video.flow_cache import legacy_relative


class HistoricalAudit:
    def __init__(self, history):
        self.history = Path(history)
        self.shared = self.history / "shared"
        recipe = read_json(self.shared / "recipe.json")
        if recipe["id"] != "glob" or recipe["storage"] != "fp32-npz-deflate-9":
            raise ValueError("Unrecognized historical recipe")
        self.indoor = tuple(recipe["data"]["canvas_indoor"])
        self.kitti = tuple(recipe["data"]["canvas_kitti"])

    @lru_cache(maxsize=8)
    def job(self, name):
        root = self.shared / "jobs" / name
        try:
            job = read_json(root / "job.json")
            sources = read_json(root / "sources.json")
        except BAD_ARTIFACT:
            return {}, {}, {}
        if job["recipe"] != "glob" or job["job"] != name:
            raise ValueError(f"Unexpected historical job metadata: {root}")
        index = {(row["camera"], row["current_id"]): row for row in job["rows"]}
        policy = {}
        for key in ("discarded_length", "skipped_length", "local.complete"):
            p = root / f"{key}.json"
            if p.is_file():
                policy[key] = read_json(p)
        return index, sources, policy

    def payload(self, original, path):
        kind, algorithm, dataset = original.parts[1:4]
        if algorithm != "farneback" or kind not in ("flow", "teacher"):
            return "unknown_payload", {}
        canvas = self.kitti if dataset == "kitti" else self.indoor
        fields = ({"forward": (2, *canvas), "backward": (2, *canvas)}
                  if kind == "flow" else {"visibility": (1, *canvas)})
        try:
            arrays = checked_arrays(path, fields)
        except BAD_ARTIFACT as error:
            return "invalid_payload", {"error": repr(error)}
        if dataset == "kitti":
            sequence, camera = original.parts[5:7]
        elif dataset in ("tum", "nyuv2"):
            sequence = original.parts[5]
            camera = "rgb" if dataset == "tum" else "h5_rgb"
        else:
            return "readable_provenance_unverified", {"reason": "unrecognized dataset"}
        prefix = "nyuv2_h5" if dataset == "nyuv2" else dataset
        job_name = f"{prefix}__{sequence}"
        rows, sources, policy = self.job(job_name)
        row = rows.get((camera, original.stem))
        detail = {"job": job_name, "job_excluded_by_length": "skipped_length" in policy}
        relative = original.relative_to("glob")
        if row is None or legacy_relative(row, f"{kind}/farneback") != relative:
            return "readable_provenance_unverified", {**detail, "reason": "no matching historical pair"}
        detail["pair"] = row["id"]
        inputs = [sources.get(row[k]) for k in ("previous_rgb", "current_rgb")]
        if not all(x and source_matches(x, x["bytes"], path.stat().st_mtime_ns) for x in inputs):
            return "readable_provenance_unverified", {**detail, "reason": "recorded RGB could not be confirmed"}

        receipt = policy.get("local.complete")
        if (receipt is not None and receipt.get("job") == job_name and receipt.get("recipe") == "glob"
                and receipt.get("sizes", {}).get(relative.as_posix()) == path.stat().st_size):
            return "verified_receipt", detail
        if kind == "teacher":
            return "teacher_readable_without_receipt", detail

        try:
            images = [fit_image(rgb(item["source"]), canvas)[0] for item in inputs]
            direct = farneback(*images)
        except (OSError, ValueError, cv2.error) as error:
            return "readable_provenance_unverified", {**detail, "reason": repr(error)}
        delta = max(float(np.max(np.abs(arrays[key]-field))) for key,field in zip(fields,direct))
        detail["online_max_delta_px"] = delta
        return ("verified_online" if delta <= LEGACY_FLOW_MAX_DELTA
                else "readable_online_difference"), detail

    def inspect(self, entry):
        original = Path(entry["old"])
        target = entry["target"]
        result = {"old": entry["old"], "target": target}
        try:
            path = safe(self.history, target)
            if path.is_symlink() or not path.is_file():
                return {**result, "status": "missing_or_not_regular"}
            if original.suffix == ".npz":
                status, details = self.payload(original, path)
            elif original.suffix == ".json":
                read_json(path)
                status, details = "metadata_readable", {}
            elif original.suffix in (".yaml", ".yml"):
                yaml.safe_load(path.read_text())
                status, details = "metadata_readable", {}
            elif original.suffix == ".csv":
                with path.open(newline="") as stream:
                    list(csv.reader(stream, strict=True))
                status, details = "metadata_readable", {}
            elif original.suffix == ".lock":
                status, details = "historical_lock", {}
            elif ".npz." in original.name:
                status, details = "temporary_artifact", {}
            else:
                status, details = "unclassified_file", {}
            return {**result, "status": status, **details}
        except (OSError, ValueError, TypeError, KeyError, csv.Error, yaml.YAMLError, cv2.error) as error:
            return {**result, "status": "read_or_metadata_error", "error": repr(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=CACHE_ROOT / "history")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cv2.setNumThreads(1)
    audit = HistoricalAudit(args.history)
    pending = [entry for entry in records(args.plan)
               if entry["target"] and Path(entry["target"]).parts[0] == "unverified"]
    totals = Counter()
    result_path = args.report.with_suffix(".jsonl")
    partial = result_path.with_suffix(".part")
    completed = 0
    if partial.exists():
        with partial.open("r+b") as checkpoint:
            while True:
                offset = checkpoint.tell()
                line = checkpoint.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    checkpoint.truncate(offset)
                    break
                result = json.loads(line)
                if completed == len(pending) or result["target"] != pending[completed]["target"]:
                    raise ValueError("Historical audit checkpoint disagrees with the migration inventory")
                totals[result["status"]] += 1
                completed += 1
    with partial.open("a") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(completed, len(pending), 32):
            batch = pending[start:start+32]
            for result in pool.map(audit.inspect, batch):
                totals[result["status"]] += 1
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            checked = start + len(batch)
            if (start-completed) % 256 == 0 or checked == len(pending):
                print(json.dumps({"checked": checked, "expected": len(pending), "counts": totals}), flush=True)
    partial.replace(result_path)
    report = {"checked": len(pending), "results": totals, "detail": str(result_path)}
    write_json(args.report, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
