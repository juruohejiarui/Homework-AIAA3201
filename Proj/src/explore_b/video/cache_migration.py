"""Plan, link and verify the retirement of the previous video cache layout."""
import argparse
from collections import Counter
import errno
import json
import os
from pathlib import Path
import stat
from zipfile import BadZipFile
from zlib import error as InvalidDeflate

from depth_project.io import read_json, write_json
from explore_b.video.component_cache import CACHE_ROOT, checked_arrays, exclusive
from explore_b.video.flow_cache import legacy_relative

ARTIFACTS = {
    "flow/farneback": ("forward", "backward"),
    "teacher/farneback": ("visibility",),
    "frames": ("inverse_depth",),
}
SOURCES = {"da2": Path("glob/frontends/da2"), "shared": Path("glob")}


def inventory(root):
    def fail(error):
        raise error

    for directory, folders, files in os.walk(root, onerror=fail):
        directory = Path(directory)
        for name in folders[:]:
            if (directory / name).is_symlink():
                files.append(name)
                folders.remove(name)
        for name in files:
            yield directory / name


def stamp(path):
    info = path.lstat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode]


def matches_stamp(path, recorded):
    # Mount drivers can assign different device numbers and permission masks.
    current = stamp(path)
    return current[1:4] == recorded[1:4] and stat.S_IFMT(current[4]) == stat.S_IFMT(recorded[4])


def source_matches(record, size, cutoff):
    try:
        info = Path(record["source"]).stat()
        return info.st_size == record["bytes"] == size and info.st_mtime_ns <= cutoff
    except (FileNotFoundError, KeyError):
        return False


def historical_entries(old, known):
    for label, branch in SOURCES.items():
        root = old / branch
        spec = read_json(root / "recipe.json")
        expected_recipe = "glob-da2" if label == "da2" else "glob"
        if spec["id"] != expected_recipe or spec["schema"] != 4:
            raise ValueError(f"Unsupported legacy recipe in {root}")
        for job_file in sorted(root.glob("jobs/*/job.json")):
            directory = job_file.parent
            try:
                job = read_json(job_file)
                sources = read_json(directory / "sources.json")
                receipt_path = directory / "local.complete.json"
                receipt = read_json(receipt_path)
                sizes = receipt["sizes"]
                if (job["recipe"] != spec["id"] or receipt["recipe"] != spec["id"]
                        or job["job"] != directory.name or receipt["job"] != directory.name
                        or len(job["rows"]) != receipt["pairs"]
                        or set(sizes) != set(job["outputs"]) or sum(sizes.values()) != receipt["bytes"]):
                    raise ValueError("Recipe or job receipt mismatch")
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                continue
            cutoff = receipt_path.stat().st_mtime_ns
            bindings = {key: source_matches(record, job["inputs"].get(key), cutoff)
                        for key, record in sources.items()}
            seen = set()
            for row in job["rows"]:
                dataset = row["dataset"]
                canvas = spec["data"]["canvas_kitti" if dataset == "kitti" else "canvas_indoor"]
                candidates = ([(kind, False) for kind in ("flow/farneback", "teacher/farneback")]
                              if label == "shared" else [("frames", True), ("frames", False)])
                for kind, previous in candidates:
                    relative = legacy_relative(row, kind, previous)
                    if relative in seen or str(relative) not in sizes:
                        continue
                    seen.add(relative)
                    path = root / relative
                    if path.relative_to(old).as_posix() in known:
                        continue
                    if not path.exists() or path.is_symlink():
                        continue
                    keys = (("previous_rgb", "current_rgb") if kind != "frames"
                            else ("previous_rgb" if previous else "current_rgb",))
                    target = Path(label) / relative
                    state = "verified"
                    shape = (2 if kind.startswith("flow/") else 1, *canvas)
                    if not all(bindings.get(row[key], False) for key in keys):
                        state, target = "pending_source", Path("unverified") / target
                    if path.stat().st_size != sizes[str(relative)]:
                        state, target = "pending_receipt", Path("unverified") / Path(label) / relative
                    try:
                        checked_arrays(path, {key: shape for key in ARTIFACTS[kind]})
                    except (BadZipFile, EOFError, KeyError, ValueError, InvalidDeflate):
                        state, target = "invalid_payload", None
                    yield path, target, state
            print(f"Scanned {label}/{directory.name}: {len(seen)} retained component candidates", flush=True)


def resume_plan(temporary, old, stats, blocked=None, reinspect=None):
    known = set()
    seen = set()
    if not temporary.exists():
        return known
    with temporary.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(start)
                break
            entry = json.loads(line)
            name = entry["old"]
            if name in seen:
                raise ValueError(f"Duplicate path in partial migration inventory: {name}")
            seen.add(name)
            try:
                matches = matches_stamp(safe(old, name), entry["stat"])
            except FileNotFoundError:
                if reinspect is None:
                    raise
                reinspect[name] = "no longer present"
                continue
            except OSError as error:
                if blocked is None or error.errno not in (errno.EIO, errno.EINVAL):
                    raise
                blocked[name] = str(error)
                known.add(name)
                continue
            if not matches:
                if reinspect is not None:
                    reinspect[name] = "file metadata changed; requires payload revalidation"
                    continue
                raise ValueError(f"Partial migration inventory no longer matches old cache: {name}")
            reason = entry["classification"]
            stats[reason] += 1
            stats[reason + "_bytes"] += entry["stat"][2]
            known.add(name)
    return known


def make_plan(project, plan):
    old = project / "explore_a"
    if not old.is_dir() or old.is_symlink():
        raise ValueError(f"Missing historical directory: {old}")
    plan.parent.mkdir(parents=True, exist_ok=True)
    temporary = plan.with_suffix(".part")
    stats = Counter()
    blocked = {}
    reinspect = {}
    known = resume_plan(temporary, old, stats, blocked, reinspect)
    if reinspect:
        compact = temporary.with_suffix(".recheck")
        with compact.open("w") as stream:
            for entry in records(temporary):
                if entry["old"] not in reinspect:
                    stream.write(json.dumps(entry) + "\n")
        compact.replace(temporary)
        report = plan.with_suffix(".rechecked.json")
        prior = read_json(report) if report.exists() else {}
        write_json(report, {**prior, **reinspect})
        print(f"Rechecking {len(reinspect)} changed checkpoint entries", flush=True)
    blocked_report = plan.with_suffix(".blocked.json")
    if blocked:
        write_json(blocked_report, {"status": "scan_continues_retirement_blocked", "paths": blocked})
        print(f"{len(blocked)} checkpoint paths have disk I/O errors; keeping the old directory", flush=True)
    print(f"Resuming with {len(known)} previously scanned paths", flush=True)
    with temporary.open("a") as stream:
        def record(path, target, reason):
            rel = path.relative_to(old).as_posix()
            signature = stamp(path)
            stats[reason] += 1
            stats[reason + "_bytes"] += signature[2]
            stream.write(json.dumps({"old": rel, "target": target.as_posix() if target else None,
                                     "classification": reason, "stat": signature}) + "\n")
            known.add(rel)

        for path, target, reason in historical_entries(old, known):
            record(path, target, reason)
        for path in inventory(old):
            relative = path.relative_to(old)
            if relative.as_posix() in known:
                continue
            parts = relative.parts
            is_payload = path.suffix == ".npz"
            retired = is_payload and any(parts[i:i+2] in (("flow", "raft"), ("teacher", "raft"))
                                         for i in range(len(parts)-1))
            if retired:
                record(path, None, "retired_raft")
                continue
            for label, branch in SOURCES.items():
                if relative.is_relative_to(branch):
                    name = relative.relative_to(branch)
                    if name.name == "recipe.json" or name.parts[0] == "jobs":
                        record(path, Path(label) / name, "provenance")
                    else:
                        record(path, Path("unverified") / relative, "pending_inventory")
                    break
            else:
                record(path, Path("unverified") / relative, "pending_inventory")
    if blocked:
        print("Scan checkpoint saved. Restore access to the paths in the blocked report before retiring.", flush=True)
        return
    temporary.replace(plan)
    blocked_report.unlink(missing_ok=True)
    write_json(plan.with_suffix(".summary.json"), stats)
    print(json.dumps(stats), flush=True)


def records(plan):
    with plan.open() as stream:
        for line in stream:
            yield json.loads(line)


def safe(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe migration path: {name}")
    candidate = root / relative
    if not candidate.parent.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Migration path escapes its root: {candidate}")
    return candidate


def apply(project, plan, retire):
    old, history = project / "explore_a", project / "history"
    marker = plan.with_suffix(".retiring.json")
    with exclusive(project / ".cache-migration.lock"):
        resumed = marker.exists()
        if resumed and not retire:
            raise ValueError("Retirement is in progress. Resume with the retire command.")
        known = set()
        for entry in records(plan):
            path = safe(old, entry["old"])
            try:
                if not matches_stamp(path, entry["stat"]):
                    raise ValueError(f"Old cache differs from migration inventory: {path}")
                known.add(entry["old"])
            except FileNotFoundError:
                if not resumed:
                    raise
            if entry["target"] is None:
                continue
            target = safe(history, entry["target"])
            if not resumed:
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(path, target, follow_symlinks=False)
                except FileExistsError:
                    pass
                except OSError as error:
                    if error.errno in (errno.ENOTSUP, errno.EXDEV):
                        raise RuntimeError("Expected same-volume hard links on ResourcesLow") from error
                    raise
            if not matches_stamp(target, entry["stat"]) or (
                    entry["old"] in known and stamp(path) != stamp(target)):
                raise ValueError(f"Migration destination does not match source: {target}")
        actual = {p.relative_to(old).as_posix() for p in inventory(old)} if old.exists() else set()
        if actual != known:
            raise ValueError("Unexpected old files appeared during migration")
        os.sync()
        print(f"Verified migration inventory for {len(known)} paths", flush=True)
        if retire:
            write_json(marker, {"phase": "retiring"})
            os.sync()
            for entry in records(plan):
                if entry["old"] not in known:
                    continue
                path = safe(old, entry["old"])
                if not matches_stamp(path, entry["stat"]):
                    raise ValueError(f"Old cache changed before removal: {path}")
                path.unlink()
            for directory, _, _ in os.walk(old, topdown=False):
                Path(directory).rmdir()
            os.sync()
            write_json(marker, {"phase": "complete"})
            print("Removed old layout after verifying retained files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "link", "retire"))
    parser.add_argument("--project-cache", type=Path, default=CACHE_ROOT)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "plan":
        make_plan(args.project_cache, args.plan)
    else:
        apply(args.project_cache, args.plan, args.mode == "retire")


if __name__ == "__main__":
    main()
