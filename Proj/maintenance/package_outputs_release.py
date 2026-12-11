"""Archive every regular output except explicit caches; never follow symlinks."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile


CACHE_COMPONENTS = {".git", "cache", ".cache", "latent", "tables", "__pycache__", "node_modules"}


def inventory(root):
    included, excluded = [], []
    for base, dirs, names in os.walk(root, followlinks=False):
        for name in list(dirs):
            path = Path(base) / name
            if path.is_symlink() or name in CACHE_COMPONENTS:
                excluded.append({"path": path.relative_to(root).as_posix(),
                                 "reason": "symlink" if path.is_symlink() else "cache",
                                 **({"target": os.readlink(path)} if path.is_symlink() else {})})
                dirs.remove(name)
        for name in names:
            path = Path(base) / name
            if path.is_symlink() or not path.is_file():
                excluded.append({"path": path.relative_to(root).as_posix(), "reason": "nonregular",
                                 **({"target": os.readlink(path)} if path.is_symlink() else {})})
            else:
                included.append(path)
    return sorted(included), excluded


class Parts:
    def __init__(self, destination, limit):
        self.destination, self.limit = destination, limit
        self.stream, self.size, self.offset = None, 0, 0
        self.assets = []

    def finish_part(self):
        if self.stream is not None:
            self.stream.close()
            self.assets.append({"name": self.path.name, "bytes": self.size,
                                "sha256": self.digest.hexdigest()})
            self.stream = None

    def write(self, data):
        view = memoryview(data)
        while view:
            if self.stream is None:
                self.path = self.destination / f"outputs-no-cache.tar.gz.part-{len(self.assets):03d}"
                self.stream = self.path.open("xb")
                self.size, self.digest = 0, hashlib.sha256()
            block = view[:self.limit - self.size]
            self.stream.write(block)
            self.digest.update(block)
            self.size += len(block)
            self.offset += len(block)
            view = view[len(block):]
            if self.size == self.limit:
                self.finish_part()
        return len(data)

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def tell(self):
        return self.offset


class HashedReader:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, count):
        data = self.stream.read(count)
        self.digest.update(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("Proj/outputs"))
    parser.add_argument("--checkpoints", type=Path, help="Also archive the standalone checkpoint directory")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--part-mib", type=int, default=512)
    args = parser.parse_args()
    if args.part_mib < 1:
        parser.error("--part-mib must be positive")
    root = args.root.resolve()
    destination = args.destination.resolve()
    if destination == root or root in destination.parents:
        parser.error("destination must be outside outputs")
    destination.mkdir(parents=True, exist_ok=True)
    roots = {"Proj/outputs": root}
    if args.checkpoints is not None:
        roots["Proj/checkpoints"] = args.checkpoints.resolve()
    files, excluded = [], []
    for prefix, source_root in roots.items():
        if not source_root.is_dir() or destination == source_root or source_root in destination.parents:
            parser.error(f"Invalid archive source or destination: {source_root}")
        members, skipped = inventory(source_root)
        files.extend((prefix + "/" + path.relative_to(source_root).as_posix(), path)
                     for path in members)
        excluded.extend({**entry, "path": prefix + "/" + entry["path"]} for entry in skipped)
    parts = Parts(destination, args.part_mib * 1024**2)
    entries = []
    print(f"Packaging {len(files)} regular files; excluded {len(excluded)} entries", flush=True)
    with gzip.GzipFile(filename="", mode="wb", fileobj=parts, compresslevel=3, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as archive:
            for index, (name, path) in enumerate(files, 1):
                before = path.stat()
                info = archive.gettarinfo(str(path), arcname=name)
                if not info.isfile():
                    raise ValueError(f"File changed type: {path}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as source:
                    reader = HashedReader(source)
                    archive.addfile(info, reader)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"Output changed during packaging: {path}")
                entries.append({"path": name, "bytes": before.st_size, "sha256": reader.digest.hexdigest()})
                if index % 2000 == 0 or index == len(files):
                    print(f"Archived {index}/{len(files)} files", flush=True)
    parts.finish_part()
    manifest = {"schema": 2, "roots": list(roots), "cache_components": sorted(CACHE_COMPONENTS),
                "included_count": len(entries), "included_bytes": sum(e["bytes"] for e in entries),
                "assets": parts.assets, "excluded": excluded, "files": entries}
    (destination / "OUTPUTS_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    checksums = [(a["sha256"], a["name"]) for a in parts.assets]
    checksums.append((hashlib.sha256((destination / "OUTPUTS_MANIFEST.json").read_bytes()).hexdigest(),
                      "OUTPUTS_MANIFEST.json"))
    (destination / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for digest, name in checksums))
    print(json.dumps({"files": len(entries), "source_bytes": manifest["included_bytes"],
                      "compressed_bytes": parts.offset, "parts": len(parts.assets)}), flush=True)


if __name__ == "__main__":
    main()
