"""Content identity for the active depth project source."""
import hashlib

from depth_project.paths import PROJECT


def source_signature():
    source = PROJECT / "src"
    digest = hashlib.sha256()
    for path in sorted((source / "depth_project").rglob("*.py")):
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
