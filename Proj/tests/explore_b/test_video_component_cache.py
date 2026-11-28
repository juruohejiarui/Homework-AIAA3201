import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from explore_b.video import cache_migration
from explore_b.video.component_cache import CANVAS, ComponentCache, packed_at_level9, recipe, source
from explore_b.video.flow_cache import LegacyFarnebackCache, legacy_relative


def test_legacy_flow_requires_same_ordered_sources(tmp_path):
    root = tmp_path / "legacy"
    row = {"dataset": "tum", "sequence": "demo", "camera": "rgb",
           "previous_id": "0", "current_id": "1", "id": "tum:demo:rgb:1"}
    for index, prefix in enumerate(("previous", "current")):
        path = tmp_path / f"{index}.png"
        cv2.imwrite(str(path), np.full((8, 8, 3), index, dtype=np.uint8))
        row[f"{prefix}_rgb"] = str(path)
    old_flow = legacy_relative(row, "flow/farneback")
    path = root / old_flow
    path.parent.mkdir(parents=True)
    flow = np.zeros((2, *CANVAS), dtype=np.float32)
    np.savez_compressed(path, forward=flow, backward=-flow)
    (root / "recipe.json").write_text(json.dumps({
        "id": "glob", "schema": 4, "flows": ["farneback"], "precision": {"flow": "fp32"},
        "data": {"canvas_indoor": list(CANVAS)}}))
    job = root / "jobs/tum__demo"
    job.mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"recipe": "glob", "rows": [row], "outputs": [str(old_flow)]}))
    sources = [source(row[f"{prefix}_rgb"]) for prefix in ("previous", "current")]
    (job / "sources.json").write_text(json.dumps({
        item["path"]: {"source": item["path"], "bytes": item["bytes"]} for item in sources}))
    (job / "local.complete.json").write_text(json.dumps({
        "job": "tum__demo", "recipe": "glob", "sizes": {str(old_flow): path.stat().st_size}}))

    legacy = LegacyFarnebackCache(root)
    assert legacy.match(row, CANVAS, sources) == path
    assert legacy.match(row, CANVAS, sources[::-1]) is None
    assert legacy.match({**row, "previous_id": "2"}, CANVAS, sources) is None

    cache = ComponentCache(tmp_path, "flow", recipe("flow"))
    output, key, _ = cache.binding(row)
    cache.write(output, key, {"forward": flow, "backward": -flow})
    np.testing.assert_array_equal(cache.read(row)["forward"], flow)
    cv2.imwrite(row["previous_rgb"], np.full((8, 8, 3), 2, dtype=np.uint8))
    with pytest.raises(FileNotFoundError):
        cache.read(row)


def test_retirement_links_before_deleting_and_can_resume(tmp_path):
    old = tmp_path / "explore_a"
    old.mkdir()
    plan = tmp_path / "migration.jsonl"
    files = {"valid.npz": "shared/valid.npz", "unknown.npz": "unverified/unknown.npz",
             "raft.npz": None}
    rows = []
    for name, destination in files.items():
        path = old / name
        path.write_bytes(name.encode())
        rows.append({"old": name, "target": destination, "stat": cache_migration.stamp(path)})
    plan.write_text("".join(json.dumps(row) + "\n" for row in rows))

    cache_migration.apply(tmp_path, plan, retire=False)
    target = tmp_path / "history/shared/valid.npz"
    assert target.samefile(old / "valid.npz")
    plan.with_suffix(".retiring.json").write_text('{"phase": "retiring"}')
    (old / "valid.npz").unlink()
    cache_migration.apply(tmp_path, plan, retire=True)

    assert not old.exists()
    assert target.read_bytes() == b"valid.npz"
    assert (tmp_path / "history/unverified/unknown.npz").read_bytes() == b"unknown.npz"
    assert {str(p.relative_to(tmp_path / "history")) for p in Path(tmp_path / "history").rglob("*.npz")} == {
        "shared/valid.npz", "unverified/unknown.npz"}


def test_repacking_preserves_fp32_bits_and_identity(tmp_path):
    output = tmp_path / "frame.npz"
    pixels = np.random.default_rng(2026).uniform(0.1, 8, CANVAS).astype(np.float32)
    np.savez_compressed(output, identity="rgb", depth=pixels)
    cache = ComponentCache(tmp_path, "depth", {})
    assert not packed_at_level9(output)
    existing, receipt = cache.read_bound(output, "rgb")
    assert receipt is None

    cache.write(output, "rgb", existing)

    assert packed_at_level9(output)
    result, _ = cache.read_bound(output, "rgb")
    np.testing.assert_array_equal(result["depth"].view(np.uint32), pixels.view(np.uint32))


def test_plan_resumes_after_interrupted_line_and_device_renumbering(tmp_path):
    payload = tmp_path / "existing.npz"
    payload.write_bytes(b"cache")
    stamp = cache_migration.stamp(payload)
    stamp[0] += 1
    stamp[4] ^= 0o020
    checkpoint = tmp_path / "migration.part"
    line = json.dumps({"old": payload.name, "classification": "verified", "stat": stamp})
    checkpoint.write_text(line + '\n{"old":')
    stats = Counter()
    assert cache_migration.resume_plan(checkpoint, tmp_path, stats) == {payload.name}
    assert checkpoint.read_text() == line + "\n"
    assert stats == {"verified": 1, "verified_bytes": 5}

    payload.write_bytes(b"recomputed cache")
    changed = {}
    assert cache_migration.resume_plan(checkpoint, tmp_path, Counter(), reinspect=changed) == set()
    assert payload.name in changed
