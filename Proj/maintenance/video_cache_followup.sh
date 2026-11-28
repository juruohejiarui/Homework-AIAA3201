#!/usr/bin/env bash
set -euo pipefail

mode="$1"
python_bin="$2"
report="$3"

case "$mode" in
  migration-finish)
    while [[ ! -s "$report/migration.jsonl" || ! -s "$report/migration.summary.json" ]]; do
      sleep 15
    done
    exec "$python_bin" -u -m explore_b.video.cache_migration retire --plan "$report/migration.jsonl"
    ;;
  audit-all)
    while [[ ! -s "$report/flow-build.json" ]] || {
      [[ ! -s "$report/depth-build.json" ]] &&
        [[ ! -s "$report/depth-nyuv2-build.json" || ! -s "$report/depth-tum-build.json" ]];
    }; do
      sleep 30
    done
    "$python_bin" - "$report" <<'PY'
from pathlib import Path
import json
import sys

directory = Path(sys.argv[1])
def check(name, expected):
    data = json.loads((directory / f"{name}-build.json").read_text())
    if (data["mode"] != "build" or data.get("storage") != "fp32-npz-deflate-9"
            or data["processed"] != expected or data["expected"] != expected):
        raise ValueError(f"Incomplete {name} build report")

check("flow", 213887)
if (directory / "depth-build.json").exists():
    check("depth", 218700)
else:
    check("depth-nyuv2", 89848)
    check("depth-tum", 128852)
PY
    status=0
    for kind in depth flow; do
      "$python_bin" -u -m explore_b.video.component_cache "$kind" --workers 4 --audit \
        --report "$report/$kind-audit.json" || status=1
    done
    exit "$status"
    ;;
  *) exit 2 ;;
esac
