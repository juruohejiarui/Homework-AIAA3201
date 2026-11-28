#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/Proj/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${VIDEO_CACHE_PYTHON:-/home/hjr/miniconda3/envs/aiaa3201/bin/python}"
report="$PWD/Proj/outputs/part3_b_video_v2/cache_audit"
mode="${1:?Specify depth, flow, migration-plan, migration-link, migration-retire, migration-finish, history-verify, or audit-all}"
shift

case "$mode" in
  migration-finish|audit-all)
    args=()
    command=(bash Proj/maintenance/video_cache_followup.sh "$mode" "$python_bin" "$report")
    ;;
  depth|flow)
    args=(-m explore_b.video.component_cache "$mode")
    if [[ "$mode" == flow ]]; then
      args+=(--workers 4)
    fi
    ;;
  migration-plan|migration-link|migration-retire)
    args=(-m explore_b.video.cache_migration "${mode#migration-}" --plan "$report/migration.jsonl")
    ;;
  history-verify)
    args=(-m explore_b.video.history_audit --plan "$report/migration.jsonl" --report "$report/history-audit.json")
    ;;
  *) printf 'Unknown mode: %s\n' "$mode" >&2; exit 2 ;;
esac

name="aiaa3201-video-$mode"
if [[ "$mode" == depth && "${1:-}" == --dataset ]]; then
  name="$name-$2"
fi
mkdir -p -- "$report"
log="$report/$name-$(date +%Y%m%d-%H%M%S-%N).log"
if screen -ls | awk -v name="$name" '$1 ~ ("^[0-9]+\\." name "$") {found=1} END {exit !found}'; then
  printf 'Screen session %s already exists\n' "$name" >&2
  exit 1
fi
if [[ "$mode" != migration-finish && "$mode" != audit-all ]]; then
  command=("$python_bin" -u "${args[@]}" "$@")
fi
screen -L -Logfile "$log" -dmS "$name" "${command[@]}"
printf 'Screen session %s, log %s\n' "$name" "$log"
