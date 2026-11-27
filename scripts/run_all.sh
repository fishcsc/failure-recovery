#!/usr/bin/env bash
# 顺序使用同四张卡；一套存在失败项时继续下一套，最后返回非零。
set -uo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:-squality}"
RUN_ROOT="${2:-$REPO_ROOT/runs/all_$(date +%Y%m%d_%H%M%S)}"
case "$DATASET" in
    squality|toolagent) DATASETS=("$DATASET") ;;
    all) DATASETS=(squality toolagent) ;;
    *) echo 'Usage: bash scripts/run_all.sh [squality|toolagent|all] [output-root]' >&2; exit 2 ;;
esac
mkdir -p "$RUN_ROOT"
RESULT=0
for SELECTED_DATASET in "${DATASETS[@]}"; do
    for EXPERIMENT in experiment2 experiment1 overview; do
        bash "$REPO_ROOT/scripts/run.sh" "$EXPERIMENT" --dataset "$SELECTED_DATASET" \
            --output "$RUN_ROOT/$SELECTED_DATASET/$EXPERIMENT" || RESULT=1
    done
done
exit "$RESULT"
