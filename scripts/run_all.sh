#!/usr/bin/env bash
# 顺序使用同四张卡，遇到失败停在当前套。
set -uo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:-squality}"
RUN_ROOT="${2:-$REPO_ROOT/runs/all_$(date +%Y%m%d_%H%M%S)}"
case "$DATASET" in
    squality|toolagent|loogle) DATASETS=("$DATASET") ;;
    all) DATASETS=(squality toolagent loogle) ;;
    *) echo 'Usage: bash scripts/run_all.sh [squality|toolagent|loogle|all] [output-root] [common options]' >&2; exit 2 ;;
esac
shift "$(( $# < 2 ? $# : 2 ))"
EXTRA=("$@")
DRY_RUN=false
for OPTION in "${EXTRA[@]}"; do
    [[ "$OPTION" == --dry-run ]] && DRY_RUN=true
done
mkdir -p "$RUN_ROOT"
for SELECTED_DATASET in "${DATASETS[@]}"; do
    DATASET_OPTIONS=()
    [[ "$SELECTED_DATASET" == loogle ]] && DATASET_OPTIONS+=(--source-eos)
    for EXPERIMENT in overview experiment1 experiment2; do
        REUSE=()
        if [[ "$EXPERIMENT" != overview && "$DRY_RUN" == false ]]; then
            REUSE=(--reuse-from "$RUN_ROOT/$SELECTED_DATASET/overview")
        fi
        bash "$REPO_ROOT/scripts/run.sh" "$EXPERIMENT" --dataset "$SELECTED_DATASET" \
            --lmcache on --output "$RUN_ROOT/$SELECTED_DATASET/$EXPERIMENT" \
            "${DATASET_OPTIONS[@]}" "${REUSE[@]}" "${EXTRA[@]}" || exit "$?"
    done
done
