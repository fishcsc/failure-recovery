#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/config.env" ]]; then
    set -a
    source "$REPO_ROOT/config.env"
    set +a
fi
BENCH_PYTHON="${BENCH_PYTHON:-python}"
export VLLM_BATCH_INVARIANT=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
cd "$REPO_ROOT"
exec "$BENCH_PYTHON" "$REPO_ROOT/experiments.py" "$@"
