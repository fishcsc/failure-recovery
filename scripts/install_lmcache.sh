#!/usr/bin/env bash
# 保留现有Torch。CUDA12.9按官方v0.5.6源码编译；CUDA13使用相同版本wheel。
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/config.env" ]]; then
    set -a
    source "$REPO_ROOT/config.env"
    set +a
fi
BENCH_PYTHON="${BENCH_PYTHON:-python}"
export REPO_ROOT
"$BENCH_PYTHON" - <<'PY'
import os
from pathlib import Path
import sys
import torch
if sys.version_info[:2] != (3, 11) or torch.__version__.split('+')[0] != '2.13.0':
    raise SystemExit('Expected migrated Python3.11 + Torch2.13.0; keep the existing environment.')
if torch.version.cuda not in ('12.9', '13.0', '13.1', '13.2'):
    raise SystemExit('Unsupported Torch CUDA build; do not replace Torch automatically.')
root = Path(os.environ['REPO_ROOT'])
constraints = (root/'environment/lmcache-constraints.txt').read_text()
constraints += '\ntorch==' + torch.__version__ + '\n'
(root/'environment/target-lmcache-constraints.txt').write_text(constraints)
print('Preserve Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
PY
"$BENCH_PYTHON" -m pip freeze > "$REPO_ROOT/environment/before-lmcache.txt"
TORCH_CUDA_VERSION="$("$BENCH_PYTHON" -c 'import torch; print(torch.version.cuda)')"
CONSTRAINTS="$REPO_ROOT/environment/target-lmcache-constraints.txt"
if [[ "$TORCH_CUDA_VERSION" == "12.9" ]]; then
    # CUDA_HOME必须指向开发工具链，不只是Torch自带的运行库。编译不需要空闲GPU。
    "$BENCH_PYTHON" - <<'PY'
from pathlib import Path
import re
import subprocess
from torch.utils.cpp_extension import CUDA_HOME
nvcc = Path(CUDA_HOME or '/missing')/'bin/nvcc'
if not nvcc.is_file() or not re.search(r'release 12\.9\b', subprocess.check_output([str(nvcc), '--version'], text=True)):
    raise SystemExit('Set CUDA_HOME to the installed CUDA12.9 toolkit (with nvcc), then rerun. Do not upgrade Torch.')
print('CUDA toolkit:', CUDA_HOME)
PY
    LMCACHE_SOURCE="${LMCACHE_SOURCE:-$REPO_ROOT/.deps/lmcache-0.5.6-cu129}"
    if [[ ! -d "$LMCACHE_SOURCE" ]]; then
        mkdir -p "$(dirname -- "$LMCACHE_SOURCE")"
        git clone --depth 1 --branch v0.5.6 https://github.com/LMCache/LMCache.git "$LMCACHE_SOURCE"
    fi
    if [[ "$(git -C "$LMCACHE_SOURCE" rev-parse HEAD)" != "3e11e10812b448142c6cdb177a3058652bd826fa" ]]; then
        echo 'LMCache checkout differs from the pinned v0.5.6 commit; preserve it and select a clean LMCACHE_SOURCE.' >&2
        exit 1
    fi
    export LMCACHE_CUDA_MAJOR=12 BUILD_WITH_CUDA=1 TORCH_CUDA_ARCH_LIST=8.6
    export MAX_JOBS="${MAX_JOBS:-2}" NVCC_THREADS="${NVCC_THREADS:-1}"
    export ENABLE_CXX11_ABI="$("$BENCH_PYTHON" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
    "$BENCH_PYTHON" -m pip install -c "$CONSTRAINTS" -r "$LMCACHE_SOURCE/requirements/build.txt"
    "$BENCH_PYTHON" -m pip install -c "$CONSTRAINTS" --no-build-isolation "$LMCACHE_SOURCE"
else
    "$BENCH_PYTHON" -m pip install -c "$CONSTRAINTS" 'lmcache==0.5.6'
fi
"$BENCH_PYTHON" -m pip check
"$BENCH_PYTHON" - <<'PY'
import torch
import lmcache
print('After installation:', torch.__version__, torch.version.cuda, lmcache.__version__)
PY
