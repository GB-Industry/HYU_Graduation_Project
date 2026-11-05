#!/bin/bash
# Environment preparation only. Invoke explicitly on a separately approved host.
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
if [[ "$(uv --version)" != 'uv 0.11.26' ]]; then
    printf '%s\n' 'Require operator-provisioned uv 0.11.26; this script does not install uv.' >&2
    exit 2
fi
if [[ ! -f requirements-gpu.lock || ! -f scripts/train_gpu_climbing.py || -e .venv ]]; then
    printf '%s\n' 'Run in a reviewed source bundle with a lock file and no existing .venv.' >&2
    exit 2
fi
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
uv python install 3.12.13
uv venv --python 3.12.13 .venv
uv pip sync --python .venv/bin/python --require-hashes --only-binary :all: requirements-gpu.lock
.venv/bin/python -B scripts/train_gpu_climbing.py --proposal
