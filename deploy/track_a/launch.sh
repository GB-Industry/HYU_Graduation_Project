#!/usr/bin/env bash
# Usage: bash deploy/track_a/launch.sh CONFIG.json --root /external/runs ...
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
: "${TRACK_A_VENV:?Set TRACK_A_VENV to the absolute path of the shared venv}"
: "${TRACK_A_GPU_UUID:?Set TRACK_A_GPU_UUID to the selected full GPU UUID}"
: "${TRACK_A_CUDA:?Set TRACK_A_CUDA to cuda12 or cuda13}"
if [[ $TRACK_A_VENV != /* || ! $TRACK_A_GPU_UUID =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]]; then
    printf 'Require an absolute venv path and full GPU UUID\n' >&2
    exit 2
fi
python="$TRACK_A_VENV/bin/python"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH JAX_SKIP_CUDA_CONSTRAINTS_CHECK CUDA_FORCE_PTX_JIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="$TRACK_A_GPU_UUID" JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
# Default matmul precision on the RTX 5090 rejected the strict Reach20 mapper.
export JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$python" -I -B "$repo/scripts/pack_track_a.py" verify "$repo"
"$python" -I -B "$repo/deploy/track_a/preflight.py" "$TRACK_A_CUDA" --metadata-only
cd -- "$repo"
exec "$python" -B -m scripts.run_track_a_cloud "$@"
