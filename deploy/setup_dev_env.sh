#!/usr/bin/env bash
# Standalone environment bootstrap for a Git checkout of boulder-prototype-v1.
# Installs locked wheels into a fresh CPython 3.12 virtualenv and configures
# import paths via a venv .pth file (never creating src/*.egg-info/).
set -euo pipefail
umask 022

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
mode=${1:-cuda12}
target=${2:-"$repo/.venv"}

if [[ ! $mode =~ ^(cuda12|cuda13|cpu)$ || $# -gt 2 ]]; then
    printf 'Usage: bash %s [cuda12|cuda13|cpu] [/path/to/new-venv]\n' "$0" >&2
    exit 2
fi

python=${PYTHON312:-python3.12}
if ! command -v "$python" >/dev/null 2>&1; then
    printf 'Error: CPython 3.12 interpreter not found (%s). Set PYTHON312 if needed.\n' "$python" >&2
    exit 1
fi

venv=$("$python" -I -B -c '
import os, platform, sys
from pathlib import Path

if sys.version_info[:2] != (3, 12) or (platform.system(), platform.machine()) != ("Linux", "x86_64"):
    sys.exit("Require Linux x86_64 and CPython 3.12 for locked wheel installation")
p = Path(sys.argv[1]).expanduser()
if not p.is_absolute():
    p = (Path.cwd() / p)
if p.is_symlink() or p.exists():
    sys.exit(f"Refusing to overwrite existing venv path: {p}")
print(p.resolve())
' "$target")

if command -v uv >/dev/null 2>&1; then
    uv venv --python "$python" --seed "$venv"
else
    "$python" -I -B -m venv "$venv"
fi

if [[ $mode == cuda12 || $mode == cuda13 ]]; then
    lock="$repo/deploy/track_a/requirements-$mode.lock"
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$venv/bin/python" --only-binary :all: \
            --index-url https://pypi.org/simple -r "$lock"
    else
        PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -I -B -m pip --isolated \
            --disable-pip-version-check install --no-cache-dir --only-binary=:all: \
            --index-url https://pypi.org/simple -r "$lock"
    fi
    "$venv/bin/python" -I -B "$repo/deploy/track_a/preflight.py" "$mode" --metadata-only
else
    cpu_pkgs=(
        "mujoco==3.14.0"
        "numpy==2.5.3"
        "scipy==1.18.1"
        "jax==0.8.2"
        "jaxlib==0.8.2"
        "optax==0.2.8"
        "ml-dtypes==0.6.0"
        "psutil==7.2.2"
        "imageio==2.38.0"
        "imageio-ffmpeg==0.6.0"
        "pillow==12.3.0"
        "matplotlib==3.11.2"
        "fonttools==4.66.1"
        "gymnasium==1.4.0"
    )
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$venv/bin/python" --only-binary :all: \
            --index-url https://pypi.org/simple "${cpu_pkgs[@]}"
    else
        PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -I -B -m pip --isolated \
            --disable-pip-version-check install --no-cache-dir --only-binary=:all: \
            --index-url https://pypi.org/simple "${cpu_pkgs[@]}"
    fi
fi

# Register repo/src and repo in venv site-packages without creating src/*.egg-info/.
"$venv/bin/python" -I -B -c '
import sys, sysconfig
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
purelib = Path(sysconfig.get_path("purelib"))
pth = purelib / "boulder_prototype_v1.pth"
pth.write_text(f"{repo / \"src\"}\n{repo}\n", encoding="utf-8")
print(f"Configured import paths via {pth}")
' "$repo"

cat <<EOF

Environment ready ($mode):
  Interpreter: $venv/bin/python
  Repo root:   $repo

Recommended runtime environment variables:
  export PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  export JAX_DEFAULT_MATMUL_PRECISION=highest
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
EOF
if [[ $mode == cpu ]]; then
    cat <<'EOF'
  export JAX_PLATFORMS=cpu
  # Note: WarpContactEnv / MJX-Warp GPU probes require an NVIDIA GPU (SM >= 7.5) and cuda12/cuda13 mode.
EOF
else
    cat <<'EOF'
  export JAX_PLATFORMS=cuda   # use cuda,cpu when passing --inspect
  # Verify GPU before running Warp probes:
  #   unset LD_LIBRARY_PATH JAX_SKIP_CUDA_CONSTRAINTS_CHECK CUDA_FORCE_PTX_JIT
  #   .venv/bin/python -I -B deploy/track_a/preflight.py cuda12 --gpu <GPU-UUID> --run-root outputs
EOF
fi
