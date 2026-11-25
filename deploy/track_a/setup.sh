#!/usr/bin/env bash
# Run with bash. Never installs drivers or makes changes to the package tree.
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
if [[ $# != 2 || ! $1 =~ ^cuda(12|13)$ ]]; then
    printf 'Usage: bash %s cuda12|cuda13 /absolute/path/to/new-venv\n' "$0" >&2
    exit 2
fi
variant=$1
python=${PYTHON312:-python3.12}
"$python" -I -B "$repo/scripts/pack_track_a.py" verify "$repo"
venv=$("$python" -I -B -c '
import os, platform, sys
from pathlib import Path
if sys.version_info[:2] != (3, 12) or (platform.system(), platform.machine()) != ("Linux", "x86_64"):
    sys.exit("The lock targets Linux x86_64 and CPython 3.12")
p, repo = Path(sys.argv[1]), Path(sys.argv[2])
if not p.is_absolute() or p.is_symlink() or p.exists() or p.resolve().is_relative_to(repo):
    sys.exit("Require a new absolute venv path outside the verified package")
if os.getuid() == 0:
    print("Warning: use an unprivileged account when possible", file=sys.stderr)
print(p.resolve())
' "$2" "$repo")
"$python" -I -B -m venv "$venv"
PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -I -B -m pip --isolated --disable-pip-version-check install \
    --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple \
    -r "$repo/deploy/track_a/requirements-$variant.lock"
"$venv/bin/python" -I -B -m pip --isolated --disable-pip-version-check check
"$venv/bin/python" -I -B "$repo/deploy/track_a/preflight.py" "$variant" --metadata-only
