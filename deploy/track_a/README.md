# Track A Remote Runbook

**Preparation only.** Nothing here authorizes renting, using paid compute, or
destroying storage. The cloud commands below are unexecuted operator examples.
Keep the package immutable and separate from the venv, caches and run root.
Use one GPU, one driver and one root per active campaign. Do not use a historical
local output directory as the run root.

## Package and verify

From the source worktree, after the driver and experiment matrix are ready:

```bash
python3.12 -B -m scripts.pack_track_a build /tmp/opencode/track-a.tar.gz
```

The tar contains paths relative to its extraction directory. It includes the
exact NN32, Reach20 checkpoint 00 and selected staged20 checkpoint pairs, the
authored banks and cold foundation at the path the factory already pins. No
historical ledgers, event logs, trace arrays, videos, caches, venv, Git history
or archived source ZIP are copied. `deploy/track_a/receipts/` has historical
evaluation counts, source hashes and revision, frozen contracts, and distinct
reset/action seed receipts. Those are derived from saved JSON without running
the historical source or loading any checkpoint into an engine. The manifest's
`source.commit` is the current Git HEAD; `source.dirty` reports the worktree
state, and `source.sha256` records the included working-tree source bytes. This
does not imply identical numerical results on a different GPU.

Keep the tar SHA-256 from the trusted build separately and confirm the SSH host
key out of band. Do not turn off host-key checks or forward your SSH agent.
Use a verified host; Vast notes that hosts can access container files. Do not
put API keys, private SSH keys or credential-bearing env files on the instance.

```bash
# Local: HOST is the SSH destination or a dedicated ssh_config alias; PORT is its SSH port.
rsync -rt --partial -e "ssh -p $PORT -o ForwardAgent=no" /tmp/opencode/track-a.tar.gz "$HOST:/workspace/"
ssh -p "$PORT" -o ForwardAgent=no "$HOST"

# Remote: compare the trusted digest before extracting or executing package code.
cd /workspace
printf '%s  %s\n' "$TRUSTED_ARCHIVE_SHA256" track-a.tar.gz | sha256sum -c -
umask 077
mkdir track-a-package
tar --extract --gzip --file track-a.tar.gz --directory track-a-package --no-same-owner --no-same-permissions
cd track-a-package
python3.12 -I -B scripts/pack_track_a.py verify .
```

Verification rejects changed, missing or extra files and links. The standalone
manifest is an integrity inventory, not a signature: use the trusted tar digest
for authenticity. Rebuild instead of editing files in place. In a trusted local
checkout the programmatic API is `build_package(repo, archive)` and
`verify_package(extracted_root) -> manifest`. The package root file is
`track_a_package_manifest.json` with `schema: "track_a_package_v1"`,
`files: {relative_path: sha256}`, and `source: {commit, dirty, sha256, note}`.

## Host and dependency choice

Prefer Ubuntu 24.04 x86_64, CPython 3.12 with venv, one full NVIDIA GPU (not
MIG), at least 16 GiB RAM actually available to the container, 16 GiB device
memory as a starting offer filter, and at least 40 GiB disk allocation. Start
small and scale worlds only from measured throughput/VRAM. The package is not
an OS or image lock; record image digest, host driver, Python patch, GPU name,
SM and UUID in the operator record. Do not install a kernel driver in the
container. Require NVML (`nvidia-smi`) with UUID-scoped telemetry and compute PID
visibility. If PID visibility is uncertain or telemetry fails, do not bypass the
runner's safety checks. 40 GiB is a planning starting point, not a trace quota.

| Variant | Contents | Operator driver floor |
|---|---|---|
| `cuda12` (first choice) | Historical JAX/JAXLIB 0.8.2 CUDA 12.9-generation runtime, Optax 0.2.8, MuJoCo/MJX/MuJoCo Warp 3.14.0, Warp 1.17.0 PyPI CUDA 12.9, plus Native and renderer | 575.57.08 or newer for CUDA 12.9 Update 1; SM >= 7.5 |
| `cuda13` (alternative) | Same JAX/JAXLIB and model/learner pins; JAX CUDA 13.0 compiler/runtime wheels with the same self-contained Warp 1.17.0 CUDA 12.9 PyPI build | 580.95.05 or newer for CUDA 13.0 Update 2; SM >= 7.5 |

[JAX installation](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)
documents Linux CUDA 12 (driver >=525, SM >=5.2), CUDA 13 (driver >=580,
SM >=7.5), and recommends pip-provided CUDA/cuDNN and removing
`LD_LIBRARY_PATH` overrides. The stricter floors in the table align with
[NVIDIA's toolkit/driver table](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#id7)
for the wheel compiler generations rather than relying on minor-version
compatibility for PTX JIT. The pinned [CUDA 12 cuDNN 9.27](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.27.0/reference/support-matrix.html)
and [CUDA 13 cuDNN 9.17.1](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.17.1/reference/support-matrix.html)
matrices list Turing (SM 7.5) as their oldest target. The CUDA 13 lock avoids
newer cuDNN versions whose documented driver floor exceeds R580.
[Warp 1.17's versioned install guide](https://raw.githubusercontent.com/NVIDIA/warp/v1.17.0/docs/user_guide/installation.rst)
confirms the PyPI build uses CUDA 12.9 and publishes separate `+cu13` release
wheels; these locks do **not** substitute those alternate Warp wheels. A modern
driver must support the chosen device as well as the wheel versions. NVIDIA's
[Blackwell guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)
distinguishes native cubins and forward-compatible PTX; CUDA 12.8 introduced
native Blackwell support, and NVIDIA lists RTX 5090/RTX PRO 6000 at SM 12.0 and
B200 at SM 10.0 in its [compute capability table](https://developer.nvidia.com/cuda/gpus).
These facts are not an end-to-end compatibility claim for this app. Do not force
PTX JIT or skip JAX CUDA checks in production. `nvidia-smi`'s CUDA label is a
driver capability, not the version of the active wheel runtime.

On the authorized remote host, image dependencies may need `python3.12-venv`,
`tmux`, `rsync`, and the EGL/GLVND runtime; `libosmesa6` is the CPU-render
alternative. For NVIDIA EGL the container runtime needs graphics capability and
the image needs the matching NVIDIA EGL vendor libraries; a working CUDA/PJRT
probe is not a rendering probe. Prefer CPU OSMesa or render after retrieval if
EGL is not available. The Python venv is shared by GPU, Native and render.

```bash
export TRACK_A_CUDA=cuda12
export TRACK_A_VENV=/workspace/track-a-venv
bash deploy/track_a/setup.sh "$TRACK_A_CUDA" "$TRACK_A_VENV"
mkdir -p /workspace/track-a-runs
df -h /workspace/track-a-runs
free -h
nvidia-smi -L
# Set TRACK_A_GPU_UUID to a full GPU-... UUID from this instance, not a device index.
export TRACK_A_GPU_UUID
unset LD_LIBRARY_PATH JAX_SKIP_CUDA_CONSTRAINTS_CHECK CUDA_FORCE_PTX_JIT
"$TRACK_A_VENV/bin/python" -I -B deploy/track_a/preflight.py "$TRACK_A_CUDA" \
  --gpu "$TRACK_A_GPU_UUID" --run-root /workspace/track-a-runs
"$TRACK_A_VENV/bin/python" -I -B deploy/track_a/preflight.py "$TRACK_A_CUDA" --render egl
```

The GPU preflight checks the selected UUID, driver/SM, temperature, free disk
and VRAM, and empty compute PID list before running one small synchronized JAX
and Warp kernel. It is not the environment benchmark. The render probe is
separate; use `--render osmesa` if selecting CPU rendering. The benchmark must
still pass with real preparation/step and checkpoint binding before any larger
run. Compare cold compile, warm timings, VRAM headroom and physical outcomes;
a fast kernel or a successful restore alone is not qualification.

The CUDA 12 setup was also installed in a fresh local venv and passed `pip check`,
metadata verification, and a real two-world Reach20 PPO smoke from the relocated
archive on the GTX 1660. CUDA 13 was resolver-tested only. Both wheel-only manifests
resolved from PyPI on CPython 3.12 / manylinux 2.39
with uv 0.13.8, to 39 and 41 exact versions, respectively:

```bash
for variant in cuda12 cuda13; do
  uv --no-config pip compile "deploy/track_a/requirements-$variant.lock" \
    --python-version 3.12 --python-platform x86_64-manylinux_2_39 \
    --only-binary :all: --default-index https://pypi.org/simple --no-header --no-annotate
done
```

## Tmux, bounded runs and checkpoint retrieval

The [first RTX 5090 run](../../docs/verification/track-a-first-5090.md) found
that default JAX matmul precision caused the strict Reach20 reference mapper
to reject finite actions. The launcher now sets
`JAX_DEFAULT_MATMUL_PRECISION=highest`, the setting that passed actual physics,
PPO, and fresh-process restore on the tested CUDA 12 deployment. A generic GPU
kernel smoke or completed Adam step is not enough: inspect first-step failures
and physics intervals per PPO transition before scaling.

Set `CONFIG` to an included `configs/track_a_cloud*.json` appropriate to the
intended phase, and choose a new operational root (separate from the package).
The launcher re-verifies package hashes and dependency metadata, sets the CUDA
UUID, then runs the cloud driver from the package root. The equivalent interface
is `python -B -m scripts.run_track_a_cloud CONFIG.json --root RUNS`, with
`--benchmark`, `--resume CHECKPOINT_DIR` and `--runtime-s SECONDS` as appropriate.
Prefer the verified launcher. In tmux, keep the driver in the foreground; do not
parallelize workers on the same UUID. Use the approved runtime cap rather than
disconnecting or killing the tmux session to stop training.

```bash
tmux new-session -s track-a
# First validate a small real Reach20 job on the new host:
CONFIG=configs/track_a_cloud_forward.json
bash deploy/track_a/launch.sh "$CONFIG" --root /workspace/track-a-runs --benchmark --worlds 6 --runtime-s 900
# Only after success, use the bounded scaling sweep:
bash deploy/track_a/launch.sh "$CONFIG" --root /workspace/track-a-runs --benchmark --benchmark-evaluate --runtime-s 1800
# Select a measured safe world count before continuing training:
bash deploy/track_a/launch.sh "$CONFIG" --root /workspace/track-a-runs --worlds "$SAFE_WORLDS" --runtime-s 3600
# Detach Ctrl-b d; later: tmux attach-session -t track-a
```

The sweep is capped at three hours of active execution by the supplied recipe.
It keeps rollout horizon, reward, controller and optimizer setting fixed, but
world count changes batch size. Requested shape 8192 is not supported by the
current owner. Stop at first failed/deadline job, >=78% sampled VRAM, or <10%
warm PPO throughput gain. `--benchmark-evaluate` separately measures effective
throughput with a six-world cold-start eval; omit if it would crowd out the
scaling sample. Plan for setup/idle/egress in the rental clock separately.

At a deadline the runner requests a graceful worker checkpoint and allows a
bounded cleanup window. Inspect the run receipt, logs and `latest.json`; resume
from an explicit completed checkpoint directory containing **both** the
committed `manifest.json` and matching `state.npz`. Never substitute the frozen
inputs or silently restart a failed job. Resume is a fresh physical episode
reset with restored numeric learner/optimizer/RNG state, not a replay of
in-flight physics. Resolve the actual checkpoint directory on the current host
after any transfer instead of using an absolute path recorded on the old host.

```bash
bash deploy/track_a/launch.sh "$CONFIG" --root /workspace/track-a-runs \
  --resume "$CHECKPOINT_DIR" --runtime-s 3600

# Local: periodically retrieve completed/quiescent run directories; don't use --delete.
rsync -rt --partial --safe-links -e "ssh -p $PORT -o ForwardAgent=no" \
  --exclude='*-cache/' --exclude='__pycache__/' --exclude='*.tmp' \
  "$HOST:/workspace/track-a-runs/" ./track-a-retrieved/
(cd "$RETRIEVED_CHECKPOINT" && python3.12 -I -B -c \
  'import hashlib,json; from pathlib import Path; m=json.loads(Path("manifest.json").read_text()); actual=hashlib.sha256(Path("state.npz").read_bytes()).hexdigest(); raise SystemExit(0 if actual==m["state_sha256"] else "checkpoint digest mismatch")')
```

Preserve generated evidence (including failures) locally before destruction.
The exclusion above is for caches and incomplete temp files; historical traces
are absent from the package, but newly requested traces are legitimate outputs
and may dominate transfer costs.

## Optimized rollout backend and user-operated CLI (v2)

The v1 package and its measurements above stay historical. v2 adds
`rollout_backend` (worker config / `--rollout-backend`): `optimized` (default,
`src/boulder_v1/gpu_fast_rollout.py`) and `reference` (the original path, kept
as fallback). See `docs/verification/track-a-high-throughput-rollout.md` for
measurements. `nworld >= 32` uses compact Warp pools.

`JAX_DEFAULT_MATMUL_PRECISION=highest` is still required and is set by every
entry point. The mapper's `ORIENTATION_TOLERANCE` is 8e-6; simulated 10-bit TF32
rotation products produce errors near 4e-4, so TF32 on SM >= 8.0 fails the
guard. The GTX 1660 (SM 7.5) has no TF32, which is why the failure was first
seen on the RTX 5090. Do not lower the precision or loosen the guard.

Operate from an extracted, verified package with a run root outside it
(`train_track_a.py` refuses an in-package run root):

```bash
python -B scripts/train_track_a.py presets
python -B scripts/train_track_a.py start --preset reach20_continuous --worlds 12 \
  --horizon 32 --updates 40 --tmux --session-name track-a --run-root /workspace/track-a-runs
python -B scripts/train_track_a.py status --run-root /workspace/track-a-runs
python -B scripts/train_track_a.py stop   --run-root /workspace/track-a-runs   # SIGUSR1, checkpointed
python -B scripts/train_track_a.py start --preset reach20_continuous --updates 2 \
  --resume CHECKPOINT_DIR --run-root /workspace/track-a-runs
python -B scripts/train_track_a.py eval   --run-root /workspace/track-a-runs --save-traces
python -B scripts/train_track_a.py render --run-root /workspace/track-a-runs   # 3 MP4s + contact sheet
tensorboard --logdir /workspace/track-a-runs   # physical/*, throughput/*, learner/*, eval/*
```

Future RTX 5090 re-benchmark (not executed; needs separate spend approval):
first a 6-world smoke, requiring about 99 physics intervals per warm
transition (one interval per transition means the precision failure). Then
scale worlds (12, 48, 128, 256, 512, ...) only while sampled VRAM stays under
78% and warm PPO throughput keeps improving. Report warm, job-inclusive and
physically valid throughput separately.

## Vast planning and teardown (not executed)

[Vast pricing](https://docs.vast.ai/guides/instances/pricing.md) is marketplace
pricing. Compute accrues in running time including setup/idle, storage continues
while the instance exists (even if stopped), and ingress/egress are per-byte
charges. [Search offers](https://docs.vast.ai/cli/reference/search-offers.md) has
storage sizing, CUDA/driver fields and rate fields. [SSH](https://docs.vast.ai/guides/instances/connect/ssh.md)
explains direct vs proxy and tmux; use a verified direct endpoint where possible
for bulk retrieval. Check the actual offer, rental expiry and final contract
terms, and get explicit spend approval before creating anything.

```bash
# Local, read-only lookup with authenticated CLI; no create/rent command.
vastai search offers 'num_gpus=1 cpu_arch=amd64 gpu_ram>=16 cpu_ram>=16 disk_space>=40 compute_cap>=750 driver_version>=575.57.08 cuda_vers>=12.9 rented=False' \
  --storage 40 --limit 10 -o dph --raw
# For CUDA 13 use driver_version>=580.95.05 cuda_vers>=13.0 compute_cap>=750.
du -h /tmp/opencode/track-a.tar.gz
```

Inspect hourly compute, running and stopped storage, disk allocation, per-GB
upload/download, speed, and host reliability. Count image/package and wheel
downloads in host ingress according to that offer, as well as results egress.
If the displayed hourly quote already includes running storage, use it as the
running rate and do **not** add that storage again. For a separate storage
quote in USD/GB/month, use the provider's GB conversion and billing month; this
worksheet uses 730 hours for a planning month. The estimate includes a stated
margin, not a billing cap. Fill the variables from the offer and the measured
benchmark before approval:

```bash
python3.12 - "$RUN_H" "$STOP_H" "$COMPUTE_USD_H" "$ALLOC_GB" \
  "$STORE_RUN_USD_GB_MO" "$STORE_STOP_USD_GB_MO" \
  "$HOST_IN_GB" "$HOST_IN_USD_GB" "$HOST_OUT_GB" "$HOST_OUT_USD_GB" "$MARGIN" <<'PY'
import sys
run, stop, compute, disk, sr, ss, ingress, inrate, egress, outrate, margin = map(float, sys.argv[1:])
estimate = run*compute + disk*(run*sr + stop*ss)/730 + ingress*inrate + egress*outrate
print(f"planned USD: {estimate:.4f}; with {margin:.0%} margin: {estimate*(1+margin):.4f}")
PY
```

After runs have stopped and local artifacts/checkpoint hashes are verified,
check the exact instance ID. **Destroy permanently deletes instance data.** A
stopped instance is not cost-free; check separately for attached or retained
volumes. Do not destroy a live/unknown instance or automate these commands:

```bash
vastai show instances --raw
vastai destroy instance "$INSTANCE_ID"
vastai show instances --raw
```

See [Vast manage instances](https://docs.vast.ai/guides/instances/manage-instances.md)
and the [destroy CLI reference](https://docs.vast.ai/cli/reference/destroy-instance.md).
