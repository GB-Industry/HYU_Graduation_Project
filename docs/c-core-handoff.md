# C Core Contracts — Team Handoff Reference

This document is the technical onboarding and collaboration reference for branch
`feat/c-core-contracts` (base contract consolidation commit `dee4f6f293ae2739c4fde4dddb734d8dfaf5f110`).
It complements the top-level [README.md](../README.md), the
[C core remediation report](verification/c-core-contracts.md), and the
[C connected queue protocol](c-connected-queue.md).

---

## 1. Git Lineage, Branch Ancestry, Remote State & Worktree Independence

### 1.1 Branch & Commit Ancestry

At base commit `dee4f6f`:

- **Base branch**: `feat/c-core-contracts` (`dee4f6f293ae2739c4fde4dddb734d8dfaf5f110` — *"feat: consolidate C live-state and acceptance contracts"*).
- **Teammate branch (untouched)**: `feat/c-independent-motion-rl` also branched at `dee4f6f`.
- **Linear ancestry from `master`**: `dee4f6f` descends linearly over **172 commits** from local `master` (`e5292aa`, Prototype v1.6, 2 commits ahead of bundle `origin/master` `5aa6690`):
  1. `074f907` -> `d0c9efc` -> `4082f95`: Validated Static Foundation Stages 0–5.3 (`rebuild/validated-static-foundation-stage3`).
  2. `864f6c9` -> `a4c4a07` -> `95a9ea1` -> `a5684dc` -> `10d438d`: Native Grip Fatigue, Stage 6A/6B0/6B1/6B PPO Pilot, Milestone 2 Profile Learning (`feat/rl-profile-learning`).
  3. `caa289a` -> `fb445e9` -> `873bf1b` -> `ddd17ba`: Policy Integrity & Generalization, Adaptive Strategy Validation, Climbing Skill Expansion, Physical Execution Reliability.
  4. `b20be17`: Functional Climbing System / Macro 1 (`feat/functional-climbing-system`).
  5. `6abe9c3`: Macro 2 / Track A GPU Batched Rollout & Cloud Tooling (`feat/adaptive-natural-climbing`).
  6. `c205cd4`: Unified Body & Directional Contact Model (`feat/unified-body-contact-model`).
  7. `83a1184`: Progressive Skill Curriculum (`feat/progressive-skill-curriculum`).
  8. Variant C (`directional-v1`, `toe-v1`) stack:
     - `54333aa` (`feat/c-integrated-climbing-training`) — loaded C ankle work & bevel telemetry
     - `75f3384` (`feat/c-easy-to-hard-climbing`) — mixed C Toe-v1 detached foot curriculum
     - `168cb08` (`feat/c-goal-space-control`) — grounded goal-space control
     - `0e004eb` (`feat/c-learnable-contact-transfer`) — Toe-v1 reverse contact loading & transfer
     - `13a9c5c` (`feat/c-support-release`) — guarded Toe-v1 source release
     - `34bb087` (`feat/c-contact-aware-transfer`) — contact-aware Toe-v1 connected transfer
     - `dee4f6f` (`feat/c-core-contracts`) — C live-state, contact acceptance v2, policy/checkpoint identity, and schema-2 readiness contracts.
- **Diverged historical branch**: Only one historical local branch lies outside `dee4f6f`'s ancestry — `feat/hl-adaptive-strategy` (`2d0cf05`, 4 Track B high-level option-selection commits branched off `fb445e9`). All other 20 historical local branches are strict ancestors of `dee4f6f`.

### 1.2 Tracked File Inventory & Hygiene Audit

Base `dee4f6f` tracks **883 files**:
- `src/boulder_v1/` (107 modules), `scripts/` (172 scripts), `tests/` + `newtests/` (239 test suites + 1 protocol spec), `configs/` (65 JSON configs), `deploy/` (15 deployment/lock/Docker files), `docs/` (107 engineering/verification docs), and root manifests (`README.md`, `pyproject.toml`, `requirements*.txt/in/lock`, `.gitignore`, `.dockerignore`).

Hygiene checks confirmed:
- **Credentials & secrets**: Zero real API keys, tokens, passwords, SSH private keys, or `.env` files exist in tracked files. Token/secret references in `tests/` and `scripts/` are internal process-lease environment variable names (`MACRO2_ACTIVE_JOB_TOKEN`), secret-redaction checks, or synthetic test fixtures.
- **Binary artifacts & caches**: Only four small verification PNGs (`107–372 KB`) are tracked under `docs/verification/`. Zero `.npz`, `.pt`, `.pth`, `.ckpt`, `.mp4`, `.gif`, `.tar.gz`, `.zip`, or `.bundle` files are tracked. Local `outputs/`, `.venv/`, compiler caches, and `__pycache__/` are git-ignored.
- **Preserved historical manifests (do not edit)**:
  - Root `pyproject.toml`, `requirements.txt`, `requirements-gpu.lock`, `requirements-ppo.lock`, and `configs/macro2_*_authorization_*.json` (`1.3–14.6 MB`) are SHA-256-pinned by sealed historical Macro 2 records and tests. Keep them byte-identical.
  - Historical authorization JSONs and archival reports under `docs/verification/` retain provenance paths from closed runs; they are preserved as historical records and are not required for active C-core workflows.
- **Editable-install warning**: Do **not** run `pip install -e .` inside a checkout. Setuptools writes `src/boulder_prototype_v1.egg-info/` inside `src/`, which alters `scripts/c_connected_evidence.py:project_sources()` (this hashes every non-`__pycache__` file in `src/`, `scripts/`, and `configs/`). Use `bash deploy/setup_dev_env.sh` (which writes a `.pth` file inside the virtualenv's `site-packages`) or `PYTHONPATH="$PWD/src:$PWD"`.

### 1.3 Remote Configuration & Collaboration Commands

In the originating workspace, Git remote `origin` points to a local read-only Git bundle file (`boulder_prototype.bundle`, containing only `refs/heads/master` at `5aa6690`). A `.bundle` file cannot accept `git push`.

**Option A — Hosted/SSH Git Remote (Recommended for active collaboration):**
```bash
# Maintainer (from the feat/c-core-contracts checkout):
git remote add collab <GIT_REMOTE_URL>
git push -u collab master feat/c-core-contracts

# Teammate (clone and start a separate feature branch off feat/c-core-contracts):
git clone --branch feat/c-core-contracts <GIT_REMOTE_URL> boulder_prototype
cd boulder_prototype
git switch -c feat/<teammate-topic> feat/c-core-contracts
```

**Option B — Offline Git Bundle (matching the original bundle workflow):**
```bash
# Maintainer:
git bundle create ../boulder_prototype-c-core-handoff.bundle master feat/c-core-contracts
git bundle verify ../boulder_prototype-c-core-handoff.bundle

# Teammate:
git clone -b feat/c-core-contracts boulder_prototype-c-core-handoff.bundle boulder_prototype
cd boulder_prototype
```

### 1.4 Worktree Independence Audit

- **Standalone C-core code (`src/boulder_v1/*`, probes, CPU tests, and conditional queue routes)**: Requires **zero** sibling worktrees. All calibrated Variant C high-step hover arrays (`_QPOS`, `_PRIOR_NM`, `_FITTED_NM`, `_TOE_QPOS`, `_TOE_PRIOR_NM`, `_TOE_FITTED_NM`) are embedded directly in `src/boulder_v1/c_landing_seed.py`; external files are only read if `include_native_trace=True` (default `False`).
- **Relocatable archive support**: Active C scripts that optionally read the historical `c-release` archive (`scripts/run_c_connected_queue.py --route replicate`, `scripts/audit_c_release_attribution.py`, `scripts/replay_c_release_420.py`) accept explicit `--archive-dir` / `--archive-run` paths (or `BOULDER_C_RELEASE_ARCHIVE` / `BOULDER_C_RELEASE_LOADED_ARCHIVE`) and relocate recorded paths inside the hash-pinned JSONs while still enforcing every SHA-256 and symlink check. `run_c_connected_queue.py` uses `/tmp` (or `BOULDER_SCRATCH_DIR`, `<= 48` chars for NVRTC) instead of requiring a machine-specific scratch directory.
- **Frozen legacy scripts**: Closed Stage 5/6/Macro 1/Macro 2 historical audit scripts (e.g., `scripts/validate_stage6a.py`, `scripts/evaluate_generalization.py`, `scripts/verify_macro2_baseline.py`, `scripts/export_macro2_videos.py`) are preserved verbatim for historical fidelity and require their original closed archives if re-audited.

---

## 2. Independent & Reproducible Environment Setup

### 2.1 Supported Platform & Locked Stack

The locked GPU + Native + render stack targets **Linux `x86_64`** (Ubuntu 24.04 / `manylinux_2_39`) and **CPython 3.12** (reference runtime: `3.12.13`):

| Component | Locked Version | Lockfile Source |
| --- | --- | --- |
| Python | `3.12.x` (`3.12.13` measured) | `deploy/setup_dev_env.sh` |
| MuJoCo / MJX / MuJoCo-Warp | `3.14.0` | `deploy/track_a/requirements-cuda12.lock` |
| NVIDIA Warp (`warp-lang`) | `1.17.0` (PyPI CUDA 12.9 build) | `deploy/track_a/requirements-cuda12.lock` |
| JAX / JAXLIB | `0.8.2` (`jax[cuda12]==0.8.2` or `cuda13`) | `deploy/track_a/requirements-cuda12.lock` / `cuda13.lock` |
| Optax / NumPy / SciPy / ml-dtypes | `0.2.8` / `2.5.3` / `1.18.1` / `0.6.0` | `deploy/track_a/requirements-cuda12.lock` |
| Rendering (`imageio`, `imageio-ffmpeg`, `pillow`, `pyopengl`, `glfw`) | `2.38.0` / `0.6.0` / `12.3.0` / `3.1.10` / `2.11.0` | `deploy/track_a/requirements-cuda12.lock` |

### 2.2 Bootstrap Commands

From any fresh clone of this repository (do not run `deploy/track_a/setup.sh` directly on a Git checkout—that script is for extracted `pack_track_a` remote deployment bundles):

```bash
# Option 1 (Recommended — NVIDIA GPU, CUDA 12.9 wheels, 39 exact packages):
bash deploy/setup_dev_env.sh cuda12

# Option 2 (NVIDIA GPU, R580+ host driver >= 580.95.05, CUDA 13.0 JAX wheels, 41 packages):
bash deploy/setup_dev_env.sh cuda13

# Option 3 (CPU-only machine — Native MuJoCo + JAX CPU + unit tests, no CUDA wheels):
bash deploy/setup_dev_env.sh cpu
```

Or without `setup_dev_env.sh`, using `uv` or `pip` directly:
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r deploy/track_a/requirements-cuda12.lock
.venv/bin/python -I -B deploy/track_a/preflight.py cuda12 --metadata-only
```

### 2.3 CUDA, Hardware & Mandatory Runtime Settings

- **GPU compute capability**: **SM >= 7.5** (Turing or newer; cuDNN 9.27 / 9.17.1 drop pre-Turing devices). Verified locally on GTX 1660 (SM 7.5, 6 GiB VRAM) and earlier Track A checks on RTX 5090 (SM 12.0).
- **NVIDIA host driver floor**:
  - `cuda12` lock: **>= 575.57.08** recommended for CUDA 12.9 Update 1 wheel compiler parity (JAX CUDA 12 minimum floor >= 525).
  - `cuda13` lock: **>= 580.95.05** for CUDA 13.0 Update 2.
  - Use the pip-installed NVIDIA CUDA/cuDNN wheels; **unset `LD_LIBRARY_PATH`**, `JAX_SKIP_CUDA_CONSTRAINTS_CHECK`, and `CUDA_FORCE_PTX_JIT`.
- **Mandatory environment variables for every GPU/Warp run**:
  ```bash
  export PYTHONPATH="$PWD/src:$PWD"
  export PYTHONDONTWRITEBYTECODE=1
  export JAX_DEFAULT_MATMUL_PRECISION=highest
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  export JAX_PLATFORMS=cuda        # use cuda,cpu when passing --inspect
  ```
  - **Why `JAX_DEFAULT_MATMUL_PRECISION=highest` is mandatory**: On Ampere/Ada/Hopper/Blackwell GPUs (`SM >= 8.0`), default 10-bit TF32 matmul introduces ~`4e-4` rotation product errors that immediately violate the `8e-6` `ORIENTATION_TOLERANCE` guard on step 1. Never lower matmul precision or relax orientation tolerances.
  - **GPU preflight check** (select an idle non-MIG GPU UUID from `nvidia-smi -L`):
    ```bash
    unset LD_LIBRARY_PATH JAX_SKIP_CUDA_CONSTRAINTS_CHECK CUDA_FORCE_PTX_JIT
    .venv/bin/python -I -B deploy/track_a/preflight.py cuda12 --gpu <GPU-UUID> --run-root outputs
    ```
- **Headless rendering**: Requires system `libegl1` / NVIDIA EGL vendor libraries for `MUJOCO_GL=egl`, or `libosmesa6` for CPU software rendering (`MUJOCO_GL=osmesa`). Verify with:
  ```bash
  .venv/bin/python -I -B deploy/track_a/preflight.py cuda12 --render egl   # or osmesa
  ```

### 2.4 CPU-Only Limitations

`WarpContactEnv.__init__` (`src/boulder_v1/unified_gpu.py`) raises `RuntimeError("Unified Warp experiments require a GPU")` whenever `jax.default_backend() != "gpu"`.

| Capability | CPU-Only (`JAX_PLATFORMS=cpu`) | NVIDIA CUDA GPU (`SM >= 7.5`) |
| --- | --- | --- |
| Native MuJoCo Variant C physics (`qualify_unified_contact.py --backend native`, `probe_c_landing.py --corrected-tread`, `audit_c_ankle.py`, `validate_controller.py`) | Supported | Supported |
| Shared `c_tread_acceptance_v2` math & Native tread kinematics (`c_contact_acceptance.py`, `c_native_tread.py`) | Supported | Supported |
| C core policy/normalizer/checkpoint/live-skill/queue CPU test suites (`54` tests) | Supported | Supported |
| Queue static preflight & schema-2 receipt sealing (`run_c_connected_queue.py` without `--run`/`--readiness-only`, `seal_c_connected_readiness.py`) | Supported | Supported |
| Headless rendering | OSMesa only (`libosmesa6`) | EGL or OSMesa |
| MJX-Warp C carriers (`WarpContactEnv`, `CCoreConnectedEnv`, `CConnectedEnv`, `CReleaseEnv`, `CTransferEnv`, `CCoreLandingEnv`) | **Blocked** | Supported |
| GPU probes, benchmarks & workers (`probe_c_core_contract.py`, `probe_c_reverse_loading.py`, `benchmark_c_diverse.py`, `train_track_a.py`, `audit_c_release_attribution.py`, `replay_c_release_420.py`) | **Blocked** | Supported |

---

## 3. Core C Interfaces

### 3.1 Architecture & Layer Boundaries

```text
Physics Owner (WarpContactEnv / NativeContactEnv)
   └─► Step(applied, endpoint, current) ──► TreadKinematics (c_tread_acceptance_v2)
                                                │
Specialist Carrier (CCoreConnectedEnv / CCoreLandingEnv / CConnectedEnv / CReleaseEnv)
   └─► LiveEndpoint ──► refresh_live_endpoint() [forward-only, no step]
          ──► SkillRequest + bind_live_skill(admit=...) ──► LiveSkill.step(action) ──► LiveOutcome
                                                │
Policy & Learner (gpu_learning.py: frozen_identity_v1 / running_v1, policy_sha256, dual checkpoint pins)
                                                │
Evidence & Queue Gate (c_connected_evidence.py -> seal_c_connected_readiness.py -> run_c_connected_queue.py)
```

**Non-interchangeability rule**: Variant C (`directional-v1`, 70 kg, 1.738 m free-root + 27 bounded hinge actuators, calibrated `toe-v1` beveled shoe meshes, directional friction-pyramid foot support & directional hand connects) is **not** ABI- or physics-compatible with the legacy 25-motor Track B / Macro 1 / Stage 6 `MotorEnv` / `BoulderEnv` stack. Never mix checkpoints, observations, or live episodes across owners or carriers.

### 3.2 Live-State & Physics Owner Interface (`src/boulder_v1/unified_gpu.py`)

- **Owner**: `WarpContactEnv(cm, nworld, *, graph_mode="warp", naconmax=None, njmax=128)` (`1 <= nworld <= 4096`, `dt = 0.002 s`, `contract["abi"] == "unified-contact-v1"`, `contract["backend"] == "mjx-warp"`).
- **Batched `State(NamedTuple)`**:
  - `data`: MJX-Warp `Data` containing all 14 `INTEGRATION_FIELDS` (`time`, `qpos` `[W, 34]`, `qvel` `[W, 33]`, `act`, `history`, `qacc_warmstart`, `plugin_state`, `ctrl` `[W, 27]`, `qfrc_applied`, `xfrc_applied`, `eq_active`, `mocap_pos`, `mocap_quat`, `userdata`) plus derived kinematics/solver arrays (`qacc`, contact pools).
  - `anchors`: `[W, neq, 11]` equality constraint anchor data. Only the body-local slice `anchors[..., :6]` may vary for active directional hand connects; `anchors[..., 6:]` must match `m.eq_data[..., 6:]`.
  - `active_eq`: `[W, 2]` `int32` (`-1` detached, or hand equality ID matching LH=0 / RH=1).
  - `stamina`: `[W, 2]` in `[0, 1]`; `violation_s`: `[W, 2]` in `[0, directional_patience_s]`; `cooldown_s`: `[W, 2]` in `[0, cooldown_s]`; `support_s`: `[W, 4, n_holds]` `>= 0`; `bad`: `[W]` `bool` (solver overflow, non-finite kinematics/forces, or malformed contact rows).
- **Three-Epoch `Step(NamedTuple)`**: `(applied, endpoint, current, eligible, acquired, trial_reason, release_reason)`.
  - `applied`: constraint solve at interval start (measured with pre-step `d.qvel`).
  - `endpoint`: forward solve on the advanced state (when `owner.measure_tread_kinematics = True`, measured with `preimpact=d`).
  - `current`: aliases `endpoint` unless a hand grip broke during the interval, in which case `eq_active` is cleared and forwarded once (`detached`).
- **Snapshots vs live handoffs**: `save_snapshot` / `load_snapshot` persist numeric physics arrays bound by `contract_sha256` for diagnostics only; they are **not** valid live-handoff tokens and do not guarantee cross-GPU bit-exact continuation.

### 3.3 Contact Measurement & `c_tread_acceptance_v2` Interface

Modules: `src/boulder_v1/c_contact_acceptance.py`, `src/boulder_v1/c_native_tread.py`, `src/boulder_v1/unified_gpu.py`.

- **Constants (`VERSION = "c_tread_acceptance_v2"`)**:
  - `TOUCH_SPEED_MPS = 0.010` (10 mm/s max closing and tangential speed on contact onset)
  - `MAX_SLIP_SPEED = 0.010` (10 mm/s continuous loaded foot-support slip guard in `support.py`)
  - `REGISTRATION_M = 0.003` (3 mm canonical lateral tread-center tolerance)
  - `ANGLE_RAD = radians(2.0)` (2° 3D `SO(3)` sole alignment tolerance)
  - `FUNCTIONAL_BW = 0.12` (~`82.404 N` minimum destination normal load for 70 kg climber)
  - `STABILIZED_S = 1.0` (continuous post-ramp stabilization dwell)
- **`TreadKinematics(NamedTuple)`**:
  `(manifold, touching, invalid, approach_mps, tangent_mps, sole_center, sole_rotation, normal_load_n)`
  - `manifold`: contact row present in broad/narrowphase (`dist` may still be positive margin-only). Any manifold in a disallowed phase fails closed (`samples.manifold.any(0) & ~allowed`).
  - `touching`: geometric touch (`dist <= 0.0` or `normal_load_n > 0.0`), explicitly including force-free and unassembled (`efc_address == -1`) rows.
  - `invalid`: non-finite distance/point/normal/velocity, `| ||normal|| - 1 | > 0.002`, negative normal load `< -FORCE_TOLERANCE`, or malformed constraint row addressing. Fails closed.
  - `approach_mps`, `tangent_mps`: peak closing (`max(-v·n, 0)`) and tangential speed across touching rows. For `endpoint`/`current` solves, relative rigid-body velocity (including angular `ω × r`) is evaluated at the **new contact point** using the **pre-step (`preimpact`) Jacobian basis and pre-step `qvel`**.
  - `sole_center`, `sole_rotation`: anatomical sole bottom-face center (`geom_xpos - geom_size[2] * R[:, 2]`) and `3x3` rotation matrix.
  - `normal_load_n`: summed non-negative normal force (`N`) per tracked tread pair.
- **Core Predicates (shared across Native and Warp)**:
  - `touchdown(xp, samples, was_loaded, allowed) -> (bad, loaded_now, peak_onset_closing_mps)`: stacks `(applied, endpoint, current)` along axis `0`. Any absent or **force-free** predecessor (`~previous`) re-arms the 10 mm/s onset test on both `approach_mps` and `tangent_mps`; a force-free touch cannot disarm a subsequent loaded impact check.
  - `registered(xp, center, rotation, target, frame) -> bool`: lateral planar error `||(center - target) @ frame[:, :2]|| <= 3 mm` AND `2 * arcsin(||rotation - frame||_F / sqrt(8)) <= 2°` relative to the **canonical geometric tread center** (`fixture.destination_frame.position`).
  - `landing_checks(xp, epochs, slot, target, frame, was_loaded, allowed) -> (bad, loaded, speeds, reg_all)`: evaluates `touchdown` and requires `registered` across all three epochs.
  - Native adapter: `c_native_tread.measure_tread_kinematics(model, data, shoe_geom, tread_geoms, *, sole_geom=None, preimpact=None, qvel=None) -> TreadKinematics`. Native and Warp share the acceptance predicates without claiming cross-solver bitwise trajectory parity.

### 3.4 Skill-Execution & Live Handoff Interface

Modules: `src/boulder_v1/c_live_skill.py`, `src/boulder_v1/c_core_connected_env.py`, `src/boulder_v1/c_connected_env.py`.

- **Dataclasses & Boundary Functions**:
  - `ArtifactProvenance(kind: Literal["live", "replay"], source: str, artifact_sha256: str | None = None)`: `capture_live_endpoint` rejects `"replay"`. (Note: this is caller-supplied in-process provenance, not cryptographic attestation.)
  - `LiveEndpoint(owner, dynamics, reference, rate, provenance, model_sha256, owner_contract_sha256)`: binds the exact in-process `WarpContactEnv` object, fixed lane order, integration state, and motor `reference`/`rate` (`[W, 27]`).
  - `refresh_live_endpoint(owner, endpoint) -> LiveRefresh`:
    1. Checks provenance (`kind == "live"`), object identity (`endpoint.owner is owner`), backend `"mjx-warp"`, `model_sha256`, `owner_contract_sha256`, and array shapes/dtypes (`_check_abi`).
    2. Runs jitted `_input_checks` per lane (finiteness, unit root quaternion within `1e-6`, zero external forces `qfrc_applied`/`xfrc_applied`, `ctrl` in bounds, consistent `active_eq`/`eq_active`/anchor fixed columns, valid `stamina`/`cooldown_s`/`violation_s`/`support_s`, `~bad`, finite `reference`, `|rate| <= 0.5`). Failures raise `LiveEndpointError(stage, message, lanes={field: (lane_idx, ...)})`.
    3. Executes one forward-only jitted `_solve` (`mjx.forward` + `owner.measure`, never `mjx.step`), rejects any change to physical integration inputs, bitwise-restores solver `qacc_warmstart`/`history` while keeping fresh kinematics/contact pools, and verifies finite `qacc`/`epoch` and `~epoch.bad`.
  - `SkillRequest(kind, moving_limb, source_hold, destination_hold, retained_holds, capability)`
  - `bind_live_skill(carrier, endpoint, *, episode=None, admit=None, request=None) -> LiveSkill`: refreshes first, invokes `admit(LiveRefresh)` (or rebinds same-carrier episode), verifies `owner`, `dynamics`, and bitwise `reference`/`rate` were not mutated, checks `~operational_abort`, and returns `LiveSkill`.
  - `LiveSkill`: exposes `.step(action)`, `.episode`, `.entry`, `.endpoint`, and `.outcome() -> LiveOutcome` (callable only once `done.all()`). Exposes **no reset or autoreset API** (`CCoreConnectedEnv.initial()` and `.reset_done()` raise `ValueError` once `_live_bound_core=True`).
- **`CCoreConnectedEnv` State Machine & Handoff**:
  - Clock: `dt = 0.002 s`, `substeps = 50` (`decision_dt = 0.10 s`), `horizon_steps = 83` (`8.3 s`).
  - **Phase 0 (unload, `1.0 s`)**: requires seated source manifold across all 3 epochs while `load < 0.20 * f0` (`f0 ~ 86.69 N` frozen comparator) for `0.10 s` (`51` ticks) and `u >= 0.8`.
  - **Phase 1 (lift/clear, `0.90 s`)**: requires zero source load, zero source manifolds, and `source_gap > 0.2 mm` across all 3 epochs for `0.20 s` (`101` ticks). `improved_release` succeeds here; `connected` advances to Phase 2 at `u >= 1.0`.
  - **Phase 2 (cross, `1.40 s`)**: advances to Phase 3 at `u >= 1.0` only if clean, `dest_gap > 0.2 mm` across all epochs, and sole center within `12 mm` of `above`.
  - **Phase 3 (approach, `1.60 s`)**: destination manifold permitted; v2 `landing_checks` enforce `<= 10 mm/s` pre-impact onset; advances to Phase 4 at `u >= 1.0` only with all-epoch destination manifold and `dst_load > 0`.
  - **Phase 4 (load ramp `0.75 s` + stabilization `1.00 s`)**: stabilization timer counts **only after `phase == 4` and `u >= 1.0`**, requiring `clean`, all-epoch `foot_support`, `dst_load >= 82.404 N`, all-epoch canonical `registered`, `_calm`, and `violation_s == 0` for `1.00 s` (`501` ticks).
  - **Failure codes (`episode.failure`)**: `1` retained support / slip / hand grip loss; `2` unexpected collision or disallowed manifold; `3` invalid pose controller; `4` solver overflow / `bad`; `5` phase-contract violation (early unseating in Phase 0, reload `>= 20% f0` in Phase 1, recontact after separation); `7` touchdown impact `> 10 mm/s` or invalid touch row.
  - **`bind_return(ep, request, *, endpoint)`**: supports **only** same-owner `connected_return` (`RIGHT_FOOT` from `rf_release_destination` -> `rf_release_source`, 3 retained holds, matching capability). Admission re-verifies actual refreshed physical stabilization (`reason == 0`, valid `foot_support`, `load >= 0.12 * BW`, canonical `registered`, `_calm`, old-source clearance `> 0.2 mm`), rebuilds role-swapped `ReleaseTask` and fresh `196`-dim `c_contact_aware_transfer_obs_v2`, drops the reset bank, and preserves `dynamics`/`reference`/`rate` bitwise.

### 3.5 Policy, Normalizer, Checkpoint & Readiness Gate Interfaces

Modules: `src/boulder_v1/gpu_learning.py`, `scripts/train_track_a.py`, `scripts/unified_learning_worker.py`, `scripts/c_connected_evidence.py`, `scripts/seal_c_connected_readiness.py`.

- **Learner Architecture (`gpu_learning.py`)**:
  - `2 x 128` `tanh` MLP (`hidden[0]`, `hidden[1]`), linear `actor` head with `actor_mean_bound = 2.0` (`2 * tanh(raw / 2)`), state-independent diagonal `log_std` clipped to `[-7.0, 0.5]`, linear `critic` head, squashed action `a = tanh(latent) in [-1, 1]^action_size`, exact `tanh_log_prob`, duration-discounted GAE (`gamma^(duration / 0.02)`, `gae_lambda^(duration / 0.02)`), and transactional Adam + `0.5` global grad-norm clip that **rolls back** any minibatch whose full-batch `gaussian_kl > max_kl (0.02)` or is non-finite.
- **Policy ABI Matrix (equal vector width is NOT ABI compatibility)**:

| Preset | Task / Layout | Obs ID (Width) | Action ID (Width) | Normalization | Checkpoint Restore Requirement |
| --- | --- | --- | --- | --- | --- |
| `unified_c_core_connected_v1` | `core_connected` / `c_connected_high_step` | `c_contact_aware_transfer_obs_v2` (196) | `c_contact_aware_transfer_action_v1` (40) | `frozen_identity_v1` (raw, unclipped, canonical `+0.0` `float32` stats `7e3591c2...`) | **Both** `--checkpoint-manifest-sha256` & `--checkpoint-state-sha256` + `policy_sha256` check; scratch or exact resume only (no v1 warm start, no BC) |
| `unified_c_connected_v1` | `connected` / `c_connected_high_step` | `c_contact_aware_transfer_obs_v1` (196) | `c_contact_aware_transfer_action_v1` (40) | `running_v1` (Welford, `[-10, 10]` clip, var floor `1e-4`) | Historical state SHA-256 pin (`--checkpoint-state-sha256`) |
| `unified_c_release_v1` | `release` / `c_release_high_step` | Release ABI (183) | Release ABI (31) | `running_v1` | Historical state SHA-256 pin |
| `unified_c_transfer_v1` | `transfer` / `asymmetric_high_step` | Transfer ABI (`CCoreLandingEnv` adds `c_reverse_toe_loading_obs_v2` probe only) | Transfer ABI (31) | `running_v1` | Historical state SHA-256 pin |
| `unified_c_goal_control_v1` | `goal_control` / `compact_anchor`, `easy_slab`, `slab_hand` | Goal-control ABI (206) | Goal-control ABI (40 — distinct semantics!) | `running_v1` | Historical state SHA-256 pin |
| `unified_c_support_v1` | `support` / `easy_slab`, `compact_anchor` | Support ABI | Support ABI (40) | `running_v1` | Historical state SHA-256 pin |
| `unified_c_active_reference_v1` | `active_reference` / `asymmetric_high_step` | Active-ref ABI | Active-ref ABI (31) | `running_v1` | Historical state SHA-256 pin |
| `unified_c_diverse_foot_v1` / `unified_c_landing_v1` | `diverse_foot` / `landing` / `asymmetric_high_step` | Whole-body ABI | Whole-body ABI (30) | `running_v1` | Historical state SHA-256 pin |

- **40-Channel Action Breakdown (`c_contact_aware_transfer_action_v1`)**:
  - `[0..26]`: 27 bounded joint-angle residual trims (`action[:, :27] * span`).
  - `[27, 28]`: continuous LH / RH grip intents (`decode_continuous`).
  - `[29]`: source unload relief depth (`unload_relief * (1 + 0.5 * a[29])`).
  - `[30]`: phase clock rate (`1 + a[30]` for `a[30] <= 0` so `-1.0` holds progress while physics advances; `1 + 0.30 * a[30]` for `a[30] > 0`; `0.0` runs nominal feedback).
  - `[31..33]`: `swing_lateral`, `swing_tangent`, `swing_lift` parabolic midpoint crossing offsets (`±[17, 16, 14] mm` in tread frame).
  - `[34..36]`: `pelvis_lateral`, `pelvis_wall_normal`, `pelvis_elevation` damped-Jacobian torso translation requests (`±[23, 15, 18] mm`; prioritizes retained hand/foot stability and drops root + moving-RF columns).
  - `[37, 38]`: `pelvis_roll`, `pelvis_pitch` torso orientation requests (`±0.10 rad`).
  - `[39]`: `lf_clearance_bias` retained-LF wall-gap ankle-pitch feedforward setpoint trim (`0.010 + 0.004 * a[39]` m).
- **`policy_sha256` vs Checkpoint Identity**:
  - `normalized_policy_sha256` (`boulder_tanh_gaussian_policy_v1`) hashes pure inference semantics (`normalization`, `observation`, `action`, `active_actions`, `actor_mean_bound`, `matmul_precision`) + little-endian bytes of `hidden`, `actor`, `log_std` (excludes critic, Adam state, and counters).
  - `read_checkpoint` snapshots `manifest.json` and `state.npz` once via `O_NOFOLLOW`, verifies both explicit caller SHA-256 pins for `frozen_identity_v1`, parses only from the verified bytes (no TOCTOU reopen), and checks `manifest["policy_sha256"]` after restoring all 41 pytree leaves.
  - **Resume semantics**: Always `fresh_admitted_episode_resets_not_bit_exact_rollout` (restores numeric learner/optimizer/RNG state onto freshly admitted physics, never mid-episode dynamics).
- **Schema-2 Readiness Gate (`scripts/seal_c_connected_readiness.py`, `scripts/c_connected_evidence.py`)**:
  - Requires production zero-update Warp reports (`c_connected_probe_v2` / `c_connected_physical_v2`) for **both** `train` and `development` banks (`feedback` 100% pass + matched `hold` 0% departure, checked from physical columns, not reward/flags) plus a `c_connected_handoff_v1` file binding exact route, decision cap, and relative report SHA-256 links. The queue reopens, rehashes, reconstructs the receipt, verifies `project_sources()` + `runtime_versions()`, and re-checks live per-lane feedback before training.

---

## 4. Controller-Assisted Physical Achievements vs Demonstrated RL Achievements

Do not conflate deterministic feedback/impedance witnesses (`action = 0` or analytic controllers) with reinforcement-learning results:

| Domain | Controller-Assisted Physical Achievement (0 RL Updates) | Demonstrated RL / Imitation Achievement & Strict Limits |
| --- | --- | --- |
| **C Core Improved Release** (`CCoreConnectedEnv`, v2 acceptance) | `2/2` development cases 542/543 (`1.230 / 1.204 s`), matched hold `0/2`; `2/2` via production Track A worker positive feedback (`0` updates). | **None.** Conditional `improved-release` route (`98,304` decisions) is parked awaiting reviewed train+dev schema-2 receipts. |
| **C Core Connected RF Transfer** (`CCoreConnectedEnv`, v2 acceptance) | Unchanged v1 motor aim fails canonical registration (`0/2`, `6.593 mm > 3 mm` despite `~99.90 N` load and zero guard faults). Probe-only `--diagnostic-aim` passes forward `2/2` (`0.140–0.148 mm` error, `1.0 s` dwell); same-owner return fails `0/2` in unload. | **None.** Zero real PPO updates or BC fitting on `unified_c_core_connected_v1`. Conditional `connected-pilot` (`32,768`) is parked; `mixed-connected` (`524,288`) is unconditionally blocked. |
| **Historical v1 Connected RF Transfer** (`CConnectedEnv`, shifted v1 disk) | `24/24` train & `24/24` dev on Warp (`6.210 s`, `123 mm` excursion, `102.3 N` load, `1.0 s` v1 dwell, `18.8 mm` min LF wall gap, `9.13 mm/s` peak slip; `2/2` on 40 mm recess). Return failed `0/2`. | Only a **1,024-decision plumbing smoke** (`16 x 64`, 2 accepted / 2 KL-rejected). Frozen dev (`8/8` mean, `12/24` Gaussian vs `13/24` random at 8 worlds) is **not** a matched learning gain. |
| **Historical Loaded Source Release** (`CReleaseEnv`, `13a9c5c`) | Case 421 passes `12/12` with zero-residual feedback; case 420 fails `0/12` on RF source-tread slip (`10.683 mm/s > 10 mm/s`). | `32,768`-decision seed-42 pilot: deterministic mean stayed `12/24 -> 12/24` (**zero deterministic gain**). Sampled Gaussian rose `12/72 -> 19/72` vs `12/72` random (`+6` on case 421, `+1` single draw on case 420 world 22 seed 3101). Frozen 2x2 attribution proved **neither trained weights alone (`0/36, 12/36`) nor learned running stats alone (`0/36, 12/36`) reproduced the gain**—it required actor weights + running observation-variance scaling (`count=1,024`, `[-10,10]` clip) jointly. Promotion remained ineligible. |
| **Historical Release-Ready** (`CReleaseEnv`) | Passes with zero-residual feedback. | `98,304` decisions (`48/48` accepted): identical mean/Gaussian success counts before and after (`~0.43%` work delta, below promotion gate). |
| **Historical Reverse Toe-v1 Landing** (`CTransferEnv` / `CCoreLandingEnv`) | v1 `2/2` on cases 302/303 (`2.366 / 2.542 s`); **fails v2 (`0/2`)** with no qualifying dwell and code 2 at `4.818 / 4.788 s`. | No v2 RL training; no accepted landing live handoff. |
| **Legacy Track A / Macro 2 / Milestone 2** (different 25-motor / 26-action plants) | Native 4-move `LF->RH->RF->LH` no-reset ascent (`~89 mm` rise at 2 ms and 1 ms) via deterministic trajectory-impedance controller. | Track A `NN32` hand release (`29/30` GPU vs `10/30` random, `9/9` Native) & Reach20 single-hand GPU pilot (`5/18` vs `0/18` random, `0/6` Native); Natural Rest 2-D posture PPO (`-37.9%` normalized arm effort); Milestone 2 high-level discrete BC (`36/36` on 9 finite cells, `24/32` held-out) with **zero PPO gain over BC** (`BC == BC+PPO`, scratch PPO `1/36` / `2/18`). |

**Summary**: There is currently **no** learned multi-step climbing policy, **no** learned Variant C connected transfer, and **no** demonstrated PPO improvement under `unified_c_core_connected_v1`.

---

## 5. Connected-Transfer Registration Failure, Diagnostic Forward Pass, Failed Return & Blocked Routes

### 5.1 Corrected Connected-Transfer Registration Failure

- **Cause**: Legacy `CConnectedEnv` (v1) defined `REGISTRATION = (-0.002, -0.007, 0.0)` m in tread coordinates, shifting `self.dest` by `7.28 mm` from the geometric tread center, and added an additional `(-2.7, -6.8, 0.0) mm` steady-impedance aim offset in `self.landing_aim`. Because `7.28 mm > 2 * 3 mm`, the v1 and canonical v2 acceptance disks **do not intersect**.
- **Core v2 behavior (`connected-dev-final.json`)**: `CCoreConnectedEnv` restores `self.dest` to `fixture.destination_frame.position` without editing the controller's `self.landing_aim`. On developmental cases 502/503, both lanes run to `8.3 s` with **zero guard faults** (`failure = 0`), gentle first touch (`~8.17 mm/s`), `~9.57 mm/s` peak slip, and `~99.90 N` destination load, but settle at **`6.593 mm` canonical lateral error** (`> 3.0 mm` gate) -> `0.0 s` dwell, `0/2` pass. Matched hold is `0/2` as intended.
- **Geometry & ankle ablations**:
  - `alternate-40-inspect.json` (compiled 40 mm wall recess, instrumented): `0/2`, `~6.60 mm` canonical error; case 502 hits code 2 at `8.132 s` (`resting_wall_geom` / `left_toe_shoe_geom`, `34.95 N`, depth `-9.44 µm`), case 503 hits code 2 at `5.226 s` (`geom_rf_release_destination` / `right_toe_shoe_geom`, `37.42 N`, slip `10.1837 mm/s`).
  - `ankle-off.json` (`--no-clearance`, removes both LF ankle prior and wall-gap clearance control): `0/2`, code 1 at `4.052–4.058 s`, `~11.4 mm/s` peak slip before destination loading.

### 5.2 Diagnostic Forward Success (`diagnostic-handoff.json`)

- Passing `--diagnostic-aim` to `scripts/probe_c_core_contract.py` subtracts `self.reg` (`(-2, -7, 0) mm`) from only the probe's commanded `landing_aim` and `above` waypoint (retaining the `(-2.7, -6.8) mm` impedance-droop compensation around canonical tread center).
- **Result**: **2/2 forward transfers pass full `c_tread_acceptance_v2`** with **`0.140–0.148 mm`** terminal lateral registration error, `>= 82.404 N` load, and `1.0 s` continuous post-ramp all-epoch dwell.
- **Live handoff check**: `bind_return` preserves all integration inputs and motor `reference`/`rate` bitwise and reproduces the fresh `196`-dim incoming observation across repeated rebinds within `atol=2e-7, rtol=1e-5`.
- **Qualification limit**: `--diagnostic-aim` is a diagnostic probe only—it is **not** a reviewed production controller revision and is rejected by `seal_c_connected_readiness.py`.

### 5.3 Failed Same-Owner Return (`diagnostic-handoff.json`)

- Starting directly from the genuinely loaded, stabilized forward endpoint without any physics reset (entry physics clocks `~10.662 s` and `~10.672 s`), **both return lanes fail (`0/2`, code 1) in Phase 0 unload** at `~11.216 s` and `~11.224 s` before RF departs its new source.
- **Exact fault row (lane 1)**: endpoint contact row `11` on retained left foot (`geom_left_foot` / `left_toe_shoe_geom`) at world point `(-0.17216143, -0.01548008, 0.45716405) m`, depth `-0.3759 mm`, normal load `~171.154 N`, tangential slip **`10.0012766 mm/s`** (`> 10.000 mm/s` `MAX_SLIP_SPEED` guard).
- **Next physical blocker**: A separately reviewed controller revision must resolve both canonical forward targeting and retained-LF tangential slip margin during return unloading without relaxing the `10 mm/s` slip gate or `3 mm` registration disk.

### 5.4 Blocked & Parked Training Routes

| Queue Route | Exact Cap | Current Gate Status | Blocking Condition |
| --- | ---: | --- | --- |
| `mixed-connected` | `524,288` | **Unconditionally blocked in code** | `c_connected_evidence.check_route()` rejects it in static preflight, `--readiness-only`, `--run`, and `seal_c_connected_readiness.py` even with a receipt. `connected_mixed` only varies two starting loads on a single hold pair. |
| `connected-pilot` | `32,768` | **Parked / blocked at readiness gate** | Unchanged core controller scores `0/2` (`6.593 mm` registration error); no schema-2 train+dev receipt exists. |
| `improved-release` | `98,304` | **Parked / blocked at readiness gate** | Physically passes dev (`2/2`), but no reviewed schema-2 readiness bundle covering **both** `train` and `development` banks + `c_connected_handoff_v1` has been sealed. |
| `replicate` | `32,768` / seed | **Optional operator-only historical archive route** | Requires separately distributed read-only `c-release` archive; runs legacy `running_v1` whole-pipeline protocol (not PPO-only attribution or core contracts). |

---

## 6. Representative Demo & Evidence Inventory

### 6.1 Pinned Compiled Models & Contracts

| Identity | SHA-256 |
| --- | --- |
| Default Connected backed-wall Toe-v1 XML (`c_connected_high_step`, 45 mm recess) | `a41bbb4400501fd6611811bc7e5e9b0cb5e730c6b0b9b544b799c6762d1dc44b` |
| Calibrated directional high-step stock XML (`asymmetric_high_step`, 2 ms) | `8a9e4cc655fcb7e5c69e4a4969541c989e28ac662c71a03ab935576487ba03a6` |
| Variant C `compact_anchor` 2 ms XML (`qualify_unified_contact.py`) | `84e23ec05b479898fd8f5cf5473fd19c4e1329ce3f256a07fbc2878a0f9f074c` |
| Core `frozen_identity_v1` 196-dim canonical stats (`c_connected_evidence.py`) | `7e3591c2c8335db46e8e127b37194e42619286ec799ab3b0c94c67259381294f` |

### 6.2 Reproducible Demos & Verification Commands (No Sibling Worktrees Needed)

Set common variables first:
```bash
PY="${PY:-.venv/bin/python}"
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
```

| Demo / Witness | Backend | Reproducible Command (use fresh output paths) | Reference Local Artifact SHA-256 (GTX 1660 / MuJoCo 3.14.0) |
| --- | --- | --- | --- |
| **Minimal CPU Demo 1**: Variant C 4-contact qualification (~2 s) | CPU Native | `"$PY" -B scripts/qualify_unified_contact.py --backend native --variant directional-v1 --layout compact_anchor --task rest --settle 1.0` | Stdout JSON (`qualified: true`, `best_continuous_s: 0.5`, model `84e23ec0...`) |
| **Minimal CPU Demo 2**: Native v2 tread landing probe (~15 s) | CPU Native | `"$PY" -B scripts/probe_c_landing.py --corrected-tread --out outputs/demo-native-tread-v2` | `native-tread-v2/report.json`: `5e29513988fde56f68ee5a250383ba303c42a73b060e67b57709f93b0a358387` |
| **Core Connected (unchanged aim)** (`0/2`, `6.593 mm` error) | GPU Warp | `JAX_PLATFORMS=cuda "$PY" -B scripts/probe_c_core_contract.py --hold --output outputs/demo-connected-dev.json` | `connected-dev-final.json`: `1cc3cd0f0b3c9474c336be50ac874992f682f715e657b1e5041faa1d9a067d19` |
| **Core Improved Release** (`2/2` pass, `0/2` hold + selective reset & refresh) | GPU Warp | `JAX_PLATFORMS=cuda "$PY" -B scripts/probe_c_core_contract.py --family improved_release --hold --output outputs/demo-release-dev.json` | `release-dev.json`: `cdfbf7eb3c940cf607028d0f37277bb9d1bcd28a6d8660cf385b820d3af6082e` |
| **Diagnostic Forward + Live Return** (`2/2` forward `0.14 mm`, `0/2` return) | GPU Warp (`cuda,cpu`) | `JAX_PLATFORMS=cuda,cpu "$PY" -B scripts/probe_c_core_contract.py --diagnostic-aim --return-attempt --inspect --output outputs/demo-handoff.json` | `diagnostic-handoff.json`: `6a7064d2a527a4fa8dd279532fc78ad752bccdd8510404f51e5d6395917deb78` |
| **Scratch Touchdown v2 Check** (zero-force + `50 mm/s` loaded reject) | GPU Warp | `JAX_PLATFORMS=cuda "$PY" -B scripts/probe_c_core_contract.py --scratch-touchdown --output outputs/demo-scratch.json` | `scratch-touchdown.json`: `c087265add7615a65a48ee3ea92fcba9a7083965133b3d271193381939e203bc` |
| **40 mm Recess Instrumented Fault Rows** | GPU Warp (`cuda,cpu`) | `JAX_PLATFORMS=cuda,cpu "$PY" -B scripts/probe_c_core_contract.py --recess-mm 40 --inspect --output outputs/demo-alt40.json` | `alternate-40-inspect.json`: `acac67c392a1bbeeadd86433f0f6ea525bd5088dcef907a5418acc4a3ec9b3a4` |
| **Paired No-Update Timing** (`16 x 8 x 3`, v1 vs core) | GPU Warp | `JAX_PLATFORMS=cuda "$PY" -B scripts/benchmark_c_diverse.py --env connected-pair --worlds 16 --horizon 8 --repeats 3 --no-feedback --gpu <GPU-UUID> --output outputs/demo-timing.json` | `paired-no-update.json`: `5aa335a1618c7a2eb9915db13ed93b3a39b9fc38b688bb54b52c31132fb3b4f6` |
| **Reverse Loading v1 vs v2** (dev cases 302/303) | GPU Warp | `JAX_PLATFORMS=cuda "$PY" -B scripts/probe_c_reverse_loading.py --bank development --output outputs/demo-rev-v1` (and with `--corrected-tread`) | `reverse-v1/report.json`: `ca9d11dad4ef675f1af731262e56342cf05644df8f1826144713d789ba22146a`<br>`reverse-v2/report.json`: `42b160dc7f1a35d2f924508a2654edeb1f531aedad0eb9f44b4956a66f98c222` |
| **Production Worker Positive Feedback** (`improved_release`, `0` updates) | GPU Warp | `"$PY" -B scripts/train_track_a.py eval --preset unified_c_core_connected_v1 --initial-policy --stance-goal-family improved_release --stance-eval-bank development --worlds 2 --mode positive --runtime-s 300 --run-root outputs/demo-track-a-pos` | `track-a-core-positive/.../result.json`: `cacaea4907def45d63778126aa456fa0da8577848d2ca61f14bbcbe63c22e8db` |

*Note*: Cross-host / cross-GPU reruns reproduce physical pass/fail outcomes and metrics within FP32 solver tolerance, not identical report file SHA-256 bytes (reports include host GPU labels, timestamps, and FP32 floating-point trajectories).

### 6.3 Archived Loaded-Release & Historical Connected Reference Digests (External Archives)

| Historical Artifact | SHA-256 |
| --- | --- |
| `c-release-attribution/matched-v2/report.json` | `17e74bbad4463c3ed4f4f1a2443a270cb94db4d8ff61dca56a6a4fd551cc782a` |
| `c-release-attribution/matched-v2/initial.npz` | `877b9c85bc2868c5c0498c6d095b9124423dab296326e610ae9fbf618cd15a69` |
| `c-release-attribution/matched-v2.log` | `352f170ae1952d281145e8ece216b0766e7ca152a63ff3c30e05de909bb2c776` |
| `architecture-audit-34bb087/AUDIT.md` | `b13fbb54309c379523bfa3cb815eaf114b54096e088db0f7ec643b8657364997` |
| `c-release` `queue-manifest.json` | `6b21ed4b2c593601c0f073813e608aa84c25be82c61e85c1cb9cb4464ee6251f` |
| `c-release` `release_loaded/100k/completed.json` | `b4972577ab4bf81a1404bf16d422db74976db969b73b923b50cf33a68bb94b01` |
| `c-release` `release_loaded/100k/train/000001/commits.json` | `a8c415d1fadd851efdc07d3990641daf2b1b623e59df65cac58c4441f79f8e45` |
| `c-release` `checkpoint-0000000004/manifest.json` | `642cb57f5dcdc31c82a15e68b61418b0d921834484c0fea0ab7acb31eac308c3` |
| `c-release` `checkpoint-0000000004/state.npz` | `00855ebb1bcb0624cf9a02e4f690dee0ecfa2cd6d44a64b4fa49a7c090125945` |
| `c-release` frozen `source.zip` (`13a9c5c`) | `40dd41ebd07860681c3ec815f86e3c71091535612352c529f7cd9d173dd25f10` |
| `c-connected` 1,024-decision smoke `state.npz` | `acdb99704986612f436bd7273e1b84c7db0407e02a4e9ffd3717cc2005cc90c3` |
| `c-connected` `train-interventions/report.json` | `a72f1b7563dd1715ef2a4ed400bcf5d3186e640a6d46c82f127455aebc24ab44` |
| `c-connected` `dev-interventions/report.json` | `721a172c666acf4aa82d2e68dc9e2bf738843638587efcc305c22495dd4664aa` |
| `c-connected` `return/report.json` | `ae085c7081766229ef1c50fd6f861902d2533210f96f1bf23de8bbecd3c06990` |
| `c-connected` `alternate-40/report.json` | `e150048a91db71202bf8d8e54201e8bd4aca235dc09053c025ea6c2da3c32031` |
| `c-connected` `no-clearance/report.json` | `fc54a8e6cf4d2e4e8b4eaa5e2b11b90186c48a3b50807bc7a90c5eab36993caa` |
| Native hover reference trace (`landing-RF/unified-trace.npz`) | `5324e907c38db7a3e2f954f56aaa8dc6b99fa396cd5c5367ff6e6b6c96957f00` |

---

## 7. Artifact Distribution Matrix (Reconstructible vs External Distribution)

| Artifact Category | Status | Size (Approx.) | Consumers & Notes |
| --- | --- | ---: | --- |
| All MJCF scenes, body profiles (`track-a-v1`, `body-v1`, `directional-v1`), `toe-v1` shoe meshes, layouts (`asymmetric_high_step`, `c_release_high_step`, `c_connected_high_step` at 45/40 mm) | **Reconstructible from repo** | — | Built deterministically by `src/boulder_v1/`. |
| Calibrated Variant C high-step hover seed & preload torques (`c_landing_seed.py`) | **Reconstructible from repo** | — | Embedded float64 literals; zero external files required when `include_native_trace=False`. |
| All C core zero-update witnesses (`connected-dev-final`, `release-dev`, `diagnostic-handoff`, `scratch-touchdown`, `alternate-40-inspect`, `paired-no-update`, `reverse-v1/v2`, `native-tread-v2`) | **Reconstructible from repo** | — | Reproducible via Section 6.2 commands (GPU needed for Warp probes, CPU for `native-tread-v2`). |
| Seeded initial policies (`init_learner`) & `frozen_identity_v1` stats contract | **Reconstructible from repo** | — | Deterministic from integer seed and `PPOConfig`. |
| All 54 C-core CPU unit tests | **Reconstructible from repo** | — | Run standalone on CPU with `JAX_PLATFORMS=cpu`. |
| **Loaded Release Pilot Archive** (`<workspace>/boulder_prototype-c-release/outputs/c-release-user/loaded/` + `outputs/c-release-verification/`) | **Requires separate distribution** | ~50 MB | Required **only** for `scripts/run_c_connected_queue.py --route replicate --archive-dir <PATH>`, `scripts/audit_c_release_attribution.py --archive-dir <PATH>`, and `scripts/replay_c_release_420.py --archive-run <PATH>`. |
| **Local C-Core Verification & Attribution Snapshot** (`<workspace>/boulder_prototype-c-core/outputs/c-core-verification/` excl. `jax-cache/`, plus `outputs/c-release-attribution/matched-v2/`) | **Optional separate distribution** | ~6 MB (147 MB w/ JAX cache) | Only needed for byte-exact comparison with original GTX 1660 JSONs without rerunning GPU probes (never distribute `jax-cache/`). |
| **Historical v1 Connected Archive & Audit** (`<workspace>/boulder_prototype-c-connected/outputs/`: `architecture-audit-34bb087/`, `c-connected-verification/` + MP4s, `c-connected-readiness/`, `c-release-case420/matched-v3/`) | **Requires separate distribution** | ~334 MB | Read-only historical reference for pre-remediation v1 reports, videos, and `AUDIT.md`. |
| **Native Hover Trace Archive** (`<workspace>/boulder_prototype-progressive-curriculum/outputs/c-first-v1/landing-native/` & `large-motion-c-step-final/`) | **Requires separate distribution** | ~8 MB | Only needed if calling `prepare_c_landing(..., include_native_trace=True, artifact_dir=<PATH>)` or `probe_c_landing.py --archive <PATH>`. |
| **Legacy Track A / Stage 5–6 / Macro 1–2 Archives** (`outputs/macro2-research-mode-v2/`, `outputs/track-a-local-v1/`, `outputs/macro2-natural-rest-v1/`, `ascent-stage5.3-final`, Stage 6 / Macro 1 outputs) | **Requires separate distribution** | Multi-GB | Only needed to rebuild legacy Reach20/NN32 `pack_track_a.py` tarballs or re-audit closed historical milestones; not needed for Variant C core work. |
