# Bouldering Adaptive Control — C Core Contracts (`feat/c-core-contracts`)

Physics-grounded 3D humanoid bouldering research platform built on MuJoCo (Native CPU) and
MJX-Warp / JAX (NVIDIA GPU). Branch `feat/c-core-contracts` consolidates the Variant C
(`directional-v1`, `toe-v1`) live-state, contact-acceptance v2, policy/checkpoint identity,
and schema-2 evidence-gating contracts.

For complete interface specifications, Git lineage, artifact SHA-256 inventories, and archive
distribution tables, see the **[C Core Team Handoff Reference](docs/c-core-handoff.md)**,
the **[C Core Remediation Report](docs/verification/c-core-contracts.md)**, and the
**[C Connected Queue Protocol](docs/c-connected-queue.md)**.

---

## Project Objectives

- Develop physically honest 3D free-root climbing control without collision filtering, forced
  contacts, adhesion, reaction injection, or relaxed slip/registration guards.
- Consolidate strict Variant C execution boundaries (`c_tread_acceptance_v2`, same-owner live
  handoff via `LiveEndpoint`/`LiveSkill`, `frozen_identity_v1` normalization, dual-pinned
  checkpoints, and schema-2 readiness receipts) before authorizing new reinforcement-learning
  campaigns.
- Keep **controller-assisted physical witnesses** strictly separated from **demonstrated RL
  achievements**:

| Category | Demonstrated Status |
| --- | --- |
| **Controller-assisted physical witnesses** (`action = 0` / analytic feedback, 0 RL updates) | C core `improved_release` passes `2/2` dev (`1.230 / 1.204 s`, hold `0/2`). Legacy v1 connected transfer passed `24/24` train & dev on a shifted `(-2, -7) mm` disk, but fails canonical v2 registration (`6.593 mm > 3 mm`). Probe-only `--diagnostic-aim` passes v2 forward transfer `2/2` (`0.140–0.148 mm` error, `1.0 s` dwell), while same-owner RF return fails `0/2` in unload. Legacy 25-motor Native baseline completes a deterministic 4-move ascent (`~89 mm` rise). |
| **Demonstrated RL / imitation results** | **Zero PPO training or BC has run on `unified_c_core_connected_v1`.** Earlier v1 connected ran only a `1,024`-decision smoke (not a learning gain). Historical `32,768`-decision loaded release (`13a9c5c`) gave `0` deterministic gain (`12/24 -> 12/24`) and a `12/72 -> 19/72` Gaussian delta that frozen 2x2 attribution showed required joint actor weights + running observation-variance scaling. Earlier Milestone 2 discrete BC (`36/36`) saw zero PPO gain over BC. **No learned climbing policy or learned Variant C transfer exists today.** |

---

## Actual Architecture

```text
Plant & Physics Owner (Variant C: 70 kg, 1.738 m free root + 27 bounded hinges, toe-v1 meshes)
  ├─ GPU batched owner: src/boulder_v1/unified_gpu.py       (WarpContactEnv, State, 3-epoch Step)
  └─ CPU Native oracle: src/boulder_v1/unified_native.py    (NativeContactEnv)
         │
         ▼
Shared Contact Acceptance (c_tread_acceptance_v2)
  ├─ Predicates:       src/boulder_v1/c_contact_acceptance.py (TreadKinematics, touchdown, registered)
  └─ Native adapter:   src/boulder_v1/c_native_tread.py       (measure_tread_kinematics)
         │
         ▼
Specialist Task & Live-Skill Layer
  ├─ Carriers:         src/boulder_v1/c_core_connected_env.py (CCoreConnectedEnv, 196 obs / 40 act)
  │                    src/boulder_v1/c_core_landing_env.py   (CCoreLandingEnv v2 reverse probe)
  │                    src/boulder_v1/c_connected_env.py, c_release_env.py, c_transfer_env.py (preserved v1)
  └─ Live boundary:    src/boulder_v1/c_live_skill.py         (LiveEndpoint, refresh_live_endpoint, LiveSkill)
         │
         ▼
Policy, Learner & Readiness Gate
  ├─ Learner & pins:   src/boulder_v1/gpu_learning.py         (JAX/Optax KL-gated PPO, frozen_identity_v1,
  │                                                            normalized_policy_sha256, dual checkpoint pins)
  ├─ CLI & workers:    scripts/train_track_a.py, scripts/unified_learning_worker.py
  └─ Evidence gate:    scripts/c_connected_evidence.py, scripts/seal_c_connected_readiness.py,
                       scripts/run_c_connected_queue.py
```

- **Backend & ABI isolation**: Variant C (`directional-v1`, 27 hinges) is **not** interchangeable
  with the legacy 25-motor Native Track B / Macro 1 / Stage 6 `MotorEnv` / `BoulderEnv` stack.
  Even within Variant C, equal vector width does not imply ABI compatibility (e.g., `core_connected`
  `196`-obs/`40`-action with `frozen_identity_v1` cannot load `connected` v1 `running_v1` or
  `goal_control` `206`-obs/`40`-action checkpoints).
- Detailed interface contracts (all struct fields, 3-epoch pre-impact contact velocity math,
  5-phase state machine, failure codes `1/2/3/4/5/7`, 40-channel action map, and checkpoint
  identity semantics) are documented in [docs/c-core-handoff.md](docs/c-core-handoff.md#3-core-c-interfaces).

---

## Quick Start & Reproducible Environment Setup

Target platform: **Linux `x86_64`** (Ubuntu 24.04 / `manylinux_2_39`) and **CPython 3.12**.
Setup is completely standalone from a single Git clone and requires **no** sibling worktrees or
external archives.

### 1. Provision a Local Virtual Environment

```bash
# Recommended — NVIDIA GPU (CUDA 12.9 wheels: MuJoCo/MJX/Warp 3.14.0, warp-lang 1.17.0, JAX 0.8.2, Optax 0.2.8):
bash deploy/setup_dev_env.sh cuda12

# Alternative — NVIDIA GPU with R580+ driver (>= 580.95.05, CUDA 13.0 JAX wheels):
bash deploy/setup_dev_env.sh cuda13

# CPU-only — Native MuJoCo, JAX CPU, live-skill/policy/queue unit tests (no CUDA wheels):
bash deploy/setup_dev_env.sh cpu
```

> **Important packaging rule:** Do **not** run `pip install -e .` in this checkout. Setuptools
> creates `src/boulder_prototype_v1.egg-info/`, which modifies `c_connected_evidence.project_sources()`.
> `deploy/setup_dev_env.sh` registers `src/` and the repo root via a `.pth` file inside `.venv`
> without touching `src/`. Also keep root `pyproject.toml` and `requirements*.lock` unmodified
> because historical Macro 2 configs pin their exact SHA-256 digests.

### 2. Required Runtime Environment Variables & Hardware Limits

```bash
PY=.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

- **NVIDIA GPU requirements**: Compute Capability **SM >= 7.5** (Turing or newer); host driver
  `>= 575.57.08` recommended for `cuda12` (`>= 580.95.05` for `cuda13`). **Unset `LD_LIBRARY_PATH`**
  so pip-provided CUDA/cuDNN wheels are used cleanly.
- **`JAX_DEFAULT_MATMUL_PRECISION=highest` is mandatory**: Default TF32 matmul on `SM >= 8.0` GPUs
  produces `~4e-4` rotation errors that fail the `8e-6` `ORIENTATION_TOLERANCE` guard.
- **GPU preflight check** (replace `<GPU-UUID>` from `nvidia-smi -L`):
  ```bash
  unset LD_LIBRARY_PATH JAX_SKIP_CUDA_CONSTRAINTS_CHECK CUDA_FORCE_PTX_JIT
  "$PY" -I -B deploy/track_a/preflight.py cuda12 --gpu <GPU-UUID> --run-root outputs
  ```
- **CPU-only limitations**: `WarpContactEnv` requires `jax.default_backend() == "gpu"`. On CPU-only
  machines, Native MuJoCo probes, `c_tread_acceptance_v2` / `c_native_tread`, queue static preflight,
  schema-2 sealing, OSMesa rendering (`libosmesa6`), and all C-core CPU unit tests run normally,
  while MJX-Warp probes (`probe_c_core_contract.py`, `probe_c_reverse_loading.py`,
  `benchmark_c_diverse.py`, `train_track_a.py` GPU workers) require an NVIDIA CUDA GPU.

---

## Minimal Verified Demo

All demos below run directly from a clean clone with zero sibling worktrees or external artifacts.

### CPU Native Demo 1 — Variant C 4-Contact Qualification (~2 s, no GPU needed)

```bash
PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B scripts/qualify_unified_contact.py \
  --backend native --variant directional-v1 --layout compact_anchor --task rest --settle 1.0
```
Expected result: exits `0`, prints JSON with `"qualified": true`, `"best_continuous_s": 0.5`,
`"outside_contact_intervals": 0`, `"invalid_intervals": 0`, and model SHA-256
`84e23ec05b479898fd8f5cf5473fd19c4e1329ce3f256a07fbc2878a0f9f074c`.

### CPU Native Demo 2 — Native `c_tread_acceptance_v2` Landing Probe (~15 s, no GPU needed)

```bash
PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B scripts/probe_c_landing.py --corrected-tread --out outputs/demo-native-tread-v2
```
Expected result: exits `0`, writes `outputs/demo-native-tread-v2/report.json` (`calibration_hover_qualified`
followed by descent stop at `5.656 s` on `resting_wall_geom/left_foot_geom` — archive diagnosis is
skipped gracefully when historical archives are absent).

### GPU MJX-Warp Demo — C Core Improved-Release Witness (requires NVIDIA GPU, SM >= 7.5)

```bash
JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B scripts/probe_c_core_contract.py \
  --family improved_release --hold --output outputs/demo-release-dev.json
```
Expected result: exits `0`, verifies `2/2` positive release, `0/2` matched hold, mixed live/frozen
selective reset preservation, and repeated `refresh_live_endpoint` invariance.

> *Legacy demo note:* Historical v1.6 `scripts/run_demo.py` and `scripts/view_scene.py --headless --mode stance`
> intentionally exit `1` (`INITIALIZATION_FAILURE`) under strict physical capture gates; use the
> Variant C commands above instead.

---

## Test Commands

Run the targeted C-core contract, policy/checkpoint, live-skill boundary, Native tread, queue, and
benchmark test suites on CPU (`JAX_PLATFORMS=cpu`, no GPU or sibling worktrees required; include
`$PWD/tests` on `PYTHONPATH` because some tests import shared helpers directly from `tests/`):

```bash
PYTHONPATH="$PWD/src:$PWD/tests:$PWD" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu \
  .venv/bin/python -B -m unittest \
  tests/test_c_core_policy.py \
  tests/test_c_live_skill.py \
  tests/test_c_native_tread.py \
  tests/test_c_connected_queue.py \
  tests/test_c_transfer_queue.py \
  tests/test_benchmark_c_diverse.py -v
```

Expected: **54 tests** pass (`OK`, with `test_real_stop_signal_only_after_worker_progress` skipped
where Linux `pidfd` signaling is unavailable or sandboxed). Note that full `unittest discover -s tests`
includes legacy Stage 5/6 and Macro 1/2 archive-verification tests that expect closed historical
`outputs/` directories; do not treat missing historical archives as C-core failures.

---

## Training and Evaluation Entry Points

- **Zero-update C core contract probes (GPU Warp)**:
  - `scripts/probe_c_core_contract.py` — default unchanged-aim connected witness; `--family improved_release --hold` for release controls; `--diagnostic-aim --return-attempt --inspect` (with `JAX_PLATFORMS=cuda,cpu`) for diagnostic forward + live return handoff; `--scratch-touchdown` for zero-force/50 mm/s touchdown rejection.
  - `scripts/probe_c_reverse_loading.py --bank development [--corrected-tread]` — reverse Toe-v1 landing v1 vs v2.
  - `scripts/benchmark_c_diverse.py --env connected-pair --worlds 16 --horizon 8 --repeats 3 --no-feedback --gpu <GPU-UUID> --output <PATH>` — paired v1 vs core no-update rollout timing.
- **User-operated Track A CLI (GPU Warp)**:
  - `.venv/bin/python -B scripts/train_track_a.py presets` — lists all registered presets including `unified_c_core_connected_v1`.
  - `.venv/bin/python -B scripts/train_track_a.py eval --preset unified_c_core_connected_v1 --initial-policy ...` — frozen zero-update evaluation (requires **both** `--checkpoint-manifest-sha256` and `--checkpoint-state-sha256` when evaluating a saved core checkpoint).
- **Evidence sealer & gated queue (training remains parked/blocked)**:
  - `scripts/seal_c_connected_readiness.py` — seals reviewed train + development `c_connected_probe_v2` reports and a `c_connected_handoff_v1` manifest into an exclusive schema-2 receipt.
  - `scripts/run_c_connected_queue.py --route <route> --seed <seed> --queue-root <dir>` — static preflight by default (creates no outputs); `--readiness-only` runs zero-update feedback/baseline; `--run` is gated on valid schema-2 receipts (or `--archive-dir` for optional historical `--route replicate`). Do not bypass the queue with direct training invocations.

---

## Current Limitations, C Core Findings & Artifact Availability

1. **Connected-transfer registration failure (unchanged controller)**: `CCoreConnectedEnv` restores
   canonical geometric tread-center registration (`<= 3 mm`, `<= 2°`). The unchanged v1 controller
   retains its historical `(-2, -7) mm` shifted aim, completing `8.3 s` cleanly (`~99.90 N` load,
   `8.17 mm/s` touch, `9.57 mm/s` slip) but settling at **`6.593 mm` lateral error** (`0/2` pass,
   `0.0 s` dwell).
2. **Diagnostic forward success, failed return**: Moving only the probe's commanded aim
   (`--diagnostic-aim`) yields **`2/2` v2 forward passes** (`0.140–0.148 mm` error, `1.0 s` dwell)
   and preserves integration/motor history bitwise across `bind_return`, but **both same-owner RF
   returns fail (`0/2`, code 1) in Phase 0 unload** (`~11.216 / 11.224 s`). In lane 1, retained
   left foot (`geom_left_foot` / `left_toe_shoe_geom`, `~171.154 N`) slips at **`10.0012766 mm/s`**,
   breaching the `10.000 mm/s` `MAX_SLIP_SPEED` guard.
3. **Parked & blocked training routes**:
   - `mixed-connected` (`524,288` decisions): **unconditionally blocked in code** across preflight,
     sealing, and execution.
   - `connected-pilot` (`32,768` decisions) & `improved-release` (`98,304` decisions): **parked** —
     no reviewed schema-2 train+dev receipts exist; a separately reviewed controller revision fixing
     canonical targeting and retained-LF return slip must precede any connected training.
4. **Scope & parity limits**: Connected fixtures cover one RF hold pair (not multi-limb/diverse-goal
   climbing). Native and Warp share `c_tread_acceptance_v2` predicates, not bitwise trajectory parity.
5. **Reconstructible vs external artifacts**: All MJCF models, Toe-v1 meshes, `c_landing_seed.py`
   calibration arrays, CPU unit tests, and zero-update C-core witnesses can be reconstructed directly
   from this repository. Only optional historical archive audits (`--route replicate`,
   `audit_c_release_attribution.py`, `replay_c_release_420.py`, legacy `pack_track_a.py build`, and
   closed Stage 5–6 / Macro 1–2 archives) require separate out-of-band distribution of git-ignored
   `outputs/` archives (full inventory and hashes in [docs/c-core-handoff.md](docs/c-core-handoff.md#7-artifact-distribution-matrix-reconstructible-vs-external-distribution)).

---

## Historical Research Chronicle (Archived Milestones)

The sections below are preserved verbatim as the chronological archive of earlier Prototype v1,
Validated Foundation (Stages 0–5.3), Stage 6, Milestone 2, Macro 1, and Macro 2 milestones. They
do not override the C core contracts or authorization gates above.

### Bouldering Adaptive Control — Prototype v1 (Archival Header)

`Prototype v0`의 2D route proof-of-concept 다음 단계로, 승인된 프로젝트 설계의 **M0 Physics Foundation** 일부를 코드 형태로 만든 프로토타입입니다.

## Macro 2 Status

### Track A High-Throughput Rollout

The [rollout optimization report](docs/verification/track-a-high-throughput-rollout.md) measures a 13.7x matched warm speedup at 12 worlds and up to 377.8 warm PPO transitions/s at 512 worlds on the GTX 1660, with unchanged physics and highest matmul precision. No 5090 re-run or cloud rental occurred. See the [runbook](deploy/track_a/README.md).

### Track A Cloud Readiness

The [cloud readiness report](docs/verification/track-a-cloud-readiness.md) and
[deployment runbook](deploy/track_a/README.md) describe the pinned, relocatable
Track A package. CUDA 12 install and real packed Reach20 PPO passed locally.
Blackwell hardware validation is pending; no instance was rented. Short Native
support passed on two procedural layouts and toe-on was physically qualified.
Diverse transfer and inside/outside edging remain unqualified. Reverse-state
and categorical-grip PPO have bounded local pilots, not learning-curve wins.

### Track A Lightweight Runner

The [local research campaign](docs/verification/track-a-lightweight-learning-results.md)
replaced the active custom Supervisor path with a lightweight runner and verified
real GPU checkpoint recovery. Frozen NN32 release reached **29/30 GPU vs 10/30
matched random**, and **9/9 corrected Native Gaussian**. Teacher-free PPO produced
complete Reach20 transfers, including **5/18 on a new destination vs 0/18 matched
random**. Native learned transfer remains **0/6**; movement is not integration-ready.
Historical stopped campaigns were not reopened.

### Track A Learned Transfer

The [fresh Track A campaign report](docs/verification/track-a-transfer-results.md)
records NN32 mean release **0/6**, independent positive release **6/6 GPU and 3/3
Native**, and state-independent randomized intent **3/6** on matched states. The
first Gaussian-seed evaluation encountered a genuine mandatory ownership-monitoring
hard stop before publishing results. Learned stochastic causality, corrected-encoder
Native actor portability, and Reach20 training remain incomplete, not qualified.

The independent account is permanently halted after **5490.361621571705 charged
seconds**, including a conservative 3600-second terminal charge. All historical
evidence and 701 new-account files are hash-pinned; no old account reopened and no
expensive execution followed the halt. Offline fixes and 186 CPU/fake tests do not
authorize resumption or establish learned hand transfer, held-out layouts or videos.

### Task-Driven Support Redesign

The [task-driven support result](docs/verification/macro2-task-driven-support-results.md)
replaces universal foot release with explicit rest, hand-movement and foot-movement
contact requirements and real destinations. A more extended, narrower-foot support
candidate is separate from the preserved compact resting benchmark.

Two eight-hold candidate banks passed static admission with three starts each,
using 35 geometric/static optimizer calls. **No new PPO or GPU physics ran.** The
first Native qualification attempt triggered an integrity stop because the adapter
incorrectly applied a live-output guard to a sealed parent's legitimate supervisor
receipt. The adapter is fixed offline, but the account remains halted after 87.78
charged seconds. Camera export is implemented but was not rendered/pixel-verified.
Dynamic support/edging, learning, generalization and conformance remain unverified;
historical evidence, sticky stops and frozen Macro 1 are unchanged.

### Goal-Conditioned Stage 2 Campaign

The [goal-conditioned campaign report](docs/verification/macro2-goal-conditioned-campaign.md)
records 2,199,552 finalized teacher-free PPO interactions, 4290 accepted/6 rejected
optimizer attempts, and zero BC. A canonical-LF 718-feature policy achieves
approximately 71-86% actual force relief on both feet, but **never qualifies learned
foot release or three-point support**. Later checkpoints and a progress-reward
ablation regress. Broader controls fail physical admission; no learned unseen-layout
generalization is claimed.

Independent GPU controls qualify bilateral release and supported rest. Actual
Native closed-loop inference executes 27 policy calls but fails hinge-speed safety.
Matched LF/RF front/side videos are linked in the report; these recorded GPU states
are not Native conformance or a naturalness win.

The account is **HALTED after launcher interruption triggered its watchdog** at
16 h 26 min 56.28 s charged. The interrupted mixed-goal run has retained checkpoints
and logs but no finalized resource/result receipt. Those observations are not added
to finalized totals or promoted to a qualified policy. No further expensive work
followed the stop. Historical accounts and frozen Macro 1 remain preserved;
Stage 3, paid cloud execution, push and merge did not start.

### Task-Conditioned Movement Amendment

The [movement-preparation amendment](docs/verification/macro2-task-conditioned-movement.md)
replaces universal supportward-pelvis and fixed arm-effort preferences for new
tasks with intended-contact/preparation geometry and phase-aware success/quality.
The task exposes bounded full-motor coordination or explicit signed primitives,
without prescribing named techniques. Historical direction scores are not universal
naturalness judgments. The amendment began offline; the separate campaign above
subsequently qualified specific 718-feature controls, not every scenario or a
learned release policy. Neither historical stopped account reopened.

### Long-Running Stage 2

The [fresh long Stage 2 campaign](docs/verification/macro2-stage2-long-campaign.md)
completed three resumable long PPO jobs and automatic continuation: 1,048,576
teacher-free interactions, 2041 accepted/7 rejected optimizer proposals, zero BC.
An independent GPU controller achieves genuine bilateral release in 6/6 cases,
with about 5.4 s contact-free support. **This is not learned three-point support.**

The strongest force-only policy scores 5/6 left and 6/6 right, but its left body
movement misses the historical supportward objective and arm effort rises. No
next-contact goal was recorded, so contextual preparation utility is unassessed.
The later stricter model remains one-sided; no diverse-layout policy is qualified.
The account is **HALTED**
after an unversioned quota-code change invalidated admission checks against old
reservations. It charged 6 h 16 min 32.41 s, not the full 24-hour maximum. Historical
bytes are intact. Offline quota versioning does not authorize resumption.

Complete observation reflection and learned-right-policy initialization are tested
but unexecuted. Native qualifications, unseen-layout policy tests and new videos
remain unmet. Macro1 is preserved; Stage3/HL did not start, and no cloud/push/merge ran.

### Stage 2 Weight Shifting

The [autonomous Stage 2 campaign](docs/verification/macro2-stage2-campaign.md)
implemented geometry-conditioned motor control and trained 52,224 scratch PPO
interactions with zero BC. The evaluated policy achieves actual partial right-foot
force redistribution in 5/6 episodes, versus 0/6 on the left. Arm/total effort rises;
no bilateral, efficiency, three-point-support or layout-generalization win is claimed.

The independent account is **HALTED after a supervisor SQLite locking/integrity
failure**, with 1 h 32 min 44.56 s charged and three Native episodes. Unused time
does not permit resumption. No video, unseen-layout policy test or Native closed-loop
policy rollout followed the halt. Offline fixes and tested inference/export code
are not fresh physical evidence. Historical accounts and frozen Macro1 are preserved.

The [multi-layout contract](docs/verification/macro2-stage2-multilayout-contract.md)
and [preregistration](docs/verification/macro2-stage2-preregistration.md) retain the
mandatory objectives; diverse-layout training and Stage 3 readiness remain unmet.

### Natural Rest PPO

The [autonomous resting campaign](docs/verification/macro2-natural-rest-campaign.md)
qualified a symmetric 15-degree-tread benchmark and trained teacher-free PPO that
actively acquires supported rest on an untouched higher-pelvis test posture.
Normalized arm effort falls 37.9% and absolute arm RMS torque 22.1%, with contact
and stability preserved. Total/leg/waist effort and movement work increase and are
reported, not hidden. Matched front/side videos and all failed ablations remain.
The policy learns two posture coordinates with analytic motor coordination, not
all 25 motors independently. Asymmetric 25 sustains a reference but fails the full
diverse-start/force-parity gate; loaded edging remains unqualified.

The single six-hour account is closed after 2 h 51 min 36.82 s, with six Native starts,
no new hard violation, 3,158,016 mixed-period PPO transitions and zero BC. Weight
Shifting did not run under that closed account. The separate Stage 2 account above
has its own partial results and terminal halt; neither extends Natural Rest's
allowance. Historical evidence and Macro1 remain preserved.

### Resting Benchmark Redesign

The [geometry-based resting redesign](docs/verification/macro2-resting-layout-redesign.md)
shows why the old high-hand layout cannot retain both hand anchors at the new
0.804 m seated pelvis height. New symmetric and asymmetric four-hold layouts use
lower hands, 17-degree elbows, 82-86-degree knees and wall-mounted supports.
Front/side kinematic comparisons are provided, not new physical-success claims.
Forces, effort, sustained support, inside-edge loading and limb unloading remain
unmeasured on the new layouts. An explicit unapproved qualification proposal
precedes any further optimization, physics, GPU work or teacher-free training.
Historical layouts, ledgers and Macro 1 remain unchanged; no new PPO ran.

### Stage 1 Stances

The [stance-only curriculum](docs/verification/macro2-stance-stage1.md) completed
1,048,576 teacher-free PPO transitions from independently admitted postures across
two fixed contact configurations. Checkpoint 192 sustained all eight physical
holds and small motor-pulse recovery, but used 2.66-6.22 times zero-action arm
effort. Lower hand force and higher foot loading did not imply lower arm torque.
The final checkpoint regressed. **No comfortable-stance win or Step 2 readiness
is claimed.** Matched videos, curves, failures and independently validated pose
references are linked in the report; no imitation or transfer training ran.

The separate 90-minute account is voluntarily closed after 40 min 35.59 s,
with three Native checks, no new resource hard stop and preserved historical
evidence. No Step 2, cloud execution, push or merge was performed.

### Grounded Campaign V4

The [fresh grounded campaign](docs/verification/macro2-grounded-campaign-v4.md)
qualified the new action-driven Native teacher against exact-source zero action
and ported its measured-state support controller to MJX-Warp. Native achieved
1.261 mm target error; GPU control replay achieved 64/64 complete target transfers
around 1.25 mm, while zero action did not separate or reach the target.

The campaign completed 1,957,888 PPO interactions but qualified no learned policy
or new planning branch. A **per-job runtime hard stop** ended further expensive
execution at 1 h 27 m aggregate; no unused hours were used to bypass it. Failed
alternatives, rejected BC, checkpoints and missing final evaluation remain explicit.
The CPU-tested post-stop evaluation fixes were not GPU-revalidated. Both LL and
HL remain first-class, with the Native hybrid preserved as baseline/fallback.

### Earlier Grounded Recovery

The [grounded recovery](docs/verification/macro2-grounded-hierarchy-recovery.md)
anchors the next LL task to an actual Native-loaded target transfer, fixes the
below-destination transit waypoint and tilted support-reference geometry, and adds
action-driven support intent rather than timed unloading. Historical causal data
is exported as explicitly partial joint-head imitation, not RL or new-ABI success.

A versioned Native hybrid option library now connects live, history-preserving
Contact Graph execution to profile-conditioned Masked PPO, no-explicit-capability
and rule interfaces. HL development no longer waits for learned LL replacement.
The existing evidence is a chain, not qualified planning branches; changed
controllers, meaningful target control and GPU parity still require qualification.
At that stage, one consolidated compute proposal was recorded with **no execution
authorization**. That earlier recovery turn ran no physics integration, GPU
execution or real training; V4 above used a later explicit grant.

### Sustained Local Learning

The separate [local contact and PPO campaign](docs/verification/macro2-local-learning-v3.md)
ran 20,971,520 sustained RL transitions and 100 separate BC updates within
4 h 33 m 58.82 s of the new six-hour grant. Sampled peaks were 1.387 GiB total
device VRAM and 3.168 GiB process-tree RSS, with no new resource hard stop.
The account is closed; old halts and the Macro 1 baseline remain unchanged.

Clearance-only liftoff prefixes also pass under a nonlearning controller, so their
learned success is not a placement or naturalness claim. Localized hover, full
transfer/loading and frozen morphology adaptation remain unqualified. The new
500-feature actor ABI, physical contact diagnostics and learning curves are
documented with the negative controls. That campaign gated High-Level execution on
learned Low-Level qualification; the later grounded work above permits independent
qualified Native hybrid options.

### Earlier Foot Realism Gate

The focused [foot-contact and leg-support audit](docs/verification/macro2-foot-contact-realism.md)
classifies edging as **B: partially representable, not robustly supported**.
Whole-leg yaw exists and the BASE endpoint carries 90.65% BW vertically through
the feet, but saved motion stays within about +/-2.5 degrees shoe yaw and does
not establish deliberate inside/outside edging or lower arm strain. Evaluation
features and bounded CPU diagnostics were added without changing contact physics,
controllers or rewards in that earlier audit. Its gate did not itself authorize
training; the later campaign used a separate explicit grant and did not reopen any
closed GPU account or establish robust edging.

### GPU Infrastructure Update

The follow-on [GPU RL validation assessment](docs/verification/macro2-gpu-validation-v2.md)
independently verified and corrected the supervisor races, exercised current
analytic-collision PPO through 256 worlds, and fixed capture-facing and terminal
grip-release mismatches. The separate 30-minute account is now **HALTED after a
confirmed CUDA allocator OOM at 512 worlds**; no GPU dispatch followed it. A
resource stop was appended without rewriting the failed job or old accounts.
Offline memory mitigations are not GPU-validated. No paid execution is authorized.
The [integrated Low-Level/High-Level plan](docs/superpowers/plans/2026-11-05-macro2-hierarchical-training-campaign.md)
and [Vast lifecycle tooling](deploy/gpu/README.md) distinguish verified public
prices, unknown billable charges, implemented code and unverified remote behavior.

The following describes the earlier infrastructure cycle, not permission to
resume either halted GPU account:

The separately authorized GPU infrastructure work now has a device-resident
MJX-Warp climbing environment, JAX/Optax PPO, explicit High-Level contact/skill
contracts, hash-locked deployment and grant-gated training/checkpoint tooling.
Full-loop tests reached 1024 environments on the local GTX 1660. This is not a
qualified learned climb, large-scale training result, or completed Macro 2.

**The new local GPU account is also HALTED:** a final worker completed but its
watchdog reported an unexpected helper-process count. No halt was cleared or
refunded and no subsequent GPU dispatch ran. See the
[implementation, measured results and remaining gates](docs/verification/macro2-gpu-v1.md),
[deployment guide](deploy/gpu/README.md), and
[single consolidated resource proposal](docs/superpowers/plans/2026-11-04-macro2-gpu-training-resource-proposal.md).
Paid/cloud execution remains unauthorized. Native CPU MuJoCo remains the oracle.

The independent earlier export-only grant produced three
[matched literal-state videos](outputs/macro2-video-export-v1/closeout.md).
Neither this export nor the GPU authorization reopened the stopped accounts below.

### Preserved Native Follow-Up

**The approved follow-up is HALTED at the application-worker/descendant ceiling;
Macro 2 is incomplete.** No owned worker remains live. Unused time or slots do
not authorize more native work, training or rendering after this stop. The
[follow-up report](docs/verification/macro2-followup-v1.md) and
[read-only closeout audit](outputs/macro2-followup-v1-closeout-v1.json) distinguish
confirmed work from retained upper charges and preserve the halted ledger.

| Native evidence | Actual capability | Limits |
| --- | --- | --- |
| Frozen Macro 1 reference impedance | Fresh BASE four-transfer ascent at 2 ms and 1 ms | Preserved functional baseline, not the failed experimental QP |
| New nonlearning motor-owner hybrid | BASE four-transfer success at both clocks | Different motor handoff/reference history |
| Lower capacity | Full 2 ms climb with strength 0.9 / grip capacity 0.85 | Known training case, not learned/blind adaptation |
| +5% arm and leg lengths | Full no-reset climb at 2 ms and 1 ms in the same fixed world | Configuration/version-specific hybrid witnesses, not one uniformly qualified agent |
| Learned BC / BC+PPO | Genuine fitting and on-policy updates; all completed frozen validations negative | No qualified learned whole-route policy or RL superiority |

Matched BASE hybrid runs are approximately 2% shorter but use slightly more work
and have WORSE raw jerk than frozen impedance. The older baseline lacks matched
50 ms filtered-jerk data, so no filtered improvement is claimed. Naturalness,
broad held-out generalization and the whole Macro 2 target remain unachieved.
The attempted uniform hybrid configuration also failed BASE; successes from
different producers/configurations are not merged into a single qualification.

The follow-up books 34 starts across 34 jobs, 24,533.586 seconds of charged active
runtime, and 60,824 optimizer charges. Only 48,024 updates are sealed confirmed
actuals (48,000 BC + 24 PPO); 12,800 remain conservative upper charges. Both
unsealed jobs and the worker-cap halt remain intact. No paid compute, GPU physics,
learner GPU or follow-up video export occurred. Saved full-climb trajectories
and source identities remain available; no exports ran under that stopped account.

## Earlier Cycle

**The active-runtime cycle is closed at 12/12 native starts; Macro 2 is incomplete.**
This isolated branch preserves the frozen `b20be17` four-transfer reference-
impedance controller. A fresh BASE 2 ms run reproduces its 88.959 mm pelvis rise.
The new 50 Hz motor owner passes stationary HOLD at 2 ms and 1 ms. Its nonlearning
hybrid LF skill succeeds at 2 ms for BASE and the known +5% limb-length regression,
with the same world holds and actual contact/loading/readiness gates.

Real CPU training executes 24,000 BC and 14 PPO optimizer calls, but the tested
BC and BC-initialized PPO policies both fail native contact guards. There is no
qualified learned transfer, learned whole-route climb, demonstrated learning
advantage, blind morphology generalization or certified naturalness improvement.
The strongest whole-route controller remains the frozen nonlearning baseline.

The [closeout and chronological evidence](docs/verification/macro2-active-runtime-v2.md)
record 28 closed jobs, 68,557 native/fatigue intervals and **1,754.482 s of active
runtime**, excluding idle calendar time. The twelve-start ceiling ends heavy
execution despite unused runtime; post-cap native, training and render admissions
are rejected. No paid compute, GPU learning or GPU physics migration occurred.
The [machine-readable audit](outputs/macro2-active-v2-closeout-v2.json) checks
historical integrity, producer snapshots, recording hashes, resource totals and
denied admissions without stepping physics or evaluating actors.

Existing literal-state 1x clips: [fresh full baseline](outputs/macro2-active-v2/94599915e803499c869dacf1c60d4e34/rear.mp4),
[successful BASE LF hybrid](outputs/macro2-active-v2/bbf43612e0244aa6bfc5530fe59bfc7a/rear.mp4),
and [FAILED PPO prefix](outputs/macro2-active-v2/19eb0ad524f24d2a970f0ce6c21ab493/side.mp4).
These local ignored artifacts must be present; a video export is not a new
physical qualification. The +5% result has a saved trajectory, not a new clip.

## Macro 2 History

The earlier calendar-accounted cycle stopped before any supervised worker was
launched; its zero-run result and expired authority remain unchanged in the
[historical resource-stop report](docs/verification/macro2-integrated-development-stop.md).
The separate grant at `998ba88` authorized the active-runtime cycle above, not a
refund or reinterpretation of that earlier account. The following preparation
documents describe the original larger proposal, not achieved evaluation coverage:

- [Architecture, experiment design and complete resource proposal](docs/superpowers/plans/2026-10-30-macro2-adaptive-natural-climbing.md).
- [Proposed resource ceilings, not authorization](configs/macro2_resource_proposal.json).
- [Preregistered profiles, worlds, comparisons and evaluation allocation](configs/macro2_experiment_protocol.json).
- [Frozen baseline artifact pins](configs/macro2_baseline.json).

Further heavy experiments require new explicit authority; changing campaign,
branch or output directory cannot restore the spent native slots. The older
foundation/version sections below are archival and do not override the current
qualification scope or grant permission to run their native commands.
The [consolidated follow-up resource proposal](docs/superpowers/plans/2026-11-02-macro2-followup-resource-proposal.md)
has a separate explicit approval receipt for one CPU-first whole-route cycle;
the proposal's original unapproved status is retained as historical text. It
does not reopen either old account.

## Validated Foundation

The current physical foundation validates model integrity, unilateral frictional
foot support, bounded hand point grasps, and deterministic static torque control.
Controller gains are physical `Nm/rad` and `Nm*s/rad`; motor strength changes torque
ceilings, not impedance. Physical readiness requires a sustained contact/motion
window, not the historical instantaneous thresholds below.

- Stage 1 model evidence: `docs/verification/validated-foundation-stage1.md`.
- Stage 2 contact evidence: `docs/verification/validated-foundation-stage2.md`.
- Stage 3 static-control evidence: `docs/verification/validated-foundation-stage3.md`.
- Stage 4 single-hand transition evidence: `docs/verification/validated-foundation-stage4.md`.
- Stage 5 transfer-family evidence: `docs/verification/validated-foundation-stage5.md`.

Stage 4 adds one measured release/reach/strict-capture/new-readiness transition
at both 2 ms and 1 ms. It preserves all Stage 1-3 physical/controller bounds and
does not certify the old synthetic multi-move route or generalized route planning.
Same-run transition evidence is available with
`MUJOCO_GL=egl python scripts/validate_transition.py --suite all --render --summary`.

Stage 5 extends that explicit contract to both hands, a native-contact foot
transfer, and a no-reset two-hand sequence. Endpoint-settled hand acquisition
reports margin inside the unchanged 1 mm gate; foot touchdown is not counted as
support until native compression/friction and persistence are verified.
Run `MUJOCO_GL=egl python scripts/validate_transfers.py --suite all --render --summary`.
These are bounded movement contracts, not generalized route planning or RL.

Stage 5 visual inspection is separate from numerical acceptance. The legacy
640x480 telemetry videos are not accepted as usable full-body visual evidence.
`MUJOCO_GL=egl python scripts/render_clean_transfers.py` renders the saved native
trajectories at 1920x1080 from three cameras with an off-body essentials panel.
See `docs/verification/validated-foundation-stage5-visual.md`: layout passes, but
the hand/sequence whole-body motion demonstration remains inadequate.

Stage 5.1 adds explicitly declared whole-body fixtures without changing physical
gains, grip/friction limits, strict capture or readiness gates. The native matrix
accepts eight positive and eight negative cases at 2 ms and 1 ms. Independent
inspection of all twelve native 1 ms decoded views, with representative 2 ms
comparisons, shows pre-release knee/hip extension and torso reorientation, a real
foot step, and cumulative no-reset sequence posture. The historical Stage 5
visual failure above is preserved; its deficiency is resolved only for these new
fixtures, not for generalized naturalism or pressure inferred from geometry.
Full regression passes (445 passed, one skipped), as do all Stage 1-5 preservation
checks and complete decoding of all 24 new MP4s. Stage 6 has not started.

See [Stage 5.1 evidence and limits](docs/verification/validated-foundation-stage5.1.md)
and [the native 16-case report](outputs/whole-body-stage5.1/report.json).
From the authorized worktree, after activating the canonical environment below:

```bash
MUJOCO_GL=egl python scripts/validate_whole_body.py --suite all --summary --output outputs/whole-body-stage5.1
MUJOCO_GL=egl python scripts/render_clean_transfers.py --fixture whole_body --input outputs/whole-body-stage5.1 --dt .002 --output outputs/whole-body-clean-2ms
MUJOCO_GL=egl python scripts/render_clean_transfers.py --fixture whole_body --input outputs/whole-body-stage5.1 --dt .001 --output outputs/whole-body-clean-1ms
```

Stage 5.2 completes a bounded fixed-scene morphology/target study: 44 accepted
records at 2 ms and 1 ms, with 30 physical successes, ten locally ROM-limited
searches, and four scoped geometric/path counterexamples. All 22 timestep pairs
agree; local search failure is not global physical impossibility. Full regression
passes with 488 passed and one skipped. Stage 6 has not started.
See [Stage 5.2 evidence, measured responses, and limits](docs/verification/validated-foundation-stage5.2.md)
and [the native 44-case report](outputs/morphology-envelope-stage5.2/report.json).

Stage 5.3 adds one native RH-up / LF-up / LH-up climbing chain, with exact
state/reference continuation and about 89 mm pelvis / 84 mm COM vertical gain.
Baseline and longer-limb profiles pass at 2 ms and 1 ms; the shorter profile
remains honestly unresolved under three fixed reference candidates. Clean
scene-only videos are verified at 1.0x native time. Full regression passes
(529 passed, one skipped), and Stage 1-5.2 preservation passes. RL has not started.
See [Stage 5.3 evidence, timing, videos and limits](docs/verification/validated-foundation-stage5.3.md).

### Interactive Stage 5.3 Playback

From the checkout, on a graphical desktop:

```bash
.venv/bin/python scripts/view_ascent.py
```

This passive MuJoCo viewer opens **paused on the recorded climbing source pose**,
not the legacy synthetic stance. It loads the certified native RH-up / LF-up /
LH-up sequence from `outputs/ascent-stage5.3-final`, checks evidence/code/model
hashes and exact move boundaries, and never steps physics or regenerates motion.
Mouse rotation, zoom and pan use MuJoCo's normal camera controls.

- `Space`: play/pause; `R` or `Home`: restart at the first climbing pose, paused.
- `1`, `2`, `3`: 0.5x, 1x, 2x playback; arrows or `,` / `.`: step backward/forward one native timestamp.
- `C`: toggle recorded contact markers. Blue connects follow saved hand equality activation; foot points and displayed loads are saved native observations.
- `--profile longer`: the +5% limb geometry; `--dt .001`: the authoritative 1 ms recording.
- `--autoplay`: start playing; `--check`: validate the saved recording without opening a window.

Playback copies literal saved pose/velocity/control/equality state into an
isolated display model/data pair and refreshes kinematics only. It does not
interpolate poses, simulate mouse perturbations, or recompute native forces.
At capture, the pre-activation sample remains exactly as recorded; activation
appears on the first saved post-capture sample (within one native interval).
Full integration vectors are checked at move boundaries; per-step warmstarts
are not recorded, so this display stream is not a dynamics-restart checkpoint.
Missing or mismatched evidence is an error, with no standing-pose fallback or
automatic recapture. The source recordings are offline/ignored artifacts and
must be present. A desktop display is required for the GUI; headless use is
limited to `--check`.

Run from the checkout with the project virtual environment:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
MUJOCO_GL=egl python scripts/validate_controller.py --render --summary
```

This validates static deterministic control, not generalized climbing movement or
complete climbing feasibility. The old physical route initializer is still rejected
by strict capture gates. Historical v1.6 claims below are archival, not current
physical certification; `idealized_debug` and archived test-controller fixtures are
explicitly NONPHYSICAL.

## 이번 버전 (v1.6: Generalized Multi-Limb Transition & Sequential Execution)이 검증하는 것

- `BoulderScene`을 simulation/planning 공통 scene 형식으로 사용
- **일반화된 다중 사지 전이 API (`TransitionRequest`, `TransitionResult`, `execute_transition`)**:
  - 특정 사지나 홀드에 종속되지 않는 범용 사지 전이 프리미티브 구현
  - 양손(`RIGHT_HAND`, `LEFT_HAND`) 및 양발(`LEFT_FOOT`, `RIGHT_FOOT`) 완전 지원
  - 명시적이고 세분화된 전이 상태 코드(`TransitionStatus`): `SUCCESS`, `INVALID_REQUEST`, `SOURCE_NOT_ATTACHED`, `INELIGIBLE_TARGET`, `SUPPORT_FAILURE`, `GRIP_FAILURE`, `REACH_FAILURE`, `ATTACH_FAILURE`, `UNSTABLE_FINAL_STATE`
- **양방향 대칭 손 전이 (Bilateral Hand Transitions)**:
  - 동일한 일반화 전이 엔진을 통해 오른손(RH: H4 -> H5, $\Delta p = 0.166\,\text{m}$) 및 왼손(LH: H3 -> H7, $\Delta p = 0.256\,\text{m}$) 실제 개별 홀드 전이 완수
  - 사지 엔드포인트 순간이동(Teleport) 없이 연속적이고 부드러운 전신 협응 궤적 생성
- **발 재배치 물리 기반 (Foot Reposition Foundation)**:
  - 왼발 발디딤 전이(LF: H1 -> H6, $\Delta p = 0.164\,\text{m}$, 0.10m 상방 스텝업) 구현
  - 기존 지지 해제, 나머지 3개 사지만으로 전신 중력 지지 유지, 연속적 이동 및 상단 스텝 사이트(`site_step_H6`) 물리적 안착
  - 생체역학적 발 방향 벡터(+Y 토우 방향) 및 기립 피치 바이어스를 통한 무릎 가동 범위 충돌 방지
- **시뮬레이션 리셋 없는 다중 전이 순차 실행 (`execute_transition_sequence`)**:
  - **시뮬레이션 상태 완전 보존**: 이전 전이에서 도출된 실제 물리 상태(`qpos`, `qvel`, 활성 구속조건, 실제 루트 위치)로부터 다음 전이를 즉시 연속 실행
  - 전이 간 `mj_resetData`, 루트 상태 덮어쓰기, 좌표 텔레포트 일체 배제
  - 3단계 연속 클라이밍 시퀀스 검증: Move 1 (RH H4->H5) $\to$ Move 2 (LF H1->H6) $\to$ Move 3 (LH H3->H7)
  - 단조 증가하는 물리 타임스탬프 및 연속적인 루트 고도($z \approx 1.21\,\text{m} \to 1.23\,\text{m} \to 1.23\,\text{m}$) 유지
- **상태 기반 실용적 안정화 판정 기준 (`check_stabilization_readiness`)**:
  - 임의의 고정 딜레이가 아닌 물리 상태 기반 판정: 루트 선속도($<0.60\,\text{m/s}$), 각속도($<3.50\,\text{rad/s}$), 관절 속도 노름, 최소 지지 수($\ge 3$), 루트 최저 높이($\ge 0.85\,\text{m}$) 종합 평가
  - 격렬한 흔들림/추락 상태와 다음 동작 수용 가능한 안정 상태를 확실히 판별
- **시퀀스 실패 전파 제어**:
  - 시퀀스 도중 한 전이가 실패할 경우 즉시 시뮬레이션을 중단하고 후속 전이 실행 배제, 실패 원인과 시점의 물리 상태를 명시적으로 반환
- **다양한 클라이머 신체 프로파일 검증**:
  - `base`, `compact_strong`, `long_reach_lower_grip` 3가지 프로파일 모두 3단계 전이 시퀀스 100% 성공
- **오프스크린 시퀀스 렌더링 및 2x2 비교 몽타주 (`sequence_montage.png`)**:
  - 375프레임 30fps 고해상도 시퀀스 비디오(`sequence_base.mp4`) 및 애니메이션 GIF(`sequence_base.gif`)
  - 실시간 HUD 오버레이: Move 회차, 이동 사지, 출발/도착 홀드, 현재 페이즈, 접촉 상태, 물리 시뮬레이션 시간, 루트 z 고도 표시

## 아직 하지 않는 것

- RL training (PPO, 정책 학습 등)
- 임의 경로에 대한 전역 모션 플래닝 (global pathfinding over arbitrary routes)
- DEADPOINT / DYNO
- 3D reconstruction
- 피로도(Fatigue) 모델링

따라서 이 버전은 **학습 결과나 완성된 climbing policy가 아니라**, 다중 사지 전이 프리미티브와 상태 리셋 없는 순차 실행 물리 엔진 기초를 검증하는 단계입니다.

## 실행 환경 (Canonical Environment: Ubuntu Linux 24.04)

### 가상환경 활성화 및 환경변수 설정
```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
```
*(Windows PowerShell 사용 시: `$env:PYTHONPATH="src;.venv\Lib\site-packages;."`)*

### 테스트 실행 (Headless / SSH 지원)
```bash
python -m unittest discover -s tests -v
```

### 데모 스크립트 실행
```bash
python scripts/run_demo.py
```

생성물:
- `outputs/scene.json`
- `outputs/model_long_reach_lower_grip.xml`
- `outputs/model_compact_strong.xml`
- `outputs/profile_binding.png`
- `outputs/grip_demo.json`

### 오프스크린 시각 검증 렌더러 (Headless / EGL)
SSH 원격 터미널 환경 또는 로컬 GUI 디스플레이가 없는 환경에서 MuJoCo EGL Offscreen Renderer API를 사용하여 정적 4점 스탠스 검증 이미지와 단일 사지 전이 비디오/키프레임을 생성할 수 있습니다:
```bash
# EGL 기반 헤드리스 렌더링 (NVIDIA GPU / Linux)
MUJOCO_GL=egl python scripts/render_demo.py --mode all

# 정적 4점 지지 스탠스 검증 이미지 생성
MUJOCO_GL=egl python scripts/render_demo.py --mode stance --profile compact_strong

# 단일 사지 리치 및 재부착 전이 비디오 생성
MUJOCO_GL=egl python scripts/render_demo.py --mode transition --profile base
```
*(Windows 환경에서는 `python scripts/render_demo.py --mode all` 실행)*

생성물 (`outputs/visual/`):
- `outputs/visual/stance_compact_strong.png` (1280x720 고해상도 정적 스탠스 검증 이미지)
- `outputs/visual/transition_base.mp4` (1280x720 @ 30fps 단일 사지 리치 및 재부착 전이 비디오)
- `outputs/visual/transition_base.gif` (30fps 애니메이션 GIF)
- `outputs/visual/transition_00_initial.png` (초기 4점 평형 스탠스)
- `outputs/visual/transition_01_release.png` (구속 해제 이벤트)
- `outputs/visual/transition_02_support.png` (3점 자유 루트 벽면 지지 유지)
- `outputs/visual/transition_03_reach.png` (탐색적 리치 궤적)
- `outputs/visual/transition_04_attach.png` (홀드 자격 판정 및 재부착)
- `outputs/visual/transition_05_stabilized.png` (안정화된 새 스탠스 안착)

### 3D 씬 뷰어 실행 (대화형 뷰어)
로컬 데스크톱 디스플레이 환경(X11/Wayland 또는 Windows)에서 대화형 GLFW 뷰어 실행 (주의: 대화형 로컬 렌더링 시에는 EGL 환경변수를 설정하지 않고 실행합니다):
```bash
# 단일 사지 리치 전이 모드 (결정론적 전이 시퀀스 시각화)
python scripts/view_scene.py --profile base --mode transition

# 정적 4점 지지 클라이밍 스탠스 모드 (양손 홀드 결합, 양발 디딤, 자유 루트 전신 중력 물리)
python scripts/view_scene.py --profile compact_strong --mode stance

# 헤드리스 무결성 검증 (SSH 환경용)
python scripts/view_scene.py --headless --mode stance
python scripts/view_scene.py --headless --mode transition
```

> **주의:** `--mode`는 MuJoCo GUI 창 안에서 변경하는 것이 아니라, **CLI 커맨드라인 옵션(`--mode transition`, `--mode stance`, `--mode pose`, `--mode free`)**으로 지정하여 실행합니다.

모드 설명:
- `--mode transition`: 단일 사지 해제, 3점 지지 유지, 탐색적 리치, 홀드 자격 판정 및 재부착, 안정화 스탠스 안착의 6단계 전이 과정을 시각화합니다.
- `--mode stance` (기본값): MuJoCo connect 구속을 통해 양손을 홀드(H3, H4)에 부착하고 양발을 홀드(H1, H2)에 지지한 상태에서, 임시 루트 지지 없이 순수 자유 루트와 중력 하에서 정적 벽면 지지 상태를 관찰합니다.
- `--mode pose`: 25개 관절 액추에이터 구동 및 엔드이펙터 사이트 시각적 디버깅을 위한 모드입니다. 자유 직립 밸런스 제어기가 아니므로, 시각 검사를 위해 임시 루트 지지가 적용됩니다.
- `--mode free` (또는 `passive`): 어떠한 루트 지지나 홀드 결합도 없는 실제 자유 루트 물리 모드입니다. 중력에 의해 바닥으로 낙하합니다.

기타 옵션:
- `--profile {base, compact_strong, long_reach_lower_grip}`
- `--headless` (GUI 창 없이 모델/물리/사이트/스탠스/전이 무결성 검증, SSH 환경용)
- `--duration SECONDS` (지정 시간 후 자동 종료)

## 설계상 다음 단계

Prototype v1.6:
1. Sequential hold-to-hold progression (multiple transitions along a route)
2. Feasibility evaluation & motion envelope analysis
3. Dynamic momentum transfer (deadpoint preparatory mechanics)

## Stage 6A Foundation

Stage 6A adds opt-in native-load per-hand fatigue and the profile-conditioned
Gymnasium `BoulderEnv`; earlier Stage 5 statements above remain historical.
The complete native bank passes two physical strategies at 2 ms and 1 ms, and
full discovery passes **578 tests, one skipped (579 total, 8697.856 s, exit 0)**.
Independent fatigue-disabled Stage 5.3 preservation passes all 14 native cases.
**Native acceptance is complete; `training_ready=False`.** No PPO training or
learned policy is included; WAIT is attached work, not detached rest.
See [Stage 6A contracts, evidence, costs and limits](docs/verification/validated-foundation-stage6a.md).

Use this Stage 6 worktree's local `.venv`, not the older sibling interpreter:

```bash
uv pip install --python .venv/bin/python -e '.[rl]'
PYTHONPATH="$PWD/src" .venv/bin/python scripts/validate_stage6a.py --suite all --output outputs/stage6a-new
```

## Stage 6B0 Feasibility

**Stage6B0 feasibility study COMPLETE; training is NOT authorized.** Opt-in
`BoulderEnv(execution_mode="training")` reduces diagnostics and safely reuses
private scratch allocations/immutable geometry; the default remains `"audited"`.
Native stepping, controls, force provenance, fatigue, admission, capture and
sustained readiness remain active. No PPO package, training or learned policy is
included.

Same-source three-action native episodes cost **324.770 s audited with ledger,
319.864 s audited without ledger, and 188.660 s training without ledger**, with
identical native trajectory hashes and all 14404 source/action intervals retained.
The measured mode improvement is **1.721x**, not the desired 5-10x. Four spawned
workers measure **209.893 high-level decisions/hour** at **91.65% scaling
efficiency**; a conditional 1024-decision collection budget is about **4.9 h**, or
**6.1 h with 25% reserve**, before learner optimization. These are single pilot
measurements, not sustained or random-policy throughput guarantees.

The frozen strategy bank has **28 valid records and 16 goals**: quality-side
changes reverse useful native strategy preference for weak typical profiles,
while longer contact loss and shorter local candidate exhaustion remain negative
evidence. Capacity-related support-reference aborts are not actual grasp releases.
The latest `outputs/stage6b0-readiness.json` has A-H true only in the declared
limited scope, but **morphology goal coverage and the trainer duration-discount
contract are incomplete; `training_ready=false`, `training_started=false`**.

The main owner's full regression passes **612 tests, one skipped (613 total,
9811.115 s)**. Two readiness unit checks added afterward passed separately, with
no subsequent core changes; this is not a newly run 615-test full suite.
Independent fatigue-disabled Stage 5.3 preservation accepts all 14 native cases.
See [Stage 6B0 evidence, bottlenecks, native choices, budgets and blockers](docs/verification/validated-foundation-stage6b0.md).

## Stage 6B1 Bounded Foundation

**Stage6B1 verification COMPLETE: Scope A ready, Scope B not ready;
training remains NOT authorized or started.** Earlier README stage claims
and cost measurements above remain historical, not silently revised results.
Stage6B1 declares Scope A as exactly three named baseline-geometry grip/endurance
profiles x three quality tasks (nine cells). Fresh coverage has **18 valid episodes /
14 goals**, with a goal-reaching strategy in every cell. Scope B
(baseline, +5%/-5% limbs, ROM 0.95) remains independently exploratory and unresolved.

The frozen interface selects ordinary per-action gamma 0.99 / GAE 0.95, including
zero-time decisions, with wrapper-only intrinsic 12-action / 120-second budget
terminals and zero bootstrap; external nonterminal rollout cuts still bootstrap.
Schema 2 exposes current `control_reference` (32) and `warmstart` (31), mitigating
controller aliasing without a strict Markov claim. Rewards and native gates remain
unchanged; WAIT is attached work, not REST. Scripted routes are external witnesses,
not policies or success oracles, and negative morphology evidence remains negative.

The final frozen-source full discovery passes **685 tests, one skipped (686 total,
10096.906 s, exit 0)**, including strict native mode equivalence and corruption/
provenance tests. Fresh fatigue-disabled Stage5.3 preservation accepts all 14 cases.
The current `outputs/stage6b1-readiness-provenance-v2/report.json` has all eight
gates true, no Scope A blockers, and authorization/start false. Older final-named
reports predate provenance hardening and remain pre-final evidence.

The sustained six-script benchmark accepts **60 episodes / 480 decisions**,
including genuine failures, attached WAIT and zero-time invalid/local rejections.
One/four-worker throughput is **308.275 / 1151.055 decisions/hour**, with **93.35%
four-worker scaling efficiency** and about **796 MiB parent-plus-worker peak RSS**.
Only after separate approval, start with **128-256 decisions**, then a conditional
1024. Four-worker collection estimates with 25% reserve are **8.34 / 16.68 / 66.73
minutes for the measured mix**, versus **45.30 / 90.60 minutes / 6.040 hours for the
conservative goal-heavy envelope**. These exclude optimizer overhead and are not
PPO/random-policy guarantees. No trainer installation or training run is authorized.

See [Stage6B1 scopes, contracts, verified evidence, costs and reproduction](docs/verification/validated-foundation-stage6b1.md).

## Stage 6B PPO Pilot

The authorized Scope A pilot completed **1024 cumulative masked-PPO decisions**
with four spawned environments, `n_steps=32`, batch 64, three epochs, gamma 0.99
and GAE lambda 0.95. Native physics, fatigue, rewards, masks, schema 2, and the
12-action/120-second contract remain unchanged. All `src` files match Stage6B-1.
The mask audit found **11 structural choices at every reference decision**, with
no forced route; structural validity is not predicted physical feasibility.

Actual training cost was **3 h 5 min / 331.7 decisions per hour**, peak summed
process RSS **1.88 GiB**. Held-out evaluation ran 72 episodes across all nine cells:
trained **2/18 goals**, random **0/18**, untrained PPO **0/18**, fixed reference A
**14/18**. Trained mean return/progress improved over the non-scripted baselines,
but physical aborts increased and useful capability-conditioned adaptation was
**not demonstrated**. Two action-seed draws per cell and one training seed do not
establish convergence or generalization. Scope B remains unresolved.

Entrypoints are `scripts/train_ppo_pilot.py` and `scripts/evaluate_ppo_pilot.py`;
the CPU dependency hash lock is `requirements-ppo.lock`. Checkpoints, metrics,
curves and full evaluation evidence are local under `outputs/stage6b-ppo-pilot`
and `outputs/stage6b-ppo-evaluation`. Full regression passed **768 tests, one skipped
(769 total, 9580.590 s)**. This pilot exhausts its training budget; it does not
authorize extended runs, Scope B, pushing or merging.

See [the concise pilot report, per-cell comparisons, limitations and exact commands](docs/verification/stage6b-ppo-pilot.md).

## Milestone 2 Profile Learning

**Decision B: imitation works; bounded PPO adds no meaningful measured value.**
A masked BC actor learned from 42 exact pre-action observations on 14 validated
successful Scope A trajectories. In a six-policy comparison with four action
seeds per cell (216 episodes), **BC and BC+PPO each reached 36/36 goals with zero
physical aborts**, versus reference A 28/36, per-cell expert 36/36, random 0/36 and
the existing scratch checkpoint 1/36. BC/PPO paired physical performance and return
are effectively identical; imitation success is not credited to PPO.

Deterministic matched-state probes recover the useful weak left/right hand-quality
preference switch for BC and BC+PPO (36/36 contrasts), absent in scratch PPO's fixed
initial preference. This is demonstrated conditioning on the trained finite bank,
not unseen morphology or convergence. All original observations/masks and physical
foundations remain unchanged.

Only **256 new PPO decisions** were used, costing **75.38 minutes**; the remaining
allowance was not spent. Full regression ran once: **840 passed, one skipped**.
Reproducible dataset, BC, continuation, evaluation and probe commands, artifact
paths, costs and scientific limitations are in the
[Milestone 2 report](docs/verification/milestone2-profile-learning.md).

## Policy Integrity And Generalization

The isolated follow-up verifies that **PPO genuinely updated all six actor tensors
and changed policy distributions**. Saved checkpoint identities, probabilities and
all 218 BC/PPO sampled actions reproduce. Equal old-bank outcomes came from mostly
identical sampled actions and an equivalent mirror route, not stale checkpoints.
Historical per-transition GAE/gradient arrays remain unavailable; new export/math
diagnostics are tested without rewriting or retraining the old experiment.

Eight preregistered fixed-morphology capability/hold-quality cases produced 144
native evaluation episodes. BC and PPO each reach **24/24 goals in the six cases
with native goal witnesses**, and **24/32 over all eight cases**. Neither stock
route nor learned policy succeeds in the two extrapolation cases; global
feasibility remains unknown. Matched-input probes show capability sensitivity,
but both routes work in every supported case, so necessary held-out adaptation
is not established. No unseen morphology/geometry or naturalness claim is made.

Reusable observational quality metering covers root/joint motion, smoothness,
torque/work, contact epochs and actual owner readiness, including abort intervals.
Native ON/OFF equivalence passes. Evaluation costs **2.288 h** under a four-hour
cap, with **zero new training**. Raw full discovery ran 921 tests with three legacy
fixture-path failures; all three pass through an explicit verified test-only
fixture bridge. This is not relabeled as a newly green full invocation.

See [integrity diagnosis, held-out results, motion metrics, validation qualifications and commands](docs/verification/policy-integrity-generalization.md).

## Adaptive Strategy Validation

Independent four-recipe discovery and 1/2 ms plus local-capability validation find
one robust opposite A/B mirror pair. Two other nominees fail validation and remain
inconclusive. No same-environment profile goal-set crossover was found.

Frozen BC/PPO, both explicit high-level capability-channel interventions, and a
profile-insensitive source-quality rule all execute the same successful nominal
recipes. Each learned arm has 16/16 goals, including 8/8 reliably labeled trials;
the quality rule has 4/4 goals. This supports useful environment-dependent choice
over constant A/B recipes, **not an incremental high-level profile-information
benefit**. The low-level controller still uses actual capabilities.

All 88 reference and 100 policy episodes are independently verified. The original
policy report remains incomplete after a final publication-seal failure; a separate
offline evidence audit preserves that distinction. Publication accounting is fixed
and tested without native reruns. Full integration regression passes 1039 tests,
one skipped (1040 total). No new policy training or physics/gate/reward changes.

See [the complete scientific and technical handoff](docs/verification/adaptive-strategy-validation.md)
for frozen cases, controls, motion quality, costs, operational failure analysis,
reproduction, and next research priorities.

## Climbing Skill Expansion

**Milestone 6B3 remains partial.** Bounded foot-reference selection enables native
three-transfer hand/hand/foot C and mirrored D witnesses at 2 ms. The 1 ms C run
recontacts its source, and the longer v1 climbs strike an added upper ledge after
one completed transfer. No six/eight-transfer climb or new learned profile adaptation
is demonstrated.

An opt-in staged foot lift and upper hold bank are implemented, with stock behavior
and contact guards preserved. The authorized one-hour recovery spent exactly eight
additional dispatches, for 18 cumulative attempts. Six records are complete and two
incomplete; none was retried. Five staged RF executions yield no successful foot
transfer: three source-recontact failures and two support-reference capacity limits.
The revised long fixture intersects both shins and fails source admission before
integration; eight-transfer execution remains gated out. The revised skill is
native-exercised, **not physically validated**. No new native-policy training occurred.

Current-source regression ran 1196 methods with three explicit historical-artifact
exclusions: 1183 passed, one skipped, and twelve methods failed/errored. All twelve
separately pass in fresh processes with real resource guards, but the original
full invocation remains unsuccessful. Default 14404-step native equivalence and
preservation of all 312 historical artifacts pass. Scratch-test guards were then
changed to avoid retaining large MuJoCo arguments, and the final combined focused
check passes 153 tests. The recovery adds 61 passing focused audit/contract checks,
not a new green full-suite invocation. Videos include the preserved v1 success and
failure and a recorded staged capacity-limit failure, not a new successful transfer.

See [skill coverage, native failures, interrupted budget, verification qualifications
and recorded demonstrations](docs/verification/climbing-skill-expansion.md).

## Physical Execution Reliability

Milestone **6B-3R** adds an opt-in execution-planning foundation, not a new native
success claim. Whole-body preflight rejects the archived shin-colliding fixture
before source admission. A separately named, collider-derived outboard task passes
source geometry checks for nominal and +/-5% limb lengths without changing the
original nine holds, body, collision masks, or safety limits.

Timed foot paths now check IK, compiled ROM, joint speed/acceleration and reproduction
through the existing reference shaper. Measured-phase replanning preserves incoming
references instead of resetting them. An optional constrained support allocator
resolves both archived static allocation false negatives while retaining the exact
capacity, friction, root-balance and motor constraints. These estimates do not prove
native tracking, loading, future fatigue, or continuous clearance.

Guarded nonphysical regression passes **405 selected checks in 22 isolated shards**,
with no native integration, training, or checkpoint loads. The historical failed full
suite remains unsuccessful and has not been rerun or relabeled. At a 2 ms static
grid, both canonical small-step variants and the saved strong-D path pass sampled
reference checks; weak-B remains locally reach/ROM-limited.

See [root causes, APIs, static evidence, regression qualifications, and the gated
native validation proposal](docs/verification/physical-execution-reliability.md).
The proposed maximum eight native episodes require separate approval and a new
producer freeze. The old 18/19 attempt count grants no remaining authorization.

## Natural Movement Milestone

Renewed local authority is separate from the exhausted Macro 1 campaign below;
its old ledger and negative results remain unchanged. The new explicit impedance
trajectory policy coordinates weight transfer, leg extension, torso motion,
palm peeling and free-hand reach rather than continuing the failed DynamicsSpec
solver repair loop.

**A fresh LF -> RH -> RF -> LH no-reset ascent passes at both 2 ms and 1 ms:**
88.959 / 88.965 mm measured pelvis rise, strict native hand capture, actual foot
landing/loading, final 0.5 s readiness and exact state/reference handoffs. Full
source/action audits show no physical-limit violations. The current selected
guarded regression passes **1059/1059** checks, not the full repository suite.

- [Qualification, implementation and limits](docs/verification/natural-climbing-milestone.md).
- [Evidence summary](outputs/natural-climbing-v1/milestone-v1.json).
- [Rear 1x video](outputs/natural-climbing-v1/scene-rear-v1/rear.mp4).
- [Side 1x video](outputs/natural-climbing-v1/scene-side-v1/side.mp4).
- [Front 1x video](outputs/natural-climbing-v1/scene-front-v1/front.mp4), with the wall hidden in the display model only.

This is a bounded physical movement milestone, **not generalized humanlike
climbing**. The four-move execution is conservative and takes about 48 seconds.
The fixed-world +5% limb profile remains unresolved in its first airborne foot
reference search. Native contact jerk remains high; visual naturalness is not
certified. No RL or GPU physics replacement is claimed.

## Functional Climbing Macro

**Macro 1 remains incomplete; the autonomous native allowance is exhausted.**
The [final autonomous development report](docs/verification/macro1-autonomous-development.md)
records 20 spent slots: **19 known native dispatches and one conservatively spent,
unsealed hand-preflight reservation**. No new complete foot transfer, native hand
transfer or connected climb qualified for the dynamics backend. The unchanged
final controller fails LF/RF unloading at 5.014 s. Earlier candidates achieve real
LF separation followed by about 2.15 s without source recontact, but no landing,
full loading or final transfer readiness. Those partials are not qualifications
for the final controller, and historical Stage 5 successes remain separate.

The opt-in `DynamicsSpec` backend now includes total-motor-torque control, native
response checks, integrator-consistent prediction, finite support-patch guards,
phase-consistent braking and bounded numerical feasibility restoration. Motor
guide history, kinematic intent and actual physical contact evidence remain
distinct. The hand-only preflight routing bug found in the last reservation is
fixed and nonphysically tested, **not native-validated or retried**.

Final verification passes **1040/1040 selected guarded checks** plus eight pure
budget tests, with zero failures/errors/skips/guard violations. All four original
campaign inventories and all 18 available child seals are preserved; the failed
hand campaign is explicitly unsealed. The report includes exact accounting,
19 representative failure recordings, reproducibility artifacts and a concrete
contact-mode-aware control/planning recommendation. Remaining wall time does not
renew native authority. No training, paid GPU, migration, push or merge occurred.

### Historical Macro Checkpoints

The [contact-control native qualification](docs/verification/macro1-contact-control-qualification.md)
at the earlier `10245cf` producer remains sealed: exactly two fresh LF/RF dispatches, both complete
negatives at alignment command 974 after 973 accepted intervals. Startup passes;
neither foot lifts off, and the conditional hand-to-foot chain is not dispatched.
**Macro 1 remains open; no further native authority remains in this campaign.**

The [integrated reference architecture](docs/verification/macro1-contact-consistent-control.md)
and its 997-check pre-qualification snapshot remain preserved. A guarded endpoint
assessment now excludes the next reference knot under the original motor/task/
deadline bounds at the recorded root, while finding instantaneous rigid-model
braking witnesses. This supports investigating dynamics-aware whole-body momentum
and contact-force control, not wider tolerances or another local filter fix.
The witnesses are not a stopping trajectory or a validated replacement controller.
That earlier post-publication checkpoint passes **1002/1002 selected guarded checks** with
zero failures/errors/skips/exclusions/guard violations; all four native campaign
trees and seals verified, with its 43 executed controller modules unchanged at `b76eb8c`.
All earlier physical outcomes below remain historical and unchanged.

**Earlier alignment checkpoint:** both fresh 1 ms retests stop during alignment, with successful native startup.
The earlier campaign stopped with three spent dispatches: one bootstrap-unconfirmed
attempt and two complete native negatives. No foot transfer or connected climb
qualified; code, nominal references and test counts do not establish completion.

The opt-in controller now combines measured-root foot tracking, continuous
reference/rate history through landing and loading, measured unloading and source
release gates, and current-epoch support estimates. Contact-consistent timed
preparation replaces independent stopping-target distortion for the declared
four-second macro preparation. Legacy modes remain available.

Earlier nominal LF/RF bench preflights passed at both 1 ms and 2 ms with complete
discrete support coverage. Nominal connected C/D three-move previews passed without faking
settled contact forces at shadow handoffs. These were not actual source settling,
foot landings, native climbs, or naturalness evidence. The earlier 688-check selection
and unsuccessful historical full suite remain historical, not current qualification.

Both 2 ms moving feet actually separated. LF stopped on reference acceleration;
RF stopped on a supporting-shoe collision with a retained target. Both also exceed
the unchanged source-startup joint-speed ceiling. No limits were relaxed, failed
IDs retried, dependent jobs released, or physical source files changed during the
campaign. Six other concrete jobs remained unattempted.

That historical publication is sealed at
`outputs/functional-qualification-plan-v1/reports/0003.json`.
Its [literal failure video](outputs/functional-qualification-plan-v1/renders/0003/artifacts/representative-failure.mp4)
is not a functional-climbing demonstration. The publication checksum repair passes
136 pure runner tests; the historical unsuccessful full suite remains unresolved.

See [the macro progress record, native failure diagnosis, costs and evidence
limits](docs/verification/functional-climbing-system.md).
`configs/functional_climbing_qualification.json` defines eight primary roles and
four provisioned refinement slots within the approved 12-dispatch/four-hour ceiling.
The original approval, clock and nonrefundable bootstrap charge are preserved.
The previous engineering revision added opt-in native-consistent startup assessment with
a 10% initial motor reserve, bounded coordinated two-foot references, and articulated
clearance/error envelopes. Initial scratch hinge acceleration improves from 182.4
to 2.884 rad/s^2; that does not establish future speed safety or equilibrium.
Both feet pass small synthetic reference perturbations at 1/2 ms without relaxing
motor limits. All four exact nominal bench curves and all-knot support checks pass.

The previous continuation checkpoint integrated explicit source alignment and bounded event-time
capture planning. Reference braking no longer overwrites the leg trajectory or
shortens physical loading: each capture branch retains the original two-second LOAD.
Both exact 1 ms benches passed the preflight wrapper through three capture
windows and stopped final references. This was synthetic-input reference feasibility,
not a new native foot transfer or observed physical contact.

One-command-interval clearance uses the original actual-speed limits, not the 20 mm
root-correction allowance as tracking uncertainty. The 1 ms source bound passes;
2 ms remains blocked near the retained holds. Interval guarantees are conditional,
the source departure corridor remains uncertified/native-guarded, and support
allocations are sampled planning estimates rather than applied forces.

The prior source-bound execution spent **2/2 approved dispatches**, with no retry.
Each native source hold passes at **0.095 rad/s** peak hinge speed, below 1 rad/s;
each move then stops after one SOURCE_ALIGNMENT interval. Neither foot releases,
lands or completes a transfer. An independent audit confirms complete negatives.
The sealed report is `outputs/functional-macro1-continuation-native-v1/reports/0001.json`.

The immediate issue is zero online-error reserve in a nominal anchor envelope.
The post-run correction composes nominal alignment error with bounded task-tracking
error, preserving terminal limits, capture envelopes and physical gates. It admits
both recorded rejected proposals in static regression, without another physics
step or reference-history reset. At that checkpoint it had only static validation;
its subsequent native negatives are recorded below.
That checkpoint's selected regression passes **948/948 checks in 44 guarded shards**; the
unrestricted native suite is not claimed green. All 53 new campaign files and all
122 older campaign files remain byte-identical. See the
[native results, timing, audit and correction](docs/verification/macro1-native-continuation.md).

After disclosure that those slots were already spent, the user explicitly approved
exactly two additional LF/RF attempts on a new shared three-hour clock. The new
`ef10278` execution is sealed at
`outputs/functional-macro1-alignment-native-v1/reports/0001.json`: both startup holds
pass; both moves execute 75 alignment intervals, then reject command 76. The
0.253544 mm reference-to-task error exceeds the unchanged approximately 0.250000 mm
budget because root translation and rotational lever-arm effects combine. Neither
foot releases, lands, loads its target or completes a transfer. Both new slots are
spent; the earlier two are not refunded. No controller refinement was performed.
See [fresh physical results, independent audit and coupled-budget diagnosis](docs/verification/macro1-alignment-qualification.md).
The 54-file new native tree and prior 53-file and 122-file trees are preserved.
Post-publication work adds guarded negative regressions, not a changed controller.
The current selection passes **950/950 checks across 45 guarded shards**, zero
failures/errors/skips/guard violations. Its first static run stopped on a module
inventory assertion; that failed report is preserved and the inventory test is
updated explicitly, without removing checks or changing physical gates. All 41
controller modules remain byte-identical to the native producer. This is not a
green unrestricted/native suite or a successful transfer.

`configs/functional_climbing_native_continuation_v3.json` proposes only two fresh
1 ms foot dispatches under a three-hour shared ceiling, two workers, 4 GiB RSS,
50 minutes per episode and a 15-minute publication reserve. Both dispatches are now
**spent** in each explicitly authorized campaign; any further retest needs new
explicit authorization, not leftover clock time.
Connected-climbing continuation remains blocked pending actual foot qualification
and its own full preflight. No additional native episode, training, paid GPU,
push, merge or migration occurred, and no dispatch is scheduled.

The [Macro 1 backend architecture decision](docs/verification/macro1-backend-architecture.md)
verifies native CPU MuJoCo for physics/control and CPU PyTorch/SB3 for historical
learning. No MJX/Isaac/Genesis execution path exists. Retain native MuJoCo for
validation; evaluate a device-resident MJWarp/Isaac Lab-Newton learning fork only
under separate approval, with Genesis as an alternative. The local GTX 1660 is not
suitable for Isaac Sim's RTX/16 GiB stack, but headless Isaac Lab/Newton has different
requirements. Static profiling identifies substantial geometry/Python/NumPy work;
physics-step time was then unmeasured. The latest authorized native pair records
**0.254754 s** raw physics-call wall versus **581.391 s** charged worker wall;
the remainder includes planning/control/contact/audit work, not exclusive PD time.
GPU throughput remains unmeasured. The backend audit's 944-check result remains
historical. The fresh clock was explicitly authorized after accounting clarification;
neither historical clock nor spent ledger was reset.
