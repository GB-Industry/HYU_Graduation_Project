# Macro 1: Simulation Backend And Performance Architecture

## Decision

This is a major architecture decision within **Macro 1**, not a new milestone.
Audited baseline: `208512955a9a4b980b7aa7d331ea5f01495eee8f`.
Upstream requirements were checked on **2026-10-27**; rolling documentation is not
a tested or installed backend version.

**Subsequent authorized execution:** the two native cases have now been executed
at `c4fbbd6`; both are complete alignment negatives with successful source holds.
Raw native-call wall totals 0.258480032 s versus 591.249576 s charged worker wall.
Both slots are spent. See [native results and the static-only alignment
correction](macro1-native-continuation.md). The no-new-runs statements below describe
this earlier backend assessment, not unused authority or a current execution request.

**Retain native MuJoCo as the physics-validation oracle. Do not migrate the current
climbing executor or start training during this assessment.** For a later batched
learning implementation, evaluate **MJWarp**, directly or through headless
Isaac Lab/Newton, before replacing the physics family. Keep Genesis as the portable
alternative if that route fails its hardware/API/fidelity gates. Isaac Sim/PhysX
would require suitable RTX hardware and a larger physics port.

The advisor's recommendation is not satisfied merely by having an NVIDIA GPU or
installing a package. Current Isaac Lab can use Newton without Isaac Sim; those
requirements differ materially from the older Isaac Lab/Isaac Sim/PhysX stack.
MJX-JAX and MJX-Warp are also different implementations, not a flag automatically
enabled by native MuJoCo or EGL rendering.

**Both user-approved native dispatches remain unspent.** No new integration,
native episodes, policy/checkpoint loading, training, GPU computation, paid GPU,
backend installation, full migration, push or merge occurred. `nvidia-smi` was used
for device discovery only. The existing plan and all closed results are unchanged.

## Actual Backend Evidence

Backend use was traced through executable calls and historical receipts, not
inferred from installed dependencies.

| Path | Executed Backend / Implementation | Concrete Evidence |
| --- | --- | --- |
| Physical model construction | Native MuJoCo | `runtime.py`, `rl_fixture.py`, and `functional_climbing_support.build_exact_fixture()` call `mujoco.MjModel.from_xml_string` and `MjData` |
| Static source, hand transfer, foot transfer, Gym WAIT | Native CPU MuJoCo | `static_control.execute_static_hold`, `single_hand.execute_single_hand`, `foot_transfer.execute_foot_transfer`, and `rl_env.BoulderEnv._wait` call `mujoco.mj_step` |
| IK / reference planning | Python/NumPy with native scratch FK/Jacobians | `contact_ik.solve_foot_reference` calls `mj_forward`, `mj_jacSite`, NumPy linear solves and candidate-coordinate `mj_integratePos`; this last call is not a dynamics step |
| Whole-body clearance | Python geometry/bound calculations with native queries | `geometry_preflight` calls `mj_kinematics`, `mj_comPos`, `mj_collision`, and `mj_geomDistance` |
| Contact processing | Native MuJoCo data plus Python ownership | `support.PhysicalFootSupportSensor` reads `mj_contactForce`; `grasp.GraspManager` reads active equality rows and native reactions |
| Support / motor control | Python/NumPy | `motion_support`, the constrained Dykstra allocator, and `runtime.compute_pose_control` produce bounded hinge torques, not injected root/support forces |
| PPO | CPU PyTorch / SB3-Contrib plus native MuJoCo environments | `CheckedMaskablePPO` delegates to `MaskablePPO.train`; `BudgetSubprocVecEnv` spawns `PilotEnv -> BoundedGripEnv -> BoulderEnv -> mj_step`. Scripts explicitly select CPU and reject CUDA Torch builds |
| BC fitting | CPU PyTorch masked NLL / Adam | `train_profile_bc.py` fits actor parameters without native stepping or PPO `.learn()` |
| Policy evaluation / teacher collection | Native MuJoCo rollouts | Evaluation calls masked policy prediction then `env.step`; demonstration collection actually runs the teacher routes |
| MJX-JAX / MJX-Warp / Isaac / Genesis | No implemented execution path | No `mjx.put_model/make_data/step`, `mujoco_warp.step`, Isaac simulation context, or Genesis scene stepping in the audited paths |

Relevant implementation files are under `src/boulder_v1/` and `scripts/` in this
worktree. `execution_mode="training"` is an allocation/diagnostic mode; it does
not switch engines or mean an actor is currently learning. `mujoco.rollout` imports
in the nonphysical harness install denial guards. EGL/`mujoco.Renderer` is rendering,
not GPU physics. An optional package's availability is a separate question from use.

Historical Stage6 receipts record actual CPU experiments: 1024 scratch-PPO
decisions, 3000 BC-fitting epochs over 42 demonstration rows, and 256 BC-initialized
PPO decisions. They are not GPU runs or revised-controller validation. BC's zero
PPO timestep count does not mean its actor was untrained. The inspected adaptive
sibling is frozen-policy/native evaluation, not another learning campaign.

The closed functional campaign records 4128 + 2366 = 6494 native intervals and
fatigue updates. Those negative traces establish native execution, not low-level
physics timing. Current reference-only readiness still has zero new native steps.

## Local Hardware And Runtime

| Item | Observed |
| --- | --- |
| CPU | AMD Ryzen 7 3700X, 8 physical cores / 16 logical CPUs |
| RAM | About 62 GiB OS-visible; about 39 GiB available at inspection |
| GPU | NVIDIA GeForce GTX 1660, 6144 MiB VRAM, compute capability 7.5 |
| GPU occupancy | About 1250 MiB already used at discovery; not reserved by this assessment |
| NVIDIA driver | 580.173.02 |
| Native runtime | Canonical read-only Stage6 Python environment, MuJoCo 3.14.0, NumPy 2.5.3 |
| Learning distributions | Torch 2.10.0+cpu, SB3/Contrib 2.9.0 |
| Accelerated simulation packages | `mujoco-mjx`, `mujoco-warp`, JAX/JAXlib, Warp, Isaac Lab/Sim and Genesis absent from this runtime |

Availability was obtained through distribution metadata, not importing or running
alternative engines. A CPU-only Torch build does not imply that the machine has no
GPU. It does mean the current training environment is not CUDA-enabled. No driver,
CUDA stack, lockfile or shared Stage6 environment was modified.

## Measured Bottlenecks

Reproducible report: `outputs/backend-performance-audit-v2/report.json`.
The profiler installs public/private step/rollout guards and actor/checkpoint/child
process fences before application imports. Execution owners are additionally denied.
It builds the exact RF 1 ms model and uses scratch queries; bound source time,
integration state and fatigue history remain unchanged. Forward timing uses a
copy of the admitted source with both actual hand equalities active, not a settled
equilibrium or a dynamics rollout.

Fast stages have one warm-up and ten wall samples. Planning stages have one
warm-up and one wall sample because they are expensive; those planning numbers
are not statistically precise throughput estimates. Separate instrumented passes
count native static-query calls and run cProfile.

| Actual Production Component | Warm Wall Median |
| --- | --- |
| Native forward solve, **not `mj_step`** | 0.053 ms |
| Scratch motor-command calculation | 0.915 ms |
| Leg IK to a 1 mm target displacement | 2.620 ms |
| Fresh endpoint contact snapshot | 2.151 ms |
| Independent static support estimate | 3.266 ms |
| Full pose geometry | 7.160 ms |
| 379-pair conditional interval geometry | 38.087 ms |
| Stationary production reference proposal | 41.400 ms |
| Production proposal with synthetic 0.1 mm root correction | 54.093 ms |
| One-second source-alignment reference plan | 25.648 s |
| Saved event-time capture-reference plan | 14.157 s |

These are nonintegrating component measurements. They must not be added as though
independent: a reference proposal already contains IK/geometry work. They include
the deliberate nonphysical guard overhead. The correction case is a synthetic
single-boundary workload, not a complete moving trajectory or achieved tracking.

Native-query wrappers **without cProfile** observed:

| Reference Case | Instrumented Wall / Proposal | Whitelisted Native Static Queries | Non-Query Remainder |
| --- | --- | --- | --- |
| Stationary | 42.968 ms | 1.848 ms | 41.120 ms |
| Root correction | 55.722 ms | 3.188 ms | 52.533 ms |

Thus about 94-96% of those instrumented proposals is outside the whitelisted
native static calls. The remainder includes Python orchestration, NumPy, other
builtins/native constructors and timing overhead: **it is not a pure-Python
percentage, nor the fraction outside physics in a native episode**. Geometry
orchestration, repeated pair/model inspection and small-array work are concrete
control-side bottlenecks. Improving only raw physics stepping leaves these costs.

cProfile exposes hotspots such as support-radius calculation, pair inventory
construction, numeric validation and Python module access, but extension/callback
accounting is inconsistent for some stages. The report marks
`cprofile_accounting_valid=false` for those stages; their self/cumulative percentages
are not used for the decision. Warmed wall samples and the separate native-query
timers are the quantitative evidence.

**Raw physics-step time remains unmeasured.** Existing episode wall time includes
planning, controller, contact, guards and recording; dividing it by step count is
not a physics benchmark. A forward solve is not a substitute for timing `mj_step`.
Calling native, MJX, Isaac or Genesis benchmark stepping commands here would violate
the no-new-runs constraint. No local cross-engine SPS, batch speedup, learning
throughput or complete episode speedup is claimed.

The profile completed in 189.992 s under a cooperative 600 s / 2 GiB cap, with
178659328-byte peak sampled process RSS and zero guard violations. Inherited
`ru_maxrss` is historical high water, not profile consumption. Both the approved
proposal inventory and the closed campaign inventory match before/after.

## Backend Compatibility And Cost

The actual compiled fixture has `nq=32`, `nv=31`, 25 direct motors, ten predeclared
point-connect equalities, Newton with 100 iterations / `1e-10` tolerance, and
`implicitfast`. Its 379 eligible retained world/self pairs include **36
BOX/ELLIPSOID pairs**, including wall versus pelvis, abdomen, chest and head.
Disabled visual geoms are not used to invent this incompatibility.
The current-model BOX/ELLIPSOID gap appears in both the checked documentation and
upstream dispatcher. Other feature entries can differ between rolling docs and
main; any eventual package version must be pinned and tested rather than inferred.

| Candidate | Practical Compatibility / Expected Performance | Port Cost And Fidelity |
| --- | --- | --- |
| Native CPU MuJoCo | Implemented and historically exercised. Appropriate low-latency validation; measured host reference work is currently expensive. Raw step SPS unmeasured here | Lowest risk; preserves current force epochs, contacts, equality lifecycle and artifacts |
| MJX-JAX | GPU/JAX is absent. Turing/driver class can satisfy current JAX CUDA requirements, but the documented collision table and upstream collision dispatcher omit active BOX/ELLIPSOID combinations in this exact model. Single-scene execution can be slower than native; useful acceleration targets large device-resident batches | Not a drop-in model conversion. Do not remove these pairs or replace ellipsoids silently. Full JAX controller/events and static shapes would be a substantial rewrite |
| MJX-Warp / direct MJWarp | Absent locally. Broad MuJoCo feature coverage, NVIDIA throughput focus and Torch interop make this the closest GPU physics-family candidate. Warp's current hardware class includes Turing; 6 GiB limits practical batch size. Single-world GPU latency is not expected to beat native CPU automatically | First candidate for a separately approved parity/speed prototype. Raw contacts/private buffers, equality reactions, per-world activation, precision and overflow handling need an adapter; numerical/bitwise parity is not assumed |
| Isaac Lab/Newton/MJWarp, headless | Current upstream Isaac Lab installs Newton by default and does not require Isaac Sim or RTX for headless simulation. GTX 1660 meets the stated SM 7.5 class, but the default CUDA/PyTorch stack requires a newer driver than installed. A compatible pinned stack would need separate setup and verification | Credible future learning framework on MJWarp, not an installed backend. Environment/action/event/controller port still required; it does not accelerate the existing Python loop by configuration alone |
| Isaac Lab + Isaac Sim/PhysX | Current Isaac Sim requires a supported RTX GPU and lists 16 GiB / RTX 4080 minimum. GTX 1660 lacks RT cores and has 6 GiB. This specific stack is unsuitable on the current machine | Requires suitable hardware and a different physics/model/contact port. Importing MJCF/USD does not preserve compliant grasp/contact behavior automatically |
| Genesis | Absent; current CPU Torch runtime is not a usable CUDA Genesis stack. Upstream supports NVIDIA CUDA, other GPU families and CPU fallback. A local 6 GiB pilot is plausible, but untested; no batch size or SPS is promised | Portable alternative, but a separate solver/API. Current MJCF importer handles ellipsoids/connect equalities and has explicit semantic translations/warnings. Per-world capture activation, capacity, force epochs, masks/pairs and friction require parity work |

MJX-Warp means the JAX API selecting `impl='warp'`; direct MJWarp uses
`mujoco_warp` and can interoperate with PyTorch without moving the whole learner to
JAX. They share a physics implementation but have different integration/graph
capture overhead. Genesis using MuJoCo to parse MJCF would not make its physics
native MuJoCo; similarly, Isaac Lab is not synonymous with PhysX in current releases.

Expected speed direction is evidence-based but **local accelerated throughput is
unknown**. Upstream million-SPS examples use other assets, batches and GPUs; they
are not estimates for this climbing model or GTX 1660. No claim is made that any
GPU package makes the current single-instance 1 kHz Python control loop real-time.

Order-of-magnitude engineering estimates, not commitments or measurements:

- A pinned model-feature/API feasibility prototype: roughly 2-5 engineer-days.
- A faithful batched MJWarp/Isaac Lab-Newton learning environment with device-side
  control, contact events, fatigue and tests: roughly 2-6 engineer-weeks.
- A Genesis or PhysX migration with equivalent custom contact lifecycle and oracle
  comparisons: roughly 3-8 engineer-weeks, plus hardware/setup where needed.
- MJX-JAX needs its collider compatibility question resolved first; there is no
  defensible unchanged-model completion estimate from package installation alone.

These ranges depend on unresolved precision, dynamic-constraint and device API
coverage. A shim that steps GPU physics but copies to NumPy for per-interval IK,
geometry, capacity and contact queries is not the intended high-throughput design.

## Required Physics Parity

Every candidate must preserve or explicitly fail these contracts:

1. The same floating-base body, mass/inertia/ROM, actuator transmission, torque
   ceilings, gravity, integration/solver/contact settings and collider eligibility.
   No solver-iteration reductions or removed body/hold contacts to win a benchmark.
2. Hands acquire bounded, predeclared three-row point-connect constraints; feet
   remain unilateral native contacts, never hidden welds. Per-world activation and
   trial-capture reaction checks must remain substantive.
3. Actual own-foot compression, friction, slip, normal/face identity, overlap and
   zero-force recontact rules. An importer or distance threshold is not contact proof.
4. Applied preintegration and fresh endpoint force epochs stay distinct. Impulses,
   forces and equality reactions must use correct units and timestamps.
5. Exactly one fatigue update per owned interval, current capacities, sustained
   readiness, continuous motor/state history, and no scratch-state adoption.
6. Fixed GPU contact/constraint buffers must fail on overflow rather than omit
   collisions. Precision and nondeterminism need measured margin/parity analysis,
   especially around micrometre signed distances and strict gates.
7. Learning observation/action masks, goals, rewards and variable-duration macro
   actions remain explicit. Existing PPO discounts per macro-action, not elapsed
   native time; native steps/s, decisions/s and optimizer updates/s are different.
   Old nine-hold policy logits cannot be remapped to extended tasks silently.

## Engineering Changes And Verification

Added `scripts/profile_climbing_backend.py` and guarded tests. It cannot run a
physics-step or accelerated-backend benchmark. Added `NativeStepTiming` to the
authorized episode adapter: it wraps the original synchronous CPU `mj_step` entry
**before** the existing audit/recorder wrappers, so a later authorized dispatch can
separate raw call wall time from outer control/contact/fatigue/recording work.
It makes no extra native call and forwards arguments, return values and exceptions.
Wrapped/synthetic functions are labeled as such, not raw physics measurements.
No timing sample was collected from a real step in this assessment.

At audit/executed producer `c4fbbd6`, all **41 physical-source modules match `2085129`**, with
controller-source hash `f2d1e2788db534c3bf199c3aa55a7b9dd58cb14467bd72e985684321807d0c21`.
No backend abstraction, migration, automatic GPU selection, dependency installation,
training change or speculative hot-loop rewrite was introduced. This prioritizes
testing actual movement rather than changing the simulator before the approved
foot qualification produces physical evidence.

`outputs/backend-audit-nonphysical-v1/report.json` passes **944/944 selected checks
in 43 isolated shards**, zero failures/errors/skips/guard violations, in **1162.045 s**.
Peak sampled worker-tree RSS is **1692946432 bytes**, below 2 GiB. Longest shard
227.296 s is below 300 s; total is below 1800 s. This is not a green unrestricted
native repository suite. A focused 61-test evidence/timing check also passed.

The profile and regression freeze the same 224 source/config/dependency inputs.
The original two-dispatch plan still contains only its unchanged manifest, SHA-256
`ca134d30aa5c4388dd5cff9cbd0a5df68692cc6fec7a7df6acf089bbd43c93a1`.
The closed campaign remains 122 files / 42175219 bytes, historical aggregate
`9f13b8fd4bef52f4f2ce39b458ec6961bbcfd1b4001fef9971ca42257ddbb97b`.

Profile SHA-256: `532308382aead3b3f9bcf731927d171193e18968607365bff7b58025779689a4`.
Regression raw report SHA-256:
`fcd64916597552020b24be480d4ca27b336ca20678f2e253c2e6e0fc02c97b6f`.
cProfile extension-accounting limitations and the initial hardware-probe test fix
are not hidden. No earlier report was overwritten or reclassified.

The audit changes harness/test inventory, not physics. Do not run the new HEAD
against an old full-source freeze as if identical. Original qualification can use
its clean approved producer at the bound root; using the new timing harness needs
an explicitly source-bound manifest/approval with the **same remaining two-dispatch
budget**, not another budget or implicit approval. This assessment does not create
that receipt, a campaign clock, ledger, attempt or replacement plan.

## Original Audit Next Actions

1. Keep the approved two native dispatches unspent for this assessment. Resume
   their actual LF/RF qualification only on explicit execution direction with the
   appropriate frozen producer; collect the new timing split if that harness is bound.
2. Use actual source safety, touchdown, two-second loading, fatigue and readiness
   results to drive the next controller work. Connected continuation remains blocked
   and Macro 1 remains incomplete without actual continuous hand/foot climbing.
3. If learning throughput is subsequently needed, request a separate, bounded
   backend feasibility/parity pilot. Pin versions and declare batch sizes 1/16/64/256
   before scaling, compile/transfer versus steady-state timings, peak VRAM, all buffer
   overflows, CPU/device synchronization and full-controller costs.
4. Time GPU work with completion barriers/CUDA events, not asynchronous launch wall
   time. Report aggregate steps/s, per-world latency, control decisions/s and learning
   updates/s separately. Compare exact contact/capture negative cases against native
   MuJoCo before training. Do not consume the foot-dispatch budget for that pilot.

Reproduce the permitted static audit only, using a new output directory:

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python -B \
  scripts/profile_climbing_backend.py --output outputs/backend-profile-recheck --repeats 10
```

## Upstream Sources

- MuJoCo MJX implementations, parity, single-world performance and tuning:
  <https://mujoco.readthedocs.io/en/stable/mjx.html>
- MJX-JAX actual collision dispatch table:
  <https://raw.githubusercontent.com/google-deepmind/mujoco/main/mjx/mujoco/mjx/_src/collision_driver.py>
- MJWarp APIs, throughput/latency distinction, overflow and nondeterminism:
  <https://mujoco.readthedocs.io/en/stable/mjwarp/index.html>
- Isaac Lab current Newton-first install and separate hardware requirements:
  <https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html>
- Isaac Sim RTX/VRAM requirements:
  <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html>
- Warp Turing/CUDA/driver requirements:
  <https://raw.githubusercontent.com/NVIDIA/warp/main/README.md>
- JAX CUDA device and driver requirements:
  <https://docs.jax.dev/en/latest/installation.html>
- Genesis installation, device resolution, precision and fallback:
  <https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html>
  <https://genesis-world.readthedocs.io/en/latest/user_guide/configuration/initialization.html>
- Genesis MJCF model/actuator/geometry/equality translation:
  <https://raw.githubusercontent.com/Genesis-Embodied-AI/Genesis/main/genesis/utils/mjcf.py>
