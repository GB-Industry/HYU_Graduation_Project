# Macro 2 GPU Infrastructure

Date: 2026-11-04. Starting revision: `9a3acae`.

## Status

Working batched GPU physics, device-side climbing mechanics, JAX PPO, checkpoint
restore, hierarchical command interfaces and grant-gated deployment code are
implemented. This is not a qualified learned climbing agent or completed Macro 2.

**Local GPU account `macro2-gpu-v1` is HALTED.** A final rerun completed its worker
but the watchdog reported `Watchdog helper process cap`. The supervisor rejected
that run. No GPU jobs were dispatched afterward, no halt was cleared, and no
time/count was refunded. There are no surviving owned workers. All five previous
ledgers, four previous authorizations, and the historical sticky-stop file retain
their pinned bytes. No paid compute, cloud instance, rental API, upload, or new
standalone Native qualification campaign was used.

The older successful controllers, failed learned-policy results and uncertain
upper charges are unchanged. New work uses an isolated `.venv`, never the shared
Stage6 environment or the closed Native accounts.

## Architecture

| Candidate | Actual result | Decision |
| --- | --- | --- |
| MJX-Warp through MJX/JAX | Real unchanged BASE XML stepped on GTX 1660; full environment and PPO subsequently executed | Selected with an explicitly recorded analytic BOX/BOX collision option |
| Direct `mujoco_warp` | Real model stepped; 16-world captured source-physics trials measured 20,220 physics steps/s | Viable alternative, but this number excludes contacts/rewards/controller/learner; no direct-Warp RL throughput claim |
| MJX-JAX | Installed implementation rejected ELLIPSOID/BOX collisions | Rejected without deleting colliders or changing collision masks |

The actual model has 358 retained eligible collision pairs. The original XML has
`nq=32`, `nv=31`, 25 direct hinge motors, an unactuated floating root, 74 geoms,
eight switchable hand point-connect equalities, and no XML sensors. Feet use
ordinary collision support, not attachment constraints. Actuator dynamics are
NONE. The 2 ms clock, implicitfast, Newton/100 iterations, `1e-10` solver tolerance,
pyramidal friction, explicit shoe friction pairs, geometry and original limits
are retained. Software sensors read actual constraints and contact forces.

BASE XML SHA256:
`5f41a34db2ae0deba80b1e55dfc06a9dd6204f7844f8e72d0c0fa31a6f3e992c`.
Known +5% XML SHA256:
`39e54f21734d3fe68cc715e0d0b379be939670f83ccbe6f97bf84ed42b21f0ce`.

JAX avoids a GPU-to-CPU observation/action roundtrip through the existing CPU
PyTorch runner. The new learner ports the PPO mathematics, not the old environment
or checkpoint ABI. Direct Warp could use CUDA PyTorch through zero-copy Warp
interop, but a CUDA PyTorch learner and its stream/graph integration were not
installed or benchmarked. The existing CPU PyTorch infrastructure remains intact.
MJX-Warp FFI graph capture and compilation costs are measured, not assumed free.

Runtime: Python 3.12.13, MuJoCo/MJX/MJWarp 3.14.0, Warp 1.17.0, JAX/CUDA12 0.8.2,
Optax 0.2.8, NumPy 2.5.3, psutil 7.2.2. The complete transitive hash lock is
`requirements-gpu.lock`, SHA256
`2c9d89c10d2dffa7aca20e922c20012316b433f7556427b72df1c556754ace03`.

## Environment

`src/boulder_v1/gpu_env.py` owns batched physical and task state. The hot path has
no per-world Python stepping, IK, geometry query, support optimizer, NumPy contact
dictionary or host observation transfer. Shared Warp contact pools are reduced
by world ID. `Data.where` is used inside vmap rather than incorrectly broadcasting
or resetting shared contact buffers with generic tree operations.

- Actions: 25 normalized reference rates plus designated-hand grip intent.
- Reference speed/acceleration: 0.5 rad/s and 2 rad/s^2, with discrete ROM braking.
- Motor-only impedance plus a fixed source-preload bank; no root/contact forces
  are injected. The historical whole-route teacher is not secretly called.
- Source preparation performs bounded Native scratch solves once per compiled
  profile, not per world or per action. Actual two-second warmup is GPU integration,
  not state adoption from a historical sparse recording or an equilibrium claim.
- Hand capture checks 1 mm site/surface gaps, 0.05 m/s relative speed, facing,
  penetration, and a separate candidate equality solve with capacity admission.
- Applied and separately refreshed endpoint forces remain distinct. Applied point
  velocity uses the preintegration Jacobian with endpoint qvel, not stale cvel.
- Fatigue updates once per committed interval from applied load/base capacity;
  detached recovery does not reset stamina. Overload/invalid support fails.
- Foot acquisition needs both-epoch >5 N support for 0.1 s after real separation;
  loading needs two continuous seconds. Readiness needs 0.5 s. Mere touchdown or
  proximity cannot satisfy success. Old-source recontact remains forbidden.
- Actual ROM, speed, quaternion, motor torque, unexpected contact, slip and
  undeclared-force guards are enforced. Buffer overflow is an operational abort,
  not a physical-failure training sample; its rollout is discarded before Adam.
- Resets are selective, fresh admitted episodes. Reference history, fatigue and
  native state persist across skill handoffs inside an episode.

The observation ABI has 465 float features: root/joints, accepted reference/rate,
physical profile, actual limits, target/skill context, hold assignments, real
contact presence, loads, slip/friction utilization, capacity/stamina and timers.
BASE, compact and known +5% profiles use separately compiled model buckets. This
is not arbitrary heterogeneous morphology mutation within one model batch.

Explicit approximations: float32 guard quantization allowances are 2e-6 for ROM
and quaternion norm, and 1e-4 N for force bookkeeping. These do not grant Native
qualification. Foot source clearance uses a conservative 15-axis box SAT gap,
not Euclidean distance at edges; both-epoch contact absence is still mandatory.
The source torque bank is not the historical adaptive support-feedback controller.

Current executable curricula are stance, transfer and route. Weight shift,
unloading, liftoff, landing and loading are physical transfer subphases, not
separately trained or independently validated skill policies.

## Physics Comparison

Native CPU MuJoCo retains its original settings and is the evaluation oracle.
Short diagnostics use matched float32-representable initial states and identical
control/equality sequences, with independent Native and GPU applied/endpoint
force measurements. There is no sparse-state continuation or Macro 1 inheritance.

| Profile, selected analytic BOX path | CPU intervals | Max qpos component error | Max qvel component error | Max foot normal error | Max hand load error |
| --- | ---: | ---: | ---: | ---: | ---: |
| BASE | 64 | 7.45e-6 | 7.92e-4 | 0.0151 N | 0.855 N |
| Known +5% | 32 | 8.53e-5 | 0.00688 | 0.0104 N | 12.811 N |
| Compact -2% limbs | 32 | 1.75e-6 | 0.000394 | 0.0112 N | 0.292 N |

qpos components use MuJoCo's metres/radians/quaternion conventions; qvel uses
metres/s or radians/s. Declared component tolerances were 0.002 and 0.05,
respectively. Torque error was below 3.6e-6 Nm. All three selected tests passed
the predeclared tolerances, supporting-hold decisions, capture-admission decisions
and equality activations. Contact manifold counts are not bit-identical. Candidate
recapture at tick 17 was rejected, not counted as a successful transfer/capture.
The longest comparison is only 128 ms; full transfer fidelity, weak-friction
stress, long fatigue evolution and learned-policy Native qualification are pending.

The default convex BOX/BOX path missed both +5% shoe contacts at one transition:
Native penetration was about 14 um with up to 68.55 N support, while GPU had no
contact. Velocity error reached 0.2234, failing the 0.05 tolerance. Tightening CCD
tolerance from 1e-6 to 1e-8 did not help. Selecting the backend's analytic BOX/BOX
primitive path fixed this diagnostic without moving holds, changing shapes,
loosening contact gates, or changing the Native oracle. GPU `disableflags=131072`
versus Native `0` is recorded as an explicit runtime option override in every
current environment contract. Other collision types remain enabled.

BASE's default-path manifold disagreement involved two palm/sphere contacts at
roughly -6.52e-8 m with <0.63 N normal force. This is not described as exact contact
parity. Detailed differences and all failed option comparisons remain in results.

Selected parity jobs: `4adad3505a414b74a45df060c917d85a` (BASE),
`2c4aff1d9c044f1ba5ccfd2428247f1d` (+5%),
`5b97ba559fb241c08a79625d6fde4ed4` (compact).
Failed default +5%: `eea710fff07a4e73a5ccaec9af82207d`;
failed tighter tolerance: `7fe80a9ae73841c6a44ca14d35d1e7a5`.

## Throughput

GTX 1660 6 GiB, driver 580.173.02. This is the last completely sealed selected-
collision matrix, with identical BASE model, 64 decisions/world, ten 2 ms native
intervals/decision, and an untrained deterministic neural policy. All measurements
include controller, physics, contact/force epochs, fatigue, observations, rewards,
termination, selective-reset logic and inference. This is not physics-only SPS.

| Worlds | Environment decisions/s | Aggregate simulated s/real s | CPU tree peak GiB | Total device peak GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 42.83 | 0.857 | 1.682 | 1.222 |
| 16 | 594.96 | 11.90 | 1.692 | 1.301 |
| 64 | 1,817.77 | 36.36 | 1.716 | 1.341 |
| 256 | 3,593.79 | 71.88 | 1.794 | 1.625 |
| 1024 | 4,497.78 | 89.96 | 2.045 | 2.880 |

One warmed measurement per batch, not confidence intervals. Worlds share a
profile and initial state; these short stance workloads do not establish random-
profile, frequent capture, recovery, or whole-route training throughput. No A100,
RTX 3060, 4096-world or multi-GPU performance is claimed. This is not a matched
speedup comparison against the historical, much more elaborate CPU controller.

At 1024 worlds: tracing/lowering 2.773 s, XLA compilation 15.607 s, first execution
including graph capture and warmup 14.905 s. Separate warmed single-batch costs:
one physics interval 15.601 ms, contact/observation 4.579 ms, inference 0.221 ms.
Those microbenchmarks are not additive attribution of the full-loop wall time.
CPU usage is recorded in one-core percentages, not whole-machine utilization.
Each report also records explicit host synchronization/observation-transfer time.

Matrix job IDs, in row order:
`94424c623d4e4553a45937b8cefda502`, `28408fe4ff264cdcaf5957008e12ca1a`,
`4902d326e461423ab67d3c1c83ebc692`, `0a0dc2b896074aba8998f056242d9b73`,
`8e69163bd7ca47da810b5472379c5227`.
The final 1024 result SHA256 is
`772b8d59f833b37a40aa41ca18f7c793f9208f66a674b20cc632930ec78f020e`.

These are development-snapshot measurements: each request pins its actual source
hashes, not a claim that every result used the final commit. A subsequent loading-
clock correction prevents credit before actual separation. Current-clock reruns
sealed at 1 and 16 worlds (`a8d57d40dd9947d38985aa3b71adfa08`,
`3be560d853d04a4ca1a7a7aae4d80376`). The following 64-world worker result is retained
but rejected by its supervisor; no newer complete matrix is claimed. Earlier
uncommitted prototypes have hash inventories, not a complete archived Git history.

## Learning And Hierarchy

The plain JAX/Optax actor-critic uses two 128-unit tanh layers, stable squashed-
Gaussian likelihoods, initial std 0.05, bounded motor actions, duration-aware GAE,
frozen rollout normalization, shuffled PPO minibatches and gradient clipping.
Each Adam proposal checks finite values and full-rollout analytic KL before
committing either parameters or optimizer moments. Default learning rate is
1e-5 and mean KL ceiling 0.02.

Actual GPU smoke: 16 worlds, two 8-decision rollouts, 256 transitions, two accepted
Adam proposals, max proposed KL 0.000521, and exact checkpoint roundtrip. This
earlier smoke used the original collision path; it is not post-switch training
qualification. Its job is `44c1212203df45fe95747c1db11fe7f3`. An earlier 3e-4 smoke
rejected both proposals at KL 0.4656; that negative is retained separately. Total
actual proposals across this account: four, two accepted and two rejected. This
is not substantial RL, successful learned climbing, or a BC/PPO comparison result.

Scratch, explicitly BC-initialized PPO, and residual RL are executable library
modes. BC requires a hashed, episode-split, ABI-matched validated demonstration
manifest; collection and fitting costs stay separate. Bare historical trajectories
are rejected. A validated exporter for the new 465-feature ABI is not yet supplied.
Residual baselines are explicit pure action hooks, never secret attachment changes.
The historical hybrid remains available as a teacher/baseline, not a GPU-native
controller port. The external CLI currently exposes scratch only.

High-level `command`, `command_discrete`, `high_level_mask` and `skill_snapshot`
preserve contact/skill, profile, completion/failure and recovery boundaries. A busy
skill cannot be preempted by a new edge request. WAIT continues the current skill;
an invalid capture is retryable within physical time limits, while a terminal
guard failure requires a fresh admitted episode, not resurrection. The eight-hold
fixture has 33 flattened limb/hold/WAIT actions. Historical nine-hold/37-action
checkpoints are rejected as a different ABI. No High-Level PPO was trained.

## Accounting And Remaining Gate

33 jobs: 30 completed diagnostics, three failed, zero uncertain. Completed
diagnostics include expected backend incompatibilities, not 30 climbing successes.
Charged active start-through-cleanup runtime: **1075.972006 s / 2700 s**. CPU oracle
integration: 352 intervals. GPU submitted intervals and policy decisions are
separately reported; early prototypes did not fully meter policy decisions, so
legacy counter sums are not presented as complete aggregate GPU action counts.

Peak sampled process-tree RSS was 2.0455 GiB and total-device VRAM 2.8799 GiB.
These samples do not prove continuous usage or identify an unexpected helper.
The final job `7c53fcbcc47e4fc68781daf6e5f3187c` returned code zero but was **failed**
with `GPU watchdog: RuntimeError: Watchdog helper process cap`. Its original
monitor did not retain the offending helper PID/executable. A transient accounting
race and a real extra descendant cannot be distinguished retrospectively. The
run is not exonerated. PID/PPID/executable/command snapshots are now added for
future stops and unit-tested, but no live GPU retest or halt reconciliation ran.

The halted GPU ledger SHA256 is
`b7b7f00e00824aadbad22fc7864a69c9b2ebe4a25c1d2fb3d86a3376918ada11`.
All sealed result/artifact hashes were verified read-only. The old accounts remain
unchanged. Unused local time does not override this new halt.

80 new nonphysical tests cover mechanics, contact epochs, braking, loading clocks,
hierarchical masks, PPO/BC/checkpoints, operational aborts, supervisors and pull-
only artifact verification. Another 83 existing budget/export/renderer regressions
passed with Native integration guards installed and zero guard violations; these
163 selected tests are not the full repository's physical qualification suite.
The isolated runtime's 36 installed packages passed `uv pip check`.
Docker image build was not verified because access
to the local daemon socket is denied. Full image digests/OS snapshot locking,
remote boot, artifact network transfer, Native policy-evaluation adaptation,
long contact transitions and large training remain unverified.

See [deployment contracts](../../deploy/gpu/README.md) and the single consolidated
[resource proposal](../superpowers/plans/2026-11-04-macro2-gpu-training-resource-proposal.md).
Neither document authorizes new execution or paid spending.
