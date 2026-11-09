# Stage 1 Stance Findings

Base: `ecb9b8f`. This stage trained **stances only**, never a foot transfer, route
or High-Level planner. The separate account is voluntarily **CLOSED**, with no
new resource hard stop. Step 2 was not started.

**Finding:** teacher-free PPO learned slow, contact-preserving whole-body posture
changes, but not comfortable arm-efficient support. Checkpoint 192 sustains all
eight evaluated starts and the small perturbation; its summed squared normalized
arm torque is **2.66-6.22 times zero action**. Final checkpoint 256 regresses in
stability. Neither is an arm-efficiency success or a naturalness result.

## Accounting And Safety

| Measurement | Result |
| --- | ---: |
| Granted aggregate / actually spent | 5,400 / **2,435.586164 s** |
| Active expensive time | **40 min 35.59 s** |
| Unused time | 2,964.413836 s; not permission to reopen this closed account |
| Jobs | 17: 15 succeeded, 2 preserved program failures |
| Sampled tree RSS / total-device VRAM peaks | **3.291 / 1.513 GiB** |
| Native episodes / integrated intervals | **3 / 12,750** |
| PPO environment transitions | **1,048,576** |
| PPO attempts / accepted / rejected | **1,024 / 769 / 255** |
| BC / replay-prior training | **0 / none** |
| Separate constrained-pose optimizer invocations | 18; not PPO or RL transitions |
| New resource hard stops | **0** |

Authorization `configs/stage1_authorization_v1.json`, SHA-256
`883d3aec26a5cf41027a9a9abd169bc7ddf4037e678cba50e993f50ec0791dc5`.
The independent gate passed after fixing deadline independence, live-cache races,
monitor-helper exit races, bounded SQLite contention, optimizer precharge,
checkpoint schema and held-out admission. The previous post-stop fixes were
validated offline before activation. All expensive imports, compilation, pose
search, physical preparation, training, evaluation, rendering and encoding were
charged from worker process start through verified cleanup and sealing.

The two non-resource program rejections remain sealed and charged:

- `659ad395eb50429cba344f8a4b029fc9`: a host check compared double-precision
  admitted poses with rounded float32 ROM endpoints. It now uses exact compiled
  Native limits; physical limits and existing runtime tolerances did not change.
- `4824ae4e534f484da9aabad1f9d77752`: the package manager hard-linked the installed
  FFmpeg binary. Read-only tool validation now allows those links and records
  binary hashes; writable evidence still rejects aliases and multiple links.

No earlier ledger, halt or frozen Macro 1 file changed. No paid resource, push or
merge ran. Sampling is not instantaneous kernel memory isolation.

## Task And Starts

The [preregistration](macro2-stance-stage1-preregistration.md) fixes the primary
objective: 10% lower normalized arm effort on held-out `C0_start_3`, while both
policies complete six seconds with >=99.9% contact validity, >=90% stable time,
no physical failure and final sustained readiness. That original crouched start
failed geometric admission and remains **unavailable, not passed or replaced**.
The requested lowered/backward root and pitched waist exceeded the almost-extended
arms' available reach. Extra results below are explicitly exploratory.

Three separately supervised authoring passes used the static rig, fixed original
world and constrained scratch solves, not saved teacher joint trajectories.
Initial geometric failures and startup/physical rejections remain in each bank.
Newly solved non-C0 sources explicitly retain the fixture's existing 1 micrometre
initial compression convention once; no force-based tuning or threshold change.
Small root/waist and declared pelvis-turn proposals were added under new IDs.

Final authoring proposed 17 admitted unoptimized starts and five comparison
candidates. Real 2.5-second GPU preparation plus six-second zero holds accepted
**eight starts: six training, two held-out, across two contact configurations**.
Those configurations are C0 and an independently authored static stance with LF
already on the existing foot target. No transition between them was trained.
Two separate candidate poses also survived. All rejected starts were published
before the accepted bank was frozen for PPO; none were silently filtered later.

The task retains the free root, 25 motors, original unilateral box shoes, hand
point grasps, friction, capacity, ROM, rate, acceleration, actual-speed and slip
limits. It uses NativeCCD device collisions, not fake contacts or support forces.
Grip channel 25 is zeroed; all 25 motor reference-rate channels remain free.
Readiness does not end an episode early. Metrics integrate every active native
physics interval and distinguish applied contact evidence from fresh endpoints.

Scripted components are the bounded reference-rate integrator, original joint PD,
fixed per-start motor feedforward, legitimate source admission/preparation and
reset distribution. PPO supplies the reference-rate actions. The 552-feature
observation includes current physical/controller state and declared reset context;
there are no desired optimized-pose labels, replay actions or imitation updates.
Preparation resets are fresh static episodes, not history-preserving handoffs.

## Teacher-Free PPO

Job `8d6f0f0360c841c7bb33cf739f396856`: seed 0, 32 worlds, horizon 128, 256 cycles,
two epochs/two minibatches, learning rate 1e-4, initial standard deviation 0.05,
gamma 0.995. Only fresh scratch PPO ran. Checkpoints include policy, normalization,
optimizer, RNG and counters, not dynamics restart state.

The reward credits low effort only with both contact epochs valid and a sustained
stable readiness window. It penalizes summed squared arm/all-motor normalized
torque, motion, a mild symmetric near-ROM envelope, filtered acceleration, work,
action changes and failures. It rewards neither maximum vertical foot force nor
straight arms, prescribed yaw or imitation. Physical hold completion alone is
not declared successful learning.

Training recorded 3,195 completed-hold events and 298 physical-failure events.
Those are training events, not independent policy qualification. The final
32-cycle block deteriorated to 149 failures. Checkpoint 192 was additionally
evaluated because its aligned training-reward block was best, with nine failures.
That selection was retrospective but based on training logs, not held-out results;
both snapshots and the final regression are retained.

| Frozen Snapshot | Unperturbed Physical Completions | Valid Stable Holds | Arm-Efficiency Wins |
| --- | ---: | ---: | ---: |
| Zero reference-rate control | 8/8 | 8/8 | Comparator |
| PPO checkpoint 192 | 8/8 | 8/8 | **0/8** |
| PPO final checkpoint 256 | 4/8 | **0/8** | **0/8** |

Frozen evaluation never adapts normalization or runs an optimizer. Zero, PPO and
the candidate-reference comparator start from the identical prepared GPU state,
reference, fatigue, contact assignment and horizon for each case. Native hybrid
holds are separate cross-backend feasibility checks, not falsely bit-matched
policy results. Zero rates with this same fixed stance prior are also equivalent
to holding that prior's reference; these are not two independent GPU baselines.

## Mechanical Results

Effort `U` is time-mean **sum** of squared torque/capacity over ten arm motors;
`A` covers all 25. These are dimensionless proxies, not metabolic expenditure.
The force columns are signed vertical forces on the actor. Foot share is the
fraction of measured net vertical support, not a maximum-force objective.

| Held-Out Start / Arm | U | A | Foot / Hand Vertical N | Work J |
| --- | ---: | ---: | ---: | ---: |
| C0 start 7, zero | 0.006490 | 0.57609 | 696.86 / 71.27 | 1.43 |
| C0 start 7, PPO192 | **0.040390** | 0.51602 | 721.79 / 46.34 | **30.35** |
| LF start 11, zero | 0.011892 | 0.65541 | 697.91 / 70.22 | 1.08 |
| LF start 11, PPO192 | **0.035893** | 0.65191 | 718.95 / 49.21 | **39.34** |

On C0's held-out start, PPO reduces all-motor effort by 10.4% while increasing arm
effort 6.22 times. Foot support share rises from 90.72% to 93.97%, yet arm torque
gets worse despite lower hand force. This directly demonstrates why neither
maximum foot loading nor lower hand-force norm is a sufficient arm-effort goal.
On the LF held-out start, arm effort rises 3.02 times for only a 0.53% all-motor
reduction. Neither result clears the stated research objective.

PPO192's held-out pelvis displacement is about `(+53,-36,+33)` mm in C0 and
`(+28,-62,+43)` mm in LF. All unperturbed intervals remain under the readiness
speed thresholds, but this is controlled movement, not a static optimum. C0's
filtered joint-jerk RMS is 1.09 versus 0.60 rad/s^3 for zero; raw jerk is about
27.6 versus 24.1 rad/s^3 and includes contact/float32 numerical noise. Joint-level
torque-square integrals, applied/endpoint support vectors, root/pelvis motion and
slip extrema remain in the raw evaluations. Learned slip peaks stay below the
original 0.01 m/s bound; more slip/work is not promoted to comfort.

Repeat evaluation applies the same deterministic 0.1-second, 5%-capacity waist
motor pulse at two seconds to every comparator, never a root wrench or state
kick. Zero and PPO192 both sustain 8/8 and regain the required continuous ready
window at 2.602 s, the earliest sampled recovery endpoint after the pulse. This
weak perturbation does **not** establish a recovery advantage over zero or large
external-push robustness.

The learned shoe yaw varies meaningfully, around 6.5-6.8 degrees on the illustrated
starts, versus roughly 0-0.10 degrees for zero. No orientation was prescribed.
This is not inside/outside edging certification: regional loaded edging and its
arm-efficiency benefit remain unqualified, preserving the earlier B limitation.

## Independent Pose Design

Constrained local searches explored neutral-facing and left/right pelvis turns,
with fixed contact geometry, root balance, friction, capacity and motor bounds.
Candidates are admitted feasible finalists, sometimes with unsuccessful optimizer
termination; they are **not global optima**. No live state, force or controller
trajectory was adopted, and no candidate trained PPO through imitation.

| Pose / Baseline | Native Hold | U | A |
| --- | --- | ---: | ---: |
| Original C0 hybrid baseline | 8.5 s, valid | 0.006343 | 0.58722 |
| LF start 8 hybrid baseline | 8.5 s, valid | 0.012298 | 0.66746 |
| Neutral comparison candidate | 8.5 s, valid | **0.011792** | **0.48542** |

Each Native run used 4,250 metered intervals including 2.5 seconds preparation.
The first C0 summary includes one extra boundary interval in its scoring mean
(6.002 s); later runs use the exact six-second interval-start window and preserve
per-interval samples. All-Native-interval QualityMeter evidence is also retained.

The neutral candidate reduces total effort about 17.3% but increases arm effort
about 85.9%, so it is a validated comparison pose, **not an ideal teacher**. One
LF right-turn candidate also sustains the GPU protocol but was not Native-tested;
the three Native slots are exhausted. C0 turned candidates slip during preparation.

Attempting a bounded joint-reference approach to the static optimized poses from
the *matched original starts* is not generally safe: C0 cases hit the actual-speed
gate around 0.38 seconds, and several LF cases hit actual ROM. Only one of eight
approaches meets the stable-hold criterion. Static feasibility is not transition
feasibility and is not readiness for weight shifting.

## Videos And Reproduction

- [Three-panel zero / learned / Native hybrid comparison](../../outputs/macro2-stance-stage1-v1/8179863478b44a10a4bfcde2c20a70bd/comparison.mp4), C0 start 0.
- [Learned-only stance policy](../../outputs/macro2-stance-stage1-v1/8179863478b44a10a4bfcde2c20a70bd/learned-only.mp4), the same physically valid six-second rollout.
- [Held-out zero / learned comparison](../../outputs/macro2-stance-stage1-v1/c6331a96b71540e9b591819a89a8033d/comparison.mp4), C0 start 7.
- [Held-out learned-only video](../../outputs/macro2-stance-stage1-v1/c6331a96b71540e9b591819a89a8033d/learned-only.mp4).
- [PPO curves](../../outputs/macro2-stance-stage1-v1/analysis-v1/learning-curves.svg) and [all 256 raw cycles](../../outputs/macro2-stance-stage1-v1/analysis-v1/learning-curves.csv).
- [72 matched measurement rows](../../outputs/macro2-stance-stage1-v1/analysis-v1/measurements.csv), including failures and perturbations.
- [Validated pose references](../../outputs/macro2-stance-stage1-v1/analysis-v1/pose-candidates.json), explicitly not used for imitation.

Videos show sealed physical states at 30 fps with literal past-sample timing,
one shared union camera, labeled frozen endpoints and verified encoded frame
counts/duration. No interpolation, actor, dynamics or force reconstruction runs
during export. Native panels are explicitly cross-backend. Each export's
`result.json` binds input hashes, tool versions/hashes, commands, camera and sample
indices. Videos do not independently certify contact forces or naturalness.

The selected learner is training job `8d6f0f0360c841c7bb33cf739f396856`, directory
`checkpoint-0000000192`. Frozen evaluation `3a69474dde0843c3b185b03f0fef699b` records
all eight starts; `9efeb75583c24fcb83058a887d91cc58` records the pulse comparison.
Do not execute these commands through the closed account again. Read-only analysis
can be reproduced into a new analysis directory with `scripts/summarize_stage1.py`.

Final report SHA-256:
`804bac6b6910f4001e7b9e90f4fc378f635aad20f24ebbc885a0ec03f6a24dde`.
Final ledger SHA-256:
`033ecdfcb3c1cb81995ddebd5c2c3f19350b2bad45fbd219c60258dfbad6479f`.
Analysis verifies all 1,184 sealed files and all 22 historical pins without
write-capable access to closed ledgers. Outputs remain local, not tracked binaries.

Final offline verification passed **145 tests**: 75 CPU-JAX/math/fake-owner/display
contracts, 16 guarded mock pose-authoring checks and 54 synthetic supervisor tests.
No Native integration, GPU backend, real optimizer or rendering was resumed after
closure. CSV counts and SVG syntax were checked, admission is blocked by the
immutable closure marker, and active/frozen worktrees are left clean after commit.

## Step 2 Gate

**Not ready.** Physical stance feasibility and a real teacher-free control policy
are demonstrated, but comfortable arm-efficient control is not. Zero is already
strong on these starts; the available candidates do not demonstrate a large arm
efficiency gap, and the primary crouch was geometrically invalid. This limits the
task's conditioning as an arm-efficiency curriculum, not just PPO's performance.

Further Stage 1 research should establish reachable, physically sustained starts
with a measured arm-efficiency gap; calibrate the effort/whole-body tradeoff; and
use independently selected validation criteria for checkpoint retention. Static
poses need safe stance-transition control before weight shifting. Those are
future proposals, not execution or Step 2 authorization. One seed, near-neighbor
held-out postures and a small motor pulse do not establish morphology, route,
long-duration, Native-policy or naturalness generalization.
