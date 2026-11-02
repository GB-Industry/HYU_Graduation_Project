# Macro 2: Adaptive Natural Motor Control

The historical pre-approval plan below was subsequently authorized at `aa869db`.
The integrated cycle then stopped at its conservative cumulative wall ceiling
before any supervised worker launch. See
`docs/verification/macro2-integrated-development-stop.md`; the new native owner
and resource supervisor remain unverified drafts, and no learning was run.

## Authority And Current State

Base: `b20be17585041e6558db4be42f48ad0c7bb8a925`.
Worktree: `/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural`.
Branch: `feat/adaptive-natural-climbing`.

This is one macro development cycle, not a new milestone or permission request
for each experiment. Ordinary edits and inexpensive nonphysical verification are
authorized. **New native campaigns, teacher collection, training and GPU work
are not yet authorized.** The old natural-climbing grant/ledger is not reused.
`configs/macro2_resource_proposal.json` is a proposal with all authorization
flags false. Approval must bind its exact SHA256 before an execution dispatcher
is enabled. No paid compute, push, merge, shared-runtime mutation or destructive
migration is authorized.

Proposed resource JSON SHA256:
`eb688387162a588e613b3004ab0bd00698396ca8386c6c215ccf7bb6795841ee`.
Experiment protocol SHA256:
`9fdd47fe89c59da43a58c4c816ab4a051e2a1b03eb8c88db72984de863781029`.

Implemented before approval:

- Reference-only pins and an independent standard-library baseline verifier.
- A preparatory motor-action/observation/reward ABI and bounded reference adapter.
- Physical profile grouping, frozen experiment splits and one resource proposal.
- Focused native/actor/I/O/child-guarded tests.

**Not implemented or claimed yet:** a live motor Gym environment, a new native
step owner, a dispatch budget ledger, exact low-level teacher data, a continuous
PPO trainer, trained weights, GPU parity, or improved physical behavior. These
require the proposed approved development cycle. Reference algebra passing does
not qualify a new physical controller.

## Frozen Functional Baseline

The successful four-transfer LF -> RH -> RF -> LH controller is **reference
impedance**, not the unsuccessful experimental native-response QP backend.
The latter may be a teacher or optional safety experiment, never a required
per-action admission oracle. Do not infer QP qualification from the ascent.

The read-only original archive is
`../boulder_prototype-functional-climbing/outputs/natural-climbing-v1`.
`configs/macro2_baseline.json` pins 32 files, both producers and all 45 controller
sources at the base Git commit. The independent verifier checks receipt payloads,
file hashes, journal links, scene/route/model/trajectory identities, native/fatigue
counts, physical guard summaries, exact continuation, readiness and hand peeling.
It also verifies the stored three-video timing/identity references and retains
the +5% limb negative. It does not import application/native code, load NPZs,
decode videos, rerun physics or promote a historical claim into fresh evidence.
No old artifacts are copied, rewritten, chmodded, resumed or relabeled.

Historical scope: baseline 2 ms / 1 ms ascent gains 88.959 / 88.965 mm, with
23,926 / 47,846 native intervals and one fatigue update per interval. The three
videos all depict the 2 ms run. The +5% profile fails a local airborne leg-only
reference search; it is not proof of physical impossibility. Fresh independent
baseline runs at both clocks are included in the proposed budget.

## Architecture Decision

Existing `BoulderEnv`, MaskablePPO and profile BC select complete limb/hold
transfers. They do not learn joint control. Every macro action still invokes
planning and a long transfer owner; reusing this action ABI would preserve the
bottleneck. The old 37-way categorical actor and 42 macro demonstration rows
are not compatible motor-policy checkpoints or low-level action labels.

Build a new skill-conditioned native owner beneath those planners. A policy
decision lasts 20 ms: ten 2 ms or twenty 1 ms intervals. Initial experiments use
the original physical gains and torque capabilities, with 25 normalized desired
reference-rate channels plus one designated-hand grip request. `motor_skill.py`
projects only motor references through the existing 0.5 rad/s, 2 rad/s^2 and
discrete braking-ROM bounds. It preserves previous unactuated reference values,
does not use IK/QP/support allocation, and does not write live state or contacts.
Zero action brakes from actual accepted reference history instead of resetting
its rate. Requested and issued actions/projection costs are logged separately.

The grip scalar has release (<-0.5), hold and capture (>0.5) intents. The future
owner permits only the designated moving hand and declared target. Foot actions
cannot create attachments. Actual grasp acquisition, maintenance, fatigue and
release remain owned by `GraspManager`; an action bit is not a contact.

### Native Ownership

Use `make_natural_fixture` and explicit source admission/preload as an initial
source bank. Count native source settling and all failed reset starts. Supported
boundary curricula may be introduced only as declared episode-start conditions
with complete state/owner provenance and fresh physical admission; never reset
inside an evaluated route or silently teleport to a demonstration frame.

At each native interval:

1. Check sticky approval/resource state, fixed model identity, finite state,
   undeclared force channels and the current required-support configuration.
2. Process permitted contact-event intents; generate a bounded motor reference
   without an online whole-transfer planner. Initially compare cheap posture
   feedback, cached/cadenced feedforward and zero feedforward. Estimated forces
   are never injected, and feedforward cannot silently span a contact change.
3. Issue complete 25-motor impedance targets and pre-step grasp guards.
4. Take exactly one native interval. Verify clock/warnings, commit issued history
   for the completed interval, and update fatigue exactly once from applied
   native reactions before any release or cooperative resource stop.
5. Check applied and fresh-endpoint contacts/forces, actual ROM/torque/speed,
   unintended support, identity, slip and separation. Fresh scratch is never
   adopted into live data. Failure terminates the episode, not a hidden reset.
6. Gate capture through native trial activation and its fresh reaction/capacity
   epoch. Sample physical event timers/readiness once per owned native interval.
7. Emit fresh endpoint observations and measured reward/cost integrals.

Post-`mj_step` live FK can be stale; do not compute reward/goals from it without
fresh kinematics. Applied and endpoint force solves are distinct. A global budget
stop must not throw between a completed native interval and required fatigue
bookkeeping. The external supervisor remains necessary for blocked library calls.

Do not reimplement the existing expensive transfer closure wholesale. Profile
native integration, contact/fatigue, observation, controller, safety, recording,
reset and optimizer overhead separately. A fast owner is a new controller and
must be validated against the frozen owner before throughput claims.

### Observation ABI

The ABI exposes joint position/velocity, root 6D orientation/velocity and gravity,
accepted reference position/rate, compiled motor limits/ROM, 13 active physical
profile parameters, designated goal/phase, local target and four contact-anchor
frames, actual end-effector positions, required-support flags and contact timers.
It also includes measured hand/foot states, availability, previous action and
native clocks. See `OBSERVATION_SHAPES` for exact shapes.

Hand-state columns: load N, effective capacity N, stamina and attached-valid.
Foot-state columns: normal N, tangential speed, friction utilization and sole
alignment. Contact-state columns: source contact, target contact, supporting/
valid attachment, and measured source separation. Contact timers record source
separation and uninterrupted target support durations. Clocks record episode
elapsed, contact-mode elapsed and remaining task horizon. Frame anchors are
explicit intent metadata, not proof of a contact; availability differs from
active contact, and a measured detached hand is not missing/corrupt data.

`observation()` validates/copies supplied fields; it cannot establish their
physical truth. The owner must fill them from native measurements and declared
intent. No invented zero fallback is allowed for unavailable required data.
The observation is partially observed, not a complete MuJoCo restart state;
use a short history or recurrent comparison if needed. Fit normalization on
training data only. `power_scale` is currently unused by dynamics and is excluded;
profile names are not capability channels or held-out identity.

### Reward And Outcomes

The preparatory reward has duration-consistent potential shaping with
Phi=-0.25*distance and gamma=0.999 per 20 ms, plus measured time, absolute joint
work, filtered acceleration, action-change, slip and fatigue costs. It pays an
outcome bonus only for independently proven success/failure. Distance zero,
reference progress or predicted contact never awards task completion. Actual
partial action duration determines discount and cost. Tests reject nonfinite
costs and positive stationary/failure shortcuts within the declared 2 m envelope.

Operational abort is not an RL transition. External rollout truncation retains
bootstrap potential; task-terminal success/failure zeros the next potential.
Declare intrinsic deadlines, observations and bootstrap semantics before
training. A skill-transition reward must use an explicit route-level convention
without a potential discontinuity or repeated bonus for recapturing the same
hold. Keep target progress monotonic at the task supervisor, not by altering
physics. This pure math is not an authorization or physical-success detector.

## Demonstrations And Learning

The old sparse trajectory contains qpos, qvel, ctrl, equality activation, time
and move index at approximately 20 ms plus event boundaries. It lacks complete
causal policy inputs, requested/shaped reference actions and per-interval fatigue
history. Endpoint `ctrl[t]` is not automatically the next action for endpoint
`qpos[t]`. Do not manufacture a BC dataset or exact dynamics reset from it.

Use it first as provenance-bound motion/goal material. Under approved execution,
collect a small exact teacher set with pre-action observations, requested action,
issued reference/rate/torque, contact changes, force epochs, fatigue, next state
and terminal/bootstrap labels. Record all source intervals and any rejected
commands. Keep original time/contact chronology; reduce imitation weight on
stationary teacher samples instead of teaching mandatory pauses or editing
native timestamps. Teacher-tracking performance is not goal generalization.

The dense legacy controller still does not emit this new 20 ms held-rate action.
Convert cached/teacher reference material into the new action ABI and execute
that teacher through the new owner before collecting its causal labels. Its
tracking/physical success is a new experimental result, not guaranteed by the
old demonstration. Do not label legacy torques or an unexecuted inverse action
fit as exact actions of the new policy.

Compare a nonlearning motor/event baseline, BC only, scratch goal-conditioned
continuous PPO, BC+PPO, and an explicit-profile-channel ablation. A small CPU
actor/critic is the initial choice; use a distribution/log-probability pipeline
consistent with issued bounded actions and audit projection/clipping. The old
categorical actor is not silently loaded. Actual model limits remain visible to
the ablation, so it tests the extra profile channel, not whether the policy has
all capability information removed. RL superiority is a hypothesis.

## Physical Evaluation And Continuity

`configs/macro2_experiment_protocol.json` defines profile tuples, fixed worlds,
known challenges, seeds, comparator selection and bounded evaluation allocation.
There are twelve frozen held-out cells: four profile-only, four world-only and
four joint. Profile identity uses physical fields, not names. Timesteps, cameras,
frames and random seeds are not environmental holdouts. The already-inspected
+5% limb case is a trainable known challenge, never a blind held-out success.
Hold locations are fixed independently of the current morphology.

Select checkpoints and the learned family on validation only, then freeze the
test bank. Source-admission failures, controller search failures and incomplete
coverage remain in the denominator/report. No test-driven tuning or silent
replacement of difficult cells is permitted. Report per-profile/world success,
hard violations, contact/fatigue stability, native duration, actual jerk, work,
learning curves, seeds and descriptive uncertainty, not just training return.

The new continuous handoff protocol is explicitly distinct from legacy per-move
stop/readiness. It keeps real capture/separation, >5 N admissible foot support,
friction/slip/ROM/torque/root constraints and final 0.5 s readiness. Require 0.1 s
persistent target foot support for acquisition and 2 s genuine loading evidence;
those physical timers may overlap later supported movement rather than imposing
an unnecessary fixed pause. Reset timers on invalid support. Do not claim an
unchanged legacy per-transfer contract when omitting intermediate stops.

Compare route results under matched physical initial/goal conditions, label both
handoff protocols, and report source/setup and movement durations separately.
Targets, not guarantees: >=25% route-duration reduction, >=15% filtered jerk-RMS
reduction, no >10% work increase and no success/safety regression. Report raw
native jerk plus the declared 50 ms physical-time filter; filtering does not
erase contact impulses or certify smoothness. Historical comparison alone is
insufficient: rerun the frozen algorithm and nonlearning comparator on the same
case bank. If learning loses, retain the strongest validation-supported fallback.

## Throughput And GPU Gate

The old successful 2 ms loop took about 571 wall seconds, with only 1.38 seconds
inside raw CPU `mj_step`. Old macro PPO achieved only hundreds of whole-transfer
decisions per hour. Neither number predicts low-level RL throughput.

First benchmark the thin CPU motor owner, reset cost and learner-inclusive
collection. Up to four CPU environments use one native thread each, with a
two-thread learner. Shared Stage 6 dependencies remain read-only. Any new
dependencies use an isolated Macro 2 environment with a pinned lockfile.

The GTX 1660 has 6 GiB; device discovery is not GPU physics qualification.
Within the proposed bounded pilot, test MJWarp/MJX-Warp only if batching is useful.
Require native model/contact/equality activation, fresh versus applied forces,
bounded capture, friction/slip, torque/ROM and fatigue parity against CPU. Count
all attempted world-intervals, compilation, transfers and synchronization; compare
end-to-end learner throughput, not raw kernels. CPU remains the acceptance
oracle. Stop the GPU branch on unsupported semantics, >10x resource overhead or
no useful total throughput gain. No GPU physics has run in this worktree.

Dyno/deadpoint and expanded physical motion limits are deferred. Safe continuous
skills, capability adaptation and evidence about learning's value come first.

## One Consolidated Resource Proposal

Requested ceiling for the complete cycle, **not yet approved**:

| Resource | Aggregate Ceiling |
| --- | --- |
| Supervised process-group wall time | 24 hours total, including teacher, failures, training, evaluation, GPU and renders |
| Summed process CPU time | 128 CPU-hours; at most 6 compute threads concurrently |
| Job attempts / training attempts | 48 total / at most 12 BC, PPO and ablation attempts |
| Native episode starts | 2,048, including failed reset/source admissions |
| Teacher / evaluation episode starts | At most 16 / 192, within the same native-start total |
| Policy decisions / native intervals | 2,000,000 / 40,000,000, including source, benchmarks and GPU worlds |
| Optimizer updates | 20,000 total, including failed/resumed training |
| Parallel hardware | One job group; up to 4 environments and 1 learner |
| Process-tree RSS | 8 GiB total |
| GPU | One local GTX 1660; 60 minutes of GPU-job wall including compilation, inside the 24-hour total |
| GPU memory | 3.5 GiB per owned GPU group; retain >=1 GiB free for other uses; no concurrent CPU training |
| New artifacts / paid cost | 10 GiB / USD 0; no cloud rental |

Per-job caps: native/teacher batches 90 min, training 3 hours, GPU pilots 30 min,
nonphysical checks/render batches 30 min. Estimated allocation is 3 h baseline/
teacher, 4 h owner/throughput/morphology, 10 h learning/ablations, 5 h evaluation,
1 h optional GPU and 1 h contingency. These are estimates, not additive authority
beyond 24 h. Caps are conjunctive: allocation is reduced if any counter exhausts.

The evaluation cap is not an unfunded six-family full Cartesian grid. Reserve
4 baseline, 24 validation, 96 held-out, 24 known-challenge, 16 negative, 24
throughput/parity and 4 spare episode starts. The 96 held-out allocation is
48 deterministic-comparator starts (two families x 12 cells x two clocks),
36 selected-family starts (three seeds x 12 cells at 2 ms), and 12 preregistered
1 ms confirmations (three seeds x four cells). Other families compete on
validation; the final held-out family is selected before seeing test outcomes.
Missing seeds/cells at a cap are incomplete evidence, not success.

Before dispatch, implement an exclusive write-ahead authority/resource ledger
bound to the approved proposal hash and committed sources/checkpoints. Central
counters span all workers, resumes and revisions; no resetting or refunding
failed/uncertain attempts. Count completed and uncertain native exposure
conservatively. Enforce process-tree wall/RSS/CPU/VRAM externally and interval/
optimizer quotas cooperatively. A killed job retains partial evidence and consumes
its reservation. No automatic retry may evade identity/attempt accounting.

Stop at any cap and report the strongest verified controller, comparisons,
videos, failures and next steps. Request additional authority only if extending
the approved macro budget, not after ordinary experiments inside it.

## Reproduction Before Approval

Use Python >=3.11; the existing canonical read-only Python 3.12 environment is:

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-stage6/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/opencode
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -B scripts/verify_macro2_baseline.py --output outputs/macro2-baseline-audit-NEW.json
"$PY" -B scripts/check_macro2_contract.py --output outputs/macro2-contract-check-NEW.json
```

Outputs are exclusive and local. The verifier is independent stdlib code;
the contract runner installs integration/rollout/actor/I/O/child guards before
application imports and binds local imported module origins and source hashes.
No native step, training update, render, checkpoint load or GPU computation is
needed for these checks. They are focused pre-approval checks, not the inherited
1,059-test full selection or native validation of a new environment.

## Pre-Approval Verification

The independent audit passes on the original archive without modifying it:
32 exact-byte pins, 45 base controller blobs, both historical positives, the
retained morphology negative, three video metadata links and the historical
1,059-check selection. Its report is `outputs/macro2-baseline-audit-v1.json`, SHA256
`d0f83d1248e9838a8cd4dd725d13834faf30e6f3a2d10196279aac6fdd7a4ffe`.
No fresh native execution or independent video decode is claimed.

The final focused run is `outputs/macro2-contract-check-v4.json`: **33/33 pass**,
zero skips, guard violations, native steps and training updates. It checks both
native-clock reference bounds, braking without history reset, live-state/root
immutability, malformed actions, observation conversion/availability, physical
profile grouping, held-out separation, reward accounting and proposal scope.
The report binds all local source/config hashes and 38 imported project-module
origins. SHA256:
`aee2ccb95c53fc1c23925b3337dea8cbcc3a8f2f89372979f4f187038ba7d7c6`.

Static review additionally caught and corrected foreign-worktree import risk,
finite float-conversion overflow and an overlarge implied evaluation matrix.
The system `python3` is older than the project's >=3.11 requirement; verification
uses the read-only canonical Python 3.12 runtime shown above, with no shared
dependency changes. All artifacts remain local/ignored; source and pins are
committed. Native reproduction, the new Gym owner, exact teacher collection,
learning and GPU parity remain pending consolidated resource approval.
