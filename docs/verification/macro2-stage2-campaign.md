# Autonomous Stage 2

Base `d2b6d83`. One freshly authorized account covered engineering, qualification,
scratch PPO, diagnosis and matched evaluation. It is now **HALTED**, not awaiting
a routine next milestone. No further expensive execution is permitted under it.

**Outcome:** genuine but unilateral, fixed-layout learned weight redistribution.
The only independently evaluated Stage2 checkpoint passes the partial right-foot
task in **5/6** episodes and the left-foot task in **0/6**. It does not qualify
bilateral unloading, contact-free three-point support, layout generalization,
mechanical efficiency, Native robustness or Stage 3 readiness.

## Terminal Halt

The final attempted layout-authoring job,
`c69a6a371a3b4a00adf481ac03fc16e1`, triggered the persistent first cause:

```text
Stage1 accounting/integrity failure: database is locked
```

The shared supervision protocol retains its historical `stage1_*` schema names;
this is the independent `macro2-weight-shift-stage2-v1` account, not a reopened
Stage1/Rest ledger. Its STOP timestamp is 2026-11-10 11:45:28.735462 UTC. The ledger
and STOP agree. No reservation, optimizer, physical rollout, video or portable
policy export followed that halt. Unused nominal hours and Native slots are not
permission to continue. STOP was not cleared, replaced, refunded or bypassed.

The launcher spawned worker/guardian processes, but retained evidence contains no
guardian-ready proof, backend/application receipt, actual counters or new bank for
this job. The empty worker log and `returncode: 0` do **not** establish successful
application execution. Exact lock holder/SQL statement cannot be recovered. A
startup reader/writer race is plausible, not proven; independent psutil cleanup
may also consume a child exit status before `Popen.wait`, an acknowledged diagnostic
limitation. No recorded owned worker/guardian PID remained at read-only closeout.

An offline Stage2-local mitigation releases the read transaction before decoding
and validating `get()` payloads. A synthetic event-gated test demonstrates that a
writer can commit while validation is delayed; the inherited implementation fails
that constructed case. Malformed jobs still persist the first STOP. This does not
prove the incident's cause, fix every possible lock path, or authorize resumption.
Real-account timeouts, journal mode, caps, ledger and STOP stayed unchanged.

## Implemented System

- Independent [authorization](../../configs/macro2_weight_shift_stage2_authorization_v1.json), [supervisor](../../scripts/stage2_campaign.py), and [worker](../../scripts/stage2_worker.py).
- Exact fixed-layout [construction and admitted pose banks](../../src/boulder_v1/weight_shift_layout.py).
- Pure full-3D [posture mapper](../../src/boulder_v1/weight_shift_posture.py), preserving separate hand END/normal and shoe SO(3) constraints.
- [MJX task](../../src/boulder_v1/gpu_weight_shift_env.py) with actual force/contact measurement, constrained motor feedforward, task-specific readiness and native-interval quality metrics.
- [Native qualifier](../../scripts/stage2_native.py), [portable inference/observation adapter](../../scripts/stage2_policy.py), and [read-only analysis](../../scripts/summarize_stage2.py).
- [Layout/curriculum contracts](../../configs/macro2_stage2_multilayout_contract_v1.json) and [preregistration](macro2-stage2-preregistration.md).

The original free root, 32/31/25 dimensions, 80 x 190 x 36 mm box shoes, bounded
hand point grasps, friction, ROM, motor capacities, reference speed/acceleration
and original contact/wall/speed gates remain. No root force, live root projection,
foot attachment or planned contact reaction was applied. Cosmetic shoe geometry
was included in wall clearance, not deleted to avoid a failure.

The final controller retains original arm/waist impedance and uses 3x leg
stiffness with sqrt(3)x leg damping, within unchanged motor torque limits. It uses
current actual sole-pressure centers, hand points, gravity and Jacobians for
four-/three-support constrained motor-feedforward estimates. Planned forces only
derive motor torque. A virtual whole-body posture coordinates bounded reference
rates; the mapper, PD and feedforward are scripted, not learned 25-motor control.

The policy has a new **635-feature** body/controller/relative-geometry/contact/
goal observation. Partial redistribution learns two rates: lateral pelvis goal
and selected-foot support intent. The strict unloading variant exposes a third
clearance rate, but **no three-coordinate unloading policy was trained**. The
two-command partial ABI is not the old two-command height/elbow ABI.

## Qualification And Diagnosis

The campaign began on the exact qualified symmetric 15-degree resting geometry.
New source poses were independently solved and admitted, then physically tested;
neither historical resting qualification nor IK was promoted into unloading proof.

| Revision / Probe | Measured Finding | Decision |
| --- | --- | --- |
| Initial simultaneous shift/support/clearance controls | Large actual force reduction, but loaded slip or stationary shoe toe/wall violation | Preserve failures; no PPO on that release target |
| Post-hoc recorded-pose diagnosis | Stationary shoe toe reaches wall while its box remains about 7 mm clear | Retain whole-shoe gate |
| Measured-root geometric tracking | Stable intermediate movement, but Native forward drift reaches mapper's 5 cm bound | Reject the tracking revision |
| All-joint 3x impedance | Native shoulder-yaw speed violation during preparation | Retain speed bound; restrict gain change to legs |
| Rearward 25 mm shoe placement on the same holds | Admission succeeds, but some integrated starts/controls fail | Do not treat a new posture as a new layout or a qualified fix |
| Leg-only impedance, actual pressure-center allocation, shift/settle feedback | Full source holds and sustained partial force redistribution available | Establish explicit partial learning target |
| Strict release after force reduction | Moving-foot loaded slip persists near low normal force | Contact-free unloading remains unqualified |

The partial target requires at least **50% actual target-foot normal-force
reduction**, both measurement epochs, continuously stable with valid remaining
supports for the final **0.5 s**, over a complete **10 s** task. It does not change
the strict release conditions: gap >0.2 mm, zero assembled contacts, normal and
resultant force <=1 N, and continuous three-support readiness. Partial success
never substitutes for those conditions.

Qualified anchor bank `e52fe627a97e48ec947343a995932672` demonstrates all six
start/foot combinations under an independent constant-goal comparator: about
57.6% force reduction, full measured support/stability, and more than six seconds
of continuous final redistribution. The source bank has nominal and +20 mm-root
training postures, plus a separately held-out -5 mm posture. An earlier +5 mm
start exhibited transient failures and was not silently reused as qualified.
Comparator goals and trajectories were never imitation labels.

## Teacher-Free PPO

One scratch run, `da35785452844c4c81d642b8bf223426`, completed:

| Quantity | Actual |
| --- | ---: |
| Policy environment interactions | 52,224 |
| Rollout/update cycles | 51 |
| Adam proposals | 204 |
| Accepted / rejected proposals | 204 / 0 |
| BC attempts / demonstration targets | 0 / none |
| Worlds / rollout horizon | 16 / 64 |
| Policy / motor / physics period | 0.2 / 0.02 / 0.002 s |

PPO uses two epochs/two minibatches, learning rate 2e-4, initial standard deviation
0.4, gamma 0.999, lambda 0.995 and a common positive reward scale 0.02. It stopped
cooperatively with cleanup headroom, not on a resource violation. Physical success
is separate from shaping reward and training curves.

The evaluated checkpoint is `checkpoint-0000000051`, with manifest SHA256
`2a20ef1fbc305520a89009ca105be949f5db4c68f2aa60e63ff634f3d2316b35`
and state SHA256
`e49fef9419e78ca6c7052fcacc7c83ea69d43d1b99535623eee7de612636e546`.
It is retained as the only evaluated partial snapshot, **not** as a qualifying
policy selection. `POLICY_SELECTED.json` was never written. Earlier checkpoints
16/32/48 and the complete failed-training/evaluation history remain preserved.

## Matched Evaluation

Evaluation `2cd3fe421c0b4e638bf0cb65c32d433f` freezes the checkpoint and observation
statistics. It contains 12 episodes per arm: three starts, two feet and two repeat
assignments, not twelve independent layouts or twelve unique starts.

| Controller | Left Partial Success | Right Partial Success | Scope |
| --- | ---: | ---: | --- |
| Zero action | 0/6 | 0/6 | All twelve remain stable, supported; task missed |
| Frozen Stage1 PPO | Not a Stage2 controller | Not a Stage2 controller | All twelve complete stable supported rest; no unloading authority |
| Independent positive control | 4/6 | 5/6 | Failed trials remain in denominator |
| Stage2 PPO | **0/6** | **5/6** | Genuine unilateral redistribution; not bilateral qualification |

Stage1 retains its historical 459-feature observation, height/elbow actions,
frozen weights/statistics and original impedance. Controllers receive identical
common prepared physical task-start states, including stamina, with original cold
motor references retained. This is explicitly matched initialization, not an
in-run pose projection or adoption of settled coordinates as reference. Stage1
and Stage2 environment owners execute serially; state hashes and admission
records are sealed in `matched-initialization.json` and traces.

For one matched nominal right-foot pair (repeat 0/world 1):

| Complete-Window Measurement | Zero | Stage1 | Positive Control | Stage2 PPO |
| --- | ---: | ---: | ---: | ---: |
| Actual target-foot normal reduction | -3.55% | Not a task metric | 57.63% | **73.75%** |
| Normalized squared arm effort, time mean | 0.01437 | 0.01735 | 0.09410 | 0.08958 |
| Normalized all-motor effort, time mean | 0.78455 | 1.11740 | 1.25241 | 1.28189 |
| Mechanical work, J | 0.895 | 15.131 | 2.635 | 3.933 |
| Raw squared-jerk integral, rad2/s5 | 8.13e6 | 1.81e5 | 1.05e7 | 1.02e7 |
| Filtered squared-jerk integral, rad2/s5 | 6758 | 300 | 8683 | 8752 |

All five valid learned right-foot successes have full measured support and stable
coverage, but the remaining seven learned episodes do not satisfy the target.
Arm effort rises substantially versus zero/Stage1. Lower foot load is therefore
**not an efficiency or naturalness win**. The analysis retains absolute per-joint
RMS/integrals, aggregate arm/leg RMS, leg/waist effort, signed forces, pelvis/hip/
shoe movement, slip and all short failed episodes. Efficiency comparisons are
separated from invalid trials rather than rewarding early failure.

Stage2 force order is LH/RH/LF/RF. Historical Stage1 force accumulators are
LF/RF/LH/RH; CSV/JSON exports label the distinction instead of mixing them.

## Unmet Objectives

- No bilateral learned qualification, three-point-support policy or sustained edging.
- No Native physical qualification: all three standalone Native episodes fail their full protocol. Partial prefixes are retained, not declared successes.
- No passed Native/MJX contact-behavior conformance or executed Native closed-loop PPO inference. Portable NumPy actor/635-feature packing and Native callbacks pass offline tests only; no sealed portable export or physical inference job ran.
- No diverse-layout training. `wide_stagger15` was authored and integrated, but its first bank lacks an admitted held-out posture and does not pass the training gate. The revised authoring attempt is the halted job, not a successful second bank.
- No executed constrained-randomized neighborhood, validation-layout policy selection, unseen-layout policy test or perturbation evaluation.
- No new matched videos: the halt precedes video export. Saved front/side-capable state traces are evidence, not video deliverables. The mathematical learning-curve SVG is not a substitute.
- No Stage 3 readiness or training; no HL, paid/cloud, push or merge.

This is **fixed-layout, one-sided partial weight-shift acquisition**, not
layout-generalized climbing control. The final source includes post-stop tested
prospective fixes, including higher held-out authoring proposals and Native
inference wiring, that have not been physically revalidated. The Native applied
sensor now uses `mj_step`'s endpoint velocity with retained preintegration geometry,
matching the original sensor/GPU epoch convention; old Native receipts are not
rewritten or promoted after that correction. Per-job source hashes
are retained; not every pre-commit intermediate source byte is versioned, so old
prototype re-execution is not claimed reproducible from the final source alone.

## Accounting And Preservation

| Item | Recorded Actual / Limit |
| --- | --- |
| Jobs | 24: 22 succeeded protocol jobs, 2 failed; none open or ledger-uncertain |
| Charged active execution | 5564.562540 s = **1 h 32 min 44.56 s** / 21600 s |
| Standalone Native slots | 3 / 6, nonrefundable |
| Native integrated intervals | 9297, including every preparation interval |
| Sampled tree RSS peak | 3.5800 GiB / 4 GiB |
| Sampled device VRAM peak | 1.4512 GiB / 5 GiB |
| Known authoring optimizer invocations | 56; not all numerical solves or physics steps |
| Known PPO + authoring counters | 260; halted authoring actual is unknown, with 64 reserved |
| Historical byte pins verified | 46/46 |
| Completed non-hard job seals verified | 23, containing 2337 declared files / 1,196,015,027 bytes |

The halted job records 1.263330 s but lacks actual counters/readiness. Replacing
only that recorded charge with its full 300 s reservation yields **5863.299210 s**
as a sensitivity calculation, not a ledger correction or guaranteed exposure
bound. Missing usage is not silently zeroed. Sampled peaks do not prove
instantaneous isolation or historical cleanup latency. Arithmetic unused budget
cannot override the terminal halt. Frozen Macro1 and all old halts remain intact.

Ledger SHA256: `59c057d1b086d3a9c50d30c906513dadc28c3d2a2420c60fbe89e979183cd7dd`.
STOP SHA256: `5cc01d704d3cf305a8cfd98f6d45f9c44ecd84e01fd4e3e73a1b58e65a23c6b4`.
Authorization SHA256: `c3a4038b2a9bf08b804d088152e59a4335f7e4bd30b87c900cfdb8335bfd9221`.
Analysis-v2 report SHA256: `a21500d9918e24116b4d2a8a642192c4117dedfff86a2e6036eda5c5de4ac450`.

## Evidence And Reproduction

The [read-only report](../../outputs/macro2-weight-shift-stage2-v1/analysis-v2/report.json),
[episode CSV](../../outputs/macro2-weight-shift-stage2-v1/analysis-v2/evaluation-episodes.csv),
[per-layout/foot CSV](../../outputs/macro2-weight-shift-stage2-v1/analysis-v2/evaluation-summary.csv),
[training CSV](../../outputs/macro2-weight-shift-stage2-v1/analysis-v2/training-curves.csv),
[learning curves](../../outputs/macro2-weight-shift-stage2-v1/analysis-v2/learning-curves.svg)
and [retained checkpoint reference](../../outputs/macro2-weight-shift-stage2-v1/analysis-v2/retained-policy.json)
are generated from immutable ledger reads and verified sealed artifacts. Local
ignored output artifacts must remain present; the code commit does not bundle
1.2 GB of measured data/checkpoints.

`scripts/summarize_stage2.py` imports no application runtime or engine. Its
`analyze()` function is read-only. Publishing uses an exclusive new `analysis-*`
directory and never overwrites prior evidence. Analysis is permitted offline;
the campaign's execution CLI remains halted, even after source fixes.

Final offline verification passes **382 tests**: 152 supervision/immutable-analysis/
curriculum tests and 230 CPU-JAX/pure/fake mapper, factory, environment, worker,
Native, portable-policy, diagnosis and resting regressions. CPU JAX runs with GPU
visibility disabled and plugin discovery suppressed. Physical stepping, dynamics,
optimization and rendering are fenced or replaced by test doubles; bounded model
compilation/kinematics tests establish geometry only. These post-halt software
tests do not requalify any physical result or lift the STOP.
