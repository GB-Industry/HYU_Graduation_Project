# Autonomous Natural Rest

Base `08e1217`. One independently authorized account covered physical engineering,
qualification, teacher-free PPO, diagnosis, refinement, independent tests and
front/side videos. It is now voluntarily **CLOSED**. No Weight Shifting, Foot
Transfer, full route, cloud, push or merge ran. Historical accounts stayed closed.

**Outcome:** a frozen policy actively reaches and maintains supported rest on the
previously untouched higher-pelvis test posture where zero action fails the goal.
Over the complete ten-second movement/hold, normalized squared arm effort falls
**37.9%**, absolute aggregate arm RMS torque falls **22.1%**, and contact/stability
gates pass. This is meaningful partial Low-Level learning, not a complete natural
climber or globally energy-optimal posture. Total/leg/waist effort and transition
work increase; those tradeoffs are not hidden.

## Physical Foundation

The old high-hand fixture and both original compact designs remain unchanged.
New campaign variants use the same 32/31/25 free-root body, ordinary box shoes,
bounded hand point grasps, friction, ROM, actuator capacities, reference limits
and real contact ownership. No root force, foot weld, projected live pose or
planned reaction enters physics. Tread inclination is an explicit world change,
not reinterpreted loaded edging or a friction increase.

| Candidate / Controller | Actual Native Result | Status |
| --- | --- | --- |
| Original compact symmetric, default 90%-feet nominal allocation | Startup waist pitch reaches 110 Nm; 90% engineering reserve rejects all six proposed starts | Not sent to PPO |
| Flat compact symmetric, bounded 80%-feet prior | Wall contact after 1,500 intervals / 3.000 s | Physical rejection retained |
| Flat symmetric, measured-posture FF | Same unintended shoe/wall support after 1,530 intervals / 3.060 s | Contact gate not relaxed |
| Symmetric 15-degree treads, measured FF | 6,250 intervals / 12.5 s, including 2.5 s preparation and ten scored seconds | Qualified; six valid device starts |
| Asymmetric 15-degree treads | Right-foot slip at four intervals / 0.008 s | Rejected, not a resource stop |
| Asymmetric 25-degree treads | 6,250 intervals / 12.5 s; normalized arm effort 0.02673 | One sustained reference, not a diverse-start curriculum |

The flat-world failure was not inferred from an image: real wall contact rows
appeared as the shoes drifted about 25 mm forward. They remained inadmissible
support and ended the episode. Measured contact-point/current-gravity motor FF
alone did not cure that world. Explicit 15-degree treads reduce tangential support
demand and leave more toe/wall room. The symmetric variant then sustains all six
starts with low slip. Original flat and failed variants, requests, source hashes,
models and measurements remain sealed.

`natural_stance.make_fixture` shares construction between Native and MJX. Exact
scenes, normals, profiles, seed coordinates and XML hashes are preserved in
[physical references](../../outputs/macro2-natural-rest-v1/analysis-v1/physical-references.json).
The symmetric treads have outward region normal `(0,-cos15,-sin15)` and selected
top normal `(0,-sin15,cos15)`. Handholds retain the compact height 1.477549 m and
nominal pelvis height about 0.803934 m. The asymmetric reference retains the
57.4 mm left-foot step and 12-degree pelvis/counter-waist rotation with 25-degree
treads. The world is fixed across its pose candidates; holds do not move to admit
an individual state.

The support prior changes an estimated allocation objective, not actual forces.
Bounded candidate priors 0.9/0.8/0.7/0.6 were compared with unchanged root-balance,
friction, hand capacity, motor reserve and startup gates. The 0.8 prior was selected
for these starts. Independent geometric whole-body references and instantaneous
startup optimization remain estimates until actual holds pass; no global posture
optimum is claimed.

## Device Conformance

The four-hold model has a new bound observation/action contract; old eight-hold
checkpoints are not reinterpreted. ID-based mapping handles hold order LH/LF/RH/RF
versus limb order LH/RH/LF/RF. Missing transfer targets become inert source indices
only in stance tasks; moving tasks still reject missing targets.

For the qualified symmetric source, independent Native and MJX integration agree:

| Matched Source Measurement | Maximum Difference |
| --- | ---: |
| Root position endpoint | 18.46 micrometres |
| Hinge position endpoint | 35.60 microradians |
| Hinge velocity endpoint | 8.43e-5 rad/s |
| Per-joint RMS torque | 0.00459 Nm |
| Normalized arm effort | 7.73e-7 |

The predeclared long-window limits were 2 mm root, 2 mrad hinge, 0.02 m/s root
velocity, 0.05 rad/s hinge velocity, 0.05 Nm RMS torque and 1e-4 arm-effort error.
Each backend also had to pass physical gates independently. This is endpoint and
integrated-effort conformance, **not bitwise contact-patch trajectory parity**.

Asymmetric25 sustains the nominal source on both backends, but five other proposed
starts slip during GPU preparation. Force conformance also fails: maximum RMS
torque discrepancy 0.5585 Nm and arm-effort difference 3.24e-4 exceed the frozen
limits. Root/hinge endpoints are within 0.212 mm / 0.744 mrad. The limits were not
weakened, and asymmetric PPO was not launched. Its physically sustained reference
is retained without claiming complete backend/curriculum qualification.

## Teacher-Free Learning

The qualified symmetric bank has four training postures, one validation posture
(`heldout03`) and one reserved test posture (`heldout05`). Higher starts are 20-60
mm above the reference, with independent fore-aft/yaw variation. Each was admitted
and integrated under zero action first. Zero maintains legitimate support but
fails the resting-height goal on the higher training starts and the test start.
These are held-out postures in one fixed world and baseline morphology, not
held-out hold layouts or body-profile generalization.

All learning is fresh scratch PPO with environment interaction only: no BC,
teacher action labels, old policy initialization, reference-action replay prior
or optimized joint-history imitation. The physically qualified pose defines an
initial/goal region, not a supervised motor target.

| Arm | Completed Policy Transitions | Updates | Physical Validation |
| --- | ---: | ---: | --- |
| Free motor-reference rates, 20 ms | 991,232 | 968 Adam proposals | Lateral drift/wall contact or missed goals; rejected |
| Two posture coordinates, 20 ms | 983,040 | 960 | Lateral drift removed; acquisition still fails |
| Same coordinates, common reward scale 0.02 | 978,944 | 956 | Nominal arm gain, but higher-start acquisition fails |
| Expanded coordinate authority, 200 ms, first segment | 102,400 | 200 | All five validation goals; efficiency incomplete |
| Same configuration continued | 102,400 | 200 | All five validation goals and >10% arm improvement |

All 3,284 proposals were finite and accepted. Rejections remain part of the
counter contract even though none occurred. Total **3,158,016 PPO policy
transitions** mixes 20 ms and 200 ms periods. The corresponding maximum internal
50 Hz control-call count is 5,001,216, including possible frozen padding; measured
training simulated time is 100,019.046875 summed world-seconds. Those quantities
are not interchangeable and are plotted separately by arm. There are 821 total
rollout/update cycles, not 821 Adam proposals.

### Diagnosed Changes

Free integrated 25-joint rates supplied too many uncontrolled directions: the
first frozen policy drifted 5-10 cm laterally despite no torque saturation. The
new interface learns **two body commands**: bounded virtual pelvis height and
elbow-flexion adjustment. General analytic hand/foot kinematics coordinates their
25 motor references. The virtual root is metadata only; actual root movement
always comes from hinge torques and unconstrained integration. Whole-goal
backtracking stays within compiled reference ROM; it never clips live state.

Only those two coordinates enter policy likelihood, KL and entropy. Other actor
outputs are inactive, not rewarded random dimensions. The original motor-rate
path/default likelihood dimension remains available for historical consumers.

The initial elbow range was also demonstrably insufficient: the highest start's
0.706 rad elbow could decrease only 0.20 rad, making the 0.30 rad reference
unreachable through that interface. It now permits a bounded 0.45 rad adjustment
and a three-second reference time constant. A scripted constant-command probe
verified physical authority before training; its actions were **not PPO labels**.
That independent reference/comparator is preserved, not credited as learned.

A uniform positive learning-reward scale of 0.02 conditions value targets without
changing physical goals, evaluation metrics or reward-component ratios. Raw and
scaled returns are separately retained. The failed unscaled policies remain.
Finally, a learned command lasts 0.2 s while inner motor decisions remain 50 Hz
and physics 500 Hz. Duration-aware discount/GAE uses gamma0.999 and lambda0.995;
the latter provides appropriate physical-time credit for delayed posture control.

The final configuration uses 32 worlds, horizon 64 policy steps, two epochs/two
minibatches, learning rate 2e-4, initial std 0.4 and latent entropy coefficient 0.001.
The selected continuation ends at `checkpoint-0000000100` in training job
`8ccc706d46da458eaa3473cfc5e98963`; it includes 204,800 successful-method policy
transitions, 400 Adam proposals and about two million internal control calls.

## Independent Results

Checkpoint 100 was selected using **physical validation**, not favorable training
reward. An exclusive selection receipt was written before final testing; the
supervisor rejects further training after that receipt. All evaluated snapshots,
including failures, remain recorded. The reserved test posture was omitted from
earlier learned-policy physics rollouts. Its prior zero-hold and independent
scripted feasibility probes were not learned-policy test outcomes.

On the frozen final policy, **all six unique starts** pass both unperturbed and
pulse tests; eight vector worlds include two replicas, not eight novel starts.
Validation arm-effort reductions are 36.3-47.6%. The independent test reduction is
37.9%. Zero succeeds on three of the six resting goals and fails the three higher
ones. The learned policy meets the resting goal on all six, including active
acquisition on the three higher starts where zero fails. Starts already resting
are maintenance/efficiency comparisons, not extra acquisition demonstrations.

| Held-Out Test Measurement | Matched Zero / Fixed Reference | Frozen PPO |
| --- | ---: | ---: |
| Actual initial pelvis height | 0.852586 m | Identical |
| Final pelvis height | 0.847903 m, goal missed | **0.806944 m**, goal met |
| Both-epoch valid contact | 100% | 100% |
| Stable-time fraction, full 10 s | 100% | **90.98%** |
| Normalized squared arm effort, full 10 s | 0.041063 | **0.025508**, -37.9% |
| Absolute aggregate arm RMS torque | 11.790 Nm | **9.187 Nm**, -22.1% |
| Normalized all-motor effort | 0.95605 | **1.08795**, +13.8% |
| Absolute aggregate leg RMS torque | 88.196 Nm | 94.180 Nm, +6.8% |
| Normalized leg / waist effort | 0.56900 / 0.34599 | 0.62268 / 0.43975 |
| Mechanical work | 1.49 J | **26.59 J** |
| Feet / hands vertical support | 626.02 / 142.13 N | 626.27 / 141.88 N |
| Final elbows, left/right | 36.89 / 36.89 deg | **13.84 / 13.84 deg** |
| Final knees, left/right | 73.01 / 73.97 deg | **78.76 / 79.71 deg** |
| Maximum loaded foot slip | about 0.0024 m/s | **0.00250 m/s**, below 0.01 |
| Motor saturation fraction | 0 | 0 |

The policy lowers the pelvis 45.6 mm from the common prepared initial state,
versus 4.7 mm passive drift for zero. At 20 ms trace resolution it enters the
goal at 1.96 s and confirms a continuous 0.5 s stable-goal window by 2.46 s;
native-interval metrics establish the full-window support criteria. Final pelvis
yaw is 1.43 degrees and wall distance 0.590 m. The yaw was an initial condition,
not learned hip-rotation generalization.

Mean force directions on the test are approximately feet `(0,-122.7,313.1)` N
and hands `(0,+122.7,70.9)` N per limb: forces are **on the actor**, and their
vertical sum is about 768.14 N. Load sharing barely changes, while arm torque
improves through posture/mechanical leverage. This is not a foot-force-maximizing
win. Absolute RMS is the Euclidean norm of per-joint RMS torque, not metabolism.

The costs are real: more bent supported legs and a moved body increase total
effort and work. Filtered joint-jerk RMS rises from0.375 to1.565 rad/s^3; raw jerk
rises from15.34 to33.58 rad/s^3 and includes contact/float32 noise. The result is
an arm-efficient controlled transition/hold, not proof of globally minimal
energy, zero oscillation or clinical muscular comfort.

The additional matched pulse is 4.5 Nm at the waist-yaw motor for0.1 s at2 s,
never a root wrench/state kick. The frozen policy passes all six starts; test
stability is90.16% with essentially the same arm gain. Both controllers recover
the velocity/readiness window at 2.602 s, so this does not establish superior
large-disturbance recovery. The prepared height/yaw test and small pulse define
the actual generalization boundary.

## Native Learned Commands

A fresh Native episode independently integrated the frozen GPU command history
on the held-out posture, using the same pure posture mapper, accepted reference
rate history, measured-point allocation and fatigue. No qpos from a recording was
adopted. It completed all 6,250 intervals, with 90.96% scored stability and final
true readiness sustained for 8.46 s. Relative to GPU: root endpoint differs 1.33
micrometres, hinge endpoint 5.32 microradians, and maximum per-joint RMS torque
0.00142 Nm. Native arm effort is0.025507, consistent with the device measurement.

This is **Native replay of learned commands**, not closed-loop Native policy
inference or a new Native generalization trial. Its raw static-hold summary says
`STABILIZATION_TIMEOUT` because that legacy protocol requires every scored sample
ready and clears terminal readiness on a static timeout. Actual final interval
readiness is true; the predefined transition rule allows 10% controlled/unready
time. A separate sealed [audit](../../outputs/macro2-natural-rest-v1/18b5ea8d04a6448f8eabbdf4fc496b32/native-replay-audit.json)
reclassifies the transition from interval evidence. **The raw report and failed
static classification were not rewritten or refunded**, and no physics was rerun
to repair a reporting result.

## Remaining Edging

No shoe geometry or support semantics changed. The 80 x 190 x 36 mm BOX remains
unilateral with ordinary friction; tilted treads are not inside-edge contacts.
Endpoint patch analysis uses saved Native forces plus exact rigid-chain FK of
the matching saved endpoint, without a new force solve. Medial eligible load is
about 50% on each shoe and normalized medial centroid near zero, not the 70% /
0.5 dominance criterion. Surface-relative yaw is tiny in the symmetric case and
about 0.10-0.15 degrees in the asymmetric endpoint. No sustained medial/outside
edge intent or pressure benefit is established. The earlier partially supported,
unqualified B finding remains; endpoint snapshots are not duration evidence.

## Videos And Artifacts

These are literal saved-state, matched-camera exports of the untouched test
posture, with no force reconstruction, policy execution or dynamics in export:

- [Front-oblique zero/hybrid versus learned comparison](../../outputs/macro2-natural-rest-v1/209f3ce2f4ec4483884124e5f7fc7734/front-comparison.mp4).
- [Side comparison](../../outputs/macro2-natural-rest-v1/209f3ce2f4ec4483884124e5f7fc7734/side-comparison.mp4).
- [Front-oblique learned-only](../../outputs/macro2-natural-rest-v1/209f3ce2f4ec4483884124e5f7fc7734/front-learned-only.mp4).
- [Side learned-only](../../outputs/macro2-natural-rest-v1/209f3ce2f4ec4483884124e5f7fc7734/side-learned-only.mp4).
- [All ablation curves](../../outputs/macro2-natural-rest-v1/analysis-v1/learning-curves.svg) and [821 cycle rows](../../outputs/macro2-natural-rest-v1/analysis-v1/learning-curves.csv), separate period/reward scales.
- [74 deduplicated evaluation rows](../../outputs/macro2-natural-rest-v1/analysis-v1/measurements.csv), absolute effort, posture, forces, failures and jerk.
- [Complete raw closeout](../../outputs/macro2-natural-rest-v1/analysis-v1/report.json) and [qualified physical references/XMLs](../../outputs/macro2-natural-rest-v1/analysis-v1/physical-references.json).

The GPU zero-action baseline is the same scripted measured-support hybrid holding
its initial reference; these are not two independent GPU controls. Native fixed
holds and independent constructed references are separate comparisons. The
selected raw policy, stats, optimizer/RNG and configuration remain in training job
`8ccc706d46da458eaa3473cfc5e98963/checkpoint-0000000100`. Selection SHA-256:
`6d6e46f340f8731e594fe2fdf00e23e72bf84d40193b6651396c927aa72608a5`.

The front-labelled export uses the existing 315-degree oblique convention, not a
strictly orthographic frontal camera; side uses 0 degrees. Both use shared union
framing across comparators. Front wall hiding is display-only and recorded.

Learned decisions are two 5 Hz height/elbow coordinates. The scripted substrate
is analytic 25-motor coordination, reference limits, 500 Hz PD, a fixed initial
preload and 10 Hz measured-posture support **motor** FF. The policy does not
independently learn all 25 motor commands, foot contacts, hip yaw or toe mechanics.
Those boundaries are part of the claimed result, not hidden teacher behavior.

## Resources And Stop

| Resource | Final Account |
| --- | ---: |
| Aggregate active limit | 21,600 s / 6 h |
| Actual process-start through cleanup/sealing | **10,296.821211 s / 2 h 51 min 36.82 s** |
| Unused | 11,303.178789 s; closed, not further authority |
| Supervised jobs | 36; protocol completion is not physical success |
| Standalone Native slots / intervals | **6 / 21,784** |
| New hard violations | **0** |
| Peak sampled tree RSS | **3.435 GiB**, cap 4 GiB |
| Peak sampled total-device VRAM | **1.286 GiB**, cap 5 GiB |
| BC updates / cloud cost | **0 / $0** |

All negative candidates, ordinary training failures and finite updates remain
sealed. Cooperative deadlines preserve checkpoints; unused reservations are not
claimed as execution. Sampling is not continuous allocator safety. All 28
historical pins and 2,722 sealed files verified using the closed ledger read-only.
Macro 1 remains frozen. No resource halt was cleared, refunded or bypassed.

Authorization SHA-256:
`27e9754122768ce99062075c0d33d6a3c27557918b3ed275f7498f8c8f03af38`.
Closed ledger SHA-256:
`4b7086a7d929a6ff022113c8a590be70839bde1696fdd6ac56984bb530659918`.
Raw summary SHA-256:
`7258bf5076a71c06234c11742300a59b9709c195eed259e8aece78dc74352bd6`.

Final offline verification passed 145 tests: 86 CPU-JAX/fake environment and learner
checks, 56 synthetic supervision/display contracts, and 3 guarded fixture checks.
Native stepping and force solving were fenced; no expensive execution resumed
after closure. Read-only analysis is reproducible with
`scripts/summarize_natural_rest.py` into a new direct analysis directory.

## Weight Shifting

**Proceed to separately scoped Weight Shifting design and physical qualification,
not automatic training or Foot Transfer.** The symmetric foundation now has
genuine active acquisition, arm-effort improvement, held-out success and matched
small-pulse evidence. The asymmetric world needs better cold-start robustness
and force parity. One-limb unloading was not qualified in this campaign; its six
Native slots are exhausted. The current posture manifold fixes all four contact
goals and does not learn lateral load transfer. A next task needs explicit
three-support readiness, actual unloading and appropriate additional action
authority, preserving the present contact/force constraints. Varied bodies,
new hold layouts, long-duration resting and a fully free-motor policy remain
future objectives, not generalization claims from this result.
