# Local Contact And Sustained Learning V3

Base: `420309c`. This is a new user-authorized account, not a reopening of either
previous GPU halt. **Sustained PPO ran, but natural placement and a qualified
learned transfer were not established.** Edging remains B: partially representable,
not robustly qualified. Both Low-Level and High-Level RL remain project objectives;
the results do not unlock High-Level training.

## Resource Closeout

The new grant is `configs/macro2_local_learning_authorization_v3.json`, SHA-256
`b6004251087855db061120e87c42f3a0f8fffdcb17a30a702b87f15c8245caa6`.
It covered one shared account, `outputs/macro2-local-learning-v3`, at most one
application worker, 4 GiB process-tree RSS, 5 GiB total-device VRAM, six aggregate
active hours and eight nonrefundable Native stance/contact qualification slots.

| Account measurement | Result |
| --- | ---: |
| Verified process-start through cleanup charge | 16,438.819573 s, 4 h 33 m 58.82 s |
| Maximum / unused allowance | 21,600 / 5,161.180427 s |
| Native slots reserved, including startup rejections and one paired probe | 8 / 8 |
| Native episodes actually integrated / intervals | 5 / 4,102 |
| Sampled peak process-tree RSS | 3.1683 GiB |
| Sampled peak total-device VRAM | 1.3867 GiB |
| New resource hard stops | 0 |
| Sustained PPO RL transitions | 20,971,520 |
| Sustained PPO Adam proposals, accepted / rejected | 10,240, 9,566 / 674 |
| Separate BC optimizer updates | 100, all accepted |
| Separate runtime-validation RL transitions | 65,536 |
| Separate runtime-validation PPO / transactional guard proposals | 8 / 2 |
| All submitted policy decisions, including evaluation/collection/warm rollout | 23,954,432 |

The account was **voluntarily closed for scientific scope**, not because the old
OOM was exonerated or a new limit was hit. All Native qualification slots were
spent, and further work needs localized body/foot-posture validation rather than
an unbounded controller project or more blind updates. Unused time is not spent
time and no previous charge was refunded. The persistent closeout prevents more
dispatch from this account.

Final ledger SHA-256:
`0ce4bbd17fc79724ec9f9057c4ffc5674ee9d83896a7ab52391ba188e4d1f43a`.
All old ledgers, authorization files, sticky halts, the earlier foot-audit artifact
and the frozen Macro 1 ledger were byte-verified. No full-route Native campaign,
paid action, new video rendering, push or merge ran.

## Supervisor Gate

An independent CPU check found a real launch-after-halt gap: a reservation could
launch after another finalized job latched an account halt. The launch transaction
now rejects a persistent halt; worker proof and the live watchdog also check it.
The optional Native-start cap is enforced in the same reservation transaction and
never refunds rejected/cancelled starts. The new subclass uses the shared runtime
ledger for Native, GPU validation, demonstration collection and PPO.

The independent recheck passed 11 synthetic probes. Final repository regressions
passed 66 selected supervisor tests, 52 CPU learning/contact/math tests and eight
guarded Native admission tests. Two unrelated supervisor tests were deliberately
excluded, not reported as passes: optimized historical closeout and canonical old
inventory. Historical pins were instead checked directly throughout execution and
at closeout. These software checks performed no Native integration or GPU work.

## Actual Contact Expressivity

The shoe remains one rigid 80 x 190 x 36 mm BOX, with ordinary unilateral contact.
No rand geometry, toe articulation, foot attachment, friction increase, injected
support force or physical threshold relaxation was added. Yaw remains whole-leg
orientation, not a direct edge-use label. Local +X is medial on the left and
lateral on the right. Actual contact coordinates and force-weighted patches, not
the presence of box-manifold corners, determine reported load regions.

The Native source validator previously required its forefoot reference site to be
inside a box face and close to a reference-height plane. That site is not a
physical support sensor. Box admission now uses actual finite sole/hold overlap,
signed collision distance, normal alignment and the clipped overlap's minimum
height. This permits genuine partial overlap and geometrically touching tilted
edges without loosening the original collision/friction/slip/force limits. Sphere
semantics are unchanged. The legacy allocation point remains a projected overlap
reference, **not a measured COP or actual loaded-edge force point**; actual Native
forces own startup/support acceptance. This is a remaining tilted-stance limitation.

Standalone probes used the same saved-final BASE contacts, model, holds, root,
waist and arms, with cold zero velocity and only leg reference changes. IK alone
was not treated as qualification.

| Matched Native attempt | Actual outcome | Last available feet / net hands vertical BW | Upper squared normalized torque |
| --- | --- | ---: | ---: |
| Toe-forward, `0a45cd4fb4a142a0a9b83089ed278495` | Complete 4 s hold, 2,000 intervals, sustained readiness | 0.90430 / 0.09570 | 0.004414 |
| Both inside edges, 5 deg roll and 20 deg yaw, `05473180f3de4ac8ac83b9e6df89237f` | Genuine medial sole-edge points, then contact/support failure after 0.002 s | 0.28474 / 0.60752 | 2.15477 |
| Outside partial-sole overlap, `e27512b3e33e4d4fac11d99f87eb5336` | One integrated interval, then contact/support failure | 0.30094 / 0.60113 | 2.24385 |

Other inside/outside candidates failed source admission or instantaneous preload.
The first toe attempt failed preflight; another completed 2,000 intervals but its
result serialization failed. Both remain charged and recorded; the incomplete
file is not promoted into successful evidence. Seven standalone attempts plus one
paired Native/GPU probe consumed the eight slots conservatively.

These last available force epochs are not equilibrium efficiency comparisons.
The failed edges have substantial acceleration and no sustained comparable task.
Their work/jerk cannot be ranked against a completed four-second hold. The Native
toe endpoint has 694.613 N through the feet and 73.510 N net vertical through the
hands; net hand resultant norms sum to 80.897 N, which is not a muscle/grip-cost
measurement. Existing Macro 1/Native all-interval work evidence remains separate.

**Conclusion:** rigid-sole medial/lateral load locations are geometrically real;
robust matched inside/outside resting behavior was not shown. The failed tests do
not prove that every possible edge posture is mechanically impossible. No major
rig redesign was attempted and no edging bonus was enabled.

## Learning And Controller Changes

The versioned actor ABI is now `boulder_gpu_motor_v3`, 500 features rather than
465. It adds actual sole-local force centroids, toe/heel/medial/lateral fractions
and availability, shoe toe/sole axes, COM-relative shoe position and upper-joint
normalized torque. Old 465-feature checkpoints are not silently reinterpreted.
GPU diagnostic reductions also reconstruct signed world foot/hand forces, including
hand equality and collision contributions. CPU tests check anatomical side and
force-frame signs.

The reward retains physical progress/transition and failure signals, mechanical
work and smoothness costs. It adds `dt * (0.03 * upper + 0.01 * all)` squared
capacity-normalized motor-torque cost. It does not reward yaw, an anatomical edge
label, more foot force or always-straight elbows. A later explicit curriculum
removes the transfer holding bonus, strengthens geometric progress shaping and
uses a longer discount horizon after source-stalling was observed.

Optional warm resets originate in **1,010 actual GPU integration intervals per
world** with zero reference-rate actions. Only physically admitted, ready seeds
are reused; no live pose is projected or teleported into a claimed continuation.
These preparation intervals are reported separately from RL transitions. Warmup
is not a Native dynamics restart or proof of morphology generalization.

The original GPU controller kept four-contact feedforward while asking a foot to
unload. A bounded correction reuses the maintained Native constrained allocator
to author three-contact **motor-torque** banks once per model, blended over two
seconds after a requested foot departure. Physical contacts, original torque
limits, grip capacities and the unactuated root still determine the motion. This
is not injected contact force and is not the full posture-dependent Native teacher.
It remains source-posture feedforward; large body/posture changes are unqualified.

The reference comparators are explicitly nonlearning. A saved-trace-authored bank
failed ROM/slip gates and was not accepted as demonstration data. A disposable
FK/IK-authored leg reference produced a clearance prefix after the support-bank
change. A fixed-root full-transfer waypoint solve failed; it is not a successful
teacher. Only the actual successful GPU prefix episodes were exported, with
obs-before/action alignment, hashes, and 61 training / 64 validation episode IDs.
Those nearly identical BASE seeds are not independent geometry holdouts.

## Sustained PPO Evidence

All sustained jobs used 64 environments, horizon 128 and two epochs with two
minibatches. Tables distinguish method/stage changes; these are exploratory arms,
not a multi-seed controlled algorithm-ranking study. The first three scratch jobs
form one resumed curriculum, and the last three BC jobs form another.

| Job prefix | Method / task | Three-contact bank | RL transitions | Adam attempts / accepted | Frozen outcome |
| --- | --- | --- | ---: | ---: | --- |
| `3a0e3fda` | Scratch stance | No | 1,048,576 | 512 / 273 | 64/64 two-second stance; no placement claim |
| `0327283b` | Scratch transfer | No | 2,097,152 | 1,024 / 1,024 | Stalls at source |
| `4b647250` | Scratch transfer, warm/progress curriculum | No | 2,097,152 | 1,024 / 1,024 | Stalls at source |
| `233f1775` | Residual transfer, trace bank | No | 2,097,152 | 1,024 / 1,024 | Slip, no separation |
| `5d769352` | Scratch clearance prefix | No | 1,048,576 | 512 / 512 | ROM failure |
| `854eb8e8` | Residual clearance prefix, wider correction | No | 2,097,152 | 1,024 / 1,024 | Speed failure |
| `4d3768f5` | BC + PPO clearance prefix | Yes | 2,097,152 | 1,024 / 1,000 | 64/64 prefix, both repeats |
| `10a70b81` | Scratch clearance prefix | Yes | 2,097,152 | 1,024 / 994 | Slip failure |
| `00521841` | Residual clearance prefix | Yes | 2,097,152 | 1,024 / 1,022 | 64/64 prefix, both repeats |
| `a96fe9e2` | BC continuation, full transfer | Yes | 2,097,152 | 1,024 / 645 | Separates, grip failure, no landing |
| `afe6cd33` | BC continuation, lower LR | Yes | 2,097,152 | 1,024 / 1,024 | Separates, bad-contact failure, no landing |

BC initialization accepted 100 separate optimizer steps and presented 799,100
training samples, reusing 7,991 collected observations. Neither number is an RL
environment-step count. Heldout prefix action MSE was 2.065e-7, not a generalization
or full-transfer success measure.

BC prefix training's first/last 64-cycle windows had 3,755/5,421 successful
terminations and 1,188/88 failures; mean per-decision reward rose from 0.02466 to
0.05196. This is actual learning, but the negative control below prevents claiming
that reward/prefix success establishes useful placement. Full-transfer continuation
never recorded target loaded-contact onset, foot load acquisition or completion.

Complete per-cycle data: [CSV](../../outputs/macro2-local-learning-v3/analysis-v2/training-curves.csv).
Separate-panel [reward curves](../../outputs/macro2-local-learning-v3/analysis-v2/reward-curves.svg)
and [episode-success curves](../../outputs/macro2-local-learning-v3/analysis-v2/episode-success-curves.svg)
keep changed tasks/rewards distinct. Success fractions are completed training
episodes, not independent evaluation geometries.

## Negative Controls And Quality

The initial prefix required actual source-contact absence and a conservative
source gap >2 mm for 0.2 s, with other supports and all physical limits intact.
**Zero reference-rate actions also pass after the controller unloads the foot.**
Prefix success is therefore not a demonstrated learned placement advantage.

Matched BASE start/model/support-bank experiments, using the second recorded
repeat where all four comparators completed the prefix:

| Prefix comparator | Time, s | Motor absolute work, J | Upper torque proxy integral, s | Mean equality-load norm sum, N | Mean feet / signed hands BW | Filtered-jerk proxy integral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero reference rates | 2.650 | 7.120 | 0.5595 | 141.50 | 0.8668 / 0.1337 | 14.56 |
| IK reference, nonlearning | 2.610 | 6.717 | 0.5434 | 140.79 | 0.8673 / 0.1332 | 14.71 |
| BC + PPO | 1.898 | 39.864 | 0.3104 | 157.91 | 0.8437 / 0.1584 | 321.97 |
| Residual PPO | 3.480 | 10.491 | 0.8007 | 144.72 | 0.8654 / 0.1344 | 103.94 |

The BC policy is faster on the weak criterion, but uses much more mechanical work
and a larger jerk proxy. Residual PPO is slower and has more integrated arm effort
than the nonlearning reference. This is **not a naturalness improvement**. The
integrals other than work are decision-sampled fresh-endpoint diagnostics, not
all-native-interval or metabolic measurements. The four trajectories are not
identical, nor do they end at equal clearance amplitudes. One first-repeat
reference failure had a large jerk outlier; it is retained rather than hidden.

Average elbow flexion was about 20.04, 20.04, 19.79 and 19.22 degrees respectively;
elbow angle alone does not establish comfortable hanging. COM/pelvis remain behind
the normal-load-weighted foot patch centroid. Those centroid offsets are not
COP/ZMP or hands-assisted stability certificates. Dominant loaded side-band
fractions sometimes occur, but no yawed-dominant-edge foot-seconds were recorded
in these final comparisons. They are not evidence of a deliberate edging strategy.

Stronger frozen probes kept the original results and criteria separate:

| Probe | Result |
| --- | --- |
| Whole-box vertical clearance >=2 cm plus finite-source separation, sustained 0.2 s | Zero control passes 64/64, but foot target error is about 172 mm; IK reference also passes clearance without accurate placement |
| Same clearance with the existing 20 mm-up END-site goal held within 10 mm | Zero and IK reference both 0/64, both repeats, eventually bad-contact failure |
| Frozen BC policy, 2 cm whole-box clearance | 0/64, bad-contact failure before qualification |
| Full learned transfer | Source separation appears, but 0 target landing/loading/completion |
| Frozen BASE BC prefix policy on known longer / compact morphologies | Both 0/64; longer slips, compact violates ROM after separation |

The localized-hover probe evaluates the intended goal rather than accepting foot
clearance from body drift. There was no accepted localized-hover demonstration or
trained localized-hover success. Known morphology probes are not a broad heldout
adaptation study. Identical vectorized BASE starts and numeric repeats do not
provide 64 independent route tests.

## Backend And Memory Scope

The first 64-world runtime test exercised eight actual PPO cycles, checkpoint
restore and two evaluations with the allocation/evaluation-buffer mitigation.
Longer sustained jobs then ran for roughly 12-24 minutes apiece without a new
resource halt. No 512-world retry occurred. Sampled memory stayed within the new
caps; this is evidence for the measured 64-world workloads, not continuous-memory
proof or a resolution of the old 512-world allocator failure.

A single matched Native/MJX-Warp source/preload episode integrated 100 intervals
(0.2 s). Maximum qpos difference was 3.069e-5 and signed external-force component
difference 0.09956 N, below declared 0.002/30 N tolerances. This checks a short
frontal transient, **not** long-horizon edging, learned-policy Native qualification
or dynamic Native parity for the subsequently added three-contact bank. The
Native oracle retained default CCD; GPU used the previously selected analytic
BOX/BOX path. Final clearance-helper refactoring was NumPy/CPU-JAX tested, not
GPU-retested after account closure.

## High-Level Gate And Next Work

The graph/masked-PPO/SMDP infrastructure remains a first-class objective. Its
contact-skill ABI requires genuine target acquisition, loading, readiness and
continuable option boundaries. A terminated clearance prefix with the foot in
the air is not a complete graph edge. The new 500-feature Low-Level ABI must be
bound explicitly by future integration. No High-Level training or learned
whole-route success is claimed.

The next bounded investigation should qualify a localized three-point body/foot
posture using the maintained Native teacher, then export current-ABI grounded
transfer demonstrations. Simply scaling these source-posture torque banks or
training longer on clearance-only rewards is not justified. Specialized rand/toe
geometry is a separate tradeoff, not silently included in this change.

## Evidence

`scripts/local_learning.py` owns the separate account and bounded workers.
`scripts/summarize_local_learning.py` byte-verifies sealed artifacts, produces
curves and performs explicit voluntary closeout without importing a backend.
Every job retains its request/config, source inventory hashes, charge, worker log,
result or failure, and sealed checkpoints. Intermediate source inventories differ;
the final CLI is not claimed to recreate every intermediate experiment bit-for-bit.

Final raw summary: `outputs/macro2-local-learning-v3/analysis-v2/report.json`, SHA-256
`95df482a8c27783fdba264256932712627f59509e7e923b63bc11ebf95c7965d`.
The original closeout's `analysis-v1` is retained; v2 re-verifies it without
writing the closed ledger and binds the final analysis source.
The summary maps all abbreviated job IDs to full artifact directories. Failed
serialization, startup and IK-authoring attempts remain recorded and charged.
Macro 1 and every previous closed account remain unchanged and authoritative.
