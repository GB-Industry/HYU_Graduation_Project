# Hierarchical RL Campaign

Status: **proposal only, not financial or execution approval**. The v2 local
validation account is halted after a confirmed CUDA allocator OOM. No local retry,
instance rental, upload or paid training follows from this document.

## Research Scope

Both Low-Level and High-Level RL remain first-class objectives. The machine-
readable design is `configs/macro2_hierarchical_training_plan_v2.json`. Preserve
the Native Macro 1 and configuration-specific hybrid successes as authoritative
baselines; neither a GPU reward nor an initialized scene inherits their results.

The final environment uses analytic BOX/BOX, 2 ms physics, nominal 20 ms decisions,
real shoe support, bounded sampled hand constraints and corrected loading clocks.
The Low-Level ABI is `boulder_gpu_motor_v2`; the categorical contact/skill contract
is `boulder_gpu_contact_skill_v2`. Old nine-hold/37-action policies are not silently
reused with this eight-hold/33-action fixture.

## Pilot And Runtime Gate

Before any paid pilot, independently verify the offline allocator mitigations
under an explicitly new bounded GPU grant. The halted 30-minute account is not
reopened. Its OOM occurred during repeated evaluation after completed PPO work;
inference-only batch capacity is not a training-memory guarantee.

Recommend an RTX 3060 **12 GiB minimum**, at least 16 GiB host RAM and four vCPUs.
Start with 256 worlds and horizon 128, not the failed local 512-world configuration.
This is based on a completed 256-world learner run, not assumed remote performance.
The final CUDA/JAX/MuJoCo stack is hash-locked; Docker and remote startup remain
untested where local permissions prevented execution.

Pilot: at most two active GPU hours, target one million and maximum two million
actual RL decisions. Include setup, compilations, saved checkpoint continuation,
deterministic evaluation, resource monitoring, source/artifact verification and
provider shutdown in the pilot's billed-wall-time allowance. Promotion requires
stable repeated-evaluation memory, accepted finite/KL-bounded updates and genuine
contact outcomes, not fitting loss or stance success alone.

## Low-Level Study

Reserve 12 of the 18 conditional campaign hours for three methods and seeds
101/202/303: scratch PPO, BC-initialized PPO, residual RL. Target two million
actual on-policy decisions per method/seed, maximum 18 million total. These are
research targets, not promised convergence or permission to exceed runtime/cost.

Start with stance, then actual weight shift/unloading, liftoff, target transfer,
touchdown/loading and continuous climbing. Current executable tasks are stance,
transfer, command and route; several named skills are transfer subphases rather
than separate pretrained tasks. Implement/validate dedicated curricula before
claiming independent skills. Promotion uses real contact absence/clearance,
two-epoch loading, sustained readiness, failure rates and frozen Native checks.

Use physical potential/event rewards plus work, time, acceleration, slip and
fatigue costs. Preserve actual ROM/torque/reference limits, transactional mean-KL
admission, and failure categories. Do not optimize proximity to a reference alone.

Morphology begins with validated BASE, -2% and +5% model buckets sharing one
conditioned policy. Randomize bucket sampling and episode goals; build and admit
new fixed-world geometry/capability buckets offline before broader randomization.
No arbitrary within-batch model mutation is assumed validated. Larger heterogeneous
batches must be benchmarked; three small 16-world buckets achieved only 576.6
decisions/s locally versus 3292.5/s for homogeneous 256-world training.

BC is optional and not a prerequisite for scratch PPO. The modern-ABI validated
demonstration exporter is not implemented. Use a current-ABI successful policy
or an independently replay-validated teacher bridge to collect up to 50,000
transitions; record teacher search/collection, Native validation, fitting and RL
costs separately. Permit up to 20,000 fitting updates only in an explicit approved
BC configuration. Never relabel old sparse trajectory states as aligned modern
demonstrations or count BC optimizer calls as RL experience.

Residual RL needs an explicitly frozen, validated baseline action policy. Bind
its model/source/normalization identity. A zero baseline is an action-range
ablation, not the original successful Native hybrid. Do not spend this campaign
on another prolonged handcrafted-controller refinement. If demonstrations or a
baseline are unavailable, report the missing comparison; do not substitute scratch
and label it BC/residual.

## High-Level Study

Reserve six conditional hours for High-Level work. Freeze and independently
Native-qualify usable Low-Level skills before full hierarchical training. Current
code supplies graph observations, structural masks, masked categorical PPO loss
and transactional updates, and asynchronous LL option execution, but no full
High-Level campaign has run.

Graph nodes contain actual contacts plus physical/fatigue/readiness state; graph
edges request a limb/hold skill. Masks retain affordance, occupancy, forbidden-
recontact and busy-skill rules. Candidate eligibility is not reachability proof.
LL completion/failure and actual durations define semi-Markov transitions. An
option timeout is not fabricated physics failure, and terminal guards cannot be
recovered by teleporting or resurrecting the state.

Compare the fixed rule-based sequence, profile-conditioned Masked PPO and an
explicit-profile-channel ablation using seeds 101/202/303. Target 10,000 option
decisions per seed while capping additional LL interactions at six million. Long
options consume that LL budget; do not count option decisions as individual
physics steps. Keep actual safety limits visible in the no-profile ablation.

## Evaluation And Experience Budget

Checkpoint every 100,000 RL decisions; deterministic GPU evaluation every 250,000.
Separate train/validation/held-out profile/world episodes. Select only on validation,
freeze checkpoints before held-out evaluation, and retain all failures. Report
true transfer/route success, guard violations, load/readiness histories, fatigue,
work, saturation and motion quality alongside environment/optimizer costs.

The successful local 256-world test included rollout, inference, contacts/rewards,
resets and an actual Adam proposal: 3292.5 decisions/s. The smaller heterogeneous
test measured 576.6/s. For 24 million LL decisions, these imply approximately
2.03 to 11.56 GPU hours before additional evaluation, compilation, export and
data-collection costs. These are local workload estimates, not RTX 3060 promises.
Physical capture-heavy learning may be slower. Re-estimate from the pilot and
stop at approved wall/cost limits even if sample targets remain unmet.

Native policy-observation evaluation adaptation is still unimplemented. It and
any new bounded Native qualification must receive separate explicit authority,
not draw from old stopped ledgers. Without it, GPU learning stays unqualified
against the authoritative Native baselines. Full hierarchy and generalization
claims remain gated accordingly.

## Verified Price And Financial Boundary

An unauthenticated public listing GET on 2026-11-05 at 03:33:57 UTC returned offer
59028907, machine 149635, host 513248: RTX 3060 12,288 MB, 9.33 effective vCPUs,
42,881 MB RAM. GPU $0.052/h plus 30 GB allocated disk $0.0083333/h gives
**$0.0603333/h**, below the $0.25/h planning ceiling. Storage is $0.20/GB/month;
download/upload are $0.00260417/$0.00390625 per GB. This is not a reservation.
An earlier observed offer became unavailable during verification, demonstrating
why the exact quote must be refreshed immediately before signoff.

At these rates, 22 billed running hours plus at most 20 GB inbound and 5 GB outbound
total **$1.39895 before taxes/payment/platform fees and stopped-storage uplift**.
The overall ceiling remains **$7**, not an instruction to spend the remainder.
No renter-specific tax, payment/platform charge or stopped-storage rate is assumed
zero: the lifecycle tool requires explicit verified values before execution.
The selected-offer URL, identity, rates and unknowns are in the unapproved
`configs/macro2_vast_pilot_plan_v1.json`.

The maximum envelope is two pilot plus 18 conditional active campaign hours, with
two extra billed hours for setup/idle/cleanup, 30 GB disk and bounded transfers.
Stopping a process or instance does not end storage charges. An independent
operator-side deadline watcher must be armed; no provider renter-controlled
auto-destroy TTL was verified. Pull/verify the closed account while SSH is alive,
then stop/confirm and destroy/confirm. Failed retrieval stops owned GPU use but
does not destroy unverified data; storage and operator intervention remain risks.

No actionable paid approval or rental is requested until the local resource gate,
fresh exact quote, account-specific charges, host keys and independent shutdown
workflow are verified. No paid resource, upload or credential use has occurred.
