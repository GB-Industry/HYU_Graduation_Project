# Track A Learned Transfer Preregistration

Recorded before fresh physical experiments, 2026-11-19, base `273ec7d`.
This is one campaign, not a reopening or extension of Research V2.

## Qualification

Stage 2 release requires actual selected-hand source load/resultant <=1 N,
source gap >0.2 mm, no relevant collision/assembled contact, zero active grasp
equalities/rows, and both applied/endpoint evidence. Remaining three contacts
must be legitimate loaded support continuously for >=0.5 s, with original
stability, actuator, ROM, speed, friction and contact-lifecycle guards satisfied.
Any unintended stance-foot slip above 0.01 m/s disqualifies that episode.
Initial and prerelease hand force, clearance, support duration, action magnitude
and saturation, work, torque-squared integral and jerk are reported separately.
The destination is the actual prospective handhold, not an arbitrary release.
No mean-policy success gate is imposed on an otherwise reproducible stochastic
strategy. Detachment without legitimate sustained support is a failed episode.

NN32 is frozen by state SHA256
`86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df`.
NN16 is the prerelease learned comparator, not a newly trained release policy.
Matched arms are zero, independent physical positive control, frozen candidate,
frozen prior and state-independent zero-mean Gaussian random motor-intent control.
The random arm uses the frozen policy's latent marginal standard deviations but
no learned means, observations or feedback. Zero is not passive physics: channel
7 targets half support, and downstream impedance/allocation remains active.

Primary independent frozen stochastic seeds are 1103, 2207, 3301, 4409, 5501:
six indexed worlds per seed, covering three authored physical starts. Thus 30
independent action-randomness episodes are conditional on only three physical
starts, not 30 distinct postures. Mean is evaluated once on those six matched
worlds; its duplicate states are not independent stochastic replications.
Variance ablations use latent standard-deviation multipliers 0.5 and 1.5 at
seeds 1103 and 2207; the original multiplier is 1.0. All failures are retained.
Wilson 95% binomial intervals are descriptive; clustered start/seed limitations
and individual failure causes accompany them. Bilateral claims require separate
right-hand physical feasibility and frozen learned evidence; infeasible directions
remain unqualified and do not block suitable left-hand transfer initialization.

## Native Portability

Fresh GPU qualification and independent positive Native witnesses precede
learned exports. Corrected-encoder Native runs call the actual frozen actor at
0.2 s intervals; command replay is never portability evidence. Run mean on all
three starts and Gaussian on three independent seeds across the three starts
when practical. Export verifies exact checkpoint/normalization/log-std identity.
Same-input actor/distribution parity uses atol 2e-6, rtol 2e-5; observation-body
parity uses atol/rtol 2e-6. Physical trajectories and random streams need not be
bit-identical between Warp and Native. Report actual mechanical discrepancies,
contact-support semantics and motor processing separately from actor math.
Historical Native old-encoder results remain historical, with no promotion.

## Transfer And Generalization

Reach20 is explicitly a separate 20.0 s task; old 12 s failures remain failures.
Success requires genuine release, actual destination acquisition/admitted grasp,
loaded desired contacts and >=0.5 s stable landing/task window under original
gates. Proximity, commanded progress, open grip or a positive-controller success
does not qualify a learned transfer. No BC, imitation targets, teacher residual,
positive replay, injected forces/contact flags or relaxed capture/friction gates.

First train transfer only from genuine four-support source resets using the
existing NN32-derived Reach20 numeric initializer. Evaluate frozen checkpoints
against that untrained initializer, positive and zero controls. Save every four
completed PPO cycles. Diagnose physical target distance, acquisition/re-release,
normal/tangent offset saturation, support and failure histograms, not just reward.
Bound initial experiments to small checkpointed blocks, then continue only for
measured physical approach/capture improvement. Signed actual END-distance
progress and longer GAE may be separately versioned if current rewards plateau;
neither prescribes an action sequence. Optimizer attempts/acceptances and actual
on-policy interactions are distinct from resource reservation ceilings.

Previously inspected anchor/lateral/validation layouts are development evidence.
`test_support` remains protected and is not used for debugging. New final held-out
geometries will be generated only after checkpoint/profile selection, sealed
before evaluation and never used for training or selection. Until then, no
independent held-out-layout claim is available. Loaded inside/outside edging and
foot transfer are separate open capabilities, not inferred from foot loading.

## Execution

One fresh Research V3 account, <=172800 aggregate supervised active seconds,
one worker, no paid compute/push/merge. Native physics, compilation, inference,
checkpoints, rendering and cleanup use that same account. A shared GPU-UUID lock
and foreign-compute census exclude concurrent Track B GPU work; Track B's current
authority is CPU-only and halted. All historical accounts/artifacts/Macro 1 stay
byte-pinned and immutable. No unused historical allowance is execution authority.

The previous mandatory observation took 24.413599432 s while the launcher gap
remained <=53.818703 ms. The blocked syscall is unknown. Optional metadata is
removed from the mandatory numeric census, with phase evidence added; original
sample-BEGIN freshness and the 12 s expiry are unchanged. Fresh real workload
tests must include compilation, checkpoint publication, rendering and a 30 s
optional-publication stall. Pure/fake tests are not hardware readiness. Ordinary
contained job failures are recoverable; resource/hardware/monitor-integrity
failures remain permanent hard stops.
