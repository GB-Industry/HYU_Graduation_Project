# Stage 1 Preregistration

Base: `ecb9b8f`. This stage is exclusively four-contact stance rebalancing. No
transfer, route, contact switching, High-Level optimizer, imitation, recorded
teacher target, replay prior or Step 2 work is authorized. The Native hybrid is a
feasibility comparator, not a movement target.

## Frozen Objective

The primary endpoint is at least **10% less time-mean summed squared arm torque
normalized by original motor capacity** than zero reference-rate action, on the
preregistered held-out `C0_start_3` six-second hold. All ten shoulder/elbow/wrist
motors count; waist is excluded from this primary endpoint but included with all
25 motors in the secondary effort metric. If this start cannot be admitted and
physically sustained, the primary endpoint is unavailable, not replaced with a
favorable post-hoc start. All authored starts and held-out results are reported.

Both policies must finish six seconds, have >=99.9% valid contact coverage at both
applied and endpoint epochs, >=90% stable-time coverage, no physical/operational
failure and a final continuous 0.5-second readiness window. Failed or shortened
holds cannot win by accumulating less effort/work. Report all-motor effort,
per-joint RMS torque, signed four-limb force distribution, slip, work, raw and
filtered jerk, pelvis/root displacement/orientation, and shoe-yaw range as
secondary diagnostics. Static torque is effort even when mechanical work is zero.

Teacher-free PPO receives only physical observations and a contact-gated reward.
The scripted substrate is bounded reference-rate integration, original joint PD
and a fixed per-start motor-feedforward estimate. All 25 motor reference channels
remain free; the unused grip channel is zeroed. Reward specification is versioned
in the stance environment. No prescribed straight arms, shoe angle or maximum
foot-force objective is used. No reward-only or single-frame naturalness claim.

## Starts And Comparators

Independently solve multiple moderate root/waist perturbations for original C0
and LF-on-existing-foot-target contact configurations, without moving any hold.
This authors fresh static initial episodes, not foot-transfer training. Preserve
all failed proposals. Require original geometry/capture/startup admission and real
2.5-second device preparation plus a six-second physical zero hold before any
start enters the training bank. Freeze the accepted/rejected bank before PPO.
At least two distinct training poses and contact configurations plus a distinct
held-out pose are required; otherwise do not claim this experiment is ready.

Track B separately searches neutral, left-hip-turned and right-hip-turned poses
using bounded constrained static geometry and support-torque estimates. These
estimates are not applied forces or physical qualification. Candidate poses are
excluded from PPO starts and targets. Validate candidates in real GPU holds and,
where possible within three total Native episodes, actual Native integration.
Preserve physically sustained candidates as a future reference dataset only.

Frozen evaluation uses the exact same GPU initial state, reference, fatigue,
controller, horizon and perturbation for zero and PPO. An evaluation-only bounded
reference controller may approach an independently optimized pose, without
training on it. The maintained Native static hybrid is evaluated separately on
the same authored pose/contact/model; backend/source preparation differences are
explicit. GPU zero rates and a fixed-reference hybrid using that same substrate
are equivalent, not independent evidence. Native integration checks feasibility.

After unperturbed evaluation, repeat with a declared 0.1-second motor-only waist
pulse at two seconds, 5% waist-yaw torque capacity, deterministic sign. No root
force or state kick is inserted. Report sustained-readiness recovery. Held-out
evaluation never updates parameters or normalization statistics.

## Execution Gate

Fresh account: `outputs/macro2-stance-stage1-v1`, at most 5,400 active expensive-job
seconds including pose search, imports, compilation, validation, training,
evaluation, rendering, encoding and cleanup. One expensive worker, at most one
serial compiler/encoder child, 4 GiB tree RSS, 5 GiB total-device VRAM, >=1 GiB GPU
free, five-second cleanup reserve. At most three Native episode reservations,
each <=180 seconds and 6,000 intervals including preparation. Slots never refund.
Other jobs <=1,800 seconds. Cooperative headroom stops preserve checkpoints;
any new hard resource/integrity/monitor/unknown-cleanup violation ends execution.

Activate only after offline validation of previous terminal/evaluation fixes and
an independent supervisor gate. Preserve all 22 historical hashes and old halts.
No paid resources, push, merge or automatic continuation to Step 2. Sampled memory
monitoring is not instantaneous kernel isolation. Videos display sealed physical
states with literal past-sample timing and cannot independently certify forces.

Activation gate passed before the first expensive reservation: 74 CPU-JAX,
fake-owner and display-contract tests, 16 guarded mock pose-authoring tests and
52 synthetic supervisor tests. The prior post-stop fixes are included. Independent
review confirmed corrected deadline, cache/helper lifecycle, optimizer precharge,
checkpoint ABI and held-out admission gates. No physical work preceded activation.

## Exploratory Start Amendment

After first authoring `a7ca2fa931b54a0b8c0e01b793bac6a3` and physical validation
`bbb71f0580684b8f956118583b4ad6c7`, the prescribed C0 crouches failed geometric
reach, and the lateral/turned poses slipped during preparation. `C0_start_3`
remains the unchanged failed primary start; it is not replaced. Append three
explicit exploratory small raised/lateral starts as indices 5-7. For newly solved
non-C0 static sources, apply the fixture's existing declared 1 micrometre root
compression once before freezing FK support frames, rather than accidentally
omitting it after re-solving the source. This is an authored starting coordinate,
not force injection, a load-dependent adjustment or a changed contact threshold.
All new starts must pass the same physical validation before PPO. Any findings
on these added starts are exploratory, not the preregistered primary endpoint.

Validation `fe658f2c0e5a4eb39c0f5827f4b467f0` sustained four unoptimized C0 starts
but rejected the unoptimized LF starts for early slip. It also sustained one
independent LF optimized comparison pose. Append a declared geometric pelvis-turn
grid (indices 8-11, yaw 0.16/0.22/0.26/0.19 rad with opposite waist-yaw offsets,
8-12 mm root raises) to explore leg/ankle posture rather than copying any candidate
joint coordinates. These are new unoptimized starts, not imitation or candidate
pose targets. The original primary start and all earlier rejections remain.

## Checkpoint Comparison

After 256 scratch PPO cycles, the final checkpoint's physical evaluation
`d00c46613d4042f8a7aef5b686ebeac2` did not clear the stability criterion. Evaluate
checkpoint 192 as a separate exploratory comparison: its aligned 32-cycle
training-reward block was best among the eight blocks, with nine physical
failures versus 149 in the final block. Selection uses training logs only, not
held-out results. Preserve both checkpoints and their failures; neither can
replace the unavailable primary endpoint or establish naturalness on a frame.
