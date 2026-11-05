# Foot Contact Realism Gate

Base: `7dad183`. **Conclusion: B, partially representable but not robustly
supported. The sustained-RL foot-realism gate is not passed.** This is not C:
the rig can yaw its feet and already achieves primary leg weight bearing. It is
not A: neither the saved motion nor the diagnostics establish natural inside/
outside edging, sustained yawed resting stability, or improved support efficiency.

No PPO, GPU execution, physics integration, new rendering, rental or paid action
ran for this audit. Existing Native/GPU ledgers and halts remain untouched. The
final bounded audit took 2.593 seconds, used one CPU, and had zero step/rollout
guard violations. All configuration changes were disposable scratch poses.

## Representation And Expressivity

Each physical shoe is one symmetric rigid BOX, 80 x 190 x 36 mm. Local +Y is the
toe; local +Z is the sole normal. The visible rounded toe, heel and upper have
collision masks zero. There is no articulated toe, deformable shoe, distinct
medial/lateral rubber or rand mechanics. Contact points can lie on a sole edge,
but the environment does not name or reward those regions.

The physical contact geoms are `left_foot_geom` and `right_foot_geom`. Explicit
shoe/surface pairs use condim=3, friction min(1.8, surface friction), and no
torsional/rolling rows. Distributed contact forces can still produce a moment.
Feet never attach; hands have bounded, bilateral three-row point constraints.

Relevant implementation: `src/boulder_v1/mjcf_builder.py:312-374,405-420,457-467`;
`support.py:97-177`; `grasp.py:335-346`.

Each leg has six controlled hinges: hip pitch/roll/yaw, knee, ankle pitch/roll.
Hip yaw is +/-45 degrees; ankle roll +/-25 degrees; ankle pitch -45..35 degrees.
All twelve leg motors are in the normalized reference-rate action space, with
0.5 rad/s reference speed, 2 rad/s^2 acceleration and compiled ROM/torque limits.
There is no ankle-yaw or toe joint. Whole-leg orientation can supply foot yaw.
Technical ranges are not a clinical anatomical model.

Native and GPU support require sole/contact and selected-surface/contact normal
alignment >=0.9, force >5 N per supporting surface, and slip <=0.01 m/s.
`acos(0.9)=25.84 degrees` is a normal-tilt limit, **not a yaw ban**. Yaw about the
support normal can preserve sole alignment. Inversion, yaw and sidewall loading
are different; ordinary 90-degree sidewall/rand contact is not admitted as sole
support. Wall contacts are not credited STEP support.

Evidence: `support.py:135-168`; `gpu_env.py:291-312`; actual joint ranges in the
recorded XML and `mjcf_builder.py:312-374`. Normals/tangent slip are meaningful,
but no anatomical region or desired loaded-foot style is exposed in the current
465-feature actor observation/reward.

## Controller And Task Bias

The canonical box target is the projected-up hold face with an 11 mm foot-site
offset (`contact_geometry.py:64-104`). The foot site is a forefoot reference, not
a physical toe-tip sensor: 55 mm ahead of the collider center and 40 mm behind
its front face.

Maintained foot IK/reference targets preserve full shoe SO(3), including twist
(`contact_ik.py:306-337`, `whole_body_reference.py:96-108`). Natural foot candidate
search changes body translation, not an inside/outside foot-orientation family
(`foot_reference_candidates.py:297-346`). Natural foot steps choose zero root yaw;
airborne -0.25 rad pitch does not demonstrate loaded edging. Landing checks are
explicitly flat-footed (`natural_climbing.py:154-260,282-287`).

Source admission additionally requires the foot site inside the selected face,
positive real sole overlap and tight sole-plane/penetration residuals
(`static_state.py:120-173`). The whole shoe need not fit. These source/reference
rules can reject partial-overlap postures that the live contact sensor supports.
They are not foot welds, but they bias initial/teacher distributions.

The successful Native teacher includes posture-dependent support allocation and
Cartesian/landing corrections. GPU uses a fixed source-preload bank blended over
0.2 s, not that complete adaptive teacher. Neither is evidence that arbitrary
edging and pelvis/arm-rest strategies are trained or robust.

## Recorded And Rendered Behavior

Audited complete Native recordings: frozen BASE `4fc9918adf2542ebb42668fceb9ae6a6`,
motor BASE `1956778df2aa47d1aebde24d32e75263`, and known +5% limbs
`286c7c6989634a148c3fdb01bfe4313c`. Existing rear final PNGs and their 1x video
reports corroborate nearly frontal forefoot placement, not loaded side edging.
No new view or video was generated or used as force evidence.

| Saved-posture statistic | Frozen BASE | Motor BASE | +5% |
| --- | ---: | ---: | ---: |
| Largest absolute shoe yaw, either foot | 2.48 deg | 2.42 deg | 2.45 deg |
| Median elbow flexion, left/right | 47.42 / 22.74 deg | 50.23 / 22.21 deg | 54.55 / 27.59 deg |
| Reconstructed action-period median feet/BW | 90.93% | 90.99% | 91.72% |
| Recorded arm / all-motor absolute work | 47.77 / 200.82 J | 49.65 / 202.99 J | 60.44 / 231.98 J |

Angles are from all sparse saved poses, not every native tick. The larger
approximately 15-degree sole tilt occurs in movement/airborne phases and is not
proof of loaded inversion. Force medians are reconstructed fresh-scratch samples,
not saved all-tick applied forces. Work is the original all-native-interval
midpoint-velocity QualityMeter result for actions, excluding the first two seconds.

No sampled loaded foot met the declared *yawed dominant-edge* heuristic: >=15 deg
yaw plus >=70% normal load in one outer-20% side band and >=0.5 normalized lateral
centroid. This heuristic is not human-style ground truth. A flat box manifold's
corners are on edges even when the load is balanced; counting corners would
falsely claim inside/outside edging.

## Leg Versus Arm Support

The BASE motor endpoint has bodyweight 768.123 N and **696.324 N upward through
the feet, 90.65% BW**, directly preserved in its saved fresh-endpoint measurements.
This is not an arm-dominant hanging counterexample.

Force direction matters. Hand equality vertical force is +84.560 N, while the
right-hand collision contributes -13.660 N. Net hands vertical force is +70.900 N,
9.23% BW. The slight non-100% sum agrees with COM acceleration -0.01148 m/s^2.
Saved foot/equality vectors are numerically reproduced by the fresh reconstruction
within 1.8e-13 N; hand collision is separately identified rather than omitted.

The individual equality-force norms are 41.020 and 104.976 N, not their vertical
support. The sum of net hand external resultant norms after collision cancellation
is 77.709 N and is explicitly not grip/fatigue load. Equality signs are checked
against hand-site Jacobians. Internal self contacts are excluded from whole-body
external balance; other contacts, gravity and COM acceleration are included.

For BASE, COM is 38.5 mm and pelvis 56.6 mm behind the normal-load-weighted foot
contact centroid. COM's horizontal foot-hull margin is +10.7 mm; pelvis's is
-7.5 mm. For +5%, COM is 69.6 mm behind the centroid and 21.9 mm outside the
foot-only hull while the hands stabilize the body. A centroid is not a COP/ZMP,
and a foot-only hull is not a certificate or failure test when hands exert force.
The audit does not substitute root/pelvis acceleration for COM acceleration.

Arms are still substantially flexed, and joint effort matters even when little
work is done. Motor BASE's recorded capacity-normalized squared upper-joint torque
integral is 11.342 s over 44.932 action seconds; shoulder RMS torques are about
19.45 and 23.26 Nm, elbows 12.00 and 11.84 Nm. These are motor-effort proxies, not
metabolic cost, muscle activation or co-contraction. Straight arms are not an
unconditional objective, and high foot load does not guarantee low arm strain.

## Matched Cold Posture Probes

Seven bounded two-leg IK/preload probes retain the recorded-final BASE model,
holds, root, waist and arm references. Both +/-20-degree yaw changes converge
within compiled ROM and several pass the existing instantaneous admission rules.
This proves nonfrontal orientation is expressible; it does not prove sustained
inside/outside edge stability.

| Instantaneous cold trial | Feet/BW | Squared normalized arm torque |
| --- | ---: | ---: |
| Original final frontal posture | 0.9055 | 0.00502 |
| Both toes yawed outward by 20 deg | 1.0744 | 0.18477 |
| Both toes yawed inward by 20 deg | 1.0116 | 0.10394 |

These have different nonzero COM accelerations and independently assessed
preloads; they are **not** controlled integrated efficiency demonstrations.
Nevertheless, they expose why an unconditional feet/BW reward is unsafe: hands
can push downward, increasing foot load beyond bodyweight while arm effort rises.
Yaw alone does not establish edging, comfort or energy benefit.

Some biased placements fail canonical source admission while both feet still
show real >5 N nonslipping collision support. The separate diagnostics identify
site centering as one veto: the left forefoot site at -84.3 mm exceeds a 60 mm
hold half-width for one medial-bias probe. The composite gate may reject other
conditions too; raw support does not make that rejected pose executable or safe.

No controller refinement, forced attachment, hold movement, support-force injection,
threshold relaxation, trajectory integration or claim of sustained balance was
used to make these probes pass.

## Implemented Scope And Training Decision

The smallest justified change here is **evaluation instrumentation**, not extra
joints, a deformable shoe, or a weakened support predicate. New
`src/boulder_v1/foot_realism.py` provides NumPy/JAX-compatible yaw/tilt/availability,
sole-local region fractions and force-weighted centroid, signed load sharing and
normalized torque proxies. Sidewalls/ineligible points are not silently counted
as sole edges; regions are geometric labels, not new collision laws. Degenerate
yaw is marked unavailable. The CPU JAX test verifies batched JIT without host
conversions; it is not GPU runtime validation.

`scripts/audit_foot_realism.py` implements the bounded read-only audit with step/
rollout/training guards, 120-second wall and 2 GiB RSS limits, artifact hashes and
force-sign/closure checks. Source hashes are in the final v5 report. Earlier v1-v4
development reports remain untouched and are not claimed to match final source.
Ten focused NumPy/CPU-JAX feature tests pass.

Native/GPU geometry, controllers, actor observation layout and rewards were **not
changed**. Training does not yet receive these new features automatically. Future
observation/reward integration must be versioned and GPU-tested after the allocator
gate; no reward for always edging, always straightening elbows, or simply maximizing
foot force has been enabled.

**No sustained PPO starts.** B is not an automatic permission: robust edging and
natural resting-effort improvements are unestablished, and the separate CUDA OOM
halt remains unresolved. `configs/macro2_foot_realism_gate_v1.json` preserves the
user's six-hour local campaign structure as a blocked plan, not authorization.
First validate matched sustained frontal/inside/outside postures and meaningful
effort/load evaluation, plus allocator readiness under new explicit authority.
Then use the bounded campaign for stance/load-sharing, placement variation,
transfers/loading and frozen evaluation, reporting physical outcomes separately
from cosmetic variation or reward increase.

Final local evidence: `outputs/macro2-foot-realism-audit-v5/report.json`.
SHA-256: `c485f78ecb55e33b959caaef903a3077f7d85f9b1c2df0f21936a4d76095318e`.
Recorded sparse states are not full dynamics checkpoints. Reconstructed forces
are explicitly fresh scratch solves, not historical applied-force replay. Frozen
Macro 1, hybrid witnesses, failed learned results and all closed accounts remain
the authoritative historical evidence, unchanged.
