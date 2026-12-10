# C independent reinforcement learning

Base `dee4f6f293ae2739c4fde4dddb734d8dfaf5f110` on `feat/c-core-contracts`.
Independent worktree `boulder_prototype-c-independent-rl`, branch
`feat/c-independent-motion-rl`. No team-handoff commit is required. The physical
plant, existing controller paths, old checkpoints and core readiness routes
are unchanged. Independent training is not a continuation of any of those routes.

## Teacher and student architecture

```text
Offline teacher: waypoints + clocks + RF IK + retained-support correction
                 -> rate/ROM-limited reference + feedforward + grip intent
                 -> PD + bounded motor control -> Warp physics -> measured guards
                 -> captured pre-action state, command, solve and outcome

Independent: measured observation -> 56-coordinate policy action
             -> generic ROM-bounded relative joint target + effort + grip
             -> same PD gains, actuator torque bounds, real grip and Warp contact
             -> guarded progress/reward -> next measured observation
             ^ an admitted source/RSI snapshot enters only at episode reset
```

Teacher pose, pelvis and retained-foot corrections generate motion; they are
not motor execution. The Connected teacher takes a 10 Hz supervisory action
(100 ms, up to 50 active ticks). RF IK, reference brake, PD and grip run at
500 Hz (2 ms), retained-support corrections at 100 Hz. The reference brake
limits reference speed to 0.5 rad/s and acceleration to 2 rad/s^2, with a
range-of-motion stop; this is not a physical hinge-velocity limit. The teacher
stores the reference rate for that brake, but PD damps measured velocity
against zero, not commanded reference rate. The neutral teacher action still
advances unload/lift/cross/approach/press clocks. Its root-balanced press maps
estimated reactions to hinge feedforward (bounded +/-24 Nm correction), not to
external forces. The LF ankle prior/correction also enters total feedforward.
The captured reference, rate, total feedforward, held grip intent and result
control cover those channels; joint angles alone would omit them. Warp does
not accept teacher writes to actuator or equality state during execution. The
grip owner handles requests, measured acquisition, directional load, cooldown
and fatigue. The root is unactuated.

Release and reverse-loading run PD and their RF servo at 500 Hz. Rise/heel
refresh their IK at 50 Hz with 500 Hz PD; the detached hand goal carrier also
changes retained gains and adds measured bias correction. The exact Connected
target/effort decomposition is not an assertion of compatibility with those
different gains. A future collector can either verify the affine torque
equivalence against the student's gains or use a separately versioned actuator
interface. Older detached-foot presets couple motion rate with a knee action;
that implicit clock is not inherited here.

The new action ABI `c_independent_joint_target_effort_grip_v1` is fully active:
27 normalized errors requesting up to +/-0.5 rad from the measured hinge
angle, 27 signed feedforward efforts at 128 Nm/unit, then two grip intents.
The relative position target is clipped to the compiled joint range. Fixed
generic PD applies `feedforward + kp * target_error - kd * measured_velocity`;
motor gear and the actual control bounds apply last. There is no internal
reference integrator, arbitrary teacher rate restriction, hidden position or
torque feedforward, or time-based command. Saturation is physical and limits
effective action authority; both target and effort can affect a hinge's torque.
For a held action the same relative command is applied at each physics tick.
The initial experiment fixes 2 ms decisions (500 Hz) because only the teacher
tape is measured at that cadence across the whole task. A 10 ms sample-and-hold
replay is a separate diagnostic, not an interchangeable checkpoint ABI.

The 213-wide `c_independent_measured_contact_obs_v1` includes root and hinge
positions/velocities, previous request and applied controls, retained/source/
destination geometry relative to the body, sole-to-goal pose, RF role, measured
load/gap/slip/support for both RF roles and retained LF, gripper state/load and
capacity, fatigue/cooldown/violation, and measured contact-gate dwell. It does
not contain a case ID, future reference, path-relative timer, teacher phase,
or teacher goal trajectory. Frozen identity normalizes nothing at runtime;
the source-unit conversions in the observation descriptor are fixed. One
seeded actor and initial latent standard deviation 0.02 are used across the
matched arms before the offline BC treatment. No BC is used by scratch arms.

## Contact and reward

The student uses the core Warp contact owner and its loaded-slip, unexpected
contact, retained-foot, grip, ROM, and zero-external-force checks. Contiguous
all-epoch seated unloading below 20% of the frozen source load for 0.10 s gates
separation. Raw source load and manifolds must be zero and gap above 0.2 mm
for 0.20 s. Source recontact fails. Destination contact is not allowed before
measured separation dwell. The shared v2 point-velocity check applies at
touchdown and rearms after force-free/absent contact. Connected success requires
all-epoch support, at least 12% BW, 3 mm / 2 degree canonical registration and
calm, uninterrupted 1 s dwell. There is no teacher press-ramp completion flag
to wait for; only the measured stable load matters. Operational faults do not
become PPO failure samples. Deliberate release of a retained grip does not
bypass the guard. Full evaluation does not reset in the middle.

Reward per physical interval: up to 0.15 best-so-far source unloading, one 0.25
separation credit, up to 0.20 improved goal proximity after separation, up to
0.20 supported registered load progress, and +3 for measured success. Clean
progress gains are bounded and non-repeatable within an episode. Failure costs
2; time costs 0.04/s, work 0.001/J (absolute motor power integral), effort
0.00002 per Nm-s, action variation 0.002 times the mean squared change per
decision, and grip fatigue 0.1 per unit consumed. These are initial experiment
weights, not optimized biomechanics or a proof against all incentives. A
failing tick earns no progress. Initial RSI progress is not a reward; destination
hold credit resets for randomized starts. Acceleration and oscillation can be
evaluated from time-aligned trajectories; there is no reference tracking loss
in PPO. Compare measured success first, then time, work, stability, grip demand
and movement differences on jointly successful cases.

## Demonstrations and RSI

The only new teacher change is in the collector: subtract the existing
registration offset from approach/landing aim. It does not change the canonical
acceptance center, installed controller defaults, press law, geometry, or
guards. The opt-in tap records the actual 2 ms commands inside the existing
500 Hz loop without changing the 100 Hz support refresh; no broad tuning.

Dataset `c_independent_demonstrations_v1`: `manifest.json` pins the physical
model, conditions, per-trajectory outcomes, tick/array schema and `data.npz`
SHA-256. Numeric arrays without pickle are indexed `[physical case, tick, ...]`.
`obs`, `action`, `present`, `representable`, `previous_representable`, `valid`,
`snapshot__*`, `teacher__*`, `trace__*`, and `stage__*` separate coherent pre-action
observations and actions from post-step results. Teacher audits retain exact
reference/rate, feedforward, control and the three contact epochs. Whole failed
attempts stay labeled and visible but do not enter BC or RSI. The captured
source remains usable by scratch if freshly admitted even when the teacher
fails. Never mix train/development rows by adjacent frame. Current train and
development cohorts have distinct press/start conditions, but **one geometry,
one RF hold pair, one capability**. Repeated lanes are not diverse cases. Final
is not used in the driver. New geometry/capability cohorts and independently
precommitted final evaluation are needed before an adaptation claim.

RSI restores full integration input fields, anchors and active grip constraints,
fatigue/timers, measured guard context, and previous applied action context.
It rebuilds derived state and observation with a fresh forward solve without
stepping or restoring teacher reference/rate. RSI validation happens before
use; the first/middle/last eligible tick per band and trajectory can be selected
without using later observations as runtime inputs. Training resets within a
fixed bank only after done; a live neighbor's integration and observation are
preserved. Evaluation uses only ordered time-zero loaded sources. Recorded
snapshots are not core live endpoint tokens, and a forward re-solve is not a
promise of bit-identical solver-derived values.

Historical improved-release is already core-qualified in its reported development
cohort and the independent carrier/capture support release-only as a separate
family. This run qualifies the changed-aim Connected teacher and its RSI bands;
it does not readmit reverse landing (v2 failed its guards), rise/heel, or detached
hand as Connected demonstration data. Rise/heel and detached witnesses use other
goal/actuation conditions; an active-toe archive has richer motor telemetry, but
none is a corrected Connected witness. No successful return or hand transfer is
required for the first controlled independent experiment.

## Warp results and limits

Hardware GTX 1660, MuJoCo/MJX 3.14.0, Warp 1.17.0, JAX 0.8.2, Python 3.12.13.
Artifacts are local under `outputs/c-independent-verification/`, not Git-tracked.

| Check | Result |
| --- | --- |
| Canonical teacher | Train cases 500/501 succeeded at 6.646/6.664 s; development 502/503 succeeded at 6.664/6.666 s. Train 6,655 representable pre-action examples; about 119 mm excursion, about 99.57 N terminal load, 1 s dwell. Development is not training data. |
| Same-state actuator map | Teacher and policy execution normalized control differ by at most 7.45e-9 at the recorded poses. All captured teacher targets/effort/grips in both train lanes fit the 56 coordinates at 2 ms. |
| Full-source replay | Frozen relative-label tape in the original lane-isolated diagnostic failed retained support at 4.114/4.784 s. Re-encoding the recorded absolute targets at the live pose in the original 2-lane shape reproduced motor intent but stopped with code 5 at 1.018/1.004 s: fresh physics reached clearance without a qualifying seated streak. The latter clock matched the tape, qpos differed by at most 0.000144 (mixed units), load by up to about 10 N. The experiments change both feedback representation and batch shape, so they do not isolate a single cause. A full replay is **not** demonstrated. No gate was relaxed. |
| Separated-state replay | Captured motor targets through the independent action interface, no intermediate reset. 2/2 at 5.176/5.208 s from separated RSI; 116.4/116.9 mm excursion, 8.25/8.26 mm/s approach, 100.475/100.480 N at the target, about 0.133 mm registration and 1.0 s dwell. Max measured qpos error 0.000105 (mixed units), applied-control error 0.00182 and instantaneous RF normal error 8.70 N. The measured student dwell gate can complete before the teacher's press-ramped suffix ends. This proves a substantial detached-to-loaded segment, not loaded-source separation. |
| Approach-state cadence | 2/2 from approach at 2 ms and 10 ms command holds, after 3.100 and 3.102 s respectively, about 15.8 mm RF motion. This local suffix does not establish 10 ms full-route expressiveness. |
| Operational check | Explicitly replaced teacher preparation/step/pose methods with errors. Zero actions did not execute the teacher and faulted code 2 after 28/38 ticks. An independent effort-channel intervention changed qvel by 0.0623 in the first tick. Six first sampled RSI bands admitted in both lanes; restored integration was exact and observation error at most 3.88e-7. The production bank validated all 22 selected RSI rows plus two sources. Selective reset and invalid-action isolation passed. |
| Learner | One 16-decision diagnostic PPO transaction, plus real operator-driver startup/resume of 8+8 decisions with dual pins. Frozen likelihood discrepancy 0 in the diagnostic; restored actions identical. No BC fitting. Development frozen evaluation from the full loaded stance, B operational smoke only, 0/2 (82 ms each). This is not a learning result. |
| Throughput | Two worlds x eight decisions, three warm no-update collects: 332.7 decisions/s aggregate (21.1 s first compile+collect). Not a large-batch estimate or warm PPO throughput. |

| Artifact | SHA-256 |
| --- | --- |
| `connected-train/manifest.json` | `eb3f97861eecf1c6f315a5cb30372c55502e5091d3fc285368ef20c4811f83e1` |
| `connected-development/manifest.json` | `4b741e973499ff195e4371f67a08a11c51bb0b704bab09dff2ad62777c0f39d9` |
| `replay-targets.log` | `07f8266f818bdbfb64d5894717a5c97c36e60f3acda406de93ebd885b509b4d1` |
| `replay-separated.log` | `079e6aabd4ab002db80f1cf58287f38eec1b2595590f5e4fe880c4f069069b38` |
| `operations.json` | `cefe44fef1ed751ea70c99929d8ae38f69e9725d27fe89f92b33357a1ffa65fd` |
| `operational-start.log` | `dc6846a4fde2f4b10bded93fa69fda8b943c1b5b35059e719352e4f2c60850f3` |
| `operational-resume.log` | `695e5df52a77c007421acfc69ed43e0e5150ac91c5b4b666d30a6cea6ad29dee` |
| `operational-eval.log` | `de6e8b0e2b3188f2a152ca7b1a18f39629c2377ea0a5ab1a4992392a25e2812e` |
| `operational-case502.mp4` | `104a8e13a4f21b71b3e44a500295cc09d056c246d74365895cc43060f2ab8445` |

The focused CPU run passed 44 protocol, dataset/tap, core learner/live, Native
tread, renderer and historical Connected integration tests. These are separate
from actual Warp results. A full matched B/C/D/E/F experiment, qualified new
geometry, and full-source teacher replay parity remain open. Use the
[operator protocol](../c-independent-rl.md); do not promote from replay alone.
