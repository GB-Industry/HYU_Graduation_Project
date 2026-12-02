# C large-motion readiness

Baseline: `172792452245775c93bc3c3d5cd312f3b9e6f64d`. All physical motion in this report ran on Native MuJoCo CPU, at 2 ms. No reinforcement learning, body edits, friction changes, root actuation, or changes to the 10 mm/s slip guard. The fixed-base diagnostic is an explicitly different model used only to isolate motor tracking.

## Why the earlier clips were nearly static

Near-touch attachment need not move the pelvis. Partial unloading leaves the foot on its starting tread. The calibrated landing carrier starts only 10 mm above one tread, permits only 5 mm/s vertical goal motion, keeps its support references fixed, and has very small motor trims. It is designed for the last part of a landing, not for crossing space. The original stance also clips each joint target to a small source-relative box (for example, 0.24 rad shoulder and 0.28 rad hip/knee); holding or repeating an action does not accumulate reach. Its reference also brakes at 0.5 rad/s and 2 rad/s^2. Wider ROM does not imply faster references or safe force redistribution.

The [compiled-body and workspace audit](c-workspace-evidence.md) inventories axes and ranges, actual link lengths, coupling through the serial chains, actuator gearing and collision masks. C has 325/255 mm upper arm/forearm links and 430/431 mm thigh/shank, separate forearm twist, a single wrist hinge per arm, and two ankle hinges per leg (no independent ankle yaw). Hand and shoe positions and orientations are therefore coupled; a position match is not a full-frame match. The collision checker only sees compiled, filtered proxies. In 131,592 fixed-root FK endpoints and separate multistart pose searches, both legs reached an oriented 190 mm rise target and both hands reached an oriented 250 mm inward cross-body target without detected scene penetration at those endpoints. Neither target was matched in the old box. The harder 330 mm inward hand target had no position match in this search; forced cross-body foot positions struck opposite-leg proxies; some toe-out targets were feasible as axis-only but not full-frame poses. These misses do not prove globally unreachable poses. Backstep, drop knee, and flagging were not qualified as load-bearing techniques. No versioned model correction is justified by this evidence alone.

## Motor evidence

| Case | Actual measurement | Qualification |
| --- | --- | --- |
| Fixed base, gravity and contacts disabled | Each hand traveled 1.047 m from its diagnostic start; each foot 0.546-0.547 m. Waist yaw spanned about 60 deg. Peak tracking error 2.40 deg, no motor saturation or measured ROM excess. | Motor diagnostic only, not wall reach or climbing. Its reference speed differs from the loaded controller. |
| Slab, left hand retracting from a separately admitted detached stance | 123.1 mm hand-site excursion, at least 121.9 mm along the goal axis for a 0.50 s dwell. Right grip and both feet remained valid. | Supported detached motion; no source release or destination acquisition. |
| High-step, right foot retracting from a separately admitted detached hover | 138.0 mm sole travel, at least 137.6 mm along the goal axis over 0.50 s. About 52 mm of world-Z rise, peak retained LF slip 9.47 mm/s, 19.40 J including admission. | Supported detached motion using `GoalMotor`; no continuous lift-off or landing. |
| High-step, longer right-foot retraction | 169.7 mm guard-clean sole travel; 0.296 s eligible dwell before retained LF slip reached 22.37 mm/s. | Failure. Separate outboard/elevation attempts stopped at predicted RF ankle-roll ROM exits. |
| Compact, slab, and wide loaded stances | Actual chest rotation relative to pelvis 20-24 deg; actual measured separate rise 43-58 mm. Compact roll shifted pelvis roughly 106-110 mm laterally relative to its neutral control. | Real four-contact motion; no limb transfer. |
| Loaded C shoe edges | Compact inside 304-306 N and outside 292-293 N, each at over 3 deg tilt and with two distinct loaded side-band points. Slab and wide reproduced tilted inside loading and outside load concentration, but the outside tilt was only about 0.2 deg. | Actual measured contact, not yaw classification or a complete backstep/drop knee. |

The three-contact hand and foot trials cannot be concatenated with the other tasks or called transfers. See the [hand](c-hand-motion.md), [foot](c-foot-motion.md), and [loaded-pose](c-loaded-pose-motion.md) protocols and trajectories. The baseline slab hand repeat qualified at 123.1 mm with 1.71 deg peak joint tracking error and 0.677 peak normalized motor use. The new foot pass had 4.00 deg peak tracking error, 0.57 deg RMS, 0.764 peak motor use, no saturated intervals, and at least 2.83 deg RF ankle-roll ROM margin. This differs from a proof of available torque in all postures.

## Controller and transfer blockers

`boulder_v1.goal_motor.GoalMotor` is an opt-in Native measured-state differential IK and bounded motor reference interface. The caller supplies moving-limb, retained support, and optional pelvis point/frame goals. It solves a damped task step around the current pose, with a joint posture bias and a second solve over unsaturated columns when needed. It can use virtual-root Jacobian columns to plan a coupled step but discards those components: only hinge targets and normalized motor commands leave the interface. It uses the same ROM, 0.5 rad/s and 2 rad/s^2 reference brake and original torque caps. It does not modify live state, solve contact forces, or replace the physical guard. The loaded probes respectively use the three-contact fitted motor prior or the existing geometric support allocator. The allocator's nominal balance is not a guarantee about actual friction, edge load, or directional grip margin after movement.

The generalized solver passed the same short RF task as the local-leg baseline. On the matched slab LH retraction it traveled 123.4 mm cleanly, but the RF then reached 23.20 mm/s with about 408 N of load. The local-arm baseline sustained 0.50 s there. The solver is therefore not a wholesale replacement for the arm baseline. For continuous RF clearance, a materially different variant updated all hinge references jointly from retained hand points, retained LF frame, free RF pose, and a pelvis target. It branched without reset at 3.838 s after the original departure gate. It hit retained LF slip at 3.914 s (10.003 mm/s, about 489 N normal load), before its first waypoint, with only 8.6 mm of clean lift-relative travel. The simpler detour reached its retreat waypoint, then failed in lift (10.006 mm/s). Neither reached hover; neither commanded landing. The prior continuous crossing's 67 mm before side collision and previously qualified reverse landing remain separate. No new continuous hand release was qualified: earlier guarded unload attempts failed on retained-shoe slip before requesting release. No full transfer or sequential transfer qualified.

The redesigned solver removes a reference-box restriction, not the loaded-contact bottleneck. The matched hand and foot outcomes, high normal load at support failure, and lack of torque saturation argue for predicting and controlling **retained-foot shear and contact motion**, rather than merely increasing stiffness, reachable ROM, or hold friction. The scratch scene checks are sampled warnings, not a continuous clearance certificate. The whole-body IK variant retains support geometry in its objective but does not optimize support loads in a contact dynamics rollout. Do not promote it on its kinematic objective alone.

## Reproduction

Run from `/home/yuchan/Desktop/project/boulder_prototype-c-training` with fresh ignored output paths. The commands do not use GPU. The existing reports above contain additional experiment flags, artifact paths and video commands for all cases.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-training
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts
opts=(--layout slab --hand LH --root-shift-m .02 .08 .15 --foot-seat-m .0004 --fit-preload --stance-gain 6 --direction retract --ramp-s 2.2)
"$PY" -B scripts/probe_c_workspace.py --out outputs/repro-c-workspace
"$PY" -B scripts/probe_c_free_motion.py --out outputs/repro-c-free
"$PY" -B scripts/probe_c_hand_motion.py "${opts[@]}" --out outputs/repro-c-slab-hand
"$PY" -B scripts/probe_c_hand_motion.py "${opts[@]}" --goal-motor --out outputs/repro-c-slab-hand-goal
"$PY" -B scripts/probe_c_foot_motion.py --case reverse-short --goal-motor --out outputs/repro-c-goal-foot
"$PY" -B scripts/probe_c_loaded_pose_motion.py --budget-s 150 --out outputs/repro-c-loaded
"$PY" -B scripts/probe_c_transfer_clearance.py --support-ik --out outputs/repro-c-cross

PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
export PYTHONPATH="$PYTHONPATH:$PIL_SITE" LP_NUM_THREADS=2
for speed in 1 .25; do
  "$PY" -B scripts/render_unified_learning.py --mp4 --fps 20 --speed "$speed" \
    --source outputs/repro-c-goal-foot/reverse-short --focus-geom right_foot_geom \
    --label 'C high-step: detached foot motion, not a transfer' \
    --output "outputs/repro-c-goal-foot/foot-${speed}x.mp4"
done
```

`--focus-geom` uses a fixed framing across recorded endpoints, replaces only the side view and overlays geom travel and rotation relative to the *first recorded frame*. Trial qualification distances start from the separately measured admission endpoint, so they are not identical to the overlay. The render does not interpolate or integrate motion. Keep the accompanying normal view for context. Foot and hand markers are available as `right_foot_geom` and `left_hand_geom`; the contact force, slip and edge loads in supporting trials come from the recorded solves, not from visuals.

| Evidence | Output paths under `outputs/` |
| --- | --- |
| Fixed-base motor diagnostic (not climbing) | `c-motion-free/free-motion-1x.mp4`, `c-motion-free/free-motion-quarter.mp4` |
| Fixed-root hand and foot reach plot (kinematics only) | `c-motion-workspace/workspace.svg` |
| Loaded slab, detached hand | `c-hand-motion-slab-retract-v1/swing-close-1x.mp4`, `c-hand-motion-slab-retract-v1/swing-close-quarter.mp4` |
| Loaded high-step, detached foot | `c-motion-goal-foot/reverse-short-1x.mp4`, `c-motion-goal-foot/reverse-short-quarter.mp4` |
| Loaded inside and outside edge | `c-loaded-pose-motion-v1/compact-inside.mp4`, `c-loaded-pose-motion-v1/compact-outside.mp4`; `compact-inside-close-quarter.mp4`, `compact-outside-close-quarter.mp4` in the same directory |
| Loaded torso rotation and elevation | `c-loaded-pose-motion-v1/wide-roll.mp4`, `c-loaded-pose-motion-v1/slab-rise.mp4` |
| Continuous crossing failure and longer detached foot failure | `c-motion-support-cross-final/retained-slip-1x.mp4`, `c-motion-support-cross/retained-slip-quarter.mp4` (same numeric trace digest); `c-foot-motion-final/reverse-inboard-quarter.mp4` |

Inspected decoded frames from the fixed-base diagnostic, loaded hand and foot, and outside-edge close-up. The focal clips are 1200 x 390 H.264, with the foot and hand quarter-speed clips lasting 21.65 and 15.05 seconds at 20 fps. The full-view clips retain the original behind/oblique/side framing.

## Return to learning

Use guarded, goal-conditioned **detached 10-15 cm motion on an admitted three-support state**, not nominal static landing or unloading, as the next learning target. Start with the RF short movement; the slab retraction is an independent hand candidate. Preserve the raw Native observations/telemetry (`qpos`, `qvel`, three-epoch supports/load/slip, orientation and goal, timestamps), actual motor controls, intended references/intent, `clean`/dwell flags and model hashes. Their motor commands are **not** 30-wide PPO action labels. The later training carrier should expose a measured, goal-relative target plus bounded motor residuals, retain a matching action transform and likelihoods, and record its own action/observation pairs under the same dynamic execution backend. Re-earn admission and test matched positives, disturbance cases, and terminal guards on Warp first. The Native motion traces are ready to use as physical references, but no new BC/PPO preset, Warp parity, or cross-layout robustness is claimed for these motions. To progress to continuous transfer, use the guard-clean route to hover as the upstream milestone and verify actual observed support and clearance before handing off to the existing landing carrier. Hand release needs a guard-passing unloading trajectory before starting any live acquisition trial.
