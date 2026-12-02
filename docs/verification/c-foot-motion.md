# Native C detached right-foot motion

**Result:** A cold-start reversal from the calibrated high-step hover moved the actual RF sole center **138.0 mm** and held at least **137.5 mm** of goal-axis displacement for **0.50 s**. Both hands and LF remained valid supports. A longer reversal reached **169.7 mm** before LF slip stopped it. This is detached motion, not continuous lift-off, landing, transfer, or a learning result.

## Bounded attempts

MuJoCo Native 3.14.0, CPU, directional C, `asymmetric_high_step`, 2 ms physics, base `1727924`. Each attempt independently earned admission at 1.730 s. Goal offsets are in the landing tread frame (lateral, along tread, outward normal). Travel is measured from the admitted sole center to actual guard-clean endpoints, not from the reset pose or from a reference.

| Attempt | Goal offset (mm) | Peak clean travel | Outcome |
| --- | ---: | ---: | --- |
| Elevation | (0, -14, +132) | 80.5 mm, including 75.6 mm vertical rise | Stopped before the next command at 3.636 s: the 20 ms coast sample predicted RF ankle-roll ROM exit. |
| Reverse inboard | (-130, -80, +85) | 169.7 mm | Stopped at 5.620 s after 0.296 s of eligible dwell. LF slip was 8.46 mm/s applied and 22.37 mm/s endpoint/current against 10 mm/s. LF lost its support bit despite 578.4 N normal load at endpoint/current. |
| Lateral outboard | (+130, -35, +40) | 42.7 mm, including 40.0 mm lateral | Stopped before the next command at 3.054 s: the 20 ms coast sample predicted RF ankle-roll ROM exit. |
| Short reversal | (-113, -55, +65) | 138.0 mm | Qualified at 5.410 s. Terminal world displacement was (-110.7, -63.6, +51.8) mm. |

In the short reversal, the final dwell's worst goal error and sole speed were 8.10 mm and 4.92 mm/s, measured over all three contact epochs. Peak retained LF slip in the entire run was 9.47 mm/s. Minimum hand cone margins were +19.4 N LH and +57.2 N RH; no grip released. The admission window's destination gap was 9.003 to 9.481 mm at all epochs. Minimum source and destination gaps over the entire run were 129.85 and 7.96 mm, with no RF leg manifolds. Absolute motor work including admission was 19.43 J. In the two predictive stops no offending command was applied, and the saved terminal intervals remained guard-clean; the long reversal's actual failed interval is saved with `clean=false`.

## Protocol

The same unmodified C XML and frozen Native landing calibration provide one reset pose and the motor preload ramp. Each case constructs a fresh Native owner with zero velocity, inactive equalities, full stamina, and no archived solver state. Both hands acquire through the owner on the first tick. The detached RF has to re-earn the landing hover's 0.20 s calm, gap, center, orientation, and closest-point speed gate before motion. There is no crossing prefix, no imported state after reset, and no landing or release command.

From the measured admission point, bounded hinge motors follow a 3 s smooth Cartesian reference using the live RF Jacobian and the original braking envelope. The shorter goal was a single follow-up to the LF slip at the end of the long sweep. The unchanged Native support/grip/ROM/load guards are evaluated at applied, endpoint, and current, alongside the existing 0.2 mm pair-clearance and no-moving-leg-manifold checks. The existing coast and command-ray screens are sampled kinematic warnings, not trial states or contact predictions. Each attempt is bounded by 2 s for admission, 5 s for motion and dwell, and 22 s wall time. No root force was applied.

## Artifacts and replay

All four attempts are under [`outputs/c-foot-motion-final/`](../../outputs/c-foot-motion-final/), with an aggregate [report](../../outputs/c-foot-motion-final/report.json) and a model, result, events, and numerical trace per case. The accepted [trace](../../outputs/c-foot-motion-final/reverse-short/unified-trace.npz) has 2,705 integrated intervals and numeric SHA-256 `1795845def7887e6f016f6613a0107fc8ec1b7408742197c091c0c398b7d7016`. All four trace and XML digests were checked. Replaying just saved motor controls and hand intents in fresh Native owners from the frozen seed reproduced `qpos`, `qvel`, time, anchors, equality flags, sole center, support bits, stamina, and release decisions exactly at all saved ticks, including the failed LF interval.

CPU OSMesa renders show measured endpoints, not a new simulation: [short 1x](../../outputs/c-foot-motion-final/reverse-short-1x.mp4), [short 0.25x](../../outputs/c-foot-motion-final/reverse-short-quarter.mp4), [long stopped 0.25x](../../outputs/c-foot-motion-final/reverse-inboard-quarter.mp4). All are 1200 x 372 H.264 at 50 fps; the short clips have 270 and 1,082 frames.

Run from the C training worktree, with a fresh output directory:

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts
R=outputs/c-foot-motion-replay
"$PY" -B scripts/probe_c_foot_motion.py --out "$R"

PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
MUJOCO_GL=osmesa LP_NUM_THREADS=2 PYTHONPATH="$PYTHONPATH:$PIL_SITE" \
  "$PY" -B scripts/render_unified_learning.py --source "$R/reverse-short" \
  --output "$R/reverse-short-quarter.mp4" --mp4 --fps 50 --speed .25
```
