# C loaded pose and motion (Native CPU)

The unchanged `directional-v1` model held all four original contacts in 15/15 bounded trials on `compact_anchor`, `slab`, and `wide` (MuJoCo 3.14.0; see the report for the engine and model hashes). These are development witnesses from a prepared source, not learned motions, transfers, or generalization tests. Edge, roll, and rise are separate trials, not a chained skill.

## Measured right-shoe edges

Values are ranges over the longest continuous calm loaded-edge window, across the Native applied, endpoint, and current solves. The control carried about 148 N in either side band. Each qualified edge window had two distinct loaded points in its target band at every solve. Peak slip over all 15 complete rollouts was 7.724 mm/s (guard: 10 mm/s).

| Layout | Right-shoe edge | Band load (N) | Fraction of admissible bottom load | Signed tilt (deg) | Loaded dwell (s) | Tilted dwell (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Compact | Inside | 304.4-306.0 | 100% | 4.08-4.42 | 1.150 | 1.150 |
| Compact | Outside | 292.0-293.0 | 100% | 3.29-3.62 | 1.042 | 1.042 |
| Slab | Inside | 305.1-306.4 | 100% | 3.80-4.29 | 1.128 | 1.128 |
| Slab | Outside | 281.1-284.8 | 97.9-100% | 0.24-0.25 | 1.088 | **0 (tilt miss)** |
| Wide | Inside | 306.0-306.5 | 100% | 5.43-5.78 | 1.306 | 1.306 |
| Wide | Outside | 269.8-277.0 | 93.5-95.7% | 0.21-0.22 | 1.394 | **0 (tilt miss)** |

Slab and wide reproduce actual **outside load concentration**, not the 3-degree tilted-outside technique. Ankle targets are limited by the original ROM: the requested +24 deg produced bounded reference offsets of +21.51 / +19.53 / +16.74 deg for compact / slab / wide. Compact also used a -5 deg right hip roll reference. An exploratory repeat with the old edging probe on slab and a right hip roll of -5 deg failed foot support/slip around 1.338 s; wide with the same hip offset kept support but stayed below 0.24 deg in the terminal comparison. This does not rule out other guarded commands.

The load criterion is inherited from `probe_whole_body_edging.py`: at every solve, use assembled source shoe/ledge contact rows that pass tread, friction-cone, penetration and bottom-sole checks. Require at least 15% body weight on the bottom, at least 70% of that load in the requested band, normalized signed pressure centroid at least 0.50, and at least two band points 1 mm apart. A point is in the side band if the signed shoe-local lateral coordinate is at least 0.60 in shoe half-width units, and on the bottom if normalized shoe-local z is at most -0.80. Toe/heel and side bands can overlap. Tilt is measured relative to the ledge tread, not inferred from yaw or commands. `tilted_edge` adds signed tilt at least 3 deg to the full load criterion; both results require at least 0.50 s after the ramp and a clean full rollout.

## Loaded posture

Measured FK rotation is the angle of the actual chest orientation **relative to the pelvis**, compared with the settled start (not an input joint angle). The roll also moved the pelvis laterally. Rise is the actual pelvis world-z increase, not total 3-D displacement. Both had to exceed their threshold continuously for 0.50 s against both the measured settled start and a time-matched neutral: at least 15 deg of chest rotation with at least 15 deg of measured negative waist-roll change, or at least 40 mm in world z, respectively.

| Layout | Chest rotation (deg) | Roll dwell (s) | Pelvis x shift vs neutral during roll (mm) | Pelvis rise vs settled start (mm) | Rise dwell (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 22.7-23.7 | 2.216 | 106.3-110.1 | 44.8-47.1 | 2.570 |
| Slab | 21.0-21.8 | 2.236 | 96.3-99.3 | 56.3-58.5 | 2.558 |
| Wide | 19.8-21.1 | 2.334 | 81.0-83.8 | 43.4-45.8 | 2.572 |

All trials start with the same per-layout prepared pose and torque allocation, request the two source hand grips on the first tick, then maintain. Neutral keeps the prepared motor reference throughout. Edging uses the existing cubic ankle/hip ramp; the roll and rise use the existing `roll-coordinated` and `rise` hinge commands and the stance reference rate/acceleration limiter. The probe issues bounded motor controls and grip intents to the live owner. It does not write live state or equality settings after reset, apply auxiliary loads, or change assets, support/ROM tolerances, cone, grip, or slip guards. The first failed interval ends the trial and, if finite, is retained in the trace but cannot qualify. Calm dwell checks both velocity boundaries of each interval.

## Reproduce and replay

From the shared C worktree, use the existing Native environment. `--layout` and `--case` are repeatable; neutral always runs first in each layout. The simulation has fixed per-case horizons of 3.0-5.15 s, and polls a shared wall budget during stepping. Source preparation and artifact writing finish as individual operations rather than being interrupted by the wall timer.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=outputs/c-loaded-pose-motion-replay
"$PY" -B scripts/probe_c_loaded_pose_motion.py --budget-s 150 --out "$R"

PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
PYTHONPATH="$PIL_SITE" LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  "$PY" -B scripts/render_unified_learning.py --source "$R/compact_anchor/outside" \
  --output "$R/compact-outside.mp4" --mp4 --fps 20 --label 'C compact | tilted outside edge'
```

Evidence is in ignored `outputs/c-loaded-pose-motion-v1/`: `report.json`, one XML/NPZ trace bundle per trial, and `compact-inside.mp4`, `compact-outside.mp4`, `slab-outside.mp4`, `wide-outside.mp4`, `slab-rise.mp4`, and `wide-roll.mp4`. The CPU renderer shows behind, rear-oblique, and side views of the same saved current states, with measured band loads, forces, and grip anchors. It only runs kinematics for drawing; it does not integrate, interpolate, or infer load from poses. For exact tilt, pelvis z, and individual contact coordinates use the report or trace, not the camera view.

Each NPZ row records the actual 2 ms endpoint state (`qpos`, `qvel`, `time`, live equality flags and anchors), motor commands, FK positions/rotations, and three-epoch contact measurements. The report lists window endpoint indices and phase/limb/band orders. Packed right-shoe `point_rows` preserve each loaded assembled row's world coordinate, normalized shoe-local coordinate, normal direction/load, measured slip, separation, and admissibility flag. For tick `i` and epoch index `e`, take `point_rows[point_offsets[3*i+e]:point_offsets[3*i+e+1]]`. `applied` is the start-of-interval solve and belongs to `epoch_time_s[i,0]`, not to `qpos[i]`; `current` corresponds to the saved/rendered endpoint. `endpoint` and `current` coincide when no grip is released. Trace digests cover the saved arrays.
