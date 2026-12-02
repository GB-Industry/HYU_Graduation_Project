# C detached hand swing on Native CPU

**Result:** One separately initialized slab LH retraction qualifies as a motor-driven detached swing. The actual hand END site moved **123.1 mm** from its admitted position and held at least **121.9 mm** of projected displacement across a clean 0.50 s dwell. No continuous unloading, release, destination acquisition, or transfer qualified or was attempted by this probe. This is not a learning result or evidence for another start.

## Physical evidence

MuJoCo Native 3.14.0, Variant C, baseline body, 2 ms ticks, base `1727924`.

| Trial | Three-contact admission | Best clean actual hand travel | Result |
| --- | --- | --- | --- |
| Slab LH retract | 0.614 s after reset | 123.1 mm displacement, 135.0 mm accumulated endpoint path | Qualified at 3.760 s, including the 0.50 s dwell. |
| Slab LH extend | 0.594 s after reset | 120.8 mm through 4.100 s | Stopped at 4.102 s on RF slip. Applied RF slip was 6.69 mm/s; endpoint/current reached 23.16 mm/s against 10 mm/s, while RF still carried 407.7 N. The RF support bit went false at those epochs. No dwell or transfer qualification. |
| Compact RH extend, untrimmed control | Not admitted | No swing commanded | Scratch path feasible, but retained LF slip hit 12.37 mm/s at 0.004 s (endpoint/current), losing its support bit. Only 0.002 s was guard-clean. |

The retraction starts mid-to-extended: at admission the LH shoulder-to-END distance was 507 mm out of a 620 mm optimistic straight-chain length (82%), versus 418 mm (67%) at the final endpoint. The last 0.20 s before admission held **74.02-74.16 mm** of source gap and **35.06-35.35 mm** of destination gap at all epochs, with RH and both shoes supporting and no LH manifold. During the whole accepted trial the smallest source and destination gaps were 72.13 and 32.95 mm, respectively. Peak raw retained slip was 4.09 mm/s LF and 7.95 mm/s RF, the retained RH cone margin stayed at least +53.76 N, and no grip released. Absolute motor work was 5.75 J, including admission. The dwell's worst palm speed and goal error were 4.98 mm/s and 2.96 mm. All motion distances are from the actual admitted hand state, not an IK point; the pelvis itself moved at most 29.5 mm from the first saved endpoint.

## What Was Tested

The probe reuses `prepare_unified_source` for the stance geometry and `estimate_support_torques` for the three-support motor prior. On the registered slab it solves a raised, closer-to-wall posture (+20/+80/+150 mm world XYZ relative to the prepared root), with a 0.4 mm shoe seating offset at each retained tread and a moving-wrist reference of -0.5 rad. The pose is written only at the separate reset. A bounded scratch fit adjusts the constant feedforward by at most 24 Nm per hinge from the three-support prior, within 95% of the compiled motor range, using 20 ms of simulated startup and regularization. The selected retraction used 285 evaluations. Those samples do not count toward admission.

The fresh live solver acquires only RH and must earn 0.20 s of calm, clear, guard-clean stance. Actual hand-position feedback, recomputed from the measured arm Jacobian at each tick, then tracks a ramped free-space goal, with no prescribed palm orientation or destination grip intent. The arm uses the shared reference brake (0.5 rad/s, 2 rad/s^2), and the other hinges use stronger local impedance about their prepared posture. Feedforward and feedback reach only bounded hinge motors. Native owns the link, anchors, capacity, direction timer, stamina and cooldown throughout. At applied, endpoint and current, the probe checks link validity, fatigue-adjusted demand against capacity, both retained treads and raw loaded-row slip, forbidden load, ROM, and selected-arm clearance and manifolds. The swing passes only after a 0.50 s dwell with at least 60 mm of projected displacement and no active direction timer, at most 10 mm of palm position error and 5 mm/s palm speed, and the repository's existing calm articulation limits. The separate decimetre gate is 100 mm throughout the same window.

**Kinematic evidence only:** The fixed-stance slab plan has a 122.1 mm chord; 79 sampled hinge poses cleared both named holds and unplanned manifolds. A separate fixed-root destination screen even reached an assembled light touch at about -0.020 mm gap, with no link, applied capture, or target load tested. It is not part of the executed swing. These screens do not predict contact forces, guarantee a collision-free continuous path, or explain away the extension's RF support failure. The old continuous RH unloading result remains separate (`probe_c_hand_release.py`).

## Replay and Render

Run in the C training worktree with fresh output names. The probe refuses to overwrite runs. Each trial has an in-process 22 s wall budget by default, at most 1.25 simulated seconds to admit, and at most 5 more seconds for swing and dwell. The scratch preload fit is capped at 420 evaluations.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts
COMMON=(--layout slab --hand LH --root-shift-m .02 .08 .15 --foot-seat-m .0004 --fit-preload --stance-gain 6)
"$PY" -B scripts/probe_c_hand_motion.py "${COMMON[@]}" --direction retract --ramp-s 2.2 --out outputs/c-hand-motion-retract-replay
"$PY" -B scripts/probe_c_hand_motion.py "${COMMON[@]}" --ramp-s 1.6 --out outputs/c-hand-motion-extend-replay
"$PY" -B scripts/probe_c_hand_motion.py --out outputs/c-hand-motion-compact-replay
```

The accepted [report](../../outputs/c-hand-motion-slab-retract-v1/report.json), [actual-state NPZ](../../outputs/c-hand-motion-slab-retract-v1/unified-trace.npz), [compiled XML](../../outputs/c-hand-motion-slab-retract-v1/model.xml), and [quarter-speed CPU render](../../outputs/c-hand-motion-slab-retract-v1/swing-quarter.mp4) are local ignored artifacts. The clip is 752 frames at 50 fps (15.04 s), H.264 at 1200 x 372. The [repeat](../../outputs/c-hand-motion-slab-repeat-v1/report.json) is array-identical, digest `cf6672cd4f41193589f6e2bcc2815c761db1c96a92031c368546a54c46f8776e`. The [extension stop](../../outputs/c-hand-motion-slab-extend-v1/report.json) includes the first failed tick with `clean=false`. The [compact control](../../outputs/c-hand-motion-compact-control-v1/report.json) is a separate failed reset. Rendered frames show recorded live endpoints only; use the report/NPZ to attribute guards to the solving epochs.
