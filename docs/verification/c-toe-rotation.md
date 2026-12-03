# Native C toe unloading and reorientation

**Result:** Hinge-only redistribution unloaded the pointed right toe enough to try a small turn while retaining all four source contacts. It did not qualify: the right foot reached **+0.730 degrees of clean yaw**, then a loaded toe row crossed the unchanged 10 mm/s slip limit. The separate leg-shortening proposal stayed guard-clean but did not unload enough to command yaw. Neither result is a 30-degree pivot or a detached transfer.

Both trials start from the [existing pointed whole-body mesh fixture](c-body-toe.md) on `compact_anchor`, with the same anatomical-frame binding, PD gains and cold-start grip acquisition. After the 1.250 s settle (including a final 0.500 s calm dwell), RF (right foot) measured 284.285 N normal load, 40.707 N net tread-plane shear, +0.441 degrees tread yaw and 7.618 degrees nose-down. The yaw command is gated on at least 0.100 s at or below 60% of that settled RF load (170.571 N) across **applied, endpoint and current**, with all original supports still required and the hand violation clocks clear. On entry the unload command is latched, then RF-only scratch IK supplies a +12 degree ramp about the measured toe landmark. Qualification would require completing the ramp and 0.500 s hold at low load, at least +8 degrees of measured yaw throughout the hold, at least 95% toe load and positive reference heel clearance during turning.

| Proposal / measured current endpoint | RF normal / net shear | RF yaw / nose-down | Result |
|---|---:|---:|---|
| **Leg shortening:** ramp the RF reference toe landmark 20 mm along the outward tread normal at unchanged target orientation, with the original feedforward. End at 3.750 s. | 267.016 / 36.189 N | +0.756 / 9.764 deg | Removed only 6.1% of settled RF load. The shoe still had two loaded rows, with closest gap -0.353 mm. Zero time below the entry threshold; no yaw commanded. |
| **Reaction redistribution:** request a 60% RF normal reaction reduction in a linearized balance model, preserving all six free-root wrench rows. Ramp only the derived hinge feedforward; latch at 72.5% blend on yaw entry at 2.560 s. | 158.682 / 58.655 N | +0.502 / 6.845 deg | Removed 44.2% of settled RF load. RF was already at 8.731 mm/s slip at yaw entry. |
| **Redistribution, first failed yaw endpoint:** tick 1570, 3.140 s total, 0.580 s into the turn. | 157.587 / 58.491 N | +1.238 / 6.465 deg | `RF:support` and `RF:slip` at endpoint/current only. Relative to yaw entry: +0.730 deg at the last clean endpoint, +0.736 deg including the failing endpoint, on a +1.172 deg terminal reference increment. |

RF stayed at 157.587-158.680 N and 58.490-58.678 N shear throughout the turning intervals (all three solves). At the stop, RF slip was **9.999310 / 10.004631 / 10.004631 mm/s** in applied / endpoint / current. The faster endpoint row carried 95.675 N; the other carried 61.912 N and slipped at 7.244 mm/s. Both were in the toe band, with peak directional friction utilization 0.503 at endpoint (budget 1.0). Minimum reference heel clearance during yaw was 17.19 mm; the toe landmark drifted 5.07 mm. Both hands and LF remained guard-clean. The observed limit was loaded point speed, not loss of normal load, friction-budget saturation, ROM, or motor clipping. This is the limit of these commands on this fixture, not a global yaw or unloading limit.

Normal load is the sum of assembled RF shoe/source row normals over the force tolerance; shear is the magnitude of the net solved shoe/source reaction projected onto the tread plane. Yaw and pitch use the retained anatomical box frame, not compiled mesh axes or desired hinge angles. The feedforward calculation uses a minimum-norm reaction delta at measured foot force centroids and hand anchors; it is a torque prior, not imposed contact forces. Both trials recorded zero root actuator force, zero externally applied force/torque and zero motor clipping. The probe does not change geometry, contact laws, required support pairs or guards; the existing mesh reset preflight remains `UNCERTIFIED` for unsupported distance queries, with the same measured-violation and actual reset-manifold screens.

## Replay

[Report with raw stop rows](../../outputs/c-toe-rotation-evidence/report.json). Each trace includes the cold reset and every completed tick, including the failing yaw endpoint (`clean=false`), plus controls, grip intents and three-solve force/angle telemetry. Replaying those controls and intents in fresh Native owners reproduced exact times, poses, velocities, equality anchors/flags, guard masks and the recorded normal, shear, yaw, pitch and slip samples.

| Case | XML-paired trace | CPU OSMesa views |
|---|---|---|
| Leg shortening | [1,876 states](../../outputs/c-toe-rotation-evidence/toe-lift-reference/unified-trace.npz) | [1x](../../outputs/c-toe-rotation-evidence/lift-1x.mp4) / [0.25x](../../outputs/c-toe-rotation-evidence/lift-quarter.mp4) |
| Reaction redistribution | [1,571 states](../../outputs/c-toe-rotation-evidence/reaction-redistribution/unified-trace.npz) | [1x](../../outputs/c-toe-rotation-evidence/redistribution-1x.mp4) / [0.25x](../../outputs/c-toe-rotation-evidence/redistribution-quarter.mp4) |

Run from the C worktree with Native MuJoCo 3.14.0 (2 ms timestep) and a fresh output directory:

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=outputs/c-toe-rotation-repro
timeout 30s "$PY" -B scripts/probe_c_toe_rotation.py --out "$R"

PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PIL_SITE"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
for case in toe-lift-reference reaction-redistribution; do
  for speed in 1 .25; do
    "$PY" -B scripts/render_unified_learning.py --mp4 --fps 20 --speed "$speed" \
      --source "$R/$case" --output "$R/$case-${speed}x.mp4" \
      --focus-geom right_toe_shoe_geom --label "$case"
  done
done
```
