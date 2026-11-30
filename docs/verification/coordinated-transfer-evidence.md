# Coordinated stance and foot-transfer evidence

**Decision:** Keep the B/C compact `roll-large` traces as four-contact stance witnesses. Keep the C high-step right-foot trace as evidence of guarded unloading and controlled flight, **not** as a transfer positive. Neither result is a learned policy, and neither qualifies another layout or a chained move.

## Larger stance targets

These are deterministic, motor-only Native MuJoCo 3.14.0 probes (2 ms ticks). Displacement is the 3-D norm from the actual settled start at 0.6 s, not from the prepared seed and not just vertical rise. A 60 or 100 mm target passes only if the four-contact trial completes cleanly and the displacement stays above threshold throughout the final 0.5 s calm window. Calm limits are 20 mm/s root translation, 0.05 rad/s root rotation, and 0.10 rad/s peak hinge speed. The table gives peak **clean** displacement and the minimum over that final window, in mm.

| Compact case | B root peak / dwell min | B COM peak / dwell min | C root peak / dwell min | C COM peak / dwell min | Qualified in both |
| --- | ---: | ---: | ---: | ---: | --- |
| `roll` (waist only) | 78.8 / 72.2 | 54.6 / 49.1 | 80.0 / 73.1 | 55.4 / 49.7 | 60 mm root only |
| `roll-knee` | 98.9 / 93.3 | 73.9 / 69.5 | 100.5 / 94.9 | 75.2 / 70.7 | 60 mm root and COM |
| `roll-coordinated` (`combo1`) | 117.4 / 115.1 | 89.7 / 87.6 | 119.3 / 116.9 | 91.2 / 89.1 | 100 mm root, 60 mm COM |
| In-span custom | 121.3 / 120.7 | 94.2 / 93.3 | 123.2 / 122.7 | 95.8 / 94.9 | 100 mm root, 60 mm COM |
| `roll-large` (`combo2`) | 138.2 / 138.0 | 107.8 / 107.1 | 140.6 / 140.4 | 109.8 / 109.1 | **100 mm root and COM** |

The large witness combines waist roll, right elbow, right knee and right hip pitch over a 2.1 s ramp (5 s command). The bounded deltas are -0.308, +0.406, +0.230 and +0.140 rad respectively. Waist and elbow exceed the *historical residual spans*, not the compiled ROM or shared reference rate limits. Extending waist roll alone to -1.55 spans, or using that same roll in `roll-combined`, instead hit the waist ROM guard in both variants. Peak measured foot slip for `roll-large` was 4.09 mm/s (B) and 4.18 mm/s (C) against 10 mm/s. The separate `rise` case reached only 46.9/47.1 mm peak +Z root displacement (B/C). `roll-knee` on B wide and C asymmetric high step passed 60 mm root only; those layouts did not repeat the compact large result.

| Archive | Reports | Three-view renders, 1x |
| --- | --- | --- |
| Initial compact sweeps | [B](../../outputs/large-motion-b-v1/report.json), [C](../../outputs/large-motion-c-v1/report.json) | |
| Coordinated (`combo1`) | [B](../../outputs/large-motion-b-combo1/report.json), [C](../../outputs/large-motion-c-combo1/report.json) | [B](../../outputs/large-motion-b-combo1/guarded-1x.mp4), [C](../../outputs/large-motion-c-combo1/guarded-1x.mp4) |
| In-span | [B](../../outputs/large-motion-b-inspan/report.json), [C](../../outputs/large-motion-c-inspan/report.json) | |
| Large (`combo2`) | [B](../../outputs/large-motion-b-combo2/report.json), [C](../../outputs/large-motion-c-combo2/report.json) | [B](../../outputs/large-motion-b-combo2/guarded-1x.mp4), [C](../../outputs/large-motion-c-combo2/guarded-1x.mp4) |

## C right-foot transfer: where it stopped

The `asymmetric_high_step` RF destination site is +140 mm X and +120 mm Z from the source (184.4 mm straight-line separation; compact RF is 143.2 mm). The target is within the prepared hip's optimistic length screen (681 mm radius vs 954 mm outer limit), which says nothing about sole clearance, tread alignment, or support dynamics. The initial destination collider gap is not the 184.4 mm site separation.

| Phase | What the baseline actually did |
| --- | --- |
| Entry / unload | Last 0.20 s of the 0.60 s settle had calm, clear entry; mean source load 300.0 N. The 3.0 s blend to the three-support feedforward prior (nominal feet fraction 0.65, not a measured load fraction) kept the destination at least 44.85 mm clear during unloading. Worst-epoch source load fell as low as 4.14 N, below the 60.00 N gate, with 0.840 s contiguous under the gate before lift (0.100 s required). |
| Depart | Lift command began at t=3.600 s with a 32 mm IK lift target. RF first separated at 3.740 s. The 0.100 s clear dwell ended at 3.838 s, with at least 0.218 mm source gap and no source manifold at applied/endpoint/current (required gap >0.200 mm). Both hands and LF stayed valid. |
| Approach / first touch | Cross began after 3.838 s. At t=4.290 s (tick 2145), RF hit the destination during the **cross to the hover waypoint**, 0.452 s into approach, before the 1.45 s switch to the lowering goal. At that tick the applied destination gap was +0.053 mm with no destination manifold; endpoint/current were -0.367 mm with two destination manifold rows. The endpoint/current reported normal load was 117.1 N and loaded-row tangential slip was **204.3 mm/s** (20.4x the 10 mm/s limit). `destination_tread` failed at endpoint and current, with no other guard failure; slip alone rules out admission. |
| Stabilize | Not reached. No `admitted_s`, no 0.50 s calm four-contact dwell, and `transfer_qualified=false`. A collision/load spike is not a support bit or a landing. |

From first separation to touch was 0.550 s (0.548 s through the last clean tick). RF traveled at most 67.2 mm on clean endpoints measured from the lift-start foot site, not 184.4 mm; max source gap after lift was 52.5 mm. LF slip peaked at 9.61 mm/s in that interval, so the support margin was small despite no support guard failure. In the [high-clearance comparison](../../outputs/large-motion-c-step-high/report.json) (~161 mm lift proposal), C earned departure clearance but failed LF support/slip at t=4.266 s during `depart`, before any approach or destination touch. The [C entry-only control](../../outputs/large-motion-c-entry-highstep/report.json) earned the RF unload gate but never lifted; its LF branch failed unloading. The [matched B RF trial](../../outputs/large-motion-b-step-v1/report.json) lost LF support on slip at t=2.404 s during unloading, before earning the gate. These are controller failures, not reach impossibility proofs.

Baseline: [report](../../outputs/large-motion-c-step-final/report.json), [2 ms trace](../../outputs/large-motion-c-step-final/step-RF/unified-trace.npz), [compiled model](../../outputs/large-motion-c-step-final/step-RF/model.xml), [0.25x render](../../outputs/coordinated-transfer-c-flight-0.25x.mp4). The [original 1x render](../../outputs/large-motion-c-step-v1/departure-blocked-1x.mp4) has a stale filename: use the report to identify the actual failure phase. `step-v1`, `step-final`, `step-repeat`, and the new CPU control match the numeric trace SHA-256 `9eb6701b994a89428a7ef7ee7ff2997d2554d64390ba216afc2b43ddefd09c6b`; these are repeats of one condition, not independent successes. The new control's NPZ arrays also match `step-final` exactly.

## One CPU approach change

The [ignored probe](../../outputs/probe_coordinated_transfer_slow_cross.py) blends the moving leg's starting hinge reference into the first approach waypoint over 0.75 s with smoothstep, instead of switching the goal immediately. Both waypoints, the 1.45 s lowering switch, feedforward, motor and rate bounds, preparation, contact law and every guard are unchanged. The two traces are array-identical through the pre-approach endpoint. Both terminate on their first loaded destination touch, during crossing.

| C RF | Touch t (elapsed after approach start) | Destination slip | Destination normal load | Peak LF slip from separation through touch | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| [Control](../../outputs/coordinated-transfer-c-control/report.json) | 4.290 s (+0.452 s) | 204.3 mm/s | 117.1 N | 9.61 mm/s | Destination tread failure; not admitted |
| [0.75 s cross ramp](../../outputs/coordinated-transfer-c-slow-cross/report.json) | 4.478 s (+0.640 s) | 151.9 mm/s | 84.2 N | 9.70 mm/s | Same failure; not admitted |

Measured destination **tangential relative speed** fell 25.7%, but was still 15.2x the limit. This is not a measurement of normal impact speed. The ramp buys 188 ms more controlled flight in this run; it does not fix the premature contact. [Slow-cross trace](../../outputs/coordinated-transfer-c-slow-cross/step-RF/unified-trace.npz) and [0.25x render](../../outputs/coordinated-transfer-c-slow-cross-0.25x.mp4).

**Next CPU reset/task:** Qualify a landing-only C RF task before retrying the full cross. In a scratch Native fixture on the same high-step layout, fit a three-support pose (LH/RH/LF) with RF centered and sole aligned over `right_foot_target`, 10 mm **measured collider clearance** at the destination and >0.2 mm/no manifold at the source. Fit the three-support motor preload for that pose, then require 0.20 s calm, clear, and guard-clean on the live solver before starting the task. Hold tangential position and orientation and lower only along the tread normal under bounded motors. Log actual closest-point clearance and relative normal/tangential velocities approaching the tread, then loaded-row slip/support at all three epochs. Pass only on real destination admission and 0.50 s of clean, calm four-contact support; reject a reset that cannot hold the three supports. Even if it passes, label it **landing-only**. The later full transfer needs a clearance-checked cross and a measured hover/low-relative-speed gate before lowering, not a timer alone.

## Exact CPU reproduction

Run from the progressive-curriculum worktree. Keep `outputs/` local and ignored; use new names if any output below already exists (the probe refuses to overwrite runs). Each run bundles `report.json` and per-case `model.xml` / `unified-trace.npz`. Wall time can vary; compare the numeric `trace_sha256`, not the report bytes.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts"
probe() { "$PY" -B scripts/probe_large_body_motion.py "$@"; }

# Executed repeats: named cases match the original combo1/2 custom traces.
probe --variant B --layout compact_anchor --case roll-coordinated --case roll-large \
  --budget-s 12 --out outputs/coordinated-transfer-b-stance
probe --variant C --layout compact_anchor --case roll-coordinated --case roll-large \
  --budget-s 12 --out outputs/coordinated-transfer-c-stance
probe --variant C --layout asymmetric_high_step --foot-transfer RF \
  --transfer-feet-fraction .65 --unload-ramp-s 3 --budget-s 22 \
  --out outputs/coordinated-transfer-c-control
"$PY" -B outputs/probe_coordinated_transfer_slow_cross.py \
  --variant C --layout asymmetric_high_step --foot-transfer RF \
  --transfer-feet-fraction .65 --unload-ramp-s 3 --budget-s 22 \
  --out outputs/coordinated-transfer-c-slow-cross

# Comparison recipes (fresh paths, not the archived originals).
probe --variant B --layout asymmetric_high_step --foot-transfer RF \
  --transfer-feet-fraction .65 --unload-ramp-s 3 --budget-s 22 --out outputs/replay-b-step
probe --variant C --layout asymmetric_high_step --transfer-entry LF --transfer-entry RF \
  --transfer-feet-fraction .65 --unload-ramp-s 3 --budget-s 14 --out outputs/replay-c-entry
probe --variant C --layout asymmetric_high_step --foot-transfer RF --high-clearance \
  --transfer-feet-fraction .65 --unload-ramp-s 3 --budget-s 22 --out outputs/replay-c-high-clearance
```

Render existing traces with CPU OSMesa. Rendered frames show saved endpoint kinematics, not re-simulated contact; use the NPZ/report for timing and guard attribution. The measured quarter-speed baseline/slow-cross clips are 17.16 s / 17.90 s at 50 fps (H.264, 1200 x 372).

```bash
PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
export PYTHONPATH="$PYTHONPATH:$PIL_SITE" MUJOCO_GL=osmesa LP_NUM_THREADS=2
render() { "$PY" -B scripts/render_unified_learning.py --mp4 --fps 50 "$@"; }
render --source outputs/large-motion-c-step-final/step-RF --speed .25 \
  --label 'C right foot | controlled flight, first-touch tread failure' \
  --output outputs/coordinated-transfer-c-flight-0.25x.mp4
render --source outputs/coordinated-transfer-c-slow-cross/step-RF --speed .25 \
  --label 'C right foot | 0.75 s cross ramp, first-touch tread failure' \
  --output outputs/coordinated-transfer-c-slow-cross-0.25x.mp4
for variant in b c; do
  for combo in combo1 combo2; do
    D="outputs/large-motion-$variant-$combo"
    render --source "$D/custom" --speed 1 --label "$variant compact | $combo guarded stance" \
      --output "$D/replay-guarded-1x.mp4"
  done
done
```
