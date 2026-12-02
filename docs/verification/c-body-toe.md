# Native C whole-body toe support and yaw

**Result:** With a probe-only anatomical-frame binding, the nominal and pointed right-toe mesh starts both passed the unchanged guards for 1.250 s on the compact C body (Native CPU). Neither of the two +30 degree tests qualified: the pre-rotated reset stalled in scratch IK, and the live motor-driven turn stopped after +4.81 degrees of clean yaw. These are full-body fixed-source tests, separate from the [isolated free-foot fixture](c-toe-support.md).

| Full-body start | RF reset gap | RF raw normal load: reset / tick-one applied / endpoint | RF toe share at tick-one endpoint | Peak RF slip over the guarded run | Longest clean, calm interval |
|---|---:|---:|---:|---:|---:|
| Stock box, nominal | -0.005 mm | 64.9 / 284.7 / 289.6 N | 51.2% | 2.17 mm/s | 1.192 s |
| Toe mesh, same nominal pose, adapted | -0.005 mm | 64.9 / 290.0 / 292.8 N | 69.4% | 2.20 mm/s | 1.194 s |
| Toe mesh, pointed RF, adapted | -0.020 mm | 17.9 / 260.4 / 264.0 N | 100% | 7.65 mm/s | 0.908 s |

All three tabled runs completed 625 ticks and exceeded the 0.500 s calm dwell gate. Stock and nominal mesh used identical prepared `qpos` and feedforward. All cases reset at zero velocity with no hand links or motor command; both source grips acquired normally on tick one. Raw loads sum assembled shoe/source-hold normal forces above `FORCE_TOLERANCE`; they are not support-qualified loads. Toe share uses `y >= 57 mm` in the retained box frame. Peak slip is the largest measured tangential point speed among positive-force source-pair rows across the applied, endpoint and current epochs. No external loads or forced equalities were used.

The pointed case used only RF's six hinges and converged in 5 of 24 allowed IK iterations. The target placed the mesh's 60 mm flat-to-bevel break 0.020 mm into the tread at 15 degrees nose-down, with the reference heel corners 40.1 mm above the tread plane. At the first endpoint both RF rows were about 60.0 mm forward, with peak slip of 1.09 mm/s. At 1.250 s the RF still had two manifold rows, 284.3 N of raw load (100% in the toe band), and was 7.62 degrees nose-down. At the **same pointed reset pose**, the stock RF box penetrated the tread by 9.079 mm (`mj_geomDistance` on scratch; not stepped).

## Two RF yaw tests

Both scratch targets rotate the retained box frame about the source tread normal, holding the world position of `[0, 60, -18]` mm in that frame (a landmark on the flat-to-bevel break, not a force centroid). Only the six RF hinges are solved; the root and all other coordinates stay fixed in scratch. Yaw is measured from the projected anatomical `+Y` in the tread plane, not from the compiled mesh axes.

| Test | Result |
|---|---|
| Fixed +30 degree pre-rotated reset | Scratch IK from the pointed reset stalled after 16 iterations with `right_ankle_roll` at its +25 degree ROM limit. Residuals: 0.218 mm at the foot site, 0.605 degrees in orientation, and 0.115 mm at the toe landmark. No Native reset or tick was executed at this pose. Even a passing pre-rotated reset would establish rest, not a pivot. |
| Live +30 degree pivot command | All six 5-degree scratch waypoints converged from the measured settled stance, with at most 0.000024 mm landmark error. Native then turned +4.81 degrees cleanly (+4.83 degrees including the failing endpoint); the 30-degree goal was not reached. |

The live test started tracking at 1.250 s after the pointed stance met the same 0.500 s calm dwell gate. It held both acquired hands and both source feet under the same three-epoch guard, without a second reset or changes to the feedforward or PD gains. The command applied the RF IK angle deltas on top of the settled PD reference, with linear interpolation between knots and a 4.0 s smooth ramp followed by a planned 0.5 s hold. The exact scratch landmark constraint does not carry over to this motor controller. At tick 1191 (2.382 s total, 1.132 s into tracking), RF slip was 9.99505 mm/s in the applied solve and 10.00168 mm/s at endpoint/current, tripping `RF:support` and `RF:slip` at endpoint/current against the unchanged **10 mm/s** limit. RF still carried 281.4 N raw normal load, all in the toe band. Endpoint landmark drift reached 6.60 mm during tracking, despite at least 19.23 mm heel clearance and 100% of raw RF normal load in the toe band throughout.

The motion verdict is separate from the Native guards: the probe would require a completed run, at least +25 degrees of clean measured yaw, no more than 5 mm of landmark drift, at least 95% toe load share, and positive heel clearance. The short guarded turn does not verify a toe-point-preserving pivot, and neither result rules out a different pose or controller.

## Binding and guard checks

- The probe subclass changes only Native's private row-to-limb map (`_limbs`). The measurement still reads the real mesh rows, wrenches and point velocities from the same solve, and `ContactModel.limb_geoms` still supplies the retained box origins, axes and half extents. No law is duplicated: Native applies the same assembled-row and validity checks, stepable tread, sole and tread alignment, penetration interval, directional friction budget, minimum accepted load, and maximum slip over positive-force rows, including rows rejected by the penetration gate. The box-region definitions are unchanged and are not an extra support gate.
- The same guard checks applied, endpoint and current epochs. Allowed source pairs name the actual mesh colliders, and `loaded_pairs` retains the true geom IDs, so unexpected loads are still named by physical pair. Without the adapter both mesh runs had zero owner foot manifolds and stopped only on `LF:support` and `RF:support` at all three tick-one epochs. The adapted runs had no guard failures. For each pose the report checks exact equality, adapter off versus on, of the sampled raw rows, physical loaded pairs, hand measurements and decisions, and integrated tick-one state. The support result changed without changing that solve.

## Limits

Direct mesh IDs in `ContactModel.limb_geoms` still fail `prepare_unified_source` with `model_or_layout_mismatch`. Their compiled axes are not anatomical: RF mesh `+Z` has a dot product of about -0.0094 with the retained box `+Z`. The probe prepares the stock start and never uses mesh IDs as frame references.

`inspect_pose_geometry` still reports `UNCERTIFIED` for 57 unsupported pairs on each mesh reset (stock: `CLEAR`). The probe rejects measured violations and checks the actual reset manifold for overdepth and unexpected penetration; it does not certify whole-scene clearance. This result does not change the production owner or establish mesh preparation, a successful pivot, or readiness on another backend.

## Saved states and cameras

Local CPU artifacts are under [`outputs/c-body-toe-yaw-final/`](../../outputs/c-body-toe-yaw-final/); see the [report](../../outputs/c-body-toe-yaw-final/report.json) for the raw applied/endpoint/current stop rows. Each trace is paired with its own full-body `model.xml` and uses the existing `unified-trace.npz` format. The live traces contain the reset and every completed interval, including the failed pivot tick (`clean=false`). Replaying saved motor controls and hand intents reproduced the reported guard outcomes and every saved time, pose, velocity, equality anchor and active flag exactly in fresh Native owners.

| Case | Unified trace | CPU OSMesa camera |
|---|---|---|
| Verified pointed rest | [626 saved states](../../outputs/c-body-toe-yaw-final/mesh_right_toe_anatomical/unified-trace.npz) | [1x MP4](../../outputs/c-body-toe-yaw-final/pointed.mp4) |
| Live yaw stopped by guard | [1,192 saved states](../../outputs/c-body-toe-yaw-final/mesh_right_toe_yaw_pivot/unified-trace.npz) | [0.5x MP4](../../outputs/c-body-toe-yaw-final/pivot-stop.mp4) |
| Pre-rotated reset blocked by IK | [One scratch pose, not simulated](../../outputs/c-body-toe-yaw-final/mesh_right_toe_yaw_reset_scratch/unified-trace.npz) | [One-frame MP4](../../outputs/c-body-toe-yaw-final/yaw-reset-scratch.mp4) |

Each MP4 shows behind and rear-oblique full-body views plus a fixed RF mesh close-up. Playback only shows saved states; use the report, not the render, for contact and guard attribution.

## Reproduce

Native MuJoCo 3.14.0, 2 ms timestep. Run from the C worktree with a fresh output directory. The probe uses CPU only, with no PPO. It writes both full-body XMLs, the traces above and `report.json`.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R=outputs/c-body-toe-yaw-repro
timeout 20s "$PY" -B scripts/probe_c_body_toe.py --out "$R"

PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
export MUJOCO_GL=osmesa LP_NUM_THREADS=2 PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PIL_SITE"
view() {
  "$PY" -B scripts/render_unified_learning.py --mp4 --fps 50 --focus-geom right_toe_shoe_geom \
    --source "$R/$1" --output "$R/$2.mp4" --speed "$3" --label "$4"
}
view mesh_right_toe_anatomical pointed 1 'Pointed toe rest'
view mesh_right_toe_yaw_pivot pivot-stop .5 'Motor-driven yaw: guard stop'
view mesh_right_toe_yaw_reset_scratch yaw-reset-scratch 1 'Unresolved scratch IK iterate (not simulated)'
```
