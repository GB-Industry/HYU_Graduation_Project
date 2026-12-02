# C fixed-root workspace

On `feat/c-integrated-climbing-training` at `1727924`, baseline C (`directional-v1`) has substantially more **geometric** reach than the original stance controller's source-relative setpoint spans expose. Both feet matched a representative 19 cm step and both hands matched a nearer cross-body target in full ROM, without detected native penetration at those endpoints. Neither target matched within the old spans in this search. This does not qualify a loaded stance, a motion path, or a transfer.

## Compiled body

The probe compiles `build_contact_model(make_unified_layout("compact_anchor"), Variant.DIRECTIONAL)` at 2 ms. It inventories the actual `MjModel`, not the MJCF defaults or a hand-coded skeleton. `workspace.json` records every joint's local axis, compiled range and addresses, each actuator's gear/ctrl range, body offsets and masses, site frames, every geom's shape/size/masks, explicit collision pairs and body exclusions. The ABI is `nq=34`, `nv=33`, `nu=27`: one unactuated free root plus 27 limited, direct-drive hinge motors. The total compiled mass is 70 kg. Shoulder width is 400 mm and hip-joint width is 187 mm. On each side the upper arm and forearm offsets are 325 and 255 mm, thigh is 430 mm, and the knee-to-ankle offset is `(0, +20, -430)` mm (430.5 mm norm). Hand boxes are 52 x 76 x 32 mm; shoe boxes are 80 x 190 x 36 mm.

| Compiled hinge(s) | Local axis and range in degrees | Nominal peak torque (Nm) |
| --- | --- | ---: |
| Waist yaw / pitch / roll | +Z [-35, 35] / +X [-25, 45] / +Y [-25, 25] | 90 / 110 / 90 |
| Shoulder pitch / roll / yaw | +X [-120, 160] / +Y [-80, 80] / +Z [-80, 80] | 85 / 85 / 75 |
| Elbow / forearm twist / wrist | +X [0, 145] / +Z [-85, 85] / +X [-60, 60] | 65 / 20 / 35 |
| Hip pitch / roll / yaw | +X [-110, 120] / +Y left [-50, 60], right [-60, 50] / +Z [-45, 45] | 140 / 110 / 80 |
| Knee / ankle pitch / ankle roll | **-X** [0, 150] / +X [-45, 35] / +Y [-25, 25] | 130 / 55 / 40 |

Motor ceilings are compiled gear times the `[-1, 1]` control bounds, not measured usable torque or load capacity. There are 74 geoms: 31 have masks `(1, 1)` and 43 have `(0, 0)`. There are 15 body exclusions (including adjacent pairs), the native parent/weld filters are enabled, and all 20 explicit pairs are shoe/world pairs, not added self-contact pairs. The visually drawn forearm/shin shells, fingers, toe and heel details are masked out; forearms and shins instead use dedicated capsule proxies, and hands and shoes use boxes. Contact against a rendered contour is therefore not necessarily represented.

## Workspace sampling

All seven root coordinates, waist, and other three limb chains stay at the CPU-prepared compact source. Root position is `(0, -0.597647, 0.803934)` m with identity orientation. In each of eight scans (four limb chains x two boxes), the six moving hinges receive 16,384 scrambled Sobol points, all 64 corners, and the reference itself: **131,592 FK endpoints**. Both sides were run using mirrored normalized samples. Hands use the C capture site and its +Z approach; feet use the sole-center position and the shoe geom axes (+Z points out of the top of the shoe). Coordinates are world X right, Y into the wall, and Z up. The old box is the original independent stance span about the prepared source, clipped to ROM: shoulder 0.24 rad, elbow/wrist 0.28, forearm twist 0.35, hip/knee 0.28, ankle 0.42. Waist is frozen in both boxes, not varied by its historical 0.28 rad span. This is not the widened large-task setting, the landing trim, or a test of actual motor tracking, rate or acceleration limits.

`Self-clear` means native collision detected no body/body penetration deeper than 1 micrometre. `Scene-clear` also rejects detected penetration of holds, wall and floor, ignoring only the three declared source pairs belonging to the frozen limbs. The moving limb's original contact is **not** exempt. The probe calls `mj_collision` on each sampled pose with equalities inactive. It checks the compiled proxies and filters, not disabled surface pairs, positive clearance margins, or the space between samples. Counts are sampling outcomes, not probabilities of usable poses. The 10 mm occupancy counts compare sampled cells at the same resolution, not exact areas or volumes; the tighter box is sampled more densely and its points need not coincide with the full-ROM samples.

| Each limb (L and R totals match) | Joint box | Self-clear | Scene-clear | Scene-clear occupied XZ cells / XYZ voxels | Max sampled scene-clear rise |
| --- | --- | ---: | ---: | ---: | ---: |
| Hand | Full ROM | 12,832 / 16,449 | 12,719 / 16,449 | 7,201 / 12,584 | 404 mm |
| Hand | Old span | 16,449 / 16,449 | 12,929 / 16,449 | 1,051 / 4,477 | 170 mm |
| Foot | Full ROM | 14,716 / 16,449 | 12,034 / 16,449 | 8,235 / 11,980 | 1,100 mm |
| Foot | Old span | 15,398 / 16,449 | 5,820 / 16,449 | 1,093 / 4,562 | 168 mm |

The loose 1.10 m foot rise is a sampled free-space point, not a high step on the wall. Chest/forearm penetrations account for 2,321 full-ROM samples per hand; opposite thighs penetrate in 1,184 full-ROM samples per foot, and the wall and floor reject many more. The plot shows front and sagittal projections, not a wall-depth slice. Full XYZ extrema and per-pair counts are in the JSON.

## Representative targets

These are virtual pose targets relative to the compact seed, not hold captures or the authored live high-step route. Bounded multistart IK checks position alone, position plus the +Z axis, and full frame. Thresholds are 2 mm and (when requested) 2 degrees. Collision screening happens after each solve. A full-frame witness also counts toward the weaker tests; an absent witness is not an infeasibility proof.

| Case, checked on both sides | Full ROM | Old span |
| --- | --- | --- |
| Foot step: 10 cm up, 6 cm out, 5 cm back; and 19 cm up, 13 cm out, 7 cm back | Scene-clear full-frame witnesses at both heights | No position match; closest fits miss by 5.7 mm and 60.7 mm |
| Foot near hip: 45 cm up, 10 cm out, 7 cm back | No position match for that XYZ (closest 24.2 mm) | No position match |
| Cross-body hand: 25 cm inward, 13 cm back, 5 cm up | Scene-clear full frame on the opposite side of centerline | No position match (78.2 mm miss) |
| Cross-body hand: 33 cm inward, 6 cm back, 13 cm up | No position match (47.1 mm miss) | No position match |
| Cross-body foot: 34 cm inward, 7 cm back, 21 cm up | Position and axis fits intersect the opposite leg; no full-frame match | No position match |
| Hand 7 cm back, source approach / 60-degree steep approach / 90-degree clocking | Scene-clear axis-only at source approach and when clocked; scene-clear full frame for the steep approach | No position match at 7 cm back; 2.5 cm back with unchanged frame passes both boxes |
| Foot 7 cm back with 30-degree toe-out / 25-degree edge tilt | Toe-out axis fit is scene-clear; full frame penetrates opposite-leg proxies. Edge tilt is scene-clear in full frame | Toe-out axis fit and full-frame edge tilt are scene-clear; no full-frame toe-out match |

The results separate a small reference box from the larger compiled ROM and show why XYZ reach alone is not enough: the same point can have very different collision and orientation outcomes. Gravity, reactions, grip pull cones, friction, slip, fatigue, actuator demand and path continuity were not tested. The frozen support poses provide no evidence of actual support. The existing [live clearance](c-transfer-clearance.md) and [landing](c-integrated-training.md) evidence is separate.

## Reproduction

Run from `/home/yuchan/Desktop/project/boulder_prototype-c-training`. The output parent must exist and the requested directory must not. The default `outputs/c-motion-workspace` already holds this run; use a fresh sibling directory for a second run.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
"$PY" -B scripts/probe_c_workspace.py --out outputs/c-motion-workspace-repro
"$PY" -B -m unittest discover -s tests -p test_c_workspace.py
```

The default run took about 33 s per run on CPU. Python 3.12.13, MuJoCo 3.14.0, NumPy 2.5.3, SciPy 1.18.1. No packages were installed or modified in the venv. The ignored [workspace report](../../outputs/c-motion-workspace/workspace.json), [SVG](../../outputs/c-motion-workspace/workspace.svg), `model.xml` and `samples.npz` were byte-identical on a second run with those versions. The NPZ stores chain `q_rad`, endpoint `xyz_m`, measured `plus_z`, and screen flags keyed by `limb__domain__field`; the JSON supplies the fixed reference, chain joint order and per-target witness qpos slices. The compiled XML SHA-256 is `84e23ec05b479898fd8f5cf5473fd19c4e1329ce3f256a07fbc2878a0f9f074c`.
