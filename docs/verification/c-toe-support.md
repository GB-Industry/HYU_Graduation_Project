# Native C toe-shoe support

**Result:** On a fixed 16 x 16 mm tread, the isolated LF and RF toe meshes each carried about 110 N while pivoting through 30 degrees of measured yaw. Their peak loaded-point slip was 3.22 and 3.25 mm/s, respectively. Both shoes also sustained separate toe-medial and toe-lateral contacts near 45 degrees of yaw. A faster LF sweep carried essentially the same load and turned the same amount, but **failed** the 10 mm/s slip gate. This is free-foot fixture evidence, not whole-body C support admission, a landing, or a climbing transfer.

## Measured Results

Native MuJoCo 3.14.0, NumPy 2.5.3, CPU, 2 ms physics. The ranges and peaks below cover all scored applied solves, including the yaw sweeps. Yaw entries for pivots show the median of the pre-sweep and final dwells. All cases had 100% toe load, zero loaded heel rows, and COP inside the tread throughout scoring.

| Case | Actual yaw (deg) | Normal load (N) | Peak slip (mm/s) | Min heel clearance (mm) | Peak point drift (mm) | Toe-medial / toe-lateral load | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| LF pivot, 3 s | +30.02 to +60.02 | 109.96-110.07 | 3.22 | 50.19 | 0.39 | 0% / 0% | Pass |
| RF pivot, 3 s | -29.80 to -59.92 | 109.43-112.08 | 3.25 | 48.61 | 0.68 | 0% / 0% | Pass |
| LF medial dwell | +46.69 | 110.00 | <0.001 | 31.05 | <0.001 | 100% / 0% | Pass |
| RF medial dwell | -46.69 | 110.00 | <0.001 | 31.05 | <0.001 | 100% / 0% | Pass |
| LF lateral dwell | +43.31 | 110.00 | <0.001 | 29.94 | <0.001 | 0% / 100% | Pass |
| RF lateral dwell | -43.31 | 110.00 | <0.001 | 29.94 | <0.001 | 0% / 100% | Pass |
| LF fast pivot, 0.5 s | +30.02 to +60.02 | 109.90-110.23 | **17.90** | 50.19 | 0.34 | 0% / 0% | **Fail: slip** |

The two slow pivots had four positive-normal rows per scored solve. The planned forefoot material point drifted less than 0.7 mm in the tread plane, even as the anatomical box center traveled 40.79 mm on LF and 41.02 mm on RF. COP stayed within 0.84 mm (LF) and 1.74 mm (RF) per axis of the tread center. Measured sole tilt was 18.98-19.07 degrees (LF) and 18.59-19.03 degrees (RF). The edge dwells had **one** positive row per scored solve: medial at box-local `(signed 31.96, 59.94, -17.72)` mm and lateral at `(opposite-signed 23.96, 59.94, -17.72)` mm. Pitch was approximately -11.88 degrees and signed roll was +/-8.00 degrees. These rows show loaded corner contacts, not a finite side rail or a two-point patch.

In the fast contrast, slip first exceeded 10 mm/s at **1.050 s** with **110.00 N** still on the tread. It exceeded the limit on 163 solves, last at 1.374 s, and peaked at **17.90 mm/s at 1.248 s**. The foot did not fall off or unload. The recording continues through the entire 2.30 s run, including the failed solves and subsequent recovery; it is not trimmed or rescored as a pass.

## Fixture and Scoring

The probe compiles the unaltered directional-v1 C `compact_anchor` XML and a copy transformed by `boulder_v1.toe_shoe.toe_shoe_xml(xml)`. Full-body mass, diagonal inertia, inertial positions and inertial quaternions compare exactly. Each foot has one mesh collider (`left_toe_shoe_geom` / `right_toe_shoe_geom`); its old box has zero masks and no explicit pairs. The isolated model copies one transformed shoe and its retained box, the compiled C foot inertia (0.959 kg), and the matching C source-hold pair law (`condim=3`, sliding friction 0.9, `solref="0.01 1"`). The fixture's flat box tread is not the production hold geometry or wall. The full transformed C model was compiled but not stepped.

Each attempt starts once near contact, from rest, with one six-DOF free foot above the static tread. Gravity plus the applied wrench gives a downward force through a chosen shoe-fixed forefoot point, ramped from 30 to 110 N over 0.25 s. Bounded orientation PD torque represents a leg input. The torque and downward load are recorded per step. There is no weld, hinge about the pivot point, equality, foot-position feedback, applied horizontal force, or pose write during the rollout. The load point can leave the tread with the foot. The slow pivots start at nominal +/-30 degrees, pitch the bevel down 18.92 degrees, and sweep a cubic yaw reference to +/-60 degrees over 0.9-3.9 s. The fast contrast changes only the sweep duration and resulting run length. Edge dwells target +/-45 degrees yaw with -12 degrees of pitch and mirrored rolls that lower the chosen edge.

Scoring begins at 0.700 s. Edge runs stop at 1.800 s, slow pivots at 4.800 s, and the fast pivot at 2.300 s. Every scored solve requires 80-140 N normal load, at least 80% toe load, no heel load, at least 20 mm heel clearance, at most 10 mm/s maximum loaded-point slip, at most 5 mm planar material-point drift, and COP on the top face. Every loaded row must have signed distance in `(-1, 0]` mm and normal alignment cosines at least 0.9 to both tread and shoe `+Z`. Edge dwells require at least 70% load in the target intersection and heading within 3 degrees of target. Pivots require heading within 5 degrees of the start target during 0.700-0.898 s and of the finish target during the last 0.5 s, plus at least 25 degrees of directed travel between those window medians. These are fixture gates, not a change to the production support rules.

## Measurements and Artifacts

- **Rows and axes:** Use only assembled positive-normal shoe/hold rows. Transform the MuJoCo contact location into the retained box frame, not the compiler-rotated mesh frame. Box `+Y` is forward and medial is `+X` on LF, `-X` on RF. Toe is `y >= 57 mm`; heel is `y <= -57 mm`. Toe-medial and toe-lateral require both toe and the corresponding signed side condition (`abs(x) >= 22 mm`) on the **same row**, with each fraction weighted by normal load. Yaw is measured from projected box `+Y` relative to world `+Y`, positive about world `+Z`.
- **Slip, COP and clearance:** Slip uses the relative velocity of both bodies at the solver contact location, projected onto that row's tangent plane using the pre-integration velocity; its reduction is the maximum over loaded rows. It is not COP speed or differenced manifold positions. COP is the planar center of pressure from the summed world wrench about the tread center, `(-M_y/F_z, M_x/F_z)`; the normal-force centroid in box coordinates is saved separately. Heel clearance is the minimum vertical clearance of the rear mesh edge above the infinite tread plane. Point drift tracks the same forefoot material point relative to its location at the first scored solve.
- **Time and replay:** Each trace state, row and applied wrench is paired at `time_s`; that force solve advances physics to `integrated_time_s`. The final integrated `terminal_qpos`, `terminal_qvel` and `terminal_time_s` are saved separately without inventing a terminal force solve. Replaying the archived wrenches from each initial state reproduced all times, poses, velocities, loaded locations and contact forces exactly. An independent velocity calculation using COM twists transported to the contact point agreed within `4.9e-17 m/s`; the same-row label/load reductions, XML and trace hashes, and video frame maps were checked. All four existing toe-shoe tests passed.

The ignored [output directory](../../outputs/c-toe-support/) contains the transformed C XML, [report](../../outputs/c-toe-support/report.json), fixture XML and compressed per-tick trace per case. The 832 x 384 CPU OSMesa views are rendered from saved states, not a repeat simulation. Visible green dots mark saved loaded contact locations; pink marks the saved COP just above the top plane. Each `render_frames.json` maps the 50 fps preview frames to exact physics times, including the first failed solve and the final integrated state. View [LF pivot](../../outputs/c-toe-support/LF-pivot/actual.mp4), [RF pivot](../../outputs/c-toe-support/RF-pivot/actual.mp4), [LF medial](../../outputs/c-toe-support/LF-toe-medial/actual.mp4), [RF lateral](../../outputs/c-toe-support/RF-toe-lateral/actual.mp4), or the [fast LF failure](../../outputs/c-toe-support/LF-fast-pivot/actual.mp4).

Run from the C training worktree with a fresh output directory. Omit `--render` for physics and traces only; rendering uses OSMesa and `ffmpeg`.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
"$PY" -B scripts/probe_c_toe_support.py --out outputs/c-toe-support-repeat --render
```

No whole-body controller, box-specific admission, Warp parity, or advantage over the stock shoe is established by this test.
