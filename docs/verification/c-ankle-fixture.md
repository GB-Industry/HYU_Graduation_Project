# C guided ankle fixture (Native CPU)

The right ankle motor raised the heel and lifted deadweight at both loads. Both 4 s raises and their matched holds passed the **10 mm/s loaded-point slip limit** and the two 0.50 s dwells. This proves positive ankle-to-payload work in a **guided fixture**, not a whole-body C heel raise, toe transfer, or cold contact admission.

## Results

Load labels are total deadweight (payload plus the 0.959 kg shoe). Force, torque, and slip ranges cover both solve epochs during scoring. Rise and signed work are measured from 1.500 to 6.600 s; the contact moment is the solved pitch component about the ankle, not an estimate from the controller's lever arm.

| Case | Tread vertical force (N) | Peak slip (mm/s) | Motor torque / contact moment (N m) | Heel / slider rise (mm) | Motor / payload work (J) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 250 N hold | 250.00-250.01 | 0.025 | -23.52 to -23.47 / +23.79 to +23.84 | -0.002 / -0.001 | -0.00036 / -0.00033 |
| 250 N raise | 248.33-255.15 | 4.069 | -26.43 to -19.42 / +19.69 to +26.57 | 27.30 / 15.61 | 4.524 / 3.756 |
| 400 N hold | 400.00-400.02 | 0.053 | -37.82 to -37.71 / +38.02 to +38.13 | -0.006 / -0.004 | -0.00149 / -0.00140 |
| 400 N raise | 396.33-416.26 | 4.043 | -40.06 to -31.22 / +31.49 to +40.32 | 27.69 / 15.84 | 7.032 / 6.186 |

Both raises moved about 10 degrees in the negative pitch direction without saturating. Payload gravitational potential increased by 3.7562 and 6.1863 J; integrated ankle-to-payload work agreed with measured payload mechanical energy change within 0.00011 J. Solved contact work on the moving shoe was -0.653 and -0.729 J (tangential contributions -0.674 and -0.763 J). The fixed-base, no-tread tracking trial reached -15.00 degrees with at most 0.024 degrees error and no contact; it did not lift a payload.

The payload gained upward momentum during each raise: 0.167 and 0.270 N s at peak, versus effectively zero in the matched holds. The positive part of the **net vertical payload impulse** integrated to 0.195 and 0.369 N s; it sums all upward net-force portions, not just the first acceleration. Signed net payload impulse over the full near-rest-to-near-rest window was only +0.0015 and +0.0035 N s. The roughly 1,275 and 2,040 N s gross vertical tread impulses occurred in the holds as well and mostly balance gravity; they are not upward momentum gains.

**Fast 400 N contrast (0.50 s ramp): failed.** First failure was the fixture's normal and vertical load band on applied at 1.652 s: 441.23 N exceeded 440 N. The slip limit first failed on tick 829, at the **1.658 s endpoint**: 8.9854 mm/s applied versus 10.0366 mm/s endpoint, with 433.75 N normal load and -50.35 N m motor torque at the endpoint. Peak slip was 28.64 mm/s at 1.798 s; 161 intervals failed slip. It still raised the slider 15.87 mm and never clipped the motor. Later settling does not erase the failure. The archive retains the entire contrast.

## Fixture and gates

- Derived from directional C `compact_anchor` using `toe_shoe_xml`. The colliding RF mesh is the real beveled C diagnostic mesh; the hidden RF box is only the anatomical frame. The script copies and checks the compiled C foot inertia, the `right_ankle_pitch` hinge and `act_right_ankle_pitch` motor, and the RF source pair parameters (`condim=3`, sliding friction 0.9, `solref="0.01 1"`). C pitch rotates about +X, negative plantarflexes, ROM is -45 to +35 degrees, and the torque cap is +/-55 N m. The 36 x 54 mm horizontal tread is fixture geometry, not a production hold or wall.
- The carrier is free **only in world Z**, with no slide motor, damping, spring, friction loss, or travel stop. Payloads are 24.5252 and 39.8157 kg. The only controlled input is the C pitch motor, driven by bounded PD and a nominal toe-lever/gravity feedforward. No toe constraints, welds, heel links, mocap, applied forces, or live pose writes. In particular no whole-body model was stepped or given artificial forces. The external guide fixes X/Y and attitude and supplies reactions: peak lateral force was 91.9/101.4 N in the raises, with guide pitch moment reaching -26.27/-40.01 N m about the ankle. The ideal guide does no work along Z and does not rotate; it is still essential external interference and cannot be identified with a free C shank or body.
- Starts are geometrically initialized from rest at -5 degrees with the mesh just at tread height. The first 1.000 s is **unscored settling**, not guarded placement: the 250/400 N starts peaked at 108.6/175.0 mm/s while settling. After that, score every interval through 6.600 s, including the initial dwell (1.000-1.500 s), the commanded move (1.500-5.500 s for the slow raises), and the final dwell (6.100-6.600 s). Holds replayed the same states and controls through the start of the move, then kept the original command. The unloaded carrier is fixed rather than guided and has no tread or payload.
- At both Native applied and scratch endpoint solves, every scored loaded interval must meet the following: normal and vertical load within +/-10% of nominal, at least 95% toe normal load and no heel load, at least 10 mm heel clearance, normal alignment cosines at least 0.9 to tread and anatomical shoe +Z, and signed contact distance in (-1, 0] mm. Slip is the maximum tangential relative material-point speed across **all positive-normal rows**, before any other check. Both dwells require slider speed <=2 mm/s, hinge speed <=0.025 rad/s, and pitch within 2 degrees of command. A qualifying raise must retain at least 7 degrees of plantarflexion, 18 mm heel rise, and 10 mm of slider rise throughout final dwell, and deliver positive payload work and upward momentum. The hold comparator checks drift instead. These are predeclared fixture gates, not full production support admission.

## Trace and reproduction

Native MuJoCo 3.14.0, NumPy 2.5.3, 2 ms implicitfast. Each case writes `model.xml`, `trace.npz` and optionally a 1x CPU OSMesa video with an exact frame-to-applied-state table. `report.json` lists config, gates, hashes, outcome and first failure for each check. Trace contact aggregates have axes `[epoch, interval, ...]`; `row_offsets[epoch, i:i+2]` slices the flat positive-normal `row_values` table, with field widths in the report. Forces and couples are signed on the shoe. Moments are summed about the ankle and the fixed tread-top center. Contact power uses solved point forces dotted with relative point velocities at the same points (plus any row couple power); the tread is fixed. All integrals use only the applied solve with its pre-integration velocity. Payload force transmitted by the ankle is inferred from the real slide acceleration, `m(g + a_z)`; work and impulse are cross-checked against endpoint energy and momentum. No separate post-release epoch exists here.

The two Native runs produced byte-identical model and trace files. Independent replay of saved motor inputs reproduced every integrated pose and velocity exactly, and rigid point kinematics reproduced applied slip within `2.1e-17 m/s`. Four existing toe-shoe tests passed. `ffprobe` verified six 540 x 440 videos, each 165 frames at 25 fps and 6.60 s. The videos show saved poses, not a rerun; the per-tick trace is the authority for the exact first failed solve.

[Report](../../outputs/c-ankle-fixture/report.json) | [250 N raise](../../outputs/c-ankle-fixture/250-raise/actual-1x.mp4) | [400 N raise](../../outputs/c-ankle-fixture/400-raise/actual-1x.mp4) | [400 N hold](../../outputs/c-ankle-fixture/400-hold/actual-1x.mp4) | [Fast contrast](../../outputs/c-ankle-fixture/400-fast-contrast/actual-1x.mp4)

Run from the C training worktree with a fresh output directory. Omit `--render` for physics only. The sweep is fixed at six cases of at most 3,300 intervals each; the intentional fast failure is required for a successful suite exit.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
timeout 90s "$PY" -B scripts/probe_c_ankle_fixture.py --out outputs/c-ankle-fixture-repro --render
```
