# C detached-motion duration comparison

The **1.8 s high-step RF** ramp gave the earliest clean dwell qualification of the tested foot ramps. The **1.0 s slab LH** ramp gave the earliest hand qualification. All six trials were guard-clean on MuJoCo Native CPU at 2 ms; none was a landing or a transfer. The repeated baseline trace digests match `c-motion-goal-foot` and `c-hand-motion-slab-retract-v1` respectively.

| Detached case | Goal ramp (s) | Peak actual displacement (mm) | First within 10 mm (s) | Peak actual speed (mm/s) | Min. dwell projection (mm) | Dwell qualified (s) | Peak retained slip (mm/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| High-step RF, baseline | 3.0 | 138.0 | 2.932 | 69.3 | 137.6 | 3.680 | 9.47 LF |
| High-step RF, fast | 1.2 | 139.1 | 1.730 | 159.4 | 137.4 | 3.586 | 9.57 LF |
| High-step RF, intermediate | 1.8 | 138.8 | 1.906 | 102.8 | 137.4 | 3.490 | 9.51 LF |
| Slab LH, baseline | 2.2 | 123.1 | 2.330 | 78.3 | 121.9 | 3.146 | 7.95 RF |
| Slab LH, fast | 1.0 | 123.1 | 2.170 | 107.7 | 122.0 | 2.958 | 7.95 RF |
| Slab LH, intermediate | 1.6 | 123.1 | 2.244 | 100.1 | 122.0 | 3.032 | 7.95 RF |

Times are simulated seconds after admission (RF 1.730 s and LH 0.614 s after reset). Displacement is the measured sole center or hand END site at the current endpoint, relative to its admitted position. First arrival requires all three epochs of a clean interval within 10 mm of the **final** goal; it does not require calm or a sustained hold. Peak speed is the maximum across applied/endpoint/current in the clean post-admission intervals. Qualification includes a 0.50 s dwell with speed at or below 5 mm/s and all existing dwell gates. Peak retained slip includes admission, against the unchanged 10 mm/s guard.

Only goal timing changed. The cubic smoothstep decelerates the **goal** to zero velocity before holding it; actual speed can peak later. In the 1.2 s RF and 1.0 s LH runs, measured peaks came at about 1.38 s and 1.82 s after admission. For the foot, the 1.2 s ramp reached the final tolerance first, but the 1.8 s ramp settled sooner and qualified 0.190 s before baseline. For the hand, the 1.0 s ramp qualified 0.188 s before baseline. The 0.5 rad/s, 2 rad/s^2 reference brake, torque limits, and physical guards were not changed.

In the foot trials, both grips and LF support remained valid, RF never supported, and its minimum destination gap was 7.96 mm including admission. In the hand trials, RH and both shoes remained valid, LH stayed unlinked, and its minimum destination gap was 32.95 mm including admission. The moving limb had no manifolds. Neither probe tested continuous departure or destination contact/acquisition.

## Traces and replay

Local ignored `outputs/` artifacts: `c-motion-duration-foot-{3p0,1p2,1p8}/reverse-short/` and `c-motion-duration-hand-{2p2,1p0,1p6}/` contain the live `unified-trace.npz` and `model.xml`. Each run has a top-level `report.json`; each foot trial also has a `result.json` and `events.json` beside the trace.

Recorded-endpoint comparisons at **1x** (baseline above shorter run; final frame held until the baseline ends): [RF 3.0 vs 1.2](../../outputs/c-motion-duration-foot-1p2/compare-1x.mp4), [RF 3.0 vs 1.8](../../outputs/c-motion-duration-foot-1p8/compare-1x.mp4), [LH 2.2 vs 1.0](../../outputs/c-motion-duration-hand-1p0/compare-1x.mp4). The render's geom travel overlay is relative to its first recorded frame, not the admitted sole center or hand site used in the table.

Reproduce from the worktree root with fresh output names. Foot `--ramp-s` defaults to the original 3.0 s and accepts 0.8 through 4.5 s, leaving room in the motion budget for the unchanged dwell.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts
for ramp in 3.0 1.2 1.8; do
  "$PY" -B scripts/probe_c_foot_motion.py --case reverse-short --goal-motor \
    --ramp-s "$ramp" --out "outputs/repro-c-duration-foot-${ramp/./p}"
done
for ramp in 2.2 1.0 1.6; do
  "$PY" -B scripts/probe_c_hand_motion.py --layout slab --hand LH --root-shift-m .02 .08 .15 \
    --foot-seat-m .0004 --fit-preload --stance-gain 6 --direction retract \
    --ramp-s "$ramp" --out "outputs/repro-c-duration-hand-${ramp/./p}"
done
```
