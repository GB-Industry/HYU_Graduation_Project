# C high-step clearance to hover

**Result:** A sampled RF detour reaches the landing probe's hover geometry with the body frozen. The live Native detour stopped on retained left-foot slip, before crossing or hover. No continuous landing or transfer qualified.

## Crossing and lookahead

The unchanged C `asymmetric_high_step` RF control reproduced the authored 2 ms numeric digest `9eb6701b994a89428a7ef7ee7ff2997d2554d64390ba216afc2b43ddefd09c6b`. Its clean lift-relative foot-site excursion was 67.2 mm before destination side contact at 4.290 s. At the last guard-clean endpoint (4.288 s) RF was still off both holds, but the destination gap was only **0.053 mm**, below the 0.2 mm clear-flight threshold. It is not a valid direct handoff into another clear-flight segment. On that same trajectory, a constant-generalized-velocity sweep at 4, 10 and 20 ms first flagged destination clearance at **4.268 s**, 22 ms before the actual strike: measured gap 4.209 mm, 20 ms prediction 0.114 mm. That is a retrospective warning, not a demonstrated braking maneuver.

The detour diverged at the original 3.838 s departure gate; all 1,919 numerical prefix rows match the control. The continuation used the same live solver owner, motor reference and rate, feedforward, anchors, and grip clocks. No mid-run reset or qpos injection was used. Each command was screened with the same velocity samples and three points from the measured RF hinges toward the next rate-limited command. Both screens are kinematic, not predictions of force or support; the Native three-epoch guards still decide whether each actual interval was valid.

## Waypoints and support limit

The scratch screen freezes the non-RF coordinates at departure. Six RF hinges solve to the five sole-center waypoints below. In 134 hinge interpolation samples (at most 0.008 rad per hinge between samples), the minimum shoe clearance over compiled RF shoe pairs was **2.745 mm**, at the source. There were no forbidden moving-leg manifolds at sampled positions. The sum of sole-center waypoint chords is **431.2 mm**, not the available live travel. At the scratch hover pose, the destination gap is **10.003 mm** and the wall gap is **4.595 mm**. This is sampled geometry, not a continuous collision certificate, a stable stance, or evidence that the live body follows the frozen-body hinge path.

| Sole-center waypoint | Destination tread frame, mm (lateral, along tread, outward normal) | Frozen departure right-thigh frame, mm |
| --- | ---: | ---: |
| Departure | (-141.9, -72.5, -112.6) | (-3.2, -435.3, -572.1) |
| Retreat | (-141.9, -97.5, -112.6) | (-3.4, -446.7, -549.9) |
| Lift | (-141.9, -97.5, +35.0) | (+9.2, -315.9, -482.4) |
| Cross | (0.0, -97.5, +35.0) | (+150.6, -327.3, -486.8) |
| Approach over tread | (0.0, -6.0, +35.0) | (+151.4, -285.4, -568.2) |
| Hover | (0.0, -6.0, +10.0) | (+149.3, -307.6, -579.6) |

The live RF reached the retreat tolerance at 4.458 s and stopped at **4.942 s** on waypoint 2. Both hand grips remained valid in all three epochs. LF slip reached **10.006 mm/s** against the unchanged 10 mm/s limit at endpoint and current, where LF lost its support bit despite 485 N of normal load. The last clean endpoint was 4.940 s, 1.200 s after first separation; max clean lift-relative RF site travel was 27.0 mm. During the continuation the measured source and destination gaps stayed at least 1.103 and 43.835 mm, with no RF manifold at either; the smallest sampled coast/command-ray gaps were 1.069/1.289 mm. The detour avoided the original side strike over the observed prefix, but traded progress for a retained-support failure. The next controller change should address LF shear during the live lift rather than widening the destination clearance or support guards. No landing command was issued. A future hover claim requires 0.20 s of continuous guard-clean, calm, three-support flight with measured 10 +/- 1 mm destination gap, <=3 mm tread-center error, <=2 deg orientation error, and <=5 mm/s closest-point relative speed at all three epochs.

## CPU Replay

Run in the C training worktree. Choose a fresh output path; the probe refuses to overwrite an existing directory. Its fixed branch budget is 10 simulated seconds after handoff, with 22-second wall budgets for each Native trial and for planning plus continuation. The authored archive is opened read-only.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-training
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src:scripts
R=/tmp/opencode/c-transfer-clearance-final
"$PY" -B scripts/probe_c_transfer_clearance.py --out "$R"

PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
MUJOCO_GL=osmesa LP_NUM_THREADS=2 PYTHONPATH="$PYTHONPATH:$PIL_SITE" \
  "$PY" -B scripts/render_unified_learning.py --mp4 --fps 50 \
  --source "$R/clearance-RF" --speed .25 \
  --label 'C RF clearance detour | retained LF slip stop, no hover' \
  --output "$R/clearance-0.25x.mp4"
```

The new run is at `/tmp/opencode/c-transfer-clearance-final/`: `report.json`, live `control-RF/` and `clearance-RF/` model/trace bundles, and `clearance-RF/approach-audit.npz` (post-handoff per-epoch data). The detour numeric trace digest is `14f2a277be6918bf5388be14c4b63a766cc0e7784b79f5e4fb19722aa29faa8f`. Its new three-view MP4 decodes as 988 frames, 1200 x 372, H.264 at 50 fps, 19.760 s. It shows recorded live endpoints only; it does not render the scratch waypoints as motion.

## Authored Evidence

Original reproduction commands remain unchanged in [coordinated transfer](coordinated-transfer-evidence.md#exact-cpu-reproduction) and [C-first landing](c-first-learning.md#user-workflow). The following original video files in the sibling `boulder_prototype-progressive-curriculum` worktree were neither copied over nor re-encoded. Hashes identify the exact authored bytes; the original 1x crossing filename is stale and the landing clips are separate-reset witnesses.

| Authored path (under sibling `outputs/`) | SHA-256 |
| --- | --- |
| `coordinated-transfer-c-flight-0.25x.mp4` | `2edbfc80e06ebd0cd8edf587378883372635e29384844f3fb4d8e6a02748c457` |
| `coordinated-transfer-c-slow-cross-0.25x.mp4` | `25fbd35a8abcd3be531fb643e03ccaf98b0c6997cb16768f9d1ba43acc623f4b` |
| `large-motion-c-step-v1/departure-blocked-1x.mp4` | `56d4e8a7d841441b6227f5bb36776fd26cfc9e63bfa2b35f21c204af1d21c164` |
| `c-first-v1/videos/c-landing-native-1x.mp4` | `2044165db0952a1b08db292964cfc57434b22c7f843ee3868c9785d8918fe158` |
| `c-first-v1/videos/c-landing-native-quarter.mp4` | `561c3662d68f6e112d1c78b980f74e4c9b6dbf3252b62f2b92f984dd1146a3fa` |
