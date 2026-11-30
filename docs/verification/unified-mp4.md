# B checkpoint playback

All clips were generated from frozen evaluation of `checkpoint-0000000100` (state SHA-256 `34e95bfd733e1678addc619bd123cd77dee549d7231773e0e4d3df63242cfb75`). Evaluation did not update weights or statistics, and the source checkpoint was not modified. Videos are CPU-rendered, H.264, 1200 x 372, 50 fps, with behind, rear-oblique, and side cameras. The renderer uses saved pose, clock, anchor coordinates, and grip flags. It calls kinematics for drawing only, never steps or reconstructs a trajectory. Frames hold the last recorded state, except the terminal state occupies the final display frame. Playback lengths are within one 20 ms display frame of the requested simulated-time scale. The trace cadence is the policy cadence (up to 100 ms), not the full 2 ms integration rate; slow motion exposes the discrete recorded samples, not fabricated substeps.

The target marker and active anchors are geometry overlays. The force overlay uses the norm of measured world-coordinate hand/foot force vectors saved from the unified carrier, and slip is the measured maximum over support feet so far, not an instantaneous foot velocity. For old traces lacking telemetry, those captions report that measurements were not saved. The checkpoint had no compact mean failures; the mean failure below deliberately uses the wide development layout, not a fabricated disturbance.

| Outcome | Layout and exact sample | 1x length | 0.25x length |
| --- | --- | ---: | ---: |
| `mean-success` | compact, world 0 | 1.00 s | 3.98 s |
| `mean-failure` | wide, world 0 | 0.08 s | 0.32 s |
| `gaussian-success` | compact, seed 1103, world 0 | 0.52 s | 2.04 s |
| `gaussian-failure` | compact, seed 1103, world 20 | 0.08 s | 0.32 s |

Output directory: `/home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum/outputs/frozen-c205-20261130/videos/`. Filenames are `<outcome>-1x.mp4` and `<outcome>-0.25x.mp4`. The extracted successful-frame inspection shows two grip links; the Gaussian failure ends with one and a cumulative 10.10 mm/s peak slip. `ffprobe` verified the dimensions, codec, rate, and lengths above.

## Reproduce the MP4s from existing traces (CPU)

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
export PYTHONPATH="$PWD/src:$PWD:$PIL_SITE" PYTHONDONTWRITEBYTECODE=1
A="$PWD/outputs/frozen-c205-20261130"
for outcome in mean-success mean-failure gaussian-success gaussian-failure; do
  D=20261130T035233Z-5e9870dd15e2
  if [[ "$outcome" = mean-failure ]]; then D=20261130T035358Z-c6776d5ca104; fi
  for speed in 1 0.25; do
    CUDA_VISIBLE_DEVICES= LP_NUM_THREADS=2 "$PY" -B scripts/train_track_a.py render \
      --unified --mp4 --video-fps 50 --speed "$speed" \
      --run-root "$A/video-evidence/evals/$D/example-$outcome" \
      --label "B checkpoint 100 | $outcome" \
      --output "$A/videos-reproduced/$outcome-${speed}x.mp4"
  done
done
```

To recreate the trace bundles, use a free GPU and a fresh `--run-root` in this worktree. Use the GPU environment from the [runbook](progressive-curriculum.md), leaving the original checkpoint untouched:

```bash
HIST=/home/yuchan/Desktop/project/boulder_prototype-body-integration/outputs/unified-learning-b-v1-seed42/20261129T193116Z-d5be7fc51d5d/checkpoint-0000000100
R="$PWD/outputs/frozen-c205-20261130/video-replay"
"$PY" -B scripts/train_track_a.py eval --run-root "$R" --checkpoint "$HIST" \
  --worlds 64 --mode gaussian --seeds 1103 --save-traces --runtime-s 380
"$PY" -B scripts/train_track_a.py eval --run-root "$R" --checkpoint "$HIST" \
  --worlds 12 --unified-layout wide --mode mean --save-traces --runtime-s 380
```

Substitute the new receipt run directories for `D` and `video-replay` for `video-evidence` in the CPU render command. The JSON reports identify each example's profile, world index and outcome. `--save-traces` exports representative success and failure per policy mode when present, not every lane.
