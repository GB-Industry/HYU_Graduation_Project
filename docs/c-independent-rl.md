# C independent RL operator protocol

See [contracts and measured evidence](verification/c-independent-motion.md).
Use only `boulder_prototype-c-independent-rl`; no historical queue is invoked.
The agent spent 32 PPO decisions on operational checks and did not fit BC.
No learning improvement or scaling approval is implied.

## Prepare and inspect

From the independent checkout, bring your own idle GPU and Track A Python.
The local verification used:

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V="$PWD/outputs/c-independent-verification"
export WARP_CACHE_PATH="$V/warp-cache" JAX_COMPILATION_CACHE_DIR="$V/jax-cache"
TRAIN=eb3f97861eecf1c6f315a5cb30372c55502e5091d3fc285368ef20c4811f83e1
DEV=4b741e973499ff195e4371f67a08a11c51bb0b704bab09dff2ad62777c0f39d9
MODEL=a41bbb4400501fd6611811bc7e5e9b0cb5e730c6b0b9b544b799c6762d1dc44b
```

To collect new data, pick fresh output paths. The teacher tap requires
`JAX_PLATFORMS=cuda,cpu`; regular GPU runs can use `cuda`.

```bash
JAX_PLATFORMS=cuda,cpu "$PY" -B -m scripts.c_independent_demonstrations collect "$V/new-train" --bank train --allow-gpu
JAX_PLATFORMS=cuda,cpu "$PY" -B -m scripts.c_independent_demonstrations collect "$V/new-development" --bank development --allow-gpu
"$PY" -B -m scripts.c_independent_demonstrations validate "$V/connected-train" --expected-sha256 "$TRAIN" --development "$V/connected-development" --development-sha256 "$DEV"
JAX_PLATFORMS=cuda "$PY" -B -m scripts.c_independent_demonstrations replay "$V/connected-train" --expected-sha256 "$TRAIN" --allow-gpu --motor-targets
JAX_PLATFORMS=cuda "$PY" -B -m scripts.c_independent_demonstrations replay "$V/connected-train" --expected-sha256 "$TRAIN" --allow-gpu --motor-targets --start-stage separated
```

Use the actual digests emitted by a new capture. `prepare` pins the exact
source/runtime, banks, case order, Arm A report and cumulative budget, without
starting jobs. Use the same execution environment at every following command.
Example diagnostic schedule for two seeds: 16 worlds x 128 decisions, four
rollouts per committed segment, endpoints at 8,192 and 32,768 per PPO arm/seed.
These are illustrative, not granted budgets:

```bash
export JAX_PLATFORMS=cuda
PLAN="$V/operator-pilot-plan.json"
SESSION="$V/operator-pilot"
"$PY" -B -m scripts.train_c_independent prepare \
  --train "$V/connected-train" --train-sha256 "$TRAIN" \
  --development "$V/connected-development" --development-sha256 "$DEV" \
  --model-sha256 "$MODEL" --session "$SESSION" --output "$PLAN" \
  --seeds 42 43 --worlds 16 --horizon 128 --commit-rollouts 4 --bc-updates 32 --stages 8192 32768
PLAN_PIN=$(sha256sum "$PLAN" | cut -d ' ' -f 1)
"$PY" -B -m scripts.train_c_independent inspect --plan "$PLAN" --plan-sha256 "$PLAN_PIN"
```

## Matched arms and scale

| Arm | Intervention |
| --- | --- |
| A | Captured canonical teacher from the ordered loaded development sources. No PPO. |
| B | Independent scratch PPO, loaded source resets. |
| C | Same scratch PPO, source plus physically admitted RSI resets. |
| D | Offline BC-only from train labels. Save and evaluate this endpoint independently. |
| E | Exact same-seed D checkpoint, then independent PPO on the source bank. |
| F | Exact same-seed D checkpoint, then independent PPO with RSI. |

All PPO arms use the same 56-action, fixed identity, seed and decision protocol.
Behavior log probability is from student actions only. GAE scales from a 20 ms
discount reference with actual physical elapsed time; each admitted 2 ms
decision counts once. Report offline teacher ticks and BC sample uses separately.
At each stage retain all chosen seeds, statuses and checkpoints. The driver
refuses to advance past an incomplete matched stage, transfers no unused budget,
and never launches work automatically. A scratch pilot may run even if a teacher
misses, provided the source is freshly admitted; BC/RSI require their own
qualified rows. This branch never reopens the historical mixed route or its cap.

For a separately reviewed scaling plan, e.g. 64 worlds x 256 decisions with
commit multiples of 16,384, target **65,536**, **999,424**, **4,997,120** and
**9,994,240** cumulative decisions per PPO arm/seed. These are budget checkpoints,
not authorization. Choose the full matched schedule before training; opening a
later stage requires a separate approval, all prior matched commits, and human
review of admission, motor authority, failure distributions, success curves,
and held-out evidence. Do not open the million-decision stages based on this
operational test. Keep a complete training split and no final-bank access during
iteration. If performance is poor, distinguish motor saturation/exploration,
RSI coverage, guard frequency, replay mismatch, and cheap reward exploitation
before increasing budgets. Don't require the teacher to solve every admitted
scratch case, but don't treat an unqualified capture as positive BC data.

## Run, stop and resume

One command runs one bounded local segment of one arm/seed. The approval body
only describes the exact authorized config; review it independently. Do not
use the operational verification plan as a research result. This example is
the first B segment of a reviewed stage (for BC-only use arm D, stage 0):

```bash
APPROVAL="$V/operator-B-stage1.json"
"$PY" -B -m scripts.train_c_independent approval-body --plan "$PLAN" --plan-sha256 "$PLAN_PIN" --arm B --stage 1 > "$APPROVAL"
APPROVAL_PIN=$(sha256sum "$APPROVAL" | cut -d ' ' -f 1)
"$PY" -B -m scripts.train_c_independent run --allow-gpu --plan "$PLAN" --plan-sha256 "$PLAN_PIN" \
  --arm B --seed 42 --stage 1 --approval "$APPROVAL" --approval-sha256 "$APPROVAL_PIN"
```

The same command with both `--manifest-sha256` and `--state-sha256` from the
immediate parent commits the next approved segment. E/F start with the matching
D pins. A `STOP` file in `$SESSION` blocks new segments; active segments are
bounded and not aborted by this file. For graceful stop, let the current segment
commit, then remove `STOP` only when ready to resume. If interrupted mid-segment,
the pending journal reservation blocks reuse; do not delete it or refund the
decision budget automatically. Resume restores learner/Adam/counters/RNG, not
bit-identical physics continuation. Runtime pins bind package metadata and
settings, not binary attestation or the GPU driver. No portable GPU package is
claimed. Large-batch throughput and resource limits need separate measurement.

## Evaluate and visualize

Freeze the paired train seed list, development cases, stochastic evaluation seed
list and criteria before looking at results. Evaluate mean separately from paired
stochastic seeds (repeat `--stochastic-seed 3101` etc. in a second invocation). Use
the same loaded source, 8.3 s horizon and physical gates; no resets. Report guard
outcomes, success fraction, and time/work/stability on jointly successful cases.
Compare E/F against each seed's D endpoint and C against B. A positive stochastic
change alone is not deterministic success or proof of adaptation. Include
trajectories at real speed; compare achieved foot paths, base displacement,
mechanical work, contact slip and grip demand, not similarity to teacher angles.

```bash
"$PY" -B -m scripts.train_c_independent evaluate --allow-gpu --plan "$PLAN" --plan-sha256 "$PLAN_PIN" \
  --arm B --seed 42 --stage 1 --manifest-sha256 "$MANIFEST_PIN" --state-sha256 "$STATE_PIN" \
  --trace-dir "$V/op-B-42-mean"
MUJOCO_GL=egl "$PY" -B -m scripts.render_unified_learning \
  --source "$V/op-B-42-mean/deterministic/lane-000" --output "$V/op-B-42-mean-502.mp4" --mp4 --speed 1
```

Rendering needs Pillow, a working offscreen MuJoCo GL backend and ffmpeg.
It displays saved states without simulating new forces.
