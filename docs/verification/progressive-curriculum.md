# Progressive curriculum runbook

**Status:** Opt-in development workflow. B compact-left stage 1 passed the Warp physical gate and completed bounded PPO pilots. Use `--reach-response micro-v3` for the best measured acquisition rate, but follow the [results and decision](progressive-results.md) before scaling. C, right-hand reach, wider layouts, and stages 2-4 are not qualified for substantial training. The [frozen c205 baseline](progressive-baseline.md) is stage-0 evidence, not a progressive result. The legacy Track A default is unchanged.

## Task and physical gates

Use B (`body-v1`, unified body with the legacy contact law), `LEFT_HAND`, and `compact_anchor` for the first scratch runs. A and C have separate opt-in presets (`unified_reach_a_v1` and `unified_reach_c_v1`), not interchangeable checkpoints or qualified alternatives. The selected hand starts detached in both task families; neither starts by unloading and releasing a loaded grip.

| Stage | Preset/task | Default start and episode limit |
| --- | --- | --- |
| 0 | `unified_attach_b_v1` / `near_touch_attachment_v1` | Already at near-touch; acquire and stabilize. Up to 16 decisions / 1.6 s. There is no `--stage 0` flag. |
| 1 | `unified_reach_b_v1` / `progressive_reach_v1` | 4.1 mm detached start; approach, acquire and stabilize. Up to 20 decisions / 2.0 s. |
| 2 | Same reach preset, `--stage 2` | 15-35 mm detached starts; up to 28 decisions / 2.8 s. Pending admission and evidence. |
| 3 | Same reach preset, `--stage 3` | 40-80 mm detached starts; up to 40 decisions / 4.0 s. Pending admission and evidence. |
| 4 | Not trainable | Unloading, supported departure, and transfer are separate work; no release-stage CLI. |

The reach distance is signed palm/target **collider clearance**, not hand-site displacement. `--start-distance-mm MIN MAX` accepts 2-100 mm; repeat a value for a single gap. `--approach-direction normal` is the default outward reset ray; `left`, `right`, `up`, and `down` add a hold-local lateral or vertical component. `--orientation-deg` is initial palm tilt about the hold-local right axis (default 0, accepted range -35 to +35). These are request bounds, not a guarantee of a feasible reset or rollout. The episode limit is distinct from the PPO `--horizon` of 16 used below.

- **Preparation:** Native builds an arm-only detached pose around the landing geometry and checks ROM, clearances, and source-only support. The reach carrier fits a bounded motor preload for each pose; the detached support check is nominal, 0.20 s, with peak slip at most 9 mm/s. Warp then has to admit only the opposite hand, leave the moving hand unlinked and beyond the 1 mm capture distance plus 0.25 mm margin, and pass the same-carrier approach/acquire/stabilize positive and maintain-only no-capture negative before any actor rollout. The positive must pass in every lane. A preload or positive passing is a physical witness, not evidence of learning. A failing bank is a stop, not permission to loosen a guard.
- **No imitation:** The preload supplies a physically supported initial state and a bounded motor feedforward prior, not policy actions or labels. During reach the actor controls a bounded motor servo and grip intent; the carrier blends toward the landing controller only after confirmed capture. There is no forced selected-hand attachment, root force, contact-force injection, behavior cloning, or optimizer update from either witness. Preparation and actor interactions are accounted for separately.
- **Execution:** At 2 ms physics, each decision lasts up to 0.10 s. The opposite hand and both feet must remain supported at applied, endpoint, and current checks, with no forbidden loaded contact, no old-source manifold, and more than 0.2 mm from the old source. The foot slip limit is 10 mm/s. Grip intent above +0.5 requests acquire, below -0.5 requests release, otherwise maintain. For B, capture still requires both the site and collider proximity checks (up to 1 mm, not necessarily physical touch), alignment, speed, and the guarded trial solve. An eligible request (`reached`) is not a landing. Success requires real target attachment and 0.50 s continuous valid support and bounded motion (root linear <= 0.02 m/s, root angular <= 0.05 rad/s, actuated joint speed <= 0.1 rad/s). A timeout is a truncation; support/separation, forbidden contact, and ROM/reference failures terminate. Nonfinite data or invalid solver/input state is an operational abort, not an ordinary failure to include in PPO or promotion. `release_events` counts releases after selected-hand capture, not departure from the old hold.

## Setup and bounded scratch runs

Run in the existing shared checkout. Use the installed interpreter as read-only: no `uv sync`, installs into it, or extra worktree. `presets` and `--help` are engine-free. `start` and `eval` launch real GPU workers (no CPU fallback). Run those only after the current GPU owner is finished and the Runner admits the new job. Keep roots and tmux names unique; do not launch the examples as a queue or reuse the active run's root.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
track() { "$PY" -B scripts/train_track_a.py "$@"; }
track presets
track start --help
track eval --help
RUNS=$(mktemp -d /tmp/opencode/progressive-b.XXXXXX)
SMOKE="$RUNS/stage1-smoke-12"
SESSION="progressive-b-$(basename "$RUNS")"
```

**First run:** B scratch, seed 42, compact normal stage 1, 12 worlds x 16 decisions x 2 rollouts = **384 actor transitions**. No `--resume` or `--initialize-from`.

```bash
track start --preset unified_reach_b_v1 --run-root "$SMOKE" \
  --stage 1 --reach-response micro-v3 --curriculum-mode fixed --unified-layout compact_anchor --limb LEFT_HAND \
  --seed 42 --worlds 12 --horizon 16 --updates 2 --checkpoint-every 1 \
  --runtime-s 600 --tmux --session-name "$SESSION"
track status --run-root "$SMOKE"
tmux attach -t "$SESSION"  # Ctrl-b d detaches without stopping
```

`launched_tmux` only acknowledges launch. Check `status` for `latest_run_dir`, worker/session state, checkpoint, and the latest PPO diagnostics. Look at `receipt.json`, `result.json`, `environment.json`, `events.jsonl`, and worker `stdout.log`/`stderr.log` inside the actual run directory. Check admission, nonfinite/operational guards, committed rollout counts, failure codes and completion times, acquisition vs stabilization, action saturation, and optimizer acceptance/rejections. `tb/` can be read by a separately installed TensorBoard (`tensorboard --logdir "$RUNS"`); it is not required to run the worker. Keep warm rollout, warm PPO, and job-inclusive rates separate if reporting them later. In-job episode counts are not frozen scores.

**Scale only after the preceding evidence is reviewed.** The 64-world runs below are separate scratch arms, not resumes from 12 worlds. At horizon 16 each rollout contributes 1,024 actor transitions. `--transitions` floors to whole rollouts; stop/deadline can produce less. The runtime values are example watchdog bounds, including cold worker preparation and compilation, not time-to-budget predictions. Runner admission, resource limits and cleanup still apply.

```bash
RUN10K="$RUNS/stage1-scratch-64-10240"
track start --preset unified_reach_b_v1 --run-root "$RUN10K" \
  --stage 1 --reach-response micro-v3 --curriculum-mode fixed --unified-layout compact_anchor --limb LEFT_HAND \
  --seed 42 --worlds 64 --horizon 16 --transitions 10240 --checkpoint-every 2 --runtime-s 1200

# Only after reviewing the 10-rollout run and its frozen comparison:
RUN100K="$RUNS/stage1-scratch-64-102400"
track start --preset unified_reach_b_v1 --run-root "$RUN100K" \
  --stage 1 --reach-response micro-v3 --curriculum-mode fixed --unified-layout compact_anchor --limb LEFT_HAND \
  --seed 42 --worlds 64 --horizon 16 --transitions 102400 --checkpoint-every 10 --runtime-s 2400

# NOT YET: nominate an approximately 1,000,000-transition run only after the
# 100-rollout evidence and a separate compute/runtime decision. 1,000,000 floors
# to 976 full rollouts = 999,424 transitions at this shape.
# track start --preset unified_reach_b_v1 --run-root "$RUNS/stage1-scratch-64-1m" \
#   --stage 1 --reach-response micro-v3 --curriculum-mode fixed --unified-layout compact_anchor --limb LEFT_HAND \
#   --seed 42 --worlds 64 --horizon 16 --transitions 1000000 --checkpoint-every 10 --runtime-s "$APPROVED_RUNTIME_S"
```

## Graceful stop and exact learner resume

Ask the owned worker to stop; don't kill the tmux session first. `stop` sends `SIGUSR1` and waits for the worker result and exit. A signal before the optimizer can discard a collected rollout; the saved learner counters, not raw interactions, are authoritative for committed training. A stop during startup/compilation may yield no new update or no usable checkpoint. On timeout, inspect status and the receipt rather than starting a second worker. If already finished, `stop` reports that and the checkpoint if available.

```bash
track status --run-root "$SMOKE"
track stop --run-root "$SMOKE" --timeout-s 120
track status --run-root "$SMOKE"

# Set CKPT to the checked final_checkpoint directory printed by status/stop.
RESUME="$RUNS/stage1-resume-12"
track start --preset unified_reach_b_v1 --run-root "$RESUME" \
  --resume "${CKPT:?set CKPT to a verified smoke checkpoint directory}" \
  --worlds 12 --horizon 16 --updates 1 --checkpoint-every 1 --runtime-s 600
track status --run-root "$RESUME"
```

Use the checkpoint **directory**, with `manifest.json` and `state.npz`; keep its parent `run.json` and any promotion receipt. Use a fresh sibling destination root, outside the source run and checkpoint. Match the preset/body, limb, model/task/ABI, layout, normalized curriculum, admitted start bank (including lane assignment), and PPO config. Pass the original `--worlds` and `--horizon` explicitly; the CLI does not inherit those shape flags for `start --resume`. A 64-world resume must say `--worlds 64`, not silently default to 12. Do not override saved geometry or training seed. This restores learner parameters, normalizer, optimizer, RNG and counters; the physics episodes start fresh at admission. `--updates 1` adds one rollout, not a cumulative target. Verify the source digest, restored counters and new counter deltas in the destination result. This is not a bitwise continuation of live physics episodes.

## Frozen comparisons and rendering

Use matching shape, geometry/stage, limb, and action RNG seeds for the initial and final arms. The fresh initial policy uses the training seed (42 here), fresh observation stats and no checkpoint. Unified eval automatically includes the deterministic `tanh(mean)` pass. `--mode gaussian --seeds ...` adds learned Gaussian passes; each `--random-seed` adds `tanh` of a **zero-mean** latent Gaussian with the loaded policy's std (a matched-final-scale control when used with the final checkpoint). There is no stat adaptation or optimizer update. Use pinned checkpoint paths rather than whatever later becomes latest. Use separate eval roots for clean artifact selection; these examples match the 64-world compact stage-1 scratch recipe.

```bash
# Set FINAL to the chosen, verified stage-1 checkpoint directory from a 64-world arm.
track eval --run-root "$RUNS/eval-stage1-initial" --initial-policy --preset unified_reach_b_v1 \
  --seed 42 --worlds 64 --unified-layout compact_anchor --stage 1 --reach-response micro-v3 --curriculum-mode fixed \
  --mode gaussian --seeds 1103 1104 1105 --save-traces --runtime-s 1200
track eval --run-root "$RUNS/eval-stage1-final" --checkpoint "${FINAL:?set a verified stage-1 checkpoint}" \
  --worlds 64 --unified-layout compact_anchor --mode gaussian --seeds 1103 1104 1105 \
  --random-seed 1103 --random-seed 1104 --random-seed 1105 --save-traces --runtime-s 1200

# A separate wide development stress test, only if that condition passes its gates:
track eval --run-root "$RUNS/eval-stage1-wide-dev" --checkpoint "${FINAL:?set a verified stage-1 checkpoint}" \
  --worlds 16 --unified-layout wide --mode gaussian --seeds 1103 1104 1105 --save-traces --runtime-s 1200
```

An external checkpoint can be evaluated without writing to its source tree. The c205 seed-42 checkpoint below is a **stage-0** control; preserve its original parent metadata, verify its archived digest, and pass no progressive flags. It cannot initialize or exactly resume a reach policy. Wide is a declared stage-0 development layout; run compact at the same shape if comparing layouts under this invocation. See the [historical report](progressive-baseline.md) for the actual prior comparison rather than treating this command as a new result.

```bash
HIST=/home/yuchan/Desktop/project/boulder_prototype-body-integration/outputs/unified-learning-b-v1-seed42/20261129T193116Z-d5be7fc51d5d/checkpoint-0000000100
sha256sum "$HIST/state.npz"  # expected: 34e95bfd733e1678addc619bd123cd77dee549d7231773e0e4d3df63242cfb75
track eval --run-root "$RUNS/eval-c205-wide-dev" --checkpoint "$HIST" \
  --worlds 16 --unified-layout wide --mode gaussian --seeds 1103 1104 1105 \
  --random-seed 1103 --random-seed 1104 --random-seed 1105 --save-traces --runtime-s 1200
```

Read each profile's `complete` flag and per-world rows in `evaluation.json`; compare success, eligible requests, acquisition, stabilization, failure modes, and elapsed simulated time. Report mean separately from seeded Gaussian and random. Nominal repeated lanes and action seeds are not independent reset geometries or training seeds. Admission failure or an incomplete profile is not a zero-success frozen arm. When comparing a geometry override, retain the evaluated contract/bank digest and keep policy semantics fixed.

For a CPU contact sheet, use the exact `receipt.run_dir` or `example-<mode>-<outcome>` directory containing the matched `model.xml` and `unified-trace.npz`. The unified renderer restores saved poses, anchors and active flags; it does not step physics. `--save-traces` exports representative successes and failures per mode, not every world/profile. Check `trace_world`, `trace_examples` and the profile in `evaluation.json`. The image is an illustration, not a guard verdict. Pillow is not installed in the training venv; the snippet locates it in a separate cached uv environment and uses OSMesa with the same read-only interpreter. If the Pillow wheel is not cached, provision it separately, not in `.venv`. Add `--mp4 --speed 0.25 --video-fps 50` and use an `.mp4` output path for slow-motion three-view playback; see [tested MP4 reproduction](unified-mp4.md).

```bash
PIL_SITE=$(uv run --offline --no-project --with pillow==13.0.0 --python "$PY" \
  python -B -c 'from pathlib import Path; import PIL; print(Path(PIL.__file__).parent.parent)')
# Set EVAL_DIR to the exact evaluation receipt.run_dir for the desired trace.
PYTHONPATH="$PYTHONPATH:$PIL_SITE" "$PY" -B scripts/train_track_a.py render --unified \
  --run-root "${EVAL_DIR:?set the evaluation run directory}" --output "$RUNS/stage1-contact-sheet.png"

# CPU-only example from an already recorded historical trace (no eval needed):
PYTHONPATH="$PYTHONPATH:$PIL_SITE" "$PY" -B scripts/train_track_a.py render --unified \
  --run-root "$PWD/outputs/frozen-c205-20261130/compact_anchor-retry/final-success" \
  --output "$RUNS/c205-compact-contact-sheet.png"
```

## Promotion, mixing, and exposure

`fixed` means no prior-stage replay or promotion receipt; a ranged fixed condition still assigns up to three discrete, stratified distance cases (endpoints and midpoint at sufficient lane count), not a continuous random start. `progressive` does not auto-advance from PPO scores. To move beyond stage 1 it requires an explicit offline `--promotion-report` for the preceding stage, same body and moving hand. Default replay fraction is 0.25 in progressive mode (configurable 0-0.5); stage 1 has no previous-stage replay. At stages 2/3 it assigns `round(worlds * fraction)` lanes to the prior stage's **default minimum** distance, normal direction, zero tilt, in the same layout. The remaining lanes get the current bank. Lanes reset to their own admitted cases; this is mixing initial conditions, not replaying demonstrations or historical trajectories. Track lane stage and gap so pooled metrics cannot hide a failing distance case.

The external JSON receipt uses `schema: "frozen-reach-promotion-v1"`, `stage`, `variant`, `moving`, and a `layouts` object with both `compact_anchor` and `wide`. For **each layout**, the validator requires integer `episodes >= 16`, `mean_stabilized / episodes >= 0.60`, `physically_valid / episodes >= 0.90` with `physically_valid >= mean_stabilized`, and a nonempty `failure_counts` map of nonnegative integer counts summing to `episodes - mean_stabilized` (include non-stabilizing timeouts, not only hard failures). Derive these from complete frozen deterministic-mean rows with the declared physical checks; a non-stabilizing episode can be physically valid only if it stayed inside those checks. Keep the checkpoint/state digest, condition/reset provenance, and per-world reports with the receipt. The validator checks receipt structure/counts, not their provenance. Sampled controls, failure diagnostics, coverage across conditions and training seeds, and the next stage's actual admission are still needed. Do not hand-fill passing counts or use this threshold as proof of generalization.

Only after that review, a next-stage attempt is a **new run**. Scratch omits `--initialize-from`; optional compatible transfer copies actor, hidden parameters and latent `log_std` only, restarting critic, normalization, optimizer, RNG and counters. That is not exact resume, and stage 0 and reach have different action semantics despite the same action width. An example for a gated stage-2 run (not authorized by this runbook):

```bash
# track start --preset unified_reach_b_v1 --run-root "$RUNS/stage2-progressive" \
#   --stage 2 --reach-response micro-v3 --curriculum-mode progressive --replay-fraction .25 \
#   --promotion-report "$REVIEWED_STAGE1_REPORT" --initialize-from "$FINAL" \
#   --unified-layout compact_anchor --limb LEFT_HAND --seed 42 \
#   --worlds 64 --horizon 16 --updates 2 --runtime-s "$APPROVED_RUNTIME_S"
```

`compact_anchor` is the initial development condition. `wide` is a harder **development** condition, allowed for training and required by the promotion receipt, not a holdout. The historical stage-0 B checkpoint improved over controls on compact but did not reliably transfer to wide. A compact positive or learned compact gain says nothing about wide reach admission or reliability. `asymmetric_high_step` is excluded from unified training pools, and from progressive reach evaluation as well. The stage-0 eval CLI can select it, but it was exposed in earlier physical qualification and frozen C evaluation. The exposed HOLDOUT label means excluded from training, not unseen across the project, and supplies no final-B or progressive score. Keep a genuinely unexposed layout separate from reset preparation, tuning, and promotion if claiming generalization later.
