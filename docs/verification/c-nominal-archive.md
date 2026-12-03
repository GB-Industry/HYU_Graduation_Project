# C toe-v1 nominal training archive

**Finding:** The seed-42 run committed **231,424 of 512,000 planned PPO decisions (45.2%)** and stopped cleanly at checkpoint 226. Its nominal training episodes were **7,337/7,339 successful (99.9727%)**, not perfect. The final rollout was 41/41, but **no frozen checkpoint evaluation was run**. This is C (`directional-v1`), not B: the nominal right-foot `toe-v1` detached-motion task on `asymmetric_high_step`, with an admitted heelward hover, a 140 mm free-space goal and a 1.8 s cubic reference. It is not a landing, a crossing from a loaded right shoe, or a diverse-start result.

## Committed work and stop

Read-only audit of `../boulder_prototype-c-training/outputs/c-toe-bcppo-512000-seed42/20261203T064212Z-3cb3429ed690`. `run.json` records clean source `54333aa30427bd928e467fec3a7e402c72ca6b9d`; the historical checkout's relevant worker, CLI, environment and learner files match the recorded source hashes. The saved `model.xml` matches the model ABI hash (`81e6325db971fd530f4c5b106deec8b944a594618c0c80f3126634ea286c01b2`).

| Quantity | Verified committed amount |
| --- | ---: |
| PPO rollout cycles | 226 of 500, with contiguous `ppo_update` events 1-226 |
| PPO policy calls / environment decisions | 231,424 each (`226 x 64 worlds x 16 decisions`) |
| PPO optimizer minibatch proposals | 904 attempted / 904 accepted / 0 rejected (`226 x 2 epochs x 2 minibatches`) |
| PPO physics intervals | 11,407,380 at 2 ms (22,814.760 summed lane-seconds; 49.29 intervals/decision on average) |
| Source hover preparation, separate | 57,600 intervals (`64 x 900`); the contract's historical pre-admission `0` is not a cost measurement |
| BC data collection, separate | 1,856 decisions, 91,520 physics intervals, 64/64 lanes passed; 1,827 fit rows and 29 held out (lane 63, same fixture) |
| BC optimization, separate | 24 attempted / 24 accepted; 43,848 learner sample exposures (`24 x 1,827`), not distinct transitions |
| Evaluation | 0 decisions; `evaluations: []` |

`result.json`, `progress.json`, `latest.json`, and the final manifest's `external_cost_totals` agree. Summing per-rollout optimizer counts and rounding each rollout's logged simulated seconds divided by 0.002 recovers the PPO totals. The 100 ms nominal decision can end on a partial interval block; `231,424 x 50` overcounts physics. Including BC and hover preparation gives 11,556,500 recorded physics intervals across the three categories. Direct non-pickle inspection of `state.npz` verified the manifest's array inventory, shapes, dtypes and finiteness, and the learner counters agree with the result. Checkpoint 220 had 225,280 decisions and 880 PPO attempts; the final six cycles added exactly 6,144 and 24. Direct inspection of `stance-demonstrations.npz` confirmed all 1,856 labels are the same action: `a[22]=0.8`, everything else zero; train action MSE went from 0.0213392 to 0.000449055, held-out MSE 0.000448893. This is BC-initialized PPO even though the learner's policy mode is named `scratch`; final provenance is `teacher_free: false`.

The final events (`events.jsonl:255-257`) are cycle 226 at 813.287 s, commit of `checkpoint-0000000226` at 813.536 s, and `finished: interrupted_checkpointed` at 813.654 s. All 23 checkpoint state files match their manifest SHA-256; the final pin below also matches `latest.json` and the checkpoint event. The worker reports `complete: false`. The wrapper receipt says `succeeded`, exit 0, 818.029 active seconds: success of the process exit, not fulfillment of the training plan. There is no discard, guard rejection, timeout or safety-stop event in the archived logs; `stderr.log` only has the Warp capsule/mesh multicontact warning. In the saved worker, the interrupted status follows a stop flag set by the `SIGUSR1`/`SIGTERM`/`SIGINT` handlers. `planned_interrupt_s` was null and the requested deadline was six hours. The archive shows a graceful checkpointed interruption, but does not identify the exact signal, sender or motive. Checkpoints contain learner state, not live physics or in-flight episode ages.

## Training distributions

Aggregate the `task_summary` of each of the 226 committed `ppo_update` rows once. There were 7,339 resets/completed episodes, 7,337 successes, 2 guard failures, 0 truncations. Both failures were **code 1**: at least one required hand link/grip or the retained left-foot support failed a check in the applied, endpoint or current epoch. Cycle 147 was 46/47 and cycle 200 was 4/5. No per-failure trace identifies the limb, epoch or cause (e.g. a sampled release versus physical support loss). Cumulative completions by 1/2/4 decisions were `0/0/1`, also `0/0/1` by 0.1/0.2/0.4 simulated seconds; the lone early completion was the cycle-147 failure. There were 45 rollouts with no completions, 179 nonempty rollouts with all successes, and two nonempty rollouts with a failure. `episode_resets` is not a fixed 64 per rollout: the worker carries episode ages across 16-decision batches and autoresets only at done. The no-completion rollouts (odd cycles 1-85, then 132 and 169) are not failed trials; episodes unfinished when training stops are not in this denominator.

| Window | Rollouts | Completed | Success | Guard fail | Truncated | Rollouts with no completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-50 | 50 | 1,600 | 1,600 | 0 | 0 | 25 |
| 1-113 | 113 | 3,622 | 3,622 | 0 | 0 | 43 |
| 114-226 | 113 | 3,717 | 3,715 | 2 | 0 | 2 |
| 177-226 | 50 | 1,642 | 1,641 | 1 | 0 | 0 |
| 226 only | 1 | 41 | 41 | 0 | 0 | 0 |

Below are **median [5th, 95th percentile] across logged rollout values**, linearly interpolated, not per-episode quantiles. Episode rows use the rollout's mean over completed lanes (25 nonempty early rollouts, 50 late); decision-level rows use all 50. Raw episode distributions and per-coordinate action distributions cannot be recovered from this log. The saturation figure counts individual action coordinates with `abs(a) >= 0.95`, pooled over all 30 coordinates; it is not the right-knee rate or actuator saturation.

| Logged quantity | Early cycles 1-50 | Late cycles 177-226 |
| --- | ---: | ---: |
| Resets per rollout | 32 [0, 64] | 34.5 [4, 61] |
| Reward per decision | 0.04500 [0.01731, 0.07273] | 0.04780 [0.02018, 0.07147] |
| Saturated action coordinates (%) | 0.2116 [0.0666, 0.5037] | 0.1937 [0.1147, 0.4077] |
| Completed return | 1.43991 [1.43922, 1.44102] | 1.44044 [1.43991, 1.44102] |
| Completed decisions | 31.828 [31.428, 31.953] | 31.130 [31.000, 31.320] |
| Completed duration (s) | 3.1184 [3.0981, 3.1289] | 3.0850 [3.0763, 3.0921] |
| Terminal goal error (mm) | 7.534 [7.509, 7.548] | 7.406 [7.374, 7.441] |
| Terminal projection (mm) | 136.129 [136.118, 136.139] | 136.221 [136.194, 136.243] |
| Peak right-foot displacement (mm) | 136.351 [136.342, 136.380] | 136.371 [136.350, 136.392] |
| Peak right-foot speed (mm/s) | 121.649 [121.049, 122.076] | 123.638 [122.987, 124.136] |
| Peak retained-foot slip (mm/s) | 9.161 [9.149, 9.170] | 9.155 [9.148, 9.163] |
| Peak root drift (mm) | 5.292 [5.242, 5.328] | 5.130 [5.068, 5.167] |
| Peak COM drift (mm) | 12.917 [12.879, 12.932] | 13.047 [12.998, 13.067] |
| Peak shoe misalignment (rad) | 0.08950 [0.08825, 0.08982] | 0.09358 [0.09270, 0.09482] |
| Absolute motor work (J) | 14.471 [14.390, 14.546] | 14.621 [14.569, 14.691] |
| Longest qualifying window (s) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |

The late tail is not captured by the 5th percentile: cycle 200's mixed batch mean return was 1.01564 and mean error was 28.218 mm. Early batches alternate between 0 and 64 finishes, later finishes spread across batches; the timing of the +1 terminal bonus strongly affects per-rollout mean reward. Weighting completed-episode means by reset count gives overall return 1.43991, duration 3.0981 s and 31.428 decisions. The modest late reductions in time and error coexist with higher peak speed, work and shoe misalignment, and two observed support failures. They do not show generalization or a gain over BC or the positive controller. The archived constant-drive BC collector took 2.860 s from admitted hover, already faster than these stochastic training averages; that is a witness comparison, not a paired frozen BC policy evaluation.

## Action and realized reward

Sources: [`gpu_learning.py`](../../src/boulder_v1/gpu_learning.py) (`actor_critic`, `policy_action`, `gae`), [`c_foot_motion_env.py`](../../src/boulder_v1/c_foot_motion_env.py) (`_motion_obs`, `_step`), [`c_landing_env.py`](../../src/boulder_v1/c_landing_env.py) (`_pose_controller`, `_guard`, `initial`), [`unified_learning_env.py`](../../src/boulder_v1/unified_learning_env.py) (`_allocate`). Use these historical `CFootMotionEnv` equations, not the parent landing reward or another stance task's reward.

- The policy sees 180 observations (`c_detached_foot_obs_v1`) and emits 30 independent active coordinates (`c_detached_foot_rate_residual_v1`). With saved running observation normalization, the network bounds each latent mean as `mu = 2*tanh(raw_mu/2)`; sampled action is `a = tanh(mu + exp(clip(log_std,-7,0.5))*epsilon)`, with independent standard-normal `epsilon`; mean eval uses `tanh(mu)`. PPO's saved `residual_scale=0.1` is **inactive** here: `mode=scratch` means no baseline is added to the policy action. The environment's `controller=residual` is a separate physical-control choice.
- One action is held for up to 50 physics ticks (`dt=0.002 s`). At each tick, zero-based coordinate 22 (right knee) updates reference progress `p_next = clip(p + a[22]*dt/(0.8*T), 0, 1)`, `T=1.8 s`. The target sole center is `x_start + (3*p_next^2 - 2*p_next^3)*chord`, where `chord` is the tread-frame `[-0.113,-0.055,0.065]` direction normalized to 0.14 m and rotated to world. `a[22]=0.8` commands a 1.8 s ramp, not a 1.8 s completed motion; negative values can reverse progress. This coordinate also supplies its ordinary knee trim.
- `a[0:27]*span_rad` supplies per-hinge angle trims. All six right-leg spans are 0.0006 rad; the other spans are 0.00288-0.00504 rad. The controller uses a damped 6D sole pose solve for the right leg, clips `2*delta` to +/-0.08 rad relative to measured joints, uses the seed pose elsewhere, then adds trims and clamps ROM. `motor_reference` tracks the wanted pose with a 0.5 rad/s rate and 2 rad/s^2 acceleration/braking envelope. With zero press in this task, `tau = ff_seed + 0.025*correction + kp*(q_ref-q) - kd*qdot`, then `ctrl = clip(tau/gear, ctrl_lo, ctrl_hi)`. Action is not direct torque or a pose write.
- `a[27:29]` are left/right grip requests: `< -0.5` releases, `> 0.5` requests acquisition on the respective retained hold, otherwise maintain. `a[29]` is an allocator bias: `abs(a[29]) > 0.25` enables a decision-start solve using measured supports; the nominal foot share is `0.8+0.10*a[29]`. Valid solves return `correction = 0.10*abs(a[29])*clip(ff_alloc-ff_seed,-12,12)`; otherwise it is zero. The correction only changes motor feedforward. `allocation_used` is the episode max of the solve-used indicator, so a reported average is a fraction of completed episodes, not a fraction of torque or physics ticks.

For each executed tick let `e_old` and `e_new` be Euclidean **actual** sole-center error to the fixed final goal before and after stepping. Let `W_tick = dt*sum_i(abs(ctrl_i*gear_i*qdot_old_i))` be the code's absolute motor-work estimate. The qualifying counter `s` increments only when progress has reached 1, error is at most 10 mm, projection is at least 130 mm, shoe alignment is within 3 degrees, peak sole speed across the three epochs is at most 5 mm/s, both ends of the tick are calm, and all guard/integration checks are clean. Otherwise `s` resets to zero. Success occurs at `s >= 251`, corresponding to a 0.500 s span between qualifying samples. The base guard requires both original hand supports and the left-foot support across the three epochs (left-foot admissible load >5 N, loaded-point slip <=10 mm/s), checks range and forbidden contacts, and keeps the right foot clear of source and destination (0.2 mm envelope plus actual contact/manifold checks). A peak alignment above 3 degrees earlier in an episode is therefore compatible with success; the 3-degree goal criterion is not a global penalty or a flight-wide limit.

```text
if guard_reason != 0: r_tick = -0.75                   # replaces the whole tick reward
else: r_tick = 0.4*(e_old - e_new)/0.14                 # signed change to final-goal error
               + 0.2*dt*I(s > 0) + I(success)          # each qualifying tick; one terminal bonus
               - 0.0007*W_tick - 0.015*dt             # work and elapsed time
r_decision = sum of r_tick over executed ticks         # freeze at done, no terminal padding
```

Success and guard failures are intrinsic terminals; the 6 s cap is a truncation if no intrinsic terminal occurred. Invalid/nonfinite operational rollouts are rejected rather than treated as normal PPO samples. Event-log episode returns are undiscounted; PPO uses decision-level GAE with `gamma=0.995`, `lambda=0.975`, both exponentiated by actual decision duration divided by 0.1 s. The goal-error term telescopes over clean undiscounted ticks; it is not an absolute-error reward each tick or a bonus on the commanded progress scalar, and it is not exact discounted potential shaping for this PPO objective.

For the final 41 successful episodes, linearity lets us reconstruct the mean-return components from the logged completed means. The reset error is 0.14 m; the mean final error was 7.388 mm, duration 3.08766 s and work 14.6982 J. The `1.44051` mean return breaks down as **`+1 + 0.37889 + 0.11822 - 0.01029 - 0.04631`** (success, error decrease, qualifying ticks, work, time). The qualifying term is inferred from the residual, not logged independently. A single 251-tick streak earns `0.1004`; `0.11822` implies about 0.591 s of total qualifying ticks, roughly 45 extra ticks on average from earlier interrupted streaks. `longest_task_window_s=0.5` measures a continuous window, not the sum of rewarded ticks. The same reconstruction gives 0.11834 early and 0.11822 late when restricting to all-success rows; this is not evidence that the extra dwell was deliberately sought.

**Implications:** The largest gain is completing the supplied movement and hold; posture tracking and the geometric path are already provided by the controller, and constant progress drive already solves the nominal reset. On a clean episode, reducing final error by 1 mm is worth about 0.00286, versus 0.0015 per extra 100 ms and 0.0007 per joule. Outside the gate, slowing down costs time and retreating immediately loses error-change reward; inside the gate, qualifying ticks earn a net +0.185/s before work, although an unbroken streak ends the episode. Repeated partial streaks can thus accrue dwell reward without extending the longest recorded window. Guard failure removes the +1 success bonus and replaces that tick's shaping with -0.75. Slip, alignment while in flight, root/COM motion, fatigue, allocator usage, action smoothness and saturation are not separate soft reward terms; some are guards or success gates and the rest are telemetry. The early-to-late nominal differences are consistent with small pacing/error changes in a near-ceiling condition, not with a verified learned toe strategy, better efficiency or safety margins. Compare frozen policies on the identical fixture before attributing anything to PPO; keep altered distance/timing as a separate diagnostic, not a diverse-start claim.

## Frozen checkpoint evaluation

The commands below are for a later **GPU-authorized** run, not part of this audit. From the archive-compatible source at `54333aa30427bd928e467fec3a7e402c72ca6b9d`, use the recorded environment (Python 3.12, JAX/JAXlib/CUDA plugin 0.8.2, Optax 0.2.8, `mujoco`/`mujoco-mjx`/`mujoco-warp` 3.14.0, `warp-lang` 1.17.0; see `run.json` for full dependencies). The recipes use the clean historical training checkout as read-only source and put all evaluations and caches under a fresh `/tmp/opencode` root. The optimized evaluator requires an actual GPU; `JAX_PLATFORMS=cpu` is not a simulation fallback.

```bash
PROJECT=/home/yuchan/Desktop/project
SRC="$PROJECT/boulder_prototype-c-training"
RUN="$SRC/outputs/c-toe-bcppo-512000-seed42/20261203T064212Z-3cb3429ed690"
CKPT="$RUN/checkpoint-0000000226"
PY="$PROJECT/boulder_prototype-adaptive-natural/.venv/bin/python"
PIN=580e8eeeb1571bf1ad9e873d72d8085eadaeda956db7f244519c085ae3fe0d4f

cd "$SRC" || exit 1
test "$(git rev-parse HEAD)" = 54333aa30427bd928e467fec3a7e402c72ca6b9d || exit 1
test -z "$(git status --porcelain)" || exit 1
printf '%s  %s\n' "$PIN" "$CKPT/state.npz" | sha256sum -c - || exit 1
test "$(jq -r .state_sha256 "$CKPT/manifest.json")" = "$PIN" || exit 1
export PYTHONPATH="$SRC/src:$SRC" PYTHONDONTWRITEBYTECODE=1
OUT=$(mktemp -d /tmp/opencode/c-nominal-eval.XXXXXX) || exit 1
track() { "$PY" -B scripts/train_track_a.py "$@"; }

# Nominal checkpoint: automatically adds deterministic mean to Gaussian + matched-std random.
track eval --checkpoint "$CKPT" --worlds 24 --mode gaussian --seeds 3101 3102 3103 \
  --random-seed 3101 --random-seed 3102 --random-seed 3103 \
  --save-traces --runtime-s 600 --run-root "$OUT/nominal"

# Same-carrier scripted positive-action witness, not a learned BC-only checkpoint.
track eval --checkpoint "$CKPT" --worlds 24 --mode positive \
  --save-traces --runtime-s 600 --run-root "$OUT/positive"

# Optional diagnostic; same checkpoint and ABI, faster commanded ramp only.
track eval --checkpoint "$CKPT" --worlds 24 --mode gaussian --seeds 3101 3102 3103 \
  --stance-motion-duration 1.2 --save-traces --runtime-s 600 --run-root "$OUT/fast"
```

Compatibility is enforced by the original CLI/worker, not a `--compat` switch: `eval --checkpoint` derives the pin from the bytes, inherits the admitted condition from the manifest, and checks the fresh live policy contract using `frozen_contract`. It then verifies the saved schema, exact JAX/Optax versions, leaf inventory, state hash and BC lineage. The frozen contract permits world count and detached-motion distance/duration changes, not a shoe, motion profile, controller, task or observation/action change. The carrier is nominal/high-step only; do not pass `--preset` with `--checkpoint`, use a diverse/held-out bank, or try to load the archive as stock, hand, landing or `diverse_foot` just because some widths match. Exact resume is stricter and is not evaluation. Nominal CLI parsing, disk pin and the contract comparison for a synthetic duration/world-count override were checked offline; no live restore, admission or evaluation was performed in this audit. On a future run, verify `result.json` has `complete: true`, the expected `initial_checkpoint.state_sha256` and zero training/optimizer counts; inspect `evaluation.json` profile `complete`, `stats_adaptation: false`, `optimizer_updates: 0`, failures, per-world rows and traces. Do not infer success from the wrapper receipt alone.
