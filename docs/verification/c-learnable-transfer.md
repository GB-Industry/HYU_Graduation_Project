# C learnable contact transfer

Base `168cb08`; historical checkpoints and output trees are read-only. See the [matched regression report](c-transfer-regressions.md) for exact original solved contact rows, intervention chronology, intermediate checkpoints, case/seed controls and replay commands. The 3,670,016 historical decisions are not new work. The present assignment used **1,024 new PPO decisions**, a single operational smoke, and no BC fitting.

## Readiness

| Component | Evidence | Limit |
| --- | --- | --- |
| `land_near` | Motor-settled Toe-v1 high-step starts with 3.8-5.8 mm commanded clearance, 2/2 train feedback and 8/8 matched development feedback; actual functional loading, 0.50 s dwell; positive/hold differentiates contact. GPU PPO smoke and frozen restore. | Already detached; one fixture and moving limb. |
| `land_approach` | Approximately 10 mm detached starts, 8/8 matched development feedback; actual functional load and dwell. | Already detached; no PPO update run on this family. |
| `land_move` | Both train and both development feedback cases physically moved the RF 45-55 mm, then loaded the destination to about 86 N for .50 s. | Limited hold reserve; both development cases failed the additional .50 s continuation attempt after .13-.15 s. No full-transfer or policy claim. Not in the auto queue. |
| Loaded continuation | Both near development endpoints continued for another .50 s without resetting coordinates, motor reference, anchors, fatigue or time; ending loads 82.75/82.71 N. | Holding the same four contacts, not a second transfer or a planner. |
| `support_shift` | Four-contact Toe-v1 independent Warp worlds on easy slab; moved COM 49-62 mm. Development case 1033 passed 2/2 with donor drop 47-48 N and receiver gain 46 N; 1032 did not maintain its force/dwell goal. | Real redistribution, not departure; 24/24 positives across both support families/layouts/banks were Native, not Warp. |
| `unload` | Easy-slab development feedback reduced RF load by 72-101 N, with 28-40 mm directed COM movement and retained-leg motion under bounded motors. | 0/4 complete on these Warp lanes (.14-.196 s longest successful window). Peak/terminal load change is not .50 s dwell or release readiness. |
| `hand_support` | 16/16 Warp matched development lanes completed detached hand targets with neutral, waypoint and bounded support commands. Example: case 203 pelvis x increased from 25.2 to 29.0 mm with right command; yaw peak increased .071 to .081 rad with yaw command. | Local corrections, not large-amplitude support authority: earlier stronger blend failed retained slip. No hand capture/release or learned generalization. |
| Loaded-source RF transfer | Easy slab four real contacts, scratch next-hold route and constrained three-support motor prior; 115.1 N best clean three-epoch peak RF load vs 59.27 N release gate. The previous alternative prior got to 61.13 N before retained LF slip. | New attempt stopped at 2.904 s on loaded-point slip; no lift or departure. Static allocation is a candidate, not dynamic feasibility or a directional grip certificate. |
| Loaded-source hand transfer | Compact Toe-v1 Native both sides acquired real sources, with 131.6 N RH / 129.5 N LH baseline demand. | Destination scratch IK stalled; the three-support allocation rejected canonical RF support overlap at the live pose. No release command or capture, not a proof a three-support equilibrium cannot exist. |

Final bank recipes are separate and evaluation-only. No new final-bank scores are claimed. Layout geometry is genuinely different between high-step, easy slab, slab hand and compact; each owner batches a single compiled model. Historical mixed/adaptive goal sampling and physical `grip_90` remain available unchanged. New loading and support policies use fixed family with multiple cases and fresh independent reset keys; there is no combined cross-ABI adaptive transfer/support curriculum. Sequence these tasks as separate experiments rather than transfer incompatible policies or put a blocked phase into automatic training.

## Physical Contract

`CTransferEnv` reuses the calibrated 27-hinge Toe-v1 plant and directional owner, its actuator brake and range limits, actual tread normal/slip and both hand anchors. Named starts are motor-prepared above the tread, checked clear in the original solves, calmed and stored as integration/contact state with references. Runtime batched reset reconstructs the solves after lane-selective `qpos`, `qvel`, contact/anchor, fatigue and clock selection. At experimental entry, no new RF contact is present.

The 182-element landing observation extends the original pose/velocity, tracking, force, grip and clocks with tread-relative target error, path progress, destination normal load and bevel-aware forefoot bands. The 31 commands are 27 bounded reference trims, two grip intents, post-touch press bias, and independent rate. Zero advances the default reference; rate `-1` holds the current height, not the physical clock. No moving-leg manifold is allowed during the free swing, and descent waits for measured registration. Landing success requires real destination support, measured normal load **at least 12% BW (82.4 N)**, centre error at most 3 mm, full-frame misalignment at most 2 degrees, and .50 s uninterrupted calm dwell; first-touch normal/tangential speed, loaded-point slip at **10 mm/s**, source clearance, ROM and outside-contact guards still apply. No touch bonus alone can mark success.

An initial local-leg press stopped near 30 N on retained LF slip. A root-balanced projection improved load to ~74 N but tripped the destination tread guard. The passing mode asks the destination reaction estimate to point along the tread normal, with compensating reactions on the retained supports to cancel the estimated free-root wrench. Only bounded *hinge torques* are applied. The actual contact owner determines loads. The initial longer move time was a different physical failure: after about 20 ms of functional load, `resting_wall_geom` / `left_toe_shoe_geom` carried 32-33 N. Shorter swing plus measured registration reached the required dwell; extended hold still failed. This is evidence of a small dynamic margin, not permission to change friction or guards.

The reverse-loading clean reward per tick is `.20 * new_gap_reduction / .012 + .30 * new_best_functional_load_fraction + .20 * new_best_dwell_seconds + completion - .0007 * |work_J| - .02 * dt`; comparison to load uses the least measured normal over all three epochs and is capped at 1, and dwell credit is capped at .50 s. A physical failure pays `-.8` instead on that interval. Approach credit is a fixed metres scale, so the longer movement bank can earn more than `.20`. Separate metrics track first touch, peak/terminal load and terminal vs best dwell. Support tasks pay `.45 * new_best_quality + .20 * new_best_dwell_seconds + completion - .0007 * |work_J| - .02 * dt`, with the same guard penalty. Quality is the least required measured force and COM progress fraction; for redistribution both donor drop and receiver gain must pass. Partial unload never authorizes release. The coupled hand controller applies a bounded virtual-root hinge solve with the measured retained feet and hand as objectives; it is 40 actions under a new contract, not a reinterpretation of the learned hand policy.

## Learning and GPU

The learner now accepts opt-in, disjoint groups of zero-based active indices for **initial** diagonal latent std. Unlisted dimensions inherit scalar std. Absolute masks across command groups were not added; all exposed dimensions retain the standard `tanh` transform, log probability, entropy and KL. Old checkpoint settings and hashes are preserved. Proposal diagnostics record finite KL mean/max/count over all attempts and separately count KL and nonfinite rejects. The `.02` gate and rollback are unchanged. Compare a smaller fresh learning rate and targeted initial exploration under the same budget; do not raise KL tolerance to reach an acceptance quota.

One `32 x 32` production near rollout used 50,139 active 2 ms intervals, ending and resetting 32 episodes with 32 successes and no physical faults. There were 4 finite PPO proposals, 1 accepted, 3 KL rejects (mean .02317, max .02896). Frozen development restore at 8 worlds: mean 8/8, Gaussian 23/24, matched-std random 23/24, the same counts as the initial queue control. **No demonstrated learning gain.** Checkpoint SHA-256 `9bb9b1d8d9ad2ae11ec08b00c3c8c416c42588ebe3469d9a6f376b4c23c9b736`. The queue's end-to-end readiness/skip behavior ran on real Warp without optimizer updates; training completion, partial restart, corruption and signal-handling paths were exercised with test artifacts. No user-budget training queue ran.

GTX 1660, matched 8,192-transition batches, no updates, same normalized starting inputs, three timed repeats after warmup:

| Profile | Decisions/s | Active intervals/s | Sampled GPU memory | Resets in measured repeats |
| --- | ---: | ---: | ---: | ---: |
| 256 x 32 | 758 | 37,216 | 1,660 MiB | 732 |
| 512 x 16 | 918 | 45,918 | 1,746 MiB | 0 |

The longer horizon spans 3.2 s versus 1.6 s and includes real landing endings. Devices samples include desktop; RSS about 2.0 GiB and CPU use about one core. This is not a matched workload in active resets and not a learning efficiency or PPO throughput comparison. Start with 256 worlds; evaluate the 32-step credit window and the 512 x 16 control separately. No need to run 1,024 worlds for this comparison.

## Operator Commands

See the [one-command queue](../c-transfer-queue.md) for the complete persistent queue, exact checkpoint and case checks, graceful stop, and restart rules. Run this setup in the transfer worktree:

```bash
PY=../boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export BOULDER_LOCAL_CACHE_ROOT="$PWD/outputs/c-transfer-cache"
Q=outputs/transfer-user
"$PY" -B scripts/run_c_transfer_queue.py --queue-root "$Q" --worlds 256 --horizon 32 --include-land-approach --readiness-only
"$PY" -B scripts/run_c_transfer_queue.py --queue-root "$Q" --worlds 256 --horizon 32 --include-land-approach --budget 100k
# Same root and options for restart. Explicitly select 500k, 1M, then conditional 5M after passing each gate.
# Stop a running queue: touch "$Q/STOP"; remove the sentinel before restarting.
"$HOME/.venvs/tensorboard/bin/tensorboard" --logdir "$Q"
```

For a separate exploration ablation or later staged task, use a distinct run root. Do not start it concurrently with the queue:

```bash
track() { "$PY" -B scripts/train_track_a.py "$@"; }
P=unified_c_transfer_v1
track eval --preset "$P" --initial-policy --stance-goal-family land_move --stance-eval-bank development \
  --worlds 8 --mode positive --save-traces --run-root outputs/c-move-readiness
track start --preset "$P" --stance-goal-family land_near --worlds 256 --horizon 32 --seed 42 \
  --stance-ppo-lr .00002 --stance-initial-std .06 \
  --stance-initial-std-groups '[[[27,28],0.02],[[29,30],0.12]]' --transitions 100000 \
  --runtime-s 1500 --run-root outputs/c-near-grouped --tmux --session-name c-near-grouped
track status --run-root outputs/c-near-grouped
track stop --run-root outputs/c-near-grouped --timeout-s 120
# CKPT is the exact committed checkpoint. Resume preserves batch/condition/config and starts fresh physics.
track start --preset "$P" --resume "$CKPT" --transitions "$ADDITIONAL_DECISIONS" --runtime-s "$LIMIT_S" \
  --run-root outputs/c-near-resume
track eval --checkpoint "$CKPT" --stance-eval-bank development --worlds 24 --mode gaussian \
  --seeds 3101 3102 3103 --random-seed 3101 --save-traces --run-root outputs/c-near-frozen
```

For optional BC-only use the same preset/condition/world/horizon/seed and replace the transitions flags with `--stance-bc-steps 24 --stance-bc-only` on a fresh run root; use the resulting checkpoint 0 for frozen comparison or exact resume. This fits a constant neutral controller witness, not a recovered motor policy. For four-contact readiness select `--preset unified_c_support_v1 --unified-layout easy_slab --stance-goal-family support_shift` (or `unload`); for the experimental hand support use `--unified-layout slab_hand --stance-goal-family hand_support`. Do not use failed unload lanes as BC positives. Use same seeds and frozen split; reserve final for after selection. Raw matched random after restoration uses the restored latent std; fix or log that scale when attributing gains.

Artifacts: `outputs/c-transfer-verification/` contains the regression receipts, `normal-press`, `approach-dev`, `move-dev-continuation`, `near-dev-continuation`, `slab-shift.json`, `slab-unload.json`, `coupled-hand-bounded`, `support-native-release.json`, `hand-release-toe*.json`, `queue-readiness`, `landing-smoke`, `landing-frozen`, `transfer-256x32.json`, and `transfer-512x16.json`. Videos are recorded-state 25 fps 1x clips including archived rise and hand comparisons, archived mixed/adaptive shift/rise/heel, measured support shift, and reverse-loading success and failure. Decoded representative destination-load frames were inspected. No source separation or full-transfer video is claimed. Re-render with `scripts/render_unified_learning.py --source "$EXAMPLE" --mp4 --fps 25 --speed 1 --output "$VIDEO"`; see [CPU renderer setup](unified-mp4.md).

Verification: focused integration/queue/support/renderer suite 75 passed, 1 skipped; learner/optimized rollout suite 46 passed, 3 skipped on CPU. Physics results above are from real MuJoCo or Warp as stated. The current blocker for a complete transfer is safe redistribution into unloading/separation, not basic destination functional loading. Stop at that guard rather than weakening it.
