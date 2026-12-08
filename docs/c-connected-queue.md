# C connected queue protocol

Run from the `boulder_prototype-c-connected` checkout with the Track A Python
environment. With neither `--run` nor `--readiness-only`, the command checks the
inputs and constructs the Track A config without creating outputs or launching jobs.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-connected
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
Q=outputs/c-connected-user
"$PY" -B scripts/run_c_connected_queue.py --queue-root "$Q" --seed 43
"$PY" -B scripts/run_c_connected_queue.py --queue-root "$Q" --seed 43 --readiness-only
# Operator opt-in: run the 43 replication, then the independent seed 44 replication.
"$PY" -B scripts/run_c_connected_queue.py --queue-root "$Q" --seed 43 --run
"$PY" -B scripts/run_c_connected_queue.py --queue-root "$Q" --seed 44 --run
```

**Replication.** Choose at least two new training seeds before inspecting new
outcomes; report all chosen seeds, including blocked or incomplete runs. Each
invocation selects one seed and uses a separate directory. The archive is the
sibling `boulder_prototype-c-release` checkout's completed loaded pilot (seed 42).
The queue checks its digests, reads its Native/Warp evidence, and never launches
into it or restores its weights. A new seed changes learner initialization and
the reset RNG together; sampled evaluation seeds stay `3101 3102 3103`. The
train and development cohorts, release ABI and scratch PPO settings are matched
to the archive. Ordered lanes follow the archived seed-parity recipe.

First run zero-update positive feedback over both banks (at least one successful
case per bank for this unresolved loaded-release pilot), then the 24-lane seeded
development baseline: mean, Gaussian and matched-scale random. `--run` then
adds scratch PPO at exactly **32,768 committed decisions** (4 x 256 x 32), and
frozen development evaluation from the exact endpoint. `--readiness-only`
stops before PPO. Report per-seed and per-case changes and guard failures, with
the trained Gaussian compared against both initial Gaussian and trained-policy
matched random. The archive was 12/24 mean both before and after, 12/72 to 19/72
Gaussian, and 12/72 matched random at the endpoint. A repeated direction is a
development signal, not independent evidence per lane, an improvement claim,
or evidence on a final bank. This protocol does not use the final bank.

**Conditional routes.** Select `--route improved-release` (**98,304**),
`--route connected-pilot` (**32,768**), or `--route mixed-connected` (**524,288**)
explicitly, with a seed and `--run` to train. Each is a separate scratch pilot,
not a continuation or a scheduled promotion. Replication counts alone cannot
open these routes. They require
`unified_c_connected_v1` on `c_connected_high_step` registered in Track A,
plus valid `<route>-readiness.json` in `--readiness-dir` (default
`outputs/c-connected-readiness`). Measured receipts for the first two routes
are present in this worktree. Mixed-connected remains blocked: two source
loads for one moving limb/target do not satisfy the distinct-goal criterion.
Require a replicated development benefit and newly qualified goal diversity
before considering that budget. Do not run pilots concurrently on the same GPU.

```bash
# Optional no-update preflight, verified on Warp; 310 s is a per-job limit.
"$PY" -B scripts/run_c_connected_queue.py --route connected-pilot --seed 43 --queue-root "$Q" --readiness-only --runtime-s 310
# User-operated sequence: retry with the same command to recover a partial queue.
for job in replicate:43 replicate:44 improved-release:43 connected-pilot:43; do
  "$PY" -B scripts/run_c_connected_queue.py --route "${job%:*}" --seed "${job#*:}" --queue-root "$Q" --run || break
done
```

**Receipt v1.** Produce the receipt from audited, zero-update Warp episodes;
retain the underlying logs/traces for review. The runner validates the receipt
as data, not as an independent attestation that the traces were collected.

- Header: `schema: 1`, exact `route`, `backend: "warp"`, `training_interactions: 0`,
  `optimizer_updates: 0`, and `implementation`, a map from repo-relative paths
  to the current SHA-256 of the CLI, worker, connected carrier and fixture.
- `carrier`: `preset`, `layout`, `task`, `family`, `distribution` (`fixed` for
  improved-release; `fixed` or `mixed` for mixed-connected), `model_sha256`,
  `observation` (`id`, `size`), and `action` (`id`, `size`, `active`). The live
  worker must match the model and ABI before PPO.
- `banks.train` and `banks.development`: each has the ordered live curriculum
  `cases` (2-24 admitted cases, disjoint IDs across banks) and `positive`/`hold`
  arrays in that same order. Mixed cases must include at least two distinct
  `moving_limb`/`goal_id` pairs per bank. Live positive feedback must pass
  every case without guard failures before either larger pilot can train.
- Episode rows: `case_id`, `complete`, `guard_failures`, `phase_resets`,
  `success`, `source_separated`, `full_reference_n`, `initial_source_n`,
  `source_normal_n`, `source_manifolds`. Both witnesses start comparably loaded
  (at least 80% of reference), with no guard faults or phase resets. Positive
  rows require `source_gap_m` > 0.2 mm and `separated_dwell_s` >= 0.20 s with
  no source normal force or manifold; hold rows must retain source support.
  Connected positives additionally require `destination_normal_n` >= 82.404 N
  and `destination_dwell_s` >= 1.0 s in the same episode, both zero for holds.
  These are measured feedback requirements, not a learned-transfer claim.

**Stop and recover.** Ctrl-C, SIGTERM, or a `STOP` file inside
`$Q/<route>/seed-<seed>` requests a graceful stop. Remove `STOP` and rerun the
same command to recover; only `--runtime-s` may vary. Check `queue.jsonl`,
numbered Track A attempts, `budget.json` and `completed.json`. A partial run
never produces the scheduled frozen endpoint. It resumes from the pinned
learner state with fresh admitted episodes, not bit-exact physics playback;
only committed decisions count toward the target. Exit `0` means the requested
mode completed, `1` means blocked/failed/incomplete, and `130` means stopped.

```bash
# Use the path for the currently running route and seed.
touch "$Q/connected-pilot/seed-43/STOP"
"$HOME/.venvs/tensorboard/bin/tensorboard" --logdir "$Q"
jq '{budget,development_comparison}' "$Q/connected-pilot/seed-43/completed.json"
```
