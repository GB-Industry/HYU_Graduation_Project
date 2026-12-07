# C transfer development queue

Run from `/home/yuchan/Desktop/project/boulder_prototype-c-transfer` with the installed Track A GPU environment:

```bash
PY=../boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export BOULDER_LOCAL_CACHE_ROOT="$PWD/outputs/c-transfer-cache"
"$PY" -B scripts/run_c_transfer_queue.py --queue-root outputs/c-transfer-queue --budget 100k
```

The default is the bounded `land_near` pilot on `asymmetric_high_step`. Add
`--include-land-approach` **on the first invocation** to run a separate, gated
pilot after `land_near`. The queue does not schedule unload, support shift,
end-to-end transfer, BC, or the final/test bank. A landing from an admitted
state is not evidence of source release or full transfer.
Use `--readiness-only` to run and seal the zero-update stages without training.
Omit it on the next invocation with the same root and options to start training.

**Sequence.** For each family, run positive controller feedback on development
first. Training is blocked if any named development case is unrepresented or
has no successful feedback lane. Then record the seeded initial policy's
development mean, Gaussian and matched-std random controls, train scratch PPO
on the train bank, and run the same frozen development profiles from the
pinned checkpoint. The queue validates the development case table, ordered
reset lanes, reset seed, sampled profile seeds, and worker completion and
frozen counters. Case recipes and lane order must match exactly; restored
physical clear gaps may differ by at most 5 micrometres across Warp solves.
The random scale matches the evaluated policy at each
endpoint; it does not have to be unchanged after training.

**Budgets.** Targets are cumulative per family and rounded down to whole
rollouts (`--worlds` times `--horizon`). With the default 256 x 16, `100k`
means exactly **98,304 committed decisions**, not 100,000. For `500k`, `1M` and
`5M`, rerun the command at the same root with `--budget <tier>`, in that order,
only after inspecting the preceding tier. The queue never escalates by itself.
Promotion requires the previous tier to be fully committed and evaluated. The
ordinary gate requires trained mean successes above initial mean, and summed
trained Gaussian successes above both initial Gaussian and matched random. At
an already perfect deterministic baseline, both deterministic policies must
stay perfect and sampled success must not regress overall or on any case. The
trained deterministic policy must improve work or time by at least 5% on
every case, with no more than 1% regression in the other metric. These are
scheduling gates, not statistical or holdout claims. Promotion resumes the
preceding checkpoint, rather than starting over.

**Stop/restart.** Ctrl-C or `kill -TERM <queue-pid>` requests a graceful stop.
For a detached queue, `touch outputs/c-transfer-queue/STOP` does the same;
remove `STOP` before restarting. The queue waits until the worker is ready to
receive `SIGUSR1`, lets the foreground Runner finish, and does not launch the
next job. Runner's own timeout and safety guards still apply. Restart with the
same root, tier, and scientific options. `--runtime-s` is a per-job wall limit
and may be changed on restart. Valid completed stages are not repeated. A
partial training run is reported as `partial_budget_resume_needed` and gets no
scheduled frozen evaluation until the rounded target is committed. Recovery
uses manifest-backed checkpoints, including a newer commit not yet referenced
by `latest.json`; collected or discarded interactions do not count as commits.
Exact resume restores the learner but starts fresh admitted physics episodes.

**Records.** `queue.jsonl` is the persistent operator log. Under each family and
tier, `plan.json` and `budget.json` distinguish requested, rounded, committed,
and remaining decisions. `completed.json` pins the evaluations and records the
promotion comparison. Numbered attempts preserve argv, CLI logs, and the
Runner's own worker logs, run config, results, and checkpoints. Do not edit or
delete lock files or artifacts, move the queue root, or launch manual Track A
jobs into attempt directories. Corrupt or inconsistent pinned artifacts stop
the queue rather than silently repeating work.

Exit statuses: `0` selected tier completed; `130` stop requested; `1` blocked,
invalid, failed, or incomplete (inspect `queue.jsonl` and the attempt logs).
