# C connected queue protocol

Use a checkout of branch `feat/c-core-contracts`. See the
[remediation report](verification/c-core-contracts.md) and the
[team handoff reference](c-core-handoff.md) for physical results, interfaces,
and limits. This protocol does not schedule a series of pilots or declare an
improvement. No queue training was launched by the remediation.

| Route | Exact committed decisions | Current status |
| --- | ---: | --- |
| `replicate` | 32,768 per seed (4 x 256 x 32) | Seeds 43 and 44 passed static archive preflight. Optional, operator-run historical whole-pipeline replication (requires separate `c-release` archive). |
| `improved-release` | 98,304 | Parked: no reviewed corrected receipt for both banks. |
| `connected-pilot` | 32,768 | Parked: unchanged controller does not meet canonical registration; no corrected receipt. |
| `mixed-connected` | 524,288 | Unconditionally blocked, including static preflight and sealing. |

## Operator setup

Provision a local CPython 3.12 CUDA environment from this checkout using
`bash deploy/setup_dev_env.sh cuda12` (see [c-core-handoff.md](c-core-handoff.md)
for CUDA 13 and CPU-only limits). The measured reference runtime used Python
3.12.13, MuJoCo/MJX/MuJoCo-Warp 3.14.0, Warp 1.17.0, JAX 0.8.2, and Optax 0.2.8
on a GTX 1660. Keep any separately distributed `c-release` archive read-only.
Use new output roots, a short scratch directory (defaults to `/tmp`, overridable
via `BOULDER_SCRATCH_DIR`), and an idle selected GPU. Do not run jobs
concurrently on the same GPU.

```bash
PY="${PY:-.venv/bin/python}"
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
Q=outputs/c-core-operator
# Pass --archive-dir /path/to/c-release-archive (or export BOULDER_C_RELEASE_ARCHIVE)
# when running --route replicate without an adjacent c-release checkout.
"$PY" -B scripts/run_c_connected_queue.py --queue-root "$Q" --seed 43 --archive-dir "$C_RELEASE_ARCHIVE"
"$PY" -B scripts/run_c_connected_queue.py --queue-root "$Q" --seed 44 --archive-dir "$C_RELEASE_ARCHIVE"
```

Without `--run` or `--readiness-only`, the command checks routing, archive or
evidence, and the CLI config without creating outputs or launching jobs.
`--readiness-only` runs feedback and frozen baseline with no PPO. Any training
invocation must select one route and seed explicitly. For optional historical
replication, first run zero-update readiness, then authorize each seed separately
if still desirable:

```bash
# Operator-only; do not launch as part of the remediation.
"$PY" -B scripts/run_c_connected_queue.py --route replicate --queue-root "$Q" --seed 43 --readiness-only
"$PY" -B scripts/run_c_connected_queue.py --route replicate --queue-root "$Q" --seed 43 --run
# After completion and with the GPU idle, repeat for the preselected seed 44.
```

Report all preselected seeds, including blocked or incomplete runs. The archive
is the seed-42 loaded pilot (32,768 actual decisions despite the `100k` folder).
Its state is pinned at `00855ebb1bcb0624cf9a02e4f690dee0ecfa2cd6d44a64b4fa49a7c090125945`
and manifest at `642cb57f5dcdc31c82a15e68b61418b0d921834484c0fea0ab7acb31eac308c3`.
New runs are scratch on the historical release carrier, **not** a warm start.
Seed changes initialization and reset RNG together. Keep ordered cohorts and
Gaussian evaluation seeds 3101-3103. Report matched per-case mean, Gaussian,
and matched-scale random outcomes, with measured failures and time/work where
applicable. Original mean 12/24 -> 12/24, Gaussian 12/72 -> 19/72 and endpoint
random 12/72 are descriptive development values. Do not attribute differences
to PPO alone or treat repeated lanes as independent cases. Do not access the
final bank for these experiments.

## Corrected gates

Conditional routes require the core preset `unified_c_core_connected_v1`, layout
`c_connected_high_step`, task `core_connected`, fixed distribution, and exact
family `improved_release` or `connected` respectively. `frozen_identity_v1` does
not fit or update observation statistics and is a different experiment from the
historical replication. There is no supported v1-to-core warm start or core BC.

The schema-2 sealer requires production, zero-update Warp reports for train and
development and a reviewed handoff linking the exact route, cap, measurement
schema, and both report SHA-256 digests. All links are relative to a single
readiness directory; the receipt is published exclusively. The queue reopens
and rehashes the inputs, reconstructs the receipt, compares the transitive
source/runtime versions and model, acceptance, normalization and ABI, then
rechecks current individual live feedback lanes before starting training.
Each physical case requires a complete feedback and a matched nondeparting hold
witness. Source departure and (only for Connected) destination dwell are checked
from physical columns, not inferred from reward or success counts. See
`scripts/seal_c_connected_readiness.py` for the producer/report schema and
`scripts/c_connected_evidence.py` for the required physical columns.

Worktree fingerprints include `src/`, `scripts/`, `configs/` and root dependency
manifests; runtime fingerprints record Python and relevant package versions, not
the driver or binary bytes. Hashes establish byte consistency, not that a claim
in a report is true. Keep reviewed raw traces and logs with the reports. Old
schema-1 receipts, scratch probes, and the changed-aim diagnostic handoff are
**not accepted inputs**. Do not relabel the existing outputs or bypass the queue
with a direct training invocation. There is no auto-promotion and no complete
qualifying evidence for either conditional route today.

For a direct core checkpoint evaluation or resume, supply independent
`--checkpoint-manifest-sha256` and `--checkpoint-state-sha256` pins together.
The worker requires both pins for core restores. The separate `policy_sha256`
does not bind the critic, Adam state, or counters and is not a replacement for
either checkpoint pin. Direct `eval` does not grant training readiness.

## Stop and resume

Ctrl-C, SIGTERM or a `STOP` file at `$Q/<route>/seed-<seed>/STOP` asks for a
graceful stop. Remove `STOP` and rerun the identical command (only `--runtime-s`
may vary) against the same source, runtime and evidence. Inspect `queue.jsonl`,
numbered attempts, `budget.json` and `completed.json`. Only sealed committed
decisions count; remaining work resumes from the pinned checkpoint with fresh
admitted physics, not the abandoned simulator batch. Partial work does not
publish a scheduled frozen endpoint. Exit `0` means requested mode completed,
`1` means blocked/failed/incomplete and `130` means stopped.
