# Local Research Mode

`research_local_v1` is an independent 172800-active-second authorization and
account, not a modification of strict supervision or a reopening of any STOP.
The canonical entry point is `scripts/research_campaign.py`; authority is
`configs/macro2_research_mode_authorization_v1.json`, and evidence is under
`outputs/macro2-research-mode-v1`.

## Policy

- One scheduled expensive worker at a time guarantees one GPU training worker.
  Its ordinary compiler, runtime and rendering descendants have no fixed count
  limit and no exact-command or compiler-argument allowlist.
- Ownership follows verified PID lifetimes, ancestry, isolated process groups
  and job tokens. Executable paths, arguments, CPU/RSS and optional per-PID GPU
  attribution are recorded. New identifiable trusted commands and child spikes
  are diagnostics. This trusted-local policy is not a hostile-code sandbox.
- Aggregate limits remain 8 GiB process-tree RSS and 8 GiB available-memory
  reserve, 5 GiB total-device VRAM and 1 GiB free, and 83 C. Actual unsafe resource
  or hardware conditions terminate execution. Cgroups can impose stricter limits.
- Mandatory resource sampling has a bounded 12-second recovery window. Transient
  errors are warnings; sustained loss of reliable supervision is a hard stop.
  Optional syscall tracing, metadata gaps and diagnostic-log rotation do not
  independently stop otherwise reliably supervised execution.
- Compiler/startup failures, transient worker crashes, checkpoint rollover and
  recoverable evaluation/serialization errors fail the affected job, not the
  account. After verified cleanup, a corrected attempt may run. Three unchanged
  failed config/source attempts require a causal fix before another retry.
- Confirmed artifact/accounting corruption, unsafe resources, unauthorized
  independent compute and unrecoverable containment/supervision failures remain
  permanent hard stops. Historical strict STOPs are never reclassified.

## Accounting And Evidence

Task quota V1 arithmetic and the authenticated source/result/checkpoint artifact
schemas are retained. Research failure classification is separate from those
immutable counters. Active runtime includes startup, compilation, physics,
learning, evaluation, rendering, diagnostics and cleanup, but excludes idle time.
Interrupted work without final counters is reported unknown with reservation
bounds, not converted to zero. Cleanup uncertainty is conservatively charged.

Source capture is frozen per job. Revisions between safely closed jobs create a
new epoch; in-job source drift safely fails the job. Same-account successful
producers must pass the existing sealed-artifact checks. Runtime caches are
diagnostic data, not substitutes for scientific input seals. All historical
files are byte-preserved and verified at activation and final audit; unchanged
file-identity stamps may cache intermediate preservation checks.

## Hardware Readiness

CPU tests are not sufficient. `runtime_probe` performs the real H8/636 MJX-Warp
source preparation, current-state inference, H64 teacher-free rollout and four
optimizer attempts, writes a numeric checkpoint, and restores it in a fresh
probe worker. Its result is explicitly not task-policy qualification and cannot
silently initialize ordinary training through the strict checkpoint API.

After runtime verification, current-source Native/GPU qualification still gates
ordinary PPO. A bounded actual training/evaluation pair produces the existing
zero/positive/PPO comparison artifact contract for actual three-view rendering
and decoded-pixel inspection. Subsequent work prioritizes destination-driven
hand/foot feasibility and learning, rather than extended rest-only optimization.

The implementation reuses pure configuration/quota functions, archive helpers
and the metered Native integration fence. It does not subclass any historical
Supervisor or reuse the strict process-admission, lifecycle or failure policy.
