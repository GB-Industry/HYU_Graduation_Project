# Macro 1: Autonomous Functional Climbing Development

## Authority And Budget

The new user instruction authorizes one macro-level local budget, not a fresh
allowance for each controller or campaign. It begins only after the previous four
native ledgers are sealed and their workers have exited. Their complete
inventories/seals were checked before initialization.

Persistent authority and ledger:
`outputs/macro1-autonomous-local-v1/authorization.md` and `ledger.json`.
The first authorization observation is `2026-10-29T06:31:30.322850551Z`.

`scripts/macro1_local_validation.py` enforces at most **20 fresh native dispatches,
86400 expensive worker-seconds, two workers, 4 GiB whole-tree RSS and 5400 s per
physical job**. An additional conservative 24-hour outer wall bound starts at the
first observation. It never extends the cumulative allowance or resets on a
commit, controller revision, new internal campaign or process restart.

An enclosing validation window charges overhead once and each overlapping worker
slot. Local episode charges are not added again. Registered nonphysical checks
reserve two time slots conservatively. Preflight, source construction, native
execution, diagnostics, rendering, audits and publication are all supervised.
The process-tree sampler and independent watchdog retain sticky resource failures.
Sampling is not a kernel cgroup memory guarantee; observed peaks and enforcement
scope remain explicit.

Native allowances are reserved globally before the maintained campaign runner can
write a local dispatch. Complete, failed, interrupted and uncertain dispatches are
spent. Conditional unused reservations are released only with a verified child
seal. If publication is uncertain, the whole outstanding reservation is charged
conservatively. Equivalent same-controller physical/protocol identities cannot be
retried by renaming jobs or directories. No training, paid GPU, migration, push or
merge permission exists.

Ledger snapshots, authorization hashes, worker lifecycle timestamps and immutable
validation receipts persist across invocations. Unreconciled activity blocks new
work. Recovery requires absent recorded workers and never creates a new clock;
unpersisted time remains chargeable. Each child campaign is independently frozen,
approved under the macro grant, audited and sealed. Changed controller sources
cannot borrow an earlier controller's physical qualifications.

## Initial Evaluation

The first informative physical evaluation selects **only LF** from the frozen
DynamicsSpec program. It tests actual whole-source stability and the complete
unload/separate/land/load/readiness lifecycle before spending a mirrored RF case
or any connected sequence. The underlying controller source remains the committed
`87ba30e` implementation until native evidence justifies a revision.

The existing non-authorizing proposal and all prior reports remain historical.
New internal campaign directories live beneath this single macro root. Root
approval receipts are derived from the actual broad user grant, bound to each
exact source/configuration, and do not refund or extend the macro budget.

This is still **one Macro 1 milestone**. Source feasibility, nominal geometry and
regression counts are not functional completion. Native outcomes, architectural
decisions, resource costs and demonstration artifacts will be recorded as they
are produced. The target remains an actual continuous hand/foot climb with stable
goal readiness and measured body progression.
