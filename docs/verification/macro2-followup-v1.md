# Macro 2 Approved Whole-Route Follow-Up

The user approved `macro2-whole-route-followup-v1` by replying `\u3131\u3131`
to the approval question naming proposal SHA256
`0ea10120b76175b76b2dbb757a0b403f7efc21eb88e0ed9df82b756d50b736af`.
The receipt is `configs/macro2_followup_authorization_v1.json`, starting at
`75eda8ec9701b92a092544b6c97085121d07ecdc`. This is a new explicit grant,
not a reset of either old account. The old 12-start account remains closed.

## Enforcement

`scripts/followup_budget.py` extends the existing process/watchdog accounting
through a dispatch hook; its old defaults and twelve-start denial stay intact.
The separate canonical account is `outputs/macro2-followup-v1/ledger.sqlite3`.
Limits are conjunctive: 128 jobs, twelve training jobs, 160 native reservations
(32 diagnostic, 80 training, 48 independent evaluation), three million attempted
native intervals, 300,000 policy decisions, 100,000 actual optimizer calls,
24 active process-hours, 48 conservatively bounded core-hours and 10 GiB new
artifacts. There are at most two application workers, one learner and two
environments. Independent evaluation retains 48 starts, 1.6 million native
intervals and eleven active hours against discretionary use.

Each job's launcher, worker and watchdog inherit two disjoint affinity CPUs;
BLAS/Torch compute threads are one. CPU accounting is the conservative upper
bound `2 * verified job runtime`, NOT measured utilization. Known jobs charge
verified process start through cleanup; no-job idle time is absent. Unknown
execution consumes upper bounds and blocks silent retries. Consumed native
reservations never refund. Final actual counters must be sealed even on handled
failures; missing reports are uncertainty, not zero use.

The external watchdog enforces 4 GiB aggregate RSS, runtime, affinity, application
descendant counts and storage. Worker artifact writes are flat/exclusive,
limited by file-count/per-file reservations, an I/O audit and `RLIMIT_FSIZE`.
This is trusted-local enforcement, not a hostile native-code sandbox; polled
resource monitors are not continuous hardware-peak measurement. No paid work,
GPU physics, learner GPU, dependency migration, push or merge is permitted.
Offline graphics remain bounded by the proposal, not yet implemented here.

## Candidate Contracts

The new route candidate uses one `MotorEnv` with opt-in `interrupt_on_move`:
decisions are at most 20 ms, with explicitly labeled event-interrupted partial
decisions. A measured move handoff retains native state, accepted reference
position/rate, contact timers and fatigue before the next policy decision.
Quality metering copies current contact intent and goal per native action
interval; source observations still require both intended stance feet.

Opt-in event guidance aligns nominal motor segments with accepted incoming
references using a bounded-duration quintic seam, keeps profile source offsets
separate, and gates landing/capture progression on actual evidence with a two-
second native waiting deadline. Released-arm peel uses a local moving-arm
Jacobian correction, not a whole-transfer oracle. Physical separation, capture,
foot >5 N support, acquisition/loading, actual readiness, ROM, torque, root speed
and once-per-interval fatigue constraints are unchanged. These are hypotheses,
not qualified whole-route results.

## Execution Gates

The initial `scripts/run_macro2_followup.py` dispatcher supports only guarded
runtime smoke, frozen BASE reproduction and nonlearning motor probes. CPU
profiling records actual operation wall/process CPU and overlapping cProfile
entries, not a purported partition or raw GPU benchmark. Training/checkpoints
and non-nominal worlds are rejected until their interfaces and prerequisites
are implemented. Every noncheck worker uses clean committed source inventories
and exact guide/input identities before launch. Each episode and failed source
attempt consumes the same new account; old guide artifacts are read-only.

The initial nonphysical checks cover new budget/escrow, old budget preservation,
event-interrupted joins, current-intent quality metering and dispatcher evidence
contracts. They do not constitute native qualification or a complete repository
test-suite run. Independent evaluation capacity must not be spent while the
multi-skill physical/learning gate is unresolved.
