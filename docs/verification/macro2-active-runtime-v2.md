# Macro 2 Active-Runtime Continuation

## New Authority

Starting commit: `998ba885c369b4cf4c4b467dd8205a84d9e11389`.
`configs/macro2_resume_authorization_v2.json` records the new user grant.
The expired authorization, its stop marker, original ledger and historical
evidence remain unchanged. This is a separate account, not a refund.

Hard cumulative limits: 86,400 seconds of actual supervised expensive-job
runtime; twelve native episode starts; at most two application workers; 4 GiB
aggregate CPU process-tree RSS; at most 10,800 seconds per job; no paid cost.
GPU physics migration is not authorized, and this dispatcher uses CPU only
with CUDA hidden. Every native reset/teacher/training start is conservatively
charged to the same twelve slots. Episode reservations never refund.

## Accounting Contract

`scripts/active_budget.py` owns a separate SQLite account under
`outputs/macro2-active-v2`. Reservations, launch intent, verified PID/start,
watchdog identity, completions, failures, cancellations and uncertainty persist.
Atomic transactions prevent over-reserving runtime or worker/episode slots.
Sources, authorization and producer identity bind each request before launch.

Known job usage is elapsed Linux boot-clock time from verified process start
through group termination and supervisor cleanup. In-process waiting counts.
Completed durations are frozen. Idle thinking, editing, documentation and tool
waiting without a supervised job never enter the runtime sum. Overlapping jobs
contribute their separate durations. Runtime caps reserve capacity while a job
is open; releasing the verified unused portion is not refunding consumed time.

An independent watchdog checks cumulative active groups' RSS and deadlines;
cleanup reserve is included inside each job cap. Worker startup waits for the
watchdog/parent proof and installs Linux's parent-death signal. A leader exiting
does not excuse surviving descendants. Crash recovery kills token-owned workers;
known starts charge through observed cleanup, and unknown exposure consumes a
conservative upper bound and blocks silent retries. Authorization changes,
unknown jobs, duplicate identities and unmatched worker proofs fail closed.

This is enforcement for trusted local worker programs, not a hostile-code
sandbox. Worker descendants must retain the owned token/group; no daemonization,
foreign actor loads or unaudited backend stepping is part of the protocol.

## Initial Tests

Fifteen lightweight supervisor tests pass, including real sleeping/forked child
probes for leader exit, launcher death, runtime timeout, aggregate RSS stop and
concurrent accounting. Synthetic tests verify idle-calendar invariance, frozen
completed durations, atomic reservations, no episode refunds and uncertain
recovery. These tests do not import application physics or train models.

The first real account job `758bca33e41e453db2859bee8fd92e98` is a guarded,
nonphysical motor-interface test: 39 checks pass with no guard violations and
zero native episodes/intervals. Verified active runtime is 2.33944 seconds;
aggregate sampled RSS peak is 242,495,488 bytes. This also exercises the new
worker/watchdog launch handshake. It does not qualify HOLD or climbing.

## Execution Gates

Use `scripts/run_macro2_resume.py`, never the expired dispatcher. Start with a
fresh frozen-impedance ascent and dense observational legacy command guide.
Such a guide is material for a teacher, not exact 50 Hz policy-action labels.
Then validate the new owner's HOLD at each clock and controlled motor/contact
behavior. Only successful execution of a teacher through the new action ABI
can supply its causal BC labels. Substantial learning remains conditional on
physical/interface gates, not on available wall budget.

Twelve native slots cannot support the previous large held-out grid. Allocate
adaptively within this one account and report actual coverage rather than
claiming a broad comparison from a few episodes. Do not count HOLD success as
ascent, known +5% challenges as blind holdouts, or a failed local planner as
global physical impossibility. Stop dependent learning if the executable owner
or teacher fails its physical gate; investigate without blindly spending slots.

## Fresh Execution

Job `8059b992173343c8aa76ef7b95ee9004` freshly reproduces the frozen 2 ms
four-transfer ascent: 23,926 native/fatigue intervals, 88.959371 mm pelvis rise,
exact boundaries and target contacts, zero physical validation problems and
50.656 mm minimum visible wall clearance. Its charged active runtime is
619.424 s. The observed dense command guide is not relabeled as policy actions.

Job `58e42ddb1afb4af9a8105abe8bcbfda3` is a negative HOLD probe: source succeeds,
then the legacy QualityMeter misses the new owner's control entry and rejects
the next command/interval boundary. Its 1,002 native/fatigue intervals still
match; no HOLD qualification is claimed. The 11.639 s runtime and episode slot
remain spent. The correction routes the owner's unchanged impedance function
through the existing tapped runtime entry; no physical threshold is changed.
