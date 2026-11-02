# Macro 2 Integrated Cycle: Resource Stop

## Outcome

**Macro 2 is incomplete. No new native episode, teacher collection, learning
update, GPU job, held-out evaluation or demonstration render was executed.**
The first supervised dispatch was a nonphysical test job. Admission rejected it
before worker creation because the conservative cumulative wall account was
already exhausted. No dependent training is authorized to proceed in this cycle.

The validated impedance baseline and original historical archive remain the
strongest qualified controller. The pre-approval 33 passing checks at `aa869db`
remain historical; they do not validate the new environment or supervisor.

## Accounting

The user approved proposal `macro2-adaptive-natural-cycle-v1` at base `aa869db`.
Its unchanged SHA256 is
`eb688387162a588e613b3004ab0bd00698396ca8386c6c215ccf7bb6795841ee`.
The separate approval receipt is `configs/macro2_authorization.json`; the
proposal's original `proposed_not_authorized` fields were not rewritten.

The implementation deliberately used a stronger admission rule than supervised
worker time alone: **all elapsed wall time from the accounting start**, including
preparation and tool waiting, is charged. This prevents unmetered development
from being treated as free after the user's instruction to count preparation.

| Item | Recorded At Stop |
| --- | --- |
| Accounting start | 2026-10-31 11:01:18 UTC |
| Observation after denied dispatch | 2026-11-02 00:21:24 UTC |
| Conservative wall charge | 134,406 seconds = 37 h 20 min 6 s |
| Authorized wall ceiling | 86,400 seconds = 24 hours |
| Conservative six-thread CPU upper charge | 806,436 seconds; not actual CPU utilization |
| Authorized CPU ceiling | 460,800 seconds = 128 CPU-hours |
| Admitted supervised jobs / denied dispatches | 0 / 1 |
| Native episodes / intervals / optimizer updates | 0 / 0 / 0 |
| Teacher / evaluation episodes / GPU jobs | 0 / 0 / 0 |
| Paid cost | USD 0 |

The resource stop is conservative: it does not mean 37 hours of physics or
training ran. Wall accounting includes the prolonged preparation/tool waiting
period. Actual preparation CPU utilization was not measured, and the CPU upper
charge must not be advertised as measured CPU consumption. No time was refunded,
the start was not moved, and a different accounting interpretation was not used
to circumvent the stop.

`outputs/macro2/ledger.sqlite3` was initialized but contains no admitted job;
`outputs/macro2/closeout.json` records the denied dispatch and explicit zero
execution counters. There is no job result, training checkpoint or success
receipt to promote. Closeout/publication is limited to documenting this stop,
preserving source and making the local commit, not further experimentation.

## Preserved Drafts

`src/boulder_v1/motor_env.py` implements an experimental budget-injected
Gymnasium owner with 50 Hz rate actions, per-native-tick impedance commands,
source preload, contact/fatigue ownership, physical guards, observations,
measured event timers and sticky terminations. HOLD is explicitly distinct from
ascent; route mode uses the legacy per-transfer readiness contract. No online
whole-transfer planner is called from a policy action. These are code intentions,
**not tested or native-qualified behavior**.

`scripts/macro2_budget.py` and `scripts/run_macro2.py` draft a central write-ahead
quota ledger, source identities, job/worker accounting and process supervision.
Count quotas are charged before dispatch and not refunded after failure. CPU
and wall charges are conservative. GPU dispatch is explicitly disabled until a
dedicated availability/parity supervisor exists. The first admission rejected
correctly at the aggregate wall check; this is not full supervisor validation.

`tests/test_motor_env.py` uses guarded scratch operations and explicitly
nonphysical clock/source stubs. `tests/test_macro2_budget.py` contains synthetic
quota/authorization tests. Neither test module was executed in this authorized
cycle. Source review found and patched per-job cap, duplicate reservation,
training-approval, aborted-job classification and orphan-process cleanup risks;
these fixes are also unverified, not evidence that the resource gate is complete.

The baseline-runner draft includes fresh native auditing and dense observational
legacy command-guide collection. Such a guide is explicitly **not exact actions
of the new motor policy**. The function was not run and generated no teacher
data. There is no low-level BC/PPO trainer or learned checkpoint in this change.

## Foundational Gates Still Open

Before any dependent learning, a separately authorized continuation must validate:

1. Synthetic resource/owner tests, actual import/runtime identity and external
   cleanup on timeout, early leader exit, quota exhaustion and operational abort.
2. Fresh frozen impedance-baseline reproduction at both clocks, including full
   source intervals and unchanged archived qualification semantics.
3. New-owner zero-action HOLD at both clocks and an understood source-to-owner
   torque/reference handoff. In particular, cadence-limited feedforward and its
   contact-change invalidation are different from the frozen owner.
4. A declared first-foot motor task and successful physical teacher execution.
   Required stance and feedforward allocation must be distinguished: omitting a
   moving foot from required support does not justify an instantaneous load switch.
5. Exact causal observations and requested actions collected through the new
   owner, then BC/PPO numerical checks and independent native evaluation.

No result addresses the known +5% leg-reference failure, improves smoothness or
duration, demonstrates capability adaptation, establishes GPU benefit or proves
learning superior. Blind holdouts have not been evaluated or used for tuning.

## Next Action

Preserve the existing controller. A continuation needs a **new explicit resource
authorization**, since this cycle stopped at its wall ceiling; do not reopen,
reset or silently reuse its account. Clarify the treatment of prolonged inactive
tool waiting before the next accounting start and meter preparation from the
beginning. The first continuation job should validate these drafts, not train
around an unvalidated controller. No additional computation is dispatched here.
