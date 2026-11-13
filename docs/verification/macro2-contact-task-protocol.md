# Contact-Task Campaign Protocol

**Execution status: HALTED.** The [result report](macro2-task-driven-support-results.md)
records static admission, the sealed-parent/live-output guard error, and the
unperformed physical/learning/camera objectives. This protocol does not authorize
reopening the account after its terminal STOP.

The sealed-parent validation adapter is corrected offline. Live-worker receipt
guards remain unchanged; terminal producer seals are checked in their proper
context. No real execution after that correction is claimed or authorized.

## Status And Authority

The initial implementation was prospective infrastructure, not a qualification
result. It was committed before authorization and execution. The later campaign
admitted a monitor, two static authors and a failed Native attempt; no new dynamic
qualification, GPU physics, PPO or rendering occurred. The prior goal-conditioned account and
all earlier accounts remain permanently stopped; none of their unused budget is
transferable. The fresh explicit user grant is for ONE new 24-hour account based
on `1d586e7`, not permission to resume the old campaign.

No legacy Stage3/HL campaign is authorized. Target-bound hand/foot
release/capture/continuation benchmarks are explicitly IN-SCOPE; the legacy
Stage3 name does not exclude these task-driven target-transfer examples.
Offline supervisor/worker contract tests and OS checks precede activation.
Actual physical qualification is the first expensive phase and gates PPO;
physical qualification is not circularly required before any physics can run.

| Binding | Frozen Value |
| --- | --- |
| Authorization ID | `macro2-task-driven-support-v1` |
| Authorization | `configs/macro2_task_driven_support_authorization_v1.json` |
| Account | `outputs/macro2-task-driven-support-v1` |
| Worker module | `scripts.contact_task_worker` |
| Supervisor parent | `scripts.long_stage2_campaign.Supervisor` |
| Quota contract/version | `task_driven_support_quota_v1`, integer `1` |

The wrapper does not inherit the goal-conditioned supervisor's foot-goal schema
or quota interpretation. Identity, exact resource limits and the complete quota
formula, config-default and observation-contract declarations must match before
any existing account is inspected. All additions below precede real authorization
generation and activation; no active account is migrated or remetered.

## Frozen Counters

Every mode returns exactly `episodes`, `evaluation`, `teacher`,
`policy_decisions`, `native_intervals`, `optimizer_updates`. All start at zero;
only the following overrides apply. `U=updates`, `D=decisions`, `N=nworld`,
`H=horizon`.

| Mode | Nonzero Reservation Counters |
| --- | --- |
| `pose_opt` | `optimizer_updates=U` |
| `gpu_validate` | `policy_decisions=32*D*N` |
| `gpu_eval` | `policy_decisions=8*D*N` |
| `gpu_train` | `policy_decisions=N*(U*H+2*500)`, `optimizer_updates=4*U` |
| `native_qual` | `episodes=1`, `native_intervals=30000`, `policy_decisions=D` |
| `video_export` | None |

The two 500-decision training batches are a constant reservation, not a claim
that periodic validation is implemented or funded. Evaluation permits up to four
arms and two batches; inherited `repeats` never multiplies its quota. Worker
execution must fit these limits or reject the request, not expand the formula.
All six counters are implemented locally without calling any parent quota.
The parent's versions 1/2, including its training periodic-validation formula,
have no meaning in this account. Every normalized config explicitly contains
version 1 and all new defaults from the first reservation. Persisted rows missing
defaults or quota bindings fail validation; no legacy-row migration is needed.
Do not change frozen formulas after activation.

## Config And Worker API

`Supervisor.validate_config(config)` is pure with respect to accounts and input
objects. `Supervisor.reserve(config, runtime_cap_s=7200)` normalizes first, then
uses the inherited exact source-bundle/lifecycle implementation. `main(argv)`
uses the shared CLI with this supervisor and fixed lazy worker module.

The default layout is `movement_anchor`; declared IDs are `movement_anchor`,
`hand_lateral`, `asymmetric`, `validation_support`, `test_support`. Parent
normalization sees only `anchor15`; the actual new ID is restored before hashing
and persistence. This adapter is not an assertion that old fixture geometry is
the new layout. The separately implemented layout contract and worker must check
the actual geometry, task/ABI compatibility and held-out isolation.

`task_list` is mandatory for every operation except `author`, `edge_author`,
`import`, `monitor_probe`, `legacy_probe`, and `legacy_video`. Authoring,
historical-recording import and monitoring permit explicit `null` defaults;
legacy operations require absent tasks. Otherwise it is a
nonempty list of complete `contact_task_v1` objects, length one or `nworld`,
normalized exclusively by `src/boulder_v1/contact_task.py:validate_task(task)`.
The fixed file is loaded using `importlib` under a registered private synthetic
package whose `__path__` is the source directory. Relative pure imports of
`schema`, `contact_geometry`, and `weight_shift_curriculum` work without running
`boulder_v1.__init__` or importing an engine/backend. No configurable module paths
exist. Missing pure contract fails closed for task-bearing configs. Actual task
execution, geometry and ABI compatibility remain worker gates. Inherited `task_goal` remains fixed
to `redistribution` as plumbing only; it never defines the new task. Old
`movement_goals`/`movement_action` are rejected.

New defaults are `controller="task_space"`, `task_id=null`, `probe_limb=null`,
`edge_side=null`, `edge_roll_deg=null`, `native_control="positive"`,
`horizon_s=12.0`, `prior_job=null`, `prior_checkpoint=null`. All appear explicitly
in every normalized config. Controller choices are `task_space` and
`motor_rates`; undefined controllers and schemas are rejected, not defaulted.
Task IDs are bounded identifiers, not paths. Generic inherited
`bank_job`, `checkpoint_job`, paired `checkpoint`, `trace_job`, `candidate` and
other validated knobs retain their same-account, sealed-producer checks.
Inherited seed, world-count and decision limits remain unchanged. Library pose
defaults remain `mode="pose_opt"`, `operation="author"`, `updates=32`,
`decisions=0`; a rest task never implies physics execution during normalization.

`native_control` is one of `zero`, `positive`, `closed_loop`. It is a declaration,
not an implemented closed-loop adapter: the Native worker must reject
`closed_loop` until an authenticated contact-task portable adapter exists, with
no old actor fallback. `horizon_s` must be a float: all modes default to `12.0`,
and only `native_qual` may request `10.0` or `20.0`. All GPU execution remains
fixed at 12 seconds. A 20-second Native task plus 2.5 seconds of source
preparation uses 11250 original 2ms intervals, below the unchanged 30000-interval
quota. It permits meaningful target-bound foot continuation, including a
two-second loaded continuation window, without an artificial 12-second task
timeout. No integrator/control clock, safety threshold or success-window
requirement is weakened. This field is distinct from the inherited
rollout-update `horizon` and does not change any frozen quota formula. Allowed
values are source-bound validation rules, not alternate config defaults.

`prior_job` is either null or a 32-character lowercase hexadecimal same-account
producer ID. `prior_checkpoint` is either null or one 1..128-character ASCII
component beginning with an alphanumeric character, followed only by
alphanumerics, `_`, `.`, `-`. A component requires `prior_job`. A null component
with an ID denotes a sealed `pose_opt`/`export` frozen-prior packet; a named
component denotes a sealed `gpu_train`/`train` checkpoint. Both are policy
references. Pure normalization checks syntax without opening SQL; the worker
must authenticate producer mode, immutable seals, source checkpoint/numeric
policy state and exact ABI before use. Packet support is not implied by schema
acceptance. Neither form permits an arbitrary path or an old-account supervisor.
The packet form resolves its checkpoint from the authenticated export packet;
no dummy checkpoint path is needed. This is a contract capability, not proof of
physical qualification or permission to skip producer authentication.

| Operations | Mode |
| --- | --- |
| `author`, `edge_author`, `import`, `export`, `select`, `monitor_probe` | `pose_opt` |
| `validate`, `legacy_probe`, `edge_gpu` | `gpu_validate` |
| `train` | `gpu_train` |
| `evaluate` | `gpu_eval` |
| `native`, `edge_native` | `native_qual` |
| `video`, `legacy_video` | `video_export` |

Edge operations require explicit `probe_limb` (`LF`/`RF`), `edge_side`
(`medial`/`lateral`), and integer `edge_roll_deg` (`3`/`5`/`8`). No arbitrary
input path is accepted. `edge_author` reserves pose-optimizer attempts, not a
Native episode, and may omit tasks. Legacy operations require absent new tasks and zero
learning. `legacy_video` is a zero-physics view intended for a historical recording
imported by the new worker into a sealed same-account producer, never direct
dispatch into an old account or execution of its archived source. Declaring an
operation does not establish implemented worker support. Main may integrate
additional reviewed operations before activation, never silently during it.

Inventoried sources are immutable while ANY reservation is open. Qualified
task/controller revisions may occur only between closed jobs and require fresh
source-bound physical qualification before PPO; previous source qualification is
not silently carried forward. Quota interpretation and integrity semantics stay
frozen for the entire account lifetime, including between jobs. This distinction
does not authorize rewriting sealed artifacts or changing any historical STOP.

## Task Semantics

The new observation family is `contact_task_observation_v1`, width **636**, not
628: the unchanged 64-feature pure task prefix, original H8 base500, and a
72-feature tail. The tail includes commands/references, separation windows,
actual root-goal delta/half extents, endpoint feasibility and the explicit
root-region-required flag. Actual root/endpoint measurements, not a prescribed
foot-loading strategy, determine task evidence. Old 459/635/671/718 actors are not
reinterpreted as this family.

Static rest acquisition (`A_rest`) uses the declared region around the exact
pinned cold foundation `fixture_metadata.seed_qpos[:3]`, in world XYZ metres:

```json
{
  "center_m3": [0.0, -0.597647056214388, 0.8039330653885804],
  "half_size_m3": [0.05, 0.06, 0.012]
}
```

This is the anchor region. Other layouts add their declared nominal-root height
shift, including +0.10 m for the asymmetric support candidate. Within each layout
the center stays fixed across starts: a raised start must acquire the region,
not move its goal with its own initial root. Hand tasks bind the actual authored
`left_reach_target` / `reach_target` regions for `LEFT_HAND` / `RIGHT_HAND`;
source contacts name the actual four support holds. No separately authored END
coordinates, joint pose, root orientation or universal foot objective is added.

The edge GPU comparison instead uses one all-four support-maintenance rest task
with `task.root_region=null`. Its nominal source root is unchanged by shoe-roll
authoring. The pure numeric `root_region_required` mask is consequently `false`;
`root_region=false` is not a valid task object. No new config-level mask or
synthetic zero-sized region is introduced. Edge evidence and task acquisition
remain separate worker gates, not a claim of completed physical qualification.

## Resources And STOP

The grant is 86400 aggregate active, cleanup-inclusive seconds. Real training is
3600..10800 seconds, default 7200; Native is at most 1800 seconds and one episode
per job with at most 30000 metered intervals. Starts are nonrefundable with no
independent start cap. One serial GPU worker and at most two application
processes are allowed. Limits remain 8 GiB aggregate tree RSS plus 8 GiB available
reserve, stricter cgroup limits winning; 5 GiB total-device VRAM plus 1 GiB free;
hard STOP at >=83 C. Publication headroom is 360 seconds, hard cleanup reserve
5 seconds, SQLite busy deadline 3 seconds, startup proof 15 seconds, unchanged
worker/watchdog guard freshness 3 seconds.

The inherited first hard STOP is sticky across restarts and SQL failures. No
recovery/halt-clear operation exists. Read-side validation remains outside short
DELETE-journal SQL read locks. Status polling does no bulk source/history hashing.
Scientific failure is not a budget refund or authority to bypass a hard stop.

## Authorization Preparation

Only main invokes `prepare_authorization(base_commit, grant_evidence,
verified_capacity=...)` after committing the consolidated worktree. The full
current clean HEAD must descend from `1d586e7`. The generator exclusively writes
the one canonical JSON, read-only, and refuses an existing authorization or
account. It records HEAD, source inventory and its SHA256, grant-base commit,
verbatim fresh grant, preparation UTC epoch time and main's supplied verified
OS/capacity evidence. Main owns those OS/host/cgroup/GPU checks; this bootstrap
does not perform or fabricate them. CLI arguments are `--base-commit`,
`--grant-evidence`, and `--verified-capacity-json`.

The generator consumes `summarize_goal_conditioned_stage2.analyze()` and its
current `verify_preservation(report)` API, including halted/unsealed observations.
It requires the permanently halted 47-job account, all 47 source bundles, all
2043 old historical pins, old authorization/ledger/STOP, all analyzer-preserved
sealed/partial artifacts and existing `analysis-v1` JSON/CSV/SVG bytes. All prior
long descendants and Macro1 pins remain intact. Archived Python is never run.
The current complete analyzer preservation inventory contains 5955 entries,
including numeric source/checkpoint/trace arrays. Its union with the 2043
historical pins contains 7998 entries; all eight existing analysis files are
additionally preserved, for 8006 byte pins in total. None are filtered by the
new task/controller, scope or horizon declarations.
All 47 rows must be terminal; an empty declared open-job list cannot hide a
nonterminal row. The exact old terminal byte identities are required before the
read-only audit and must agree with its preservation inventory:

| Old Goal-Conditioned Item | SHA256 |
| --- | --- |
| Authorization | `004d967ff0e064d4a26f369f5313c1131b7f56d2b60bb51e9cfd6876fd304df5` |
| Ledger | `de9d4bea3fc4978939db27a68868fccb3e7252b17eb185202010230852f3c8f4` |
| STOP | `98bc96bac5d9d92c97446efae611dc6748c89bc0551370fa4c65729f950364c8` |

The prior frozen worktree's documented revision remains
`b20be17585041e6558db4be42f48ad0c7bb8a925`; the historical Macro1 ledger pin is
`7d71762f7a521e4b002c8b38fd20c3ce452f1e7a2cecc0b29ff17ba90f621185`.
The current read-only analyzer verifies historical byte pins, not a new Git
cleanliness/checkout claim about that frozen worktree. No old supervisor is
constructed and no historical account is reopened.

The selected Natural Rest bank is `0faea7287fbd47828ff9902baf7c8518`, not an
inferred author-bank ID: its `validated-bank.json`, `model.xml`, `supervisor.json`,
checkpoint-100 manifest/state from `8ccc706d46da458eaa3473cfc5e98963`, and
`POLICY_SELECTED.json` already occur in the old pins and are explicitly required.
The cold nominal authored source `fdbe6b3ed7284014ad9371d9250c0781` also already
has pinned bank/model/request/result/supervisor/log bytes, all explicitly required;
that source is not a claim that its starts equal the selected actor's starts.
The prior partial canonical result remains checkpoint-155 from
`ac4ad24237094de284b7798bd6d4d990` and evaluation/traces from
`4258df0446a645709fa20498f67c74c4`, explicitly required in analyzer preservation.
These pins preserve evidence, not qualification or a reusable producer seal for
an unsealed observation. Supervisor historical verification only hashes bytes;
only the old analyzer opens its own halted ledger using immutable read-only,
SELECT-only SQL. The bootstrap never constructs a supervisor or creates SQL.

## Offline Verification

Run `.venv/bin/python -B tests/test_contact_task_campaign.py`. The actual fixed
pure task source and its full required-field schema are tested before config
canaries, with package initializer and backend imports fenced. Every account and
SQL fixture is synthetic under `/tmp/opencode`; engine/worker imports, process
launch and real GPU queries are fenced. Coverage includes exact authority before
account inspection, strict/idempotent defaults and pure task loading, operation
and layout mapping, frozen six-counter arithmetic independent of parent formulas,
V1 source bundles/fingerprints, STOP persistence, historical tampering, inherited
SQL deadlines/short locks/corruption, and exclusive authorization preparation
against synthetic 2043-pin/47-job evidence. No actual physics result is claimed.
Pure rest-region/hand-target geometry, explicit Native controls/horizons,
path-free prior references, edge authoring and all newly persisted defaults are
also covered. No real account, device or physical task has run in this work.

The pre-activation run passes **32 contact-task supervisor tests** and **21 prior
goal-conditioned supervisor tests**. A separate nonpublishing invocation of the
current immutable read-only analyzer verifies **47 terminal jobs, 47 source
archives, all 2043 historical pins, all 5955 preservation entries**, all eight
published analysis files, and the exact old terminal hashes above.
This is historical preservation verification only; no new physical result or
execution authority is inferred.
