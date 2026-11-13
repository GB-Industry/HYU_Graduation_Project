# Goal-Conditioned Stage2 Protocol

**Execution status: HALTED.** The [campaign report](macro2-goal-conditioned-campaign.md)
records the launcher/watchdog STOP, finalized and interrupted-work evidence, and
unmet objectives. This protocol is not permission to reopen the stopped account.

## Independent Authority

The reviewed goal-conditioned baseline is commit
`ce5f2a1a5b849eb66639592a396668501b61fc12`, Git source tree
`d89a6d131765f527e067cd1fb162c38b5db90dba`. Its relevant offline
regressions passed 459 tests before any new physical execution. Subsequent
campaign adapters retain exact new-ABI checkpoint and source bindings.

`scripts/goal_conditioned_stage2_campaign.py` defines a thin subclass of
`long_stage2_campaign.Supervisor`. Its identity is
`macro2-stage2-goal-conditioned-v1`, its canonical authorization is
`configs/macro2_stage2_goal_conditioned_authorization_v1.json`, its single account
is `outputs/macro2-stage2-goal-conditioned-v1`, and its fixed dispatch module is
`scripts.goal_conditioned_stage2_worker`. No backend or worker is imported by
the supervisor. Worker implementation and qualification are distinct from authority.

The fresh user grant is 86400 aggregate active expensive seconds, not calendar
time and not a per-operation budget. Engineering, failed work, debugging,
qualification, training, evaluation, monitoring and videos all share this account.
Historical STOPs remain independent, immutable and permanently halted. Neither
remaining historical time nor successful old policies transfer execution credit.

The new constructor rejects any nonexact quota contract or resource authority
before the inherited constructor can inspect an account. User approval, forbidden
capabilities, canonical paths, historical pins and account identities retain all
inherited checks. No historical supervisor is instantiated.

| Resource | Frozen Authority |
| --- | --- |
| Aggregate active runtime | 86400 s, cleanup inclusive |
| Training reservation | 3600..10800 s; default 7200 s |
| Other reservation | At most 10800 s; Native at most 1800 s |
| Concurrency | One serial worker/GPU job, one GPU, two application processes |
| CPU memory | 8 GiB aggregate process-tree RSS plus 8 GiB available reserve |
| Admission memory | Effective host/cgroup limit and available memory at least 16 GiB |
| GPU memory | At most 5 GiB total-device VRAM, at least 1 GiB free |
| Temperature | Hard STOP at >=83 C; unavailable monitoring fails closed |
| Publication/cleanup | 360 s cooperative checkpoint headroom; 5 s hard cleanup reserve |
| SQLite/startup | 3 s bounded connection busy deadline; 15 s worker startup proof |
| Guard freshness | Unchanged 3 s |
| Bounds | nworld <=32; updates <=8192; horizon <=128; decisions <=4000 |
| Native starts | Counted, nonrefundable, no independent start cap |

Stricter actual cgroup constraints win. Temperature/ECC/query ownership,
process-tree ownership, deadlines, watchdogs, SQL transactions/read-lock release,
source bundling, producer seals, runtime charging, closeout, recovery and sticky
STOP behavior are inherited unchanged. Historical SQLite/startup defaults remain
0.75/3 seconds. Ordinary scientific failure is not a hard resource violation.
Sampled monitoring is not instantaneous isolation or a hostile-code sandbox.

## Frozen Quotas

Every normalized config contains
`quota_contract="goal_conditioned_stage2_quota_v1"` and integer `quota_version=2`.
Omitted request fields normalize to these constants; explicit alternatives,
including version 1, booleans and floating-point 2, are rejected. A persisted
config missing either field fails inherited exact normalization, never remetering
an old row. Direct `quota(config)` requires both fields already present.

Let `N=nworld`, `U=updates`, `H=horizon`, `D=decisions`, `R=repeats`.
All six counters are computed locally without calling any parent quota formula.

| Mode | episodes | evaluation | teacher | policy_decisions | native_intervals | optimizer_updates |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| pose_opt | 0 | 0 | 0 | 0 | 0 | U |
| gpu_validate | 0 | 0 | 0 | 32 * D * N | 0 | 0 |
| gpu_train | 0 | 0 | 0 | N * (U * H + (floor(U / 64) + 2) * 500) | 0 | 4 * U |
| gpu_eval | 0 | 0 | 0 | 5 * 2 * R * D * N | 0 | 0 |
| native_qual | 1 | 0 | 0 | D | 30000 | 0 |
| video_export | 0 | 0 | 0 | 0 | 0 | 0 |

Pose optimization retains its inherited 64-call maximum. Train validation room
reserves capacity for initial and periodic/final 500-decision passes; reserved
capacity is not a claim that those passes executed. The movement worker's actual
frozen evaluations were separate counted jobs between training segments.
For `N=32, U=8192, H=64`, policy decisions are 18857216 and optimizer attempts
32768. At `H=128`, policy decisions are 35634432. Old unversioned long-account
configs retain their old `+1` formula, including 18841216 at horizon 64; no
default, row, fingerprint or STOP in the old account is changed.

## Config API

Operations never infer mode. Strict bindings are `import/author/export/select/
monitor_probe -> pose_opt`, `validate/legacy_probe -> gpu_validate`,
`train -> gpu_train`, `evaluate -> gpu_eval`, `native -> native_qual`, and
`video -> video_export`. Unknown operations, modes, fields and mismatches fail
before reservation. Omitted operation retains the inherited default for the mode.

All inherited strict task/layout/model/reference knobs remain supported.
`movement_goals` is optional and uses the existing pure goal validator, currently
one goal or one per world. `movement_action` requires goals and accepts only the
inherited interfaces. There is no new supervisor restriction on train-phase
expansion: `anchor`, `layout_family` and `qualified_randomization` remain config
capabilities, while the future worker must enforce competence, goal/ABI and split
gates. Capability is not evidence that an adapter or expansion is implemented.

Optional `movement_goal_catalog` admits 1..16 distinct explicit goals. Validation
uses bounded paired-goal batches to witness every source/goal pair, not a weakened
coverage rule. At most 16 validation passes fit the original 32-pass quota.
Evaluation rejects catalogs exceeding its frozen ten-pass quota (at most six
unique goals with three comparator arms). Each batch gets a fresh environment,
unique traces and actual resource charges; training can repeat catalog goals
across its world batch. Native/export retain the full qualification catalog while
selecting an actual per-episode goal. Perturbation and production control-source
hashes bind both qualification and matched comparisons.

The dispatch now implements goal-conditioned GPU validation/train/evaluation and
new 718-feature Native/portable adapters. Native diagnostics, GPU command replay
and closed-loop inference have distinct labels. `native_control` and `trace_world`
are explicit Native-only fields. Selection, final test and non-anchor
training remain fail-closed until their dedicated adapters/gates exist; no old
671 policy is silently migrated. Offline adapter tests are not physical evidence.
Recorded-state front/side video export is implemented and was executed before
STOP; canonical actions are never interpreted as physical display states.

Optional `movement_frame="canonical_LF_v2"` selects goal-safe LF observation/action
coordinates without changing physical state. Canonical Native/export is explicitly
unsupported. Optional `movement_reward="progress_v2"` binds a separate canonical
posture-rate GPU reward ablation. Absent keys retain old normalization; no default
keys are inserted into persisted requests. Variants 1/2/3 authenticate actor-only
initialization with fresh critic/std/optimizer/RNG/counters; variant 0 remains exact
resume. None alters the frozen quota formulas.

`posture_rates` is an additional explicit three-action signed-world rate interface
for migration comparisons. It uses the original bounded reference integrator and
clearance-gated foot impedance, without supportward sign rectification or named
joint trajectories. The separate full-motor interface remains available. An
always-live primitive foot-servo ablation was physically worse and withdrawn;
its sealed failures remain evidence, not silently erased code history.

Source admission requires actual prepared support plus either a full-horizon
four-support zero hold or a measured continuous >=0.5 s all-four-support stable
window before release under the independent comparator. Both epochs, all four
real contacts and unchanged hard gates are required. A zero controller that later
fails remains a failed baseline, not a successful hold. This separates source
controllability from requiring one particular zero-rate controller to hold for
the entire maneuver; strict unloading/three-support thresholds are unchanged.

`legacy_probe` maps to `validate` only while calling inherited normalization, then
restores its own operation identity for fingerprints/dispatch. It requires
`gpu_validate`, absent `movement_goals` and `movement_action` (even null is
rejected), and zero optimizer updates. Its intended worker scope is frozen
671-feature GPU comparisons with no learning or statistics adaptation. The worker
must authenticate frozen actor compatibility; the supervisor does not load it.

Inherited source bundling uses `long_stage2_campaign.ROOT`, which is the same
current worktree as this module. It archives the exact live reservation inventory
and preserves the inherited `long_stage2_sourcezip_v1` manifest schema. No source
root substitution or historical source execution is introduced.

## Authorization Bootstrap

Do not run `scripts/prepare_goal_conditioned_authorization.py` until the main
agent has committed the consolidated base. It is a normal generated-config
bootstrap, not an activation command. Its API is
`prepare_authorization(base_commit, grant_evidence) -> dict`; the CLI requires
`--base-commit` (full current HEAD) and `--grant-evidence` (latest explicit user
grant quoted verbatim). The working tree must be clean and both the target JSON
and new account path must be absent. There is no overwrite or alternative-output
CLI. No authorization JSON or real account was created during implementation.

The bootstrap subsequently ran once at committed base `0719edb`, producing the
authorization with SHA256
`004d967ff0e064d4a26f369f5313c1131b7f56d2b60bb51e9cfd6876fd304df5`
and 2043 historical pins. It must not be rerun to replace the grant or bypass STOP.

The bootstrap reads the previous long authorization, requires all 99 flattened
pins, verifies their bytes, calls read-only `summarize_long_stage2.analyze`, and
calls its inherited `base.verify_preservation` before and after assembly. It adds
the complete preservation inventory, including old long authorization, ledger,
STOP, sealed artifacts and preserved untrusted partials, without discarding the
99 pins. Analyzer SQL is immutable, read-only and SELECT-only; historical pinned
SQL is never opened. No analysis directory is published.

The generated config records `base_git_commit`, full `base_source_inventory`,
and `base_source_inventory_sha256`, calculated as SHA256 of ASCII JSON with
sorted keys and separators `(',', ':')`. This is the committed-base inventory
before the generated authorization exists; future reservations also inventory
the generated JSON. It records verbatim grant evidence, complete flattened
`old_account_sha256`, and `long_account_preservation_sha256`. Base/source bytes
are rechecked before the inherited exclusive, fsynced, readonly JSON write.
Neither the generator nor importing the supervisor initializes an account.

## Synthetic Verification

Run with the normal native interpreter, not the engine/GPU environment:

```sh
.venv/bin/python -B tests/test_goal_conditioned_stage2_campaign.py
```

Every synthetic file, ledger and authorization is under `/tmp/opencode`; SQL
outside that tree is rejected. Engine/worker imports, GPU queries and process
launches are fenced. Generator tests use synthetic pins and a mocked read-only
analysis result; they never analyze real SQL or generate the real authorization.

The suite covers exact authority before account inspection, immutable six-counter
quotas under parent formula drift, version/type rejection, all operation/mode
bindings, optional goals, phase expansion capability, frozen legacy probes,
unchanged historical defaults, source archives/fingerprints, and exclusive
bootstrap preservation. It directly reuses long-supervisor synthetic tests for
connection deadlines, lock expiry/sticky STOP, immediate corruption failure,
short read locks and malformed-status STOP. Full launcher/watchdog CPU lifecycle
tests remain reusable through unchanged inherited methods; this focused suite
does not launch processes or claim real worker/engine qualification.
