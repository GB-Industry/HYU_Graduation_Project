# Autonomous Support Results

## Terminal Status

The one authorized `macro2-autonomous-task-support-v2` campaign is permanently
halted. At 2026-11-16 01:13:19.486095 UTC, the watchdog observed three application
processes against the unchanged maximum of two during GPU reevaluation job
`c8e958c351b746d2b76e1a088fd7efdf`. The account's `STOP.json`, metadata halt,
ledger job, and terminal receipt agree. No reservation follows that job.

No further expensive execution, training, rendering, or inference is permitted
under this account. The arithmetic unused allowance is not executable credit.
No historical STOP, authorization, quota, ledger, or sealed artifact was changed.
Frozen Macro 1 remains clean and unchanged. No new authorization was created.

Account: `outputs/macro2-autonomous-task-support-v2`.
Authority: `configs/macro2_autonomous_task_support_authorization_v2.json`.
Protocol: [Autonomous Support Protocol](macro2-autonomous-support-protocol.md).

## Implemented Diagnostics

The 636-feature, nine-active-action actor now has a supervised NumPy portable
export and an actual Native closed-loop **rest-only** adapter. Export requests
use `operation="export"`, `mode="pose_opt"`, and
`native_control="closed_loop"`; the default strict frozen-prior export remains
unchanged. Numeric restore validates the entire 41-leaf learner inventory,
locked versions, observation/action/controller contracts, source seals, zero-BC
history, frozen observation statistics, and actual CPU-JAX inference parity.

Only explicitly reviewed initial owner-source hashes may differ from the current
owners. Other observation, learning, controller, physics, and dependency sources
must match. Archived actor provenance never substitutes for fresh current-epoch
Native and GPU qualification. This is not arbitrary checkpoint migration.

Native evaluates current physical PRE observations every 0.2 seconds, records
the actual observations/actions, and performs no actor inference during the
2.5-second source preparation. It does not replay commands or fall back to zero
actions. Hand/foot motion and edge tasks reject before backend setup. The strict
Native loaded-contact/friction tolerance remains 1e-6; GPU retains its separately
declared 1e-4 policy. Numerical backend equivalence is not claimed.

Video code now includes behind-climber, rear-oblique, and complementary
75-degree side views with unchanged opaque walls and literal recorded states.
Early successful terminal tasks are no longer mislabeled as unsuccessful merely
for ending before the horizon. Force annotations use compact per-limb magnitudes.
These camera/annotation changes passed analytical and fake-render tests only:
**no actual three-view render or MP4-decoded pixel inspection ran before STOP**.
The side view remains fail-closed when verified wall geometry offers no accessible
75-degree eye direction; wall-only ray checks do not prove actor visibility.

## Finalized Learning

Producer `9841fc7090f745d583f07a12465aa182` ended normally with
`COOPERATIVE_STOP` and `checkpoint-0000000072`, retaining:

| Quantity | Actual Value |
| --- | ---: |
| Completed rollout updates | 72 |
| RL transitions | 147456 |
| PPO optimizer attempts | 288 |
| Accepted / rejected proposals | 285 / 3 |
| BC attempts / accepted / samples | 0 / 0 / 0 |

The result, all 72 metrics rows, and the numeric learner state corroborate these
counts. All 41 checkpoint arrays match their declared finite numeric inventory.
This was not completion of the requested 8192 rollout updates.

Checkpoint state SHA256:
`bddb525a87ecc24a4d4efc4bf69b3d132030a25fefeef04bbe67fe11fc797616`.

## Current Native Evidence

All rows below use the same `A_rest` task and `movement_anchor` model. Each
completed 7250 actual intervals: 1250 preparation plus 6000 task intervals, or
2.5 plus 12.0 seconds. Every row has `physical_valid=true`, `task_success=true`,
and `status="HORIZON"`. The task requires stable all-four support inside the
declared nominal root region, not limb release.

| Control | Source Start | Job | Final Task Window, s |
| --- | --- | --- | ---: |
| Positive | Nominal | `9c77677dda6f429f971b5beb1a894ccc` | 11.998 |
| Positive | Offset | `16442c7af52043939386685b2d6d9505` | 10.724 |
| Positive | Heldout posture | `c605b39ed4d74236aab391764ad1d4c6` | 9.226 |
| Frozen learned | Nominal | `c12cf77bb9be47a7be8f02165199b352` | 10.650 |
| Frozen learned | Offset | `2cb42dc299c9423f85b9197ae9fee954` | 8.922 |
| Frozen learned | Heldout posture | `65ba4be8904649bfbfaa612fa84ac74c` | 5.556 |

The three learned runs made **180 actual inference calls**, 60 per run, with
finite recorded 636-feature observations at the declared cadence, frozen
statistics, and zero preparation inference. All final applied/endpoint samples
are stable, valid, task-qualified, and inside the root region. Unknown support
exposure is zero. "Heldout posture" does not mean unseen layout geometry.

Portable export: `9506b5b620f14509bde8df00b839508b`. Its CPU parity check used
the actual restored learner and NumPy actor, with two actor calls over 18 total
observations and zero physics/optimizer execution. Portable NPZ SHA256:
`b3a7f7e04e9e29f68bd7b9b8e9980b2745aa22fbab627ab20f728baf2fe4bd08`.

Current physical signature:
`a3cd2e414b8344b4561cb326aa9d9b3ff8a4eae4365d4c5c5681971602d324ea`.

## GPU Evidence Scope

Fresh validation `7ffdc16aceac44cda4579e199cf87e3d` qualified positive control
on 6/6 worlds; zero control succeeded on 2/6. These are six worlds covering
three source postures, not six unseen geometries. Both arms completed 600 inner
steps with 7200 total charged policy decisions. There was no learned arm here.

Earlier frozen evaluation `8ece6103dbe2442f97628ec95941d526` had PPO 6/6,
positive 6/6, and zero 2/6, with 10800 charged policy decisions. It used the
trained layout and the prior source epoch:
`5ceb6fe8abe1eda08c9ddcbba61ee9c95e64b2f970bf16c6e0195c90b3a9dee6`.
It remains valid archived evidence for that epoch, not a replacement for the
interrupted current-epoch learned GPU evaluation or unseen-layout generalization.

## Matched Native Costs

The three positive/learned pairs have identical complete cold qpos arrays, task,
model, physical signature, and controller settings. The following totals sum
the reports' `quality["all"]` across three successful 14.5-second runs per arm:
**43.5 seconds including 7.5 seconds of preparation**. These are not task-only
12-second metrics. Phase bins mix preparation/task time and cannot be relabeled
as a clean task-only split. Equal cold starts do not establish identical settled
Native/GPU states or equal successful-phase durations.

| Metric | Positive | Learned | Change |
| --- | ---: | ---: | ---: |
| Arm normalized squared-torque integral, s | 1.260251 | 1.371875 | +8.86% |
| Leg normalized squared-torque integral, s | 21.476923 | 21.047750 | -2.00% |
| Waist normalized squared-torque integral, s | 14.881363 | 14.242579 | -4.29% |
| All normalized squared-torque integral, s | 37.618537 | 36.662204 | -2.54% |
| All absolute-torque integral, Nm s | 11945.391719 | 11850.593616 | -0.79% |
| All absolute work, J | 44.082360 | 41.536924 | -5.77% |
| Recorded squared-jerk integral, rad^2/s^5 | 26127820.907027 | 13056129.977531 | -50.03% |

Changes are ratios of pooled totals, without repeated-trial uncertainty bounds.
Lower total cost/jerk is not a naturalness score. In particular, **arm effort did
not improve**: its normalized squared-torque integral increased 8.86% and its
absolute-torque integral increased 1.53%; arm work changed only -0.26%.

## STOP Diagnosis

The recorded application PIDs were `[18972, 19622, 19623]`; the worker was
18972, owner 18966, and watchdog 18973. The stored context contains PID numbers,
not executable paths, command lines, or descendant parent identities. The worker
log is empty. Parallel compiler helpers, possibly `ptxas`, are a hypothesis,
**not an identified cause**. The process-count violation itself is proven.

Warp compilation artifacts exist, but no first `model.xml`, evaluation traces,
result, failure report, or actual-resource receipt was published. GPU setup had
started and evaluation-trial publication had not been reached; the exact killed
instruction and actual preparation intervals remain unknown, not zero.
Per-job JAX/Warp caches explain why prior training did not guarantee a warm
evaluation, but do not identify the extra processes.

Terminal state is `failed`, `hard_limit=true`, return code -15, and charged
cleanup-inclusive runtime 55.271088982 s. No job is open or uncertain. All
recorded owner/worker/watchdog PIDs and both extra descendants were absent at
the offline audit. The receipt supports clean closeout, but does not expose
per-descendant death timestamps; sub-five-second cleanup is not independently
certified by this report.

Any future compiler-serialization or pre-cleanup PID-diagnostic improvement
needs separately reviewed source and new explicit execution authority. The
two-process cap and this STOP are not waived, widened, or cleared.

## Accounting And Preservation

An immutable/read-only, SELECT-only SQLite and artifact audit found:

- 21 terminal jobs: 20 operational successes and one hard failure.
- 6571.724309340119 aggregate active seconds charged, including cleanup.
- 79828.27569065988 arithmetic unused seconds, unusable after STOP.
- Known finalized successful-job counters: 12 Native episodes, 80287 Native
  intervals, 173310 policy decisions, 323 optimizer updates, zero teacher counter,
  and zero evaluation quota counter. The latter does not mean no evaluation:
  GPU evaluation is metered as policy decisions. Of the optimizer updates, 288
  were PPO and 35 static authoring.
- Failed-job actual counters are unavailable; the successful-job totals above
  are not presented as complete actual-resource totals.
- All 8041 historical byte pins verified, covering 7093267240 bytes.
- All 21 terminal supervisor receipts match ledger payloads; request bindings
  agree. All 902 receipt-listed files match their SHA256 seals.
- All 21 source archives and all 10266 members verify, including the failed
  archive strictly as data. No source drift occurred during reservations.
- Recorded peaks: aggregate RSS 4407549952 bytes, total-device VRAM 1874853888
  bytes, and GPU temperature 50 C. These are monitor observations, not live
  capacity certification. The actual terminal limit was the process count.

Audit-completion SHA256 values:

| Item | SHA256 |
| --- | --- |
| Current ledger | `00cd9d4a1cae8f74bd02eb50f21328b6eac6dc0896c03ae3bf659d76e835e497` |
| Current STOP | `a4af89cd971a6c84e6ed396a178b8b9b5ca916d10b7df436d34113d8f1b5ab67` |
| Current authorization | `05f4d82ca38a6c2a06a58af798b5b3c56e630c14186254ac5e4ef4d364a5e1ff` |

Hashes prove present byte agreement, not WORM filesystem protection. Most sealed
artifact files remain writable. The new source changes are uncommitted; each
executed job independently captured its complete source ZIP and hashes.

## Verification And Limits

The final reviewed source passed 245 focused tests: 127 policy/worker/Native
CPU tests, 101 camera/video/config/authorization tests, and 17 isolated real
subprocess-supervision tests. CPU-JAX inference and real observation-method-body
parity are not physical qualification. Actual Native evidence is listed above.

Subsequent consolidation review tightened portable export provenance: Native
compares the portable arrays directly with the authenticated checkpoint arrays
and verifies the export producer's recorded implementation sources. Source seals
must be valid SHA256 strings; a null non-owner seal is no longer accepted. The
consolidated source passed 246 focused regressions (128, 101, and 17 respectively).
These offline corrections do not change the archived physical-run source epoch,
reopen its STOP, or retroactively create fresh physical evidence.

This campaign demonstrates resting-region acquisition and sustained support on
one layout, with actual learned Native closed-loop evidence. Earlier hand
unload/transfer positive probes failed loaded-foot slip before hand release;
they were never promoted into training qualification. Asymmetric foot authoring
is static-only. Loaded-edge physics, learned release/capture/transfer, recovery,
new-layout generalization, final scoped actor selection, inspected three-view
video, Stage3, and High-Level training remain unestablished. The current STOP
prevents further expensive work under this authority.
