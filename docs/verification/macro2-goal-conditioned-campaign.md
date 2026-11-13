# Goal-Conditioned Stage 2 Results

## Outcome

**Stage 2 is incomplete and Stage 3 is not ready.** This independently authorized
campaign performed substantial real teacher-free learning and physical evaluation,
but did not produce a qualified learned foot-release policy.

- Eight finalized training jobs record **2,199,552 RL interactions**, **1074
  rollouts**, **4296 optimizer attempts**, **4290 accepted**, **6 rejected**, and
  **zero BC attempts**. Parameter initializations do not inherit interaction counts.
- The strongest evaluated bilateral partial policy is canonical-LF checkpoint 155
  from `ac4ad24237094de284b7798bd6d4d990`: approximately **71-86% actual force
  relief on both feet**, with support and hard limits preserved in eight frozen
  episodes. It still has one target contact, approximately 46-92 N of load, and
  nonpositive separation.
- Across five frozen PPO evaluations, **0/36 qualify unloading**; 35/36 complete
  physically valid horizons. Partial force relief is not genuine release.
- Independent GPU controls qualify compact bilateral release and supported rest.
  These are feasibility/maintenance controls, not learned-policy success.
- Actual Native closed loop executes 27 actor calls before a hinge-speed failure.
  Neither measured Native run qualifies physical conformance.
- Broader layouts and several goal classes remain unqualified. No learned
  multi-layout or unseen-layout generalization is demonstrated.
- Four existing videos compare recorded zero/positive/PPO states, front and side.
- Launcher interruption during mixed rest/release training triggered a sticky
  watchdog STOP. The account is **HALTED**, irrespective of unused arithmetic time.

Account: `outputs/macro2-stage2-goal-conditioned-v1`. Short job IDs below are unique
prefixes. Machine-readable evidence is in
[analysis-v1/report.json](../../outputs/macro2-stage2-goal-conditioned-v1/analysis-v1/report.json),
with training/evaluation/qualification CSVs and a saved-reward curve. That curve is
not physical qualification or evidence of convergence.

## Terminal Halt

Interrupted job `37088a191cb6450ca3123b72f93f1518` has this immutable STOP:

```text
Stage1 watchdog: Stage1 stopped or launcher died
```

The launcher was interrupted while training was active. The guardian stopped the
owned execution; the row is ledger-`failed`, `hard_limit=true`. This is an
ownership/watchdog hard stop, **not evidence of an RSS, VRAM or temperature
exceedance**. The recorded launcher/worker/watchdog PIDs were absent at offline
reconciliation. No open or uncertain reservation remains. No physics, optimizer,
GPU work, Native execution or rendering followed the STOP.

The ledger contains **47 jobs: 43 succeeded and 4 failed**. A succeeded diagnostic
worker can still report scientific physical failure. There is no
`POLICY_SELECTED.json` or `CLOSED.json`; the STOP was not cleared or converted into
a normal closure. Charged active runtime is **59,216.275895 s = 16 h 26 min 56.28 s**,
including failed work and cleanup, against an 86,400-second maximum. The nominal
27,183.724105-second remainder is not a refund or permission to resume.

## Committed Interface

The reviewed interface was committed before expensive activation:

| Identity | Value |
| --- | --- |
| Movement interface commit | `ce5f2a1a5b849eb66639592a396668501b61fc12` |
| Interface Git source tree | `d89a6d131765f527e067cd1fb162c38b5db90dba` |
| Fresh supervisor/adapter source base | `0719edba3a745bfce34b1fce8a0e2300c005b246` |
| Base source-inventory SHA256 | `5e3d567508b453c8b596ce8b3af320b0f10aaee88aa5ba969be5ca9bf3c376f1` |
| New authorization commit | `a47e644` |
| Canonical-LF implementation | `595b853` |
| Versioned progress-reward ablation | `851a22a` |

Each reservation archives its exact source inventory, normalized configuration
and source/config fingerprint. The **47 archives contain 21,049 source members**.
Edits occurred only between sealed reservations. The historical quota drift was
not repeated: the new six-counter formulas remained frozen at
`goal_conditioned_stage2_quota_v1`, version 2. SQLite short-read, bounded-lock,
startup, concurrent-lifecycle and immutable-quota regressions preceded activation.
See the [protocol](macro2-goal-conditioned-protocol.md) for the execution contract.

The actor has **718 features**: 47 goal/phase/readiness features plus the retained
671-feature physical/controller state. Goals identify the foot and either a
prospective next contact or a declared pelvis region. Target positions, normals
and frames are body-relative. Catalog admission requires every source/goal pair.

Implemented action choices are full 25-hinge rates plus support intent, three
signed absolute posture goals, and three signed posture rates. Actual PPO here
uses **three active posture-rate channels**, not 26 independent learned motors.
The primitive retains analytic coordination and bounded internal motor impedance;
its reduced authority is explicit. It is not a named climbing technique. The
full-motor comparator failed physical qualification and was not silently trained.

No universal supportward reward, fixed arm penalty, hip-angle penalty or named
joint trajectory was added. Actual contact, slip, ROM, actuator and speed gates
remain. Feet are unilateral, not equalities; the free root remains unactuated.
The 80 x 190 x 36 mm BOX shoe and known Foot Edging limitations are unchanged.

## Compatibility

Old 459/635/671-feature checkpoints remain independent baselines/evidence, not
718-feature actors. The legacy 671 GPU zero/positive probe reproduces six genuine
releases, but does not execute a learned old-policy comparison. Historical
force-only/direction-qualified scores are not pooled with this new task.

Canonical LF is a distinct 718-feature ABI. It reflects RF observations, including
goal geometry, before normalization; LF observations remain bitwise unchanged.
Actor commands map back exactly once. Physical state and contact identities are
never mirrored or projected. Pure/CPU-JAX tests cover independent mirrored goals,
frames, supported limbs, histories and action signs; real canonical qualification
subsequently passes eight compact start/foot episodes.

The compatible learned **left** actor was strongest here and initializes the new
canonical-LF actor. This does not claim GPU validation of the older 671-feature
learned-right initializer; that remedy remains unexecuted. Variants 1/2/3 copy only
authenticated hidden/actor parameters and observation statistics, reset
critic/std/optimizer/RNG/counters, and record
`PARAMETER_INITIALIZATION_NOT_RESUME`. Frame/reward migrations have finite exact
contract allowlists. Variant 0 remains exact resume. No demonstrations or BC labels
enter the PPO objective.

## Physical Qualification

Full unload still requires **both applied and endpoint evidence**: normal and
resultant force <=1 N, **strict gap >0.2 mm**, zero assembled target contacts,
legitimate other-three support and **>=0.5 s continuous stabilization**. Loaded-foot
slip remains <=0.01 m/s; root linear/angular and hinge speed limits remain 0.1 m/s,
0.5 rad/s and 1 rad/s. Rest/recovery require all four supports. Temporary clearance
does not qualify the whole task.

Prepared source support plus either a complete zero four-contact hold or a
measured >=0.5 s all-four-support stable window under the independent controller
establishes source controllability before release. Later zero-controller failures
remain failures; this does not weaken learned-release criteria.

| Control / Job | Positive Result | Scope |
| --- | --- | --- |
| Legacy 671 / `e6eb0225` | 6/6; 5.400-5.402 s release windows; final gap 4.374-4.525 mm | Aggregate source gate still false |
| Movement718 absolute / `e721f96d` | 6/6; 3.406-3.608 s windows; final gap 6.2095-6.2834 mm | Aggregate gate false: heldout RF source hold fails |
| Signed rates / `eb14f482` | 6/6; goal-qualified | Initial training admission |
| Canonical LF / `830abc71` | 8/8; goal-qualified; 5.400-5.402 s windows | Both feet, three source postures, repeated nominal pair |
| Supported rest / `514dd33e` | 8/8; 9.998 s goal-ready window | Maintenance, not unloading or learned acquisition |
| Mixed rest/release / `83263f64` | 16/16; all 12 source/goal declarations qualified | Eight unload and eight supported-rest episodes |

Successful release controls have zero target force/contact at both epochs. The
millimeter numbers above are final gaps, not window minima. Canonical-830 window
minima are approximately 0.2022-0.2121 mm, still above the strict 0.2 mm threshold.

Simultaneous constant commands initially fail. Measured-feedback sequencing helps
the independent comparator without gating PPO actions or supplying teacher
targets. An always-live foot-servo ablation is physically worse and is withdrawn.
All failed variants and exact source versions remain preserved.

## Teacher-Free Training

All finalized jobs below complete normally as `COOPERATIVE_STOP`, publishing
checkpoints before their deadlines. Counts are job-local. Actual settings are
32 worlds, H64, 0.2 s policy commands, 0.02 s motor decisions, 0.002 s physics,
LR 0.0002, two epochs and two minibatches.

| Job | Initialization / Profile | Rollouts | RL Interactions | Accepted / Rejected | Final Checkpoint |
| --- | --- | ---: | ---: | ---: | ---: |
| `c15cb119` | Fresh baseline, std .2, entropy .001 | 72 | 147456 | 288 / 0 | 72 |
| `c1671f55` | Exact baseline resume | 70 | 143360 | 274 / 6 | 142 |
| `4d1d3590` | Variant 1, std .5, entropy .01 | 155 | 317440 | 620 / 0 | 155 |
| `101a89c9` | Exact high-exploration resume | 154 | 315392 | 616 / 0 | 309 |
| `ac4ad242` | Variant 2 canonical-LF initialization | 155 | 317440 | 620 / 0 | 155 |
| `e34330b9` | Exact canonical resume | 155 | 317440 | 620 / 0 | 310 |
| `10970cfa` | Exact canonical resume | 156 | 319488 | 624 / 0 | 466 |
| `9cf142a5` | Variant 3 reward-only initialization | 157 | 321536 | 628 / 0 | 157 |
| **Finalized subtotal** | **Zero BC** | **1074** | **2199552** | **4290 / 6** | |

Baseline learning is conservative. Higher exploration improves LF relief but not
RF. Canonicalization makes relief bilateral; later continuation regresses rather
than converges. Versioned `progress_v2` replaces recurring partial-force credit
with potential-based progress/terminal cancellation, increases sustained-goal
credit and keeps a fixed physical-failure penalty. Physical criteria do not change.
It does not solve release and is not continued unchanged.

### Interrupted Mixed Catalog

`37088a19` resumes canonical checkpoint 155 with a qualified rest/release catalog.
It is interrupted after **4624.424696 charged seconds**, without a final worker
result/resource receipt or independent frozen mixed-policy evaluation.

Seven periodic checkpoints and 115 complete log rows remain. Their bytes are
listed in the failed row's terminal artifact inventory and hash-checked; this does
not make the job a successful producer or its counters finalized. The analyzer's
`unsealed_training_observations` means **nonfinalized training evidence**, not an
assertion that no terminal inventory hashes exist.

| Observation | New Rollouts | Optimizer Attempts | RL Interactions | Meaning |
| --- | ---: | ---: | ---: | --- |
| Checkpoint 267 minus sealed source 155 | 112 | 448 | 229376 | Current snapshot lower bound; no final receipt |
| Complete log prefix | 115 | 460 | 235520 | Current log lower bound; zero truncated-tail bytes |

These overlap and must not be added. Neither enters the finalized subtotal; the
full campaign training total remains unknown in the receipt-based audit. No
partial checkpoint is selected, qualified for reuse, evaluated after STOP, or used
to reopen the account.

## Frozen Evaluation

Weights and normalization are frozen for each matched zero/positive/PPO
evaluation; failed episodes stay in every denominator. Eight-world tests repeat
the nominal pair, not eight distinct postures. Heldout postures share the anchor
layout and are not unseen-layout tests.

| Evaluation / Policy | Episodes | PPO Physical / Task Success | LF Relief | RF Relief |
| --- | ---: | ---: | --- | --- |
| `16032e96` / baseline 142 | 6 | 6 / 0 | 6.6-10.2% | 2.2-7.2% |
| `720e0cde` / high-std 309 | 8 | 8 / 0 | 60.0-64.9% | -1.0-0.03% |
| `4258df04` / canonical 155 | 8 | 8 / 0 | **71.6-85.7%** | **71.6-85.7%** |
| `9c5c3cf4` / canonical 466 | 8 | 8 / 0 | 29.0-73.5% | 29.0-73.5% |
| `0cbff146` / progress 157 | 6 | 5 / 0 | -3.7-38.4% | 33.3-38.4% |
| **Total PPO** | **36** | **35 / 0** | | |

All 36 PPO rows have zero current and maximum unload windows. Canonical-155
retains approximately 46-92 N at one contact, with gaps about -0.201 to -0.106 mm.
The failed progress-ablation row's zero endpoint force is not release. The
strongest partial snapshot is retained as a reference, not selected/promoted.

Its manifest SHA256 is
`49e98e654f5635a6024c89e3763ecd9c958f28bff8e19a3544d18d2f408f075c`;
its state SHA256 is
`2b057a5419bff82d9b01830b16dd80ae84152cb7e491cd6d10820c5021b35cf5`.

## Contextual Quality

Direction and temporary arm loading are not universal errors. Quality comparisons
require successful, physically valid, task-matched strategies. All 108 declared
comparisons are signature-matched but **0/108 are eligible**: zero and PPO do not
complete unloading. Lower cost of an unsuccessful stationary controller is not an
efficiency win; task completion alone would not prove naturalness either.

Canonical-155 per-episode means follow. These are descriptive measured costs,
**not rankings of equivalent successful strategies**. Failed/short rows remain.

| Metric | PPO LF / RF | Zero LF / RF | Positive LF / RF |
| --- | --- | --- | --- |
| Arm absolute torque integral, Nm s | 282.4 / 282.4 | 144.1 / 144.1 | 626.8 / 832.2 |
| Leg absolute torque integral, Nm s | 2196.2 / 2196.2 | 1877.2 / 1877.2 | 2139.7 / 2843.3 |
| Arm normalized absolute integral, s | 4.396 / 4.396 | 2.713 / 2.713 | 8.608 / 11.409 |
| All-motor normalized squared integral, s | 9.744 / 9.744 | 7.729 / 7.729 | 14.203 / 19.000 |
| Mechanical work, J | 18.929 / 18.928 | .890 / .890 | 5.911 / 7.859 |
| Filtered squared-jerk integral, rad2/s5 | 16796 / 16692 | 6224 / 6194 | 11239 / 13250 |
| Actual task duration, s | 10 / 10 | 10 / 10 | 7.570 / 10 |

Per-motor torques, group peaks, saturation, work, raw/filtered jerk, hip/joint and
pelvis/foot configurations, trajectories, forces, slip and friction-demand traces
remain in the original records. Phases distinguish preparation, actual contact/load
transition and stabilization. Frozen PPO never qualifies unload transition or
stabilization. Rest does not falsely claim unloading. No universal configuration
scalar is invented: `final_stable_quality` remains unknown.

## Layouts And Goals

Three independent cold starts are authored for each changed layout, not teacher
trajectories, with 15 optimizer calls per changed bank. The wider training candidate
and independent validation candidate have different actual hold geometry/normals/
heights and geometry IDs. Both fail sustained qualification and do not train.

| Independent Positive Scope | Task Success | Limitation |
| --- | ---: | --- |
| `wide_stagger15` / `db321d43` | 6/8 | One slip and one invalid contact |
| `validation_offset15` / `8947865d` | 0/8 | Code 10: wall intersection or lost nonmoving-foot stance |
| Free 26-action comparator / `d3f9cd6b` | 0/8 | Loaded-foot slip; not a trained full-motor policy |
| Near-hold class / `df24cea4` | 8/8 | Overall diverse catalog is unqualified |
| Cross-body class / same job | 6/8 | Two infeasible/ROM failures |
| Wide outward class / same job | 0/8 | Slip/recontact; no full window |
| Supported rest / `514dd33e` | 8/8 | Four loaded supports; maintenance only |
| Perturbed recovery / `1be8f6f3` | 6/8 | Two RF failures precede the pulse |

Validation-layout controls separate the selected foot but fail whole-body safety
at 8.070-8.162 s; temporary release is not success. Successful recovery controls
experience a 0.100 s pulse. The failed RF cases stop at 0.134 s, before its 2.0 s
start, so they do not establish perturbation-induced failure.

No unsupported class enters PPO. Non-anchor training and final selection/test
remain fail-closed; learned release never satisfies progression. No random child
trains, no frozen heldout-layout learned test runs, and anchor pose variation is
not generalization. Mixed rest/release training begins only after complete catalog
qualification but has no frozen evaluation after its interruption.

Prospective contacts are not new collision objects or Stage 2 landings. Outer-
reach/region checks are necessary preparation evidence, not complete future ROM,
collision, capture or support certification. The primitive's reduced authority
and contact/backend fragility limit these results; they do not prove fundamental
rig infeasibility or that named techniques are required.

## Native Validation

| Job | Scope | Native Intervals | Task Intervals | Actor Calls | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `835eec4a` | Setup attempt | 0 | Unknown | 0 | Fixture/provenance equality error |
| `e12fa983` | Independent positive control | 3609 | 2359 | 0 | Physical failure |
| `8a4f96f6` | Frozen 718 actor, actual closed loop | 3914 | 2664 | **27** | Physical failure |

The setup mismatch is corrected by binding actual XML/model/profile/scene fields
rather than provenance dictionaries or tuple/list encoding. Subsequent diagnostics
execute real integration through the metered guard. Known Native integration is
**7523 intervals**, with three nonrefundable episode charges. Full qualification
would require 6250 preparation/task intervals and the full 5000-interval task.

Positive control reaches a maximum goal-ready window of **0.110 s**, then fails
stationary-foot slip (0.013891/0.016300 m/s), hinge speed (1.381110 rad/s), and
support. Learned inference fails hinge speed at **1.039455 rad/s**, with zero
goal-ready window. Root speeds are below their caps in both last intervals;
these are not root-speed exceedances.

Actual closed loop uses noncanonical high-std checkpoint 309 through sealed export
`69a9f48af7024805b474e0bae5cca5a2`, not canonical-155 and not command replay. Native
preparation is independently reached, not matched GPU initial dynamics. No command-
replay episode ran. Canonical Native/export remains explicitly unsupported. No
full-window conformance or Foot Edging improvement is claimed.

## Comparison Videos

The comparison uses canonical-155, evaluation
`4258df0446a645709fa20498f67c74c4`, with zero/positive/PPO panels. Existing receipts
verify H.264/yuv420p, **1440 x 540**, **30 fps**, **300 frames**, **10 s**.

- [LF Front](../../outputs/macro2-stage2-goal-conditioned-v1/91af9a8d37ce40149e8af89dca92b1f3/front-comparison.mp4)
- [LF Side](../../outputs/macro2-stage2-goal-conditioned-v1/91af9a8d37ce40149e8af89dca92b1f3/side-comparison.mp4)
- [RF Front](../../outputs/macro2-stage2-goal-conditioned-v1/7df61a89261f40ccb685b44da95971b0/front-comparison.mp4)
- [RF Side](../../outputs/macro2-stage2-goal-conditioned-v1/7df61a89261f40ccb685b44da95971b0/side-comparison.mp4)

Only literal recorded physical states enter rendering, with labeled terminal
freezes and recorded contact labels. It performs zero physics, actor or optimizer
calls, does not recompute display forces, and claims no Native conformance. Display
clock checks handle native-substep termination and float32 drift without state
interpolation. Failed timing proof and a soft two-second ffprobe timeout remain
accounted for. The opt-in ten-second query bound changes no safety monitor, hard
job deadline or historical default. All successful videos predate STOP.

## Resource Integrity

| Saved Sampled Peak | Actual | Authority |
| --- | ---: | ---: |
| Aggregate process-tree RSS | 4147126272 bytes, about 3.86 GiB | 8 GiB |
| Total-device VRAM | 2437939200 bytes, about 2.27 GiB | 5 GiB plus >=1 GiB free |
| GPU temperature | 51 C | Hard stop at >=83 C |

These are saved samples, not continuous isolation guarantees. Initial host/cgroup
checks establish 67,369,472,000 bytes capacity and at least 32 GB available; the
8 GiB available-memory reserve remains mandatory. One GPU worker/two application
process rules are inherited. Setup, compilation, Native diagnostics, failures,
videos and cleanup share the one account. ECC is unsupported, not measured zero;
XID monitoring is explicitly unavailable.

All **2043 historical pins**, all **47 source archives** and members, and terminal
artifact inventories are verified read-only. SQL is `mode=ro&immutable=1`, SELECT-
only; no stopped-account supervisor API is used. Analysis does not promote partial
work to a successful producer or mutate ledger, STOP, authorization or old reports.

| Preserved Item | SHA256 |
| --- | --- |
| New ledger | `de9d4bea3fc4978939db27a68868fccb3e7252b17eb185202010230852f3c8f4` |
| New STOP | `98bc96bac5d9d92c97446efae611dc6748c89bc0551370fa4c65729f950364c8` |
| New authorization | `004d967ff0e064d4a26f369f5313c1131b7f56d2b60bb51e9cfd6876fd304df5` |
| Previous long ledger | `673ae3099704a1bdecdee4877ce172e277f68b53d5d35f28dbf79998facdc562` |
| Previous long STOP | `f5d42cbd90cb11438eb94cc65819271436cd4503b5b91cde643f987f3cd93f15` |
| Earlier Stage 2 ledger | `59c057d1b086d3a9c50d30c906513dadc28c3d2a2420c60fbe89e979183cd7dd` |
| Frozen Macro 1 ledger | `7d71762f7a521e4b002c8b38fd20c3ce452f1e7a2cecc0b29ff17ba90f621185` |

Frozen Macro 1 stays clean in its original worktree. No push, merge, paid cloud,
Stage 3 Foot Transfer or High-Level training ran. Earlier closed/stopped accounts
and their unused allowances remain untouched.

## Offline Verification

The final affected regression groups pass **734 tests**:

| Group | Tests | Scope |
| --- | ---: | --- |
| CPU-JAX goals, canonical reflection, controllers, frozen policy/Native packing | 234 | Fenced fake owners and pure arithmetic; no real physics |
| Workers, portable/Native adapters, videos and interrupted-evidence analysis | 262 | Fake backends, synthetic checkpoints/accounts and CPU initialization math |
| New/legacy supervisors, quotas, worker lifecycle and analysis | 238 | Temporary accounts and bounded CPU process toys; no campaign execution |

Stale Native test fixtures were brought up to date with explicit ABI metadata,
the pure reward descriptor and complete PPO profiles; production guards were not
weakened to accept incomplete fixtures. All 47 archived configurations and quotas
also match current pure validation without supervisor initialization or mutable
account access. Whitespace checks pass. These post-STOP tests and immutable audits
are not new physical evidence or authority to resume the campaign.

## Readiness

Implementation, compact-control feasibility, substantial teacher-free training,
canonical mapping, independent evaluations, Native closed loop, videos and the
preservation audit are delivered. **Learned genuine release, sustained learned
three-point support, learned multi-layout generalization, successful learned
recovery, Native conformance, selection and Stage 3 readiness are not delivered.**

The limiting evidence is conservative partial-relief learning, later regression,
unqualified broader controls/layouts, and Native whole-body safety failures. Goal
features alone do not establish useful next-contact-specific coordination. More
unchanged PPO or automatic Stage 3 training is not justified by these results.
The final watchdog STOP independently prohibits further expensive execution,
regardless of a proposed engineering fix.
