# Macro 2 Research Results

## Outcome

The independent 48-active-hour Research Mode campaign performed real cold GPU
physics/PPO, checkpoint restart, actual inspected three-view videos, dynamic
hand/foot preparation experiments, and teacher-free movement training. It did
not stop on CUDA helper discovery or ordinary job failure.

The campaign ultimately hit a **genuine reliable-supervision-loss hard stop**
after a resource-lease publication gap exceeded its frozen 12-second recovery
window. Expensive execution ceased. Its sampled resources stayed within limits,
but that does not justify continuing without reliable supervision.

**Strongest learning evidence:** preparation training improved from 59.68% to
94.51% success among completed training episodes in its first/last blocks.
There is **no independent frozen evaluation of that interrupted prepare policy**.
Earlier frozen unloading policies scored 0/6. No learned hand release, foot
movement, unseen-layout generalization or naturalness is claimed.

Machine-readable counts/curves: [research summary](macro2-research-summary.json).
Policy: [Local Research Mode](macro2-research-mode.md).

## Architecture And Source

Research Mode is independent of every historical Supervisor. It uses fresh
authority `configs/macro2_research_mode_authorization_v1.json` and account
`outputs/macro2-research-mode-v1`, with 172800 aggregate active seconds. It has:

- One scheduled expensive/GPU-training worker, but **no fixed child-process cap**.
- No exact-command or compiler-argument allowlist. Verified process ownership,
  trusted local provenance and aggregate resource use replace those restrictions.
- Process trees, PID/start identities, executable paths, argv, CPU/RSS, optional
  native syscall traces, device memory/temperature/ECC and per-PID NVML evidence.
- Recoverable compiler/startup/crash/rollover/serialization failures after verified
  cleanup, with at most three unchanged failed config/source attempts.
- Diagnostic handling for novel trusted commands, child spikes, optional trace
  gaps and log rotation. No incremental list of CUDA argv exceptions.
- Genuine safety/resource/integrity failures and sustained mandatory-supervision
  loss remain hard stops. Existing artifact/NN/physics verification is retained.

Limits stayed at 8 GiB tree RSS plus 8 GiB available-memory reserve, 5 GiB
total-device VRAM plus 1 GiB free, and temperature below 83 C; stricter cgroups
win. Task quota V1 arithmetic is unchanged and charges actual configured rollout
horizons. Runtime includes startup, compile, Native/GPU work, rendering and cleanup,
not idle calendar time. Research failure classification does not rewrite history.

| Local Commit | Work |
| --- | --- |
| `20b3f50ddb76d218fd72495c16f7bfd5209cbb4c` | Independent Research supervisor/guardian and recoverable classification. |
| `31c386b` | Exclusive 48-hour authority and all 9110 preservation pins. |
| `ba57f59` | Explicit event-completed scientific tasks, measured-force comparator variants, wider exploration, actual camera inspection. |
| `f75d316` | Correct containment/metadata distinction, actual H16/H32/H64 research rollouts and restricted feasible curricula. |

Base commit was `f4c47ccde4dd9195b78ea64f93abf3240ffa9780`. Preactivation
source-inventory SHA256 was
`1a9224ca42fac7d79c2e87cf9e2a978d4c75aba3cd51f6fbe603b672b2fd9058`.
Final offline code inventory is 509 members, SHA256
`f8e1ced9abc0a6aae79c1fa0b70e8d63b0e9b285e308a5e73140ac8ab396312b`.
It includes a post-stop runtime-publication fix and was **not** physically
executed. Actual jobs retain their own full source ZIPs and source manifests.

## Cold GPU And Recovery

The previous strict system's two-application-process limit counted ordinary
compiler descendants. Its exact-executable/mode/argv admission then rejected a
serial `nvlink --version` discovery probe even without exceeding that cap. Those
historical STOPs remain untouched; the unidentified older PIDs remain unidentified.

The new first probe `29b1fe7ec47545dc934901244c0f936a` instead encountered a
real NVRTC error: its temporary-directory pathname was too long. It failed
recoverably, cleaned up, and did not stop the campaign. Short, job-owned
`/tmp/opencode/m2-*` compiler directories corrected that cause.

| Real Readiness Job | Result | Actual RL Transitions | Optimizer Attempts/Accepted |
| --- | --- | ---: | ---: |
| `36c6aad45f104db589fdddbf602c603e` | Cold H64/N2 physics, inference, PPO, checkpoint | 128 | 4/4 |
| `9b96472f83c2461683c24e2c0e7bcde9` | Fresh-process restore and another H64/N2 cycle | 128 | 4/4 |

Warp 1.17.0 used CUDA Toolkit 12.9 on the GTX 1660, sm_75. Captured modules
include MJX-Warp collision, constraint, forward-dynamics and solver kernels.
The first successful probe recorded 999 successful child execs: 996 assembler
compilations, assembler/linker version probes, and `uname -p`. All recorded exits
were zero; no new benign command caused an admission stop. The trace is evidence,
not a fixed-argv authorization table. Polling alone is not complete helper capture.

The interface is H8/636, 26-wide policy carrier with nine active task-space
channels, controlling 25 physical motors. Each probe made two explicit batched
inference calls in addition to rollout/optimizer forward passes. Those probes
are runtime diagnostics, not policy competence or ordinary training producers.

A subsequent current-Research cleanup-verification defect conflated disappearing
protected guardian metadata with worker containment after a zero-exit Native
success. CPU reproduction, safe current census, unchanged sealed results and no
recorded resource/integrity event supported an **append-only current-incident
review**. The exact original failing census was not logged and remains unresolved.
The original STOP, failed receipt and conservative 900-second charge were never
edited; no strict historical account was reopened. The guard now separates
ownership from diagnostic metadata, retries transient census gaps, verifies
after guardian shutdown and checks late hard events before finalization.

The later genuine supervision loss is separate, remains unresolved, and cannot
use that lifecycle-review path.

## Actual Video Evidence

Both actual comparison exports contain zero, independent positive and actual PPO
panels, with opaque walls and literal recorded physical states:

| Task / Job | Behind Climber | Rear Oblique | Side |
| --- | --- | --- | --- |
| Rest, `81015a09` | [MP4](../../outputs/macro2-research-mode-v1/81015a09b2164ec5a424a326dc7a0ffd/behind_climber-comparison.mp4) | [MP4](../../outputs/macro2-research-mode-v1/81015a09b2164ec5a424a326dc7a0ffd/rear_oblique-comparison.mp4) | [MP4](../../outputs/macro2-research-mode-v1/81015a09b2164ec5a424a326dc7a0ffd/side-comparison.mp4) |
| Hand unloading, `9078843f` | [MP4](../../outputs/macro2-research-mode-v1/9078843faf7a44b88c00a49a7838c30f/behind_climber-comparison.mp4) | [MP4](../../outputs/macro2-research-mode-v1/9078843faf7a44b88c00a49a7838c30f/rear_oblique-comparison.mp4) | [MP4](../../outputs/macro2-research-mode-v1/9078843faf7a44b88c00a49a7838c30f/side-comparison.mp4) |

Each is 1440x540, 360 H.264 frames at 30 fps, 12 seconds. The assistant used
image-capable reads on actual MP4-decoded images, not only configuration or
pre-encode previews. The primary camera shows the complete climber in front of
the wall; oblique/side views reveal hips, knees, arm extension and shoe/hold
relationship. Side-view self-overlap means complementary views are necessary;
small hand holds are tiny at overview resolution.

The positive unload endpoint freezes truthfully after its early success; PPO and
zero remain unsuccessful. All four contacts stay present: **unloading is not
release or target acquisition**. Full inspected filenames, frame scopes and
limitations are recorded in [camera inspection](macro2-research-camera-inspection.md).
The original sealed exporters' default pixel-verification flags were not rewritten.

## Physical Experiments

The unactuated root, real unilateral 80x190x36-mm BOX soles, manager-owned hand
grasps, torque/ROM/speed limits, friction and 10-mm/s loaded-slip limit were kept.
No root projection/wrench, foot equality, invented force, softened predicate or
wholesale rig redesign was used. Native/GPU retain different declared contact
cutoffs; independent task success is not bit-identical dynamics conformance.

The hand factorial isolated virtual-body preparation from support redistribution:

| Comparator | Original Full-Horizon Result | Causal Evidence |
| --- | --- | --- |
| None | Physically valid 12 s, task unmet | LH ratio about .892, target reference never feasible. |
| Body only | LF endpoint slip at 9.618 s | Target feasibility acquired; little unloading. |
| Support only | RF slip at 2.720 s | LH ratio about .533; target remained infeasible. |
| Combined | RF slip at 8.508 s | Acquired both goals, including a 1.712 s uninterrupted qualified window, then failed. |

Loaded-foot contacts contracted at the hold edge with ankle-rate bursts despite
little reference motion and no motor saturation. Contact-point velocity formulas
were checked and did not indicate a COM/reference-point bug. A measured-load
feedback candidate improved some stability but did not qualify full-horizon
unloading; negatives remain preserved.

New, explicitly hashed `completion_mode="event"` tasks complete after the
**unchanged** simultaneous .5-second physical goal window, rather than requiring
an already-complete primitive to keep changing references until 12 s. Old
full-horizon failures were not retroactively promoted. Event rewards/profile
contracts were versioned; no imitation targets were supplied.

| Current Reference Qualification | Native | GPU Positive / Zero | Scope |
| --- | --- | --- | --- |
| Hand unloading | 3/3 event successes | 6/6 versus 0/6 | Anchor, three postures; one later positive reevaluation was 5/6. |
| Hand geometric preparation | 3/3 accepted successes | 6/6 versus 0/6 | Anchor nominal/offset/heldout postures, exact full-END/ROM feasibility and source support. |
| Foot unloading | 1/1 event success | 6/6 versus 0/6 | **One asymmetric nominal pose**, six GPU repeats, not the whole family. |

Hand prepare completion times were 3.156/2.738/2.548 s. Idle zero control was
stable but never full-END feasible in any of its six worlds, so this is not
merely resting. The hand remained about 72.1 mm from its destination: preparation
concerns prospective reachability, **not arrival**.

The asymmetric raised foot starts failed strict endpoint slip at 5.670/5.834 s.
A fresh `research_nominal` bank preserved the exact parent nominal pose and
unaltered excluded entries/digests. It was independently requalified in Native
and GPU, without claiming six distinct starts or whole-family competence.
No foot PPO, actual release/transfer, loaded medial/lateral edging, or unseen
layout evaluation completed before the final hard stop.

## Teacher-Free Learning

No BC, demonstrations, teacher labels or positive-controller residual actions
were used. Positive controls established feasibility only. Movement profiles
after the event revision used scratch-compatible 636 inputs, nine active
channels, initial exploration std .5, and strict numeric/contract checks on
resume. Initial runtime/rest probes used the earlier .2 profile and were not
silently adopted as compatible movement checkpoints.

| Work | Completed Cycles | Actual Interactions | Optimizer Attempts |
| --- | ---: | ---: | ---: |
| H64/N32 hand unload, `3fb33e7f` | 18 | 36864 | 72, all accepted |
| H64/N8 continuation, `aeae840d` | 23 | 11776 | 92, all accepted |
| Finalized unload subtotal | 41 | **48640** | **164** |
| Separate rest baseline | 1 | 512 | 4 |
| Two readiness probes | 2 | 256 | 8 |
| Interrupted H16/N8 prepare, completed metric records | **141** | **18048** | **564: 531 accepted, 33 rejected** |

Known completed ordinary PPO is **67200 interactions**, plus 256 readiness
interactions, **67456 total known**. Hand tasks account for 66688. Including
readiness, 740 known optimizer proposals comprise 707 accepted and 33 rejected.
All BC counters remain zero. Exposure beyond complete interrupted metrics remains
unknown; no failed-job terminal counter receipt was fabricated.

Frozen unloading evaluation was **0/6** at checkpoints 18 and 41. The latter
was physically valid 6/6 and reached prospective feasibility transiently in 4/6,
but returned to full-support blend and had no qualifying unload window. Lower
work on those failed episodes is not an efficiency improvement. Unchanged
unloading continuation was stopped rather than consuming the allowance.

The material curriculum change trained full-END geometry preparation first and
used H16 to obtain more frequent optimizer feedback. The actual configured
horizon controls kernels and quota charges; strict legacy H64 semantics remain.

| Prepare Cycles, Zero-Based | Mean Reward / Transition | Success / Failure Events | Success Among Completed Episodes |
| --- | ---: | --- | ---: |
| 0-24 | -.644621 | 37 / 25 | 59.68% |
| 25-49 | -.391935 | 52 / 20 | 72.22% |
| 50-74 | -.491286 | 56 / 24 | 70.00% |
| 75-99 | -.394037 | 76 / 25 | 75.25% |
| 100-124 | +.560287 | 138 / 7 | 95.17% |
| 125-140 | +.512975 | 86 / 5 | 94.51% |

Total: 445 success/106 failure training events. These are changing stochastic
policies on nominal/offset training starts only; heldout training snapshots were
zero. Post-reset task summaries cannot attribute each terminal event to a source.
**No independent frozen prepare evaluation ran.** Neither these training rates
nor geometry feasibility alone establish a qualified learned skill.

## Checkpoints And Reproducibility

| Artifact | Meaning / State SHA256 |
| --- | --- |
| `aeae840d921a448481d27b7d406a8b03/checkpoint-0000000041` | Latest finalized hand state, 48640 cumulative interactions; `be76775281ed0c3f55ee04ac8b803afb2a1d019fc453f0fdd5fa923bcf0978dc` |
| `a787402aff1a4a0e81b2b0ec18209e5b/checkpoint-0000000169` | Latest durable partial state, 65024 cumulative interactions; `8bd589031caecb59c275b4956345184f6cda4f6280a10bba34e3762c0c6ec738` |

Paths are relative to the Research account. Checkpoint 169 contains its parent's
48640 plus **16384 new prepare interactions**, not 65024 new ones. Thirteen
additional cycles/1664 interactions are logged beyond its saved parameters.
Eight partial checkpoints contain 41 finite numeric arrays each and match their
manifest hashes. The failed job is not an eligible successful producer under
the current API; any future authorized import must verify its explicit ABI and
provenance. Dynamics state is not saved; resume uses fresh admitted resets.

Full curves are the sealed jobs' `metrics.jsonl`. Partial prepare metrics SHA256:
`d838ad47221c16a9fa5fbafc4a9b7e24db22f8124590ff38910441ee592b68ba`.
There is no scientifically selected best policy. The moving-task Native learned
adapter remains unsupported; historical learned Native rest evidence is preserved
separately, not relabeled as new hand/foot closed-loop competence.

## Final Hard Stop

Authoritative event:
`hard-events/46c48ae9bded4d20bc6bd22a1f456036.json`:

```text
Reliable resource supervision lost beyond recovery window
```

Last retained complete lease: boot clock 6394044.419183730. Its optional NVML
call took 1.4 ms and finished about 2.3 ms later. Peaks metadata was generated 20.644 s later, and the
guardian's sample log 31.389 s later. The recorded sample gap was 31.597 s,
beyond the frozen 12 s window. A living guardian and later publication of that
old sample are not fresh supervision.

This supports a prolonged post-sampling publication/persistence or scheduling
delay. Synchronous runtime JSON fsync and an orphaned progress temporary make
storage delay plausible; no guardian syscall trace identifies the exact blocking
operation. No specific GPU/driver failure is established. Ordinary `ptxas` and
`nvlink` launches were allowed, not the reason for stopping.

Cleanup verified an empty owned census. The job's terminal actual counters remain
null. A progress temporary precharged cycle 142 but proves no completion beyond
the 141 full metric records. Later PID absence and verified cleanup do not
resolve the genuine supervision gap or permit restarting this account.

An offline prospective fix removes synchronous fsync from ephemeral leases and
progress while preserving atomic replacement. Scientific result/source files,
checkpoints, authority and archive verification retain their durable I/O. The
fix passed a targeted regression but is **not hardware-qualified**, cannot cure
all possible scheduling/write stalls, and supplies no new execution permission.
Future control publication should be isolated from optional diagnostics/storage
and validated under I/O pressure without extending the safety window casually.

## Accounting And Integrity

- **41 terminal jobs:** 38 protocol successes, three failures, zero open jobs.
  Protocol success is not scientific success.
- **15392.798230247572 active seconds charged**, about 4.276 hours. The 157407.2
  arithmetic remainder is unusable after the genuine hard stop, not new credit.
- Known final-counter work plus separately observed partial work is at least
  121457 policy-decision charges and 775 optimizer charges, including static
  authoring. These are not all RL interactions; validation/evaluation use the
  decision counter too. Native exposure is 113861 intervals across 22 episodes.
- Final actual counters from the interrupted job are unavailable. Its reservation
  bounds remain 1056576 decisions and 32768 optimizer attempts; they are not
  actual execution counts. No cumulative checkpoint counts were double-added.
- Sampled peaks: tree RSS 4659531776 bytes, device use 1650458624 bytes, 49 C,
  minimum host available 18348703744 bytes. These are not unsampled guarantees,
  especially across the supervision gap. ECC/Xid unsupported/unavailable status
  is not a clean-health certificate.
- Offline audit verified **9110/9110 historical pins**, 41/41 terminal receipts,
  17612/17612 sealed artifact hashes, all 20837 members/CRCs in 41 source archives,
  and all 15 checkpoint state hashes. No integrity mismatch was found.
- All six historical strict STOPs remain unchanged. Frozen Macro 1 remains clean
  at `b20be17585041e6558db4be42f48ad0c7bb8a925`; its pinned ledger also matches.
- Initial Research checks passed 18 focused cases; event/physics-owner CPU suites
  passed 201 plus 11 comparator checks; scope/horizon checks passed nine cases and
  59 existing worker cases. Final offline Research suites passed **36 tests**.
  These do not replace the real runtime/physics/video evidence above.

| Immutable Current Item | SHA256 |
| --- | --- |
| Authorization | `76565a36500c2da75937fe0565eeba285af4f4e18153b8aec96ccdaa5382d5e9` |
| Ledger | `2b09f16385c30d34fe0d4a5829c5bc70687950b30f72d6736cb308452630b846` |
| Original lifecycle incident STOP | `1fd0435cb54c4ad2c073a684195a69a010a38fe1728452003f3bca1f2d7ae6ab` |
| Additive lifecycle review | `2c87078b6eb3acd85dcbbbd96f59b5ea7d4a66371f169aebff766fc94d990607` |
| Final genuine hard event | `a1decffea9fdbbfca28cec965eb2148213235cd60b455ee979f14cd88c3645c4` |

Hashes establish byte consistency, not WORM filesystem protection. Audits used
immutable/read-only SELECT-only historical SQL and archived sources as data.
No paid/cloud work, push, merge, unrelated Stage3 or High-Level training occurred.

## Next Scientific Priorities

1. With separate explicit authorization, qualify nonblocking safety publication
   under realistic I/O/scheduling pressure, then independently evaluate saved
   prepare checkpoint 169 before allocating more PPO.
2. If prepare competence survives frozen seen/heldout-pose evaluation, return to
   measured unloading and test actual hand release/transfer. Preserve the full
   stable-support and landing criteria rather than promoting geometry alone.
3. Train the declared nominal foot curriculum, retaining the two raised-start
   failures, then improve reference/pressure-patch control before expanding scope.
4. Dynamically qualify additional train layouts and genuinely unseen layouts.
   No current result establishes multi-layout learning or unseen-layout competence.
5. Extend Native learned observation/phase parity beyond rest; evaluate loaded
   medial/lateral edge forces and successful-task effort/work/jerk. Do not infer
   naturalness from lower torque or cheap failed episodes.
