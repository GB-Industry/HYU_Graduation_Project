# Grounded Hierarchical Campaign V4

Base: `6333498`. The user authorized one fresh local ten-hour campaign, twelve
standalone Native qualification starts, at most two application workers including
descendants, one GPU job, 4 GiB total process-tree RSS and 5 GiB GPU VRAM. The new
account retained the proposal's stricter one expensive worker, one compiler child,
>=1 GiB device free, stage budgets, fifteen-minute Native job cap and 26 total
Native episode cap. No paid resources, push or merge ran.

**Outcome:** the action-driven Native controller and matching measured-state
MJX-Warp controller now complete a meaningful whole-body target transfer. Matched
zero action does not. Learning has not produced a qualified replacement policy.
Attempted alternative contact choices remain unqualified. A new per-job runtime
hard stop ended all further expensive execution, including independent HL work.

## Resource Stop And Accounting

Authorization: `configs/macro2_grounded_campaign_authorization_v4.json`, SHA-256
`40a9be1681d20a097b7e45526b20566765b8127832d5c295c17494710fe23bda`.
Account: `outputs/macro2-grounded-campaign-v4`.

| Measurement | Result |
| --- | ---: |
| Aggregate verified process-start through cleanup | 5,237.062016 s, 1 h 27 m 17.06 s |
| Aggregate maximum / unused | 36,000 / 30,762.937984 s |
| Standalone Native slots spent | 10 / 12 |
| Application jobs | 17 |
| Completed PPO interactions | 1,957,888 |
| Completed PPO proposals / accepted | 956 / 956 |
| BC proposals / accepted / rejected | 200 / 100 / 100 |
| Resource hard stops | 1, per-job runtime deadline |
| Peak sampled tree RSS / total-device VRAM | 2.962 / 1.986 GiB |
| Residual learning / HL Masked PPO execution | Neither ran |

The final BC/PPO job, `3ec0869c4d8a4f7297d482846d8f86e4`, reached its watchdog
deadline, received SIGTERM and finalized failed with **`hard_limit=true`**. Its
charge is 1,796.008909 s of a 1,800 s cleanup-inclusive reservation. The persistent
halt is exactly:

```text
GPU watchdog: RuntimeError: Runtime deadline including cleanup reserve
```

The remaining aggregate hours and Native slots are **not permission to continue**.
No expensive job, resumed optimizer, standalone Native test or final policy
evaluation ran after this stop. There was no limit increase, charge refund, new
replacement account or halt clearing. The per-job stop is not an OOM and does not
resolve or exonerate any historical GPU halt.

Final halted ledger SHA-256:
`71d5de433b464a215250402112c480397f58774a9cfe529fc9b77e00dd0e139f`.
Peak sampled process-tree RSS and total-device VRAM are in the raw summary. Both
were below 4/5 GiB; sampling is not a continuous-memory proof. All old inventories,
the previous halted/closed ledgers and the frozen Macro 1 ledger were verified.

The killed worker did not publish its final in-memory `actual_resources` map.
The original failed job and conservative reserved counter bounds are unchanged.
Sealed metrics and the final non-periodic `checkpoint-0000000111` independently
prove 111 completed PPO cycles and 909,312 RL transitions. Its checkpoint has
544 optimizer attempts: 100 supervised BC steps plus 444 PPO proposals. No
optimizers run in the subsequent evaluation tail. No unseen evaluation success or
exact completed tail-decision count is inferred.

## Verified Supervisor

`scripts/grounded_campaign.py` implements one new canonical, source-bound account.
Reservations atomically check aggregate/stage runtime, one open worker, twelve
nonrefundable standalone qualification slots, and the stricter total Native cap.
Native training episodes would consume runtime and total episode quota, not
silently consume or reset the standalone qualification count. No such HL training
episode actually ran.

The independent pre-execution gate found a ledger-alias hazard: SQLite setup could
write through a ledger symlink or hardlink before rejecting it. The supervisor now
checks canonical directory, regular single-link ledger/journal files and old pins
**before every SQLite open/write**. The focused independent recheck passed all
seven alias/account probes. Synthetic tests also cover stage/aggregate caps,
nonrefundable starts, canonical Native/GPU commands, and launch-after-halt rejection.

The runtime watcher enforced the actual stop and verified cleanup. Historical
accounts were never opened for mutation.

## Native Positive And Zero Controls

Both controls use the same newly admitted BASE model, same C0 contacts, original
control reference, zero accepted initial rates, and identical two-second source
hold. Their recorded initial qpos, qvel, reference and clock match **exactly**.
No sparse state was adopted or physics restarted from a recording.

| Native control | Job | Result |
| --- | --- | --- |
| New support-intent teacher | `05769a9b6dcc468185612b9912853b7a` | Complete target transfer; END error **1.261 mm**; no physical failure |
| Zero action, same controller | `a270789c705a49b9b419abab06aaa705` | Stable twenty-second evaluation; no separation/touchdown/acquisition events; **150.995 mm** target error; no success |

Teacher lifecycle, Native seconds:

| Event | Time |
| --- | ---: |
| Actual source separation | 5.574 |
| Real low-force target touchdown | 10.522 |
| Applied / endpoint >5 N support | 10.764 |
| Persistent acquisition | 10.864 |
| Two-second loading and MOVE_READY | 12.764 |

There are 6,382 metered Native intervals including the 1,000-interval source hold.
The target transfer requires actual distinct target identity, <=10 mm END-site
error, valid source separation, applied/endpoint loading, acquisition, loading and
readiness. Clearance alone never awards success. Zero input retains support intent
at one rather than starting a clock-driven unload.

The maintained hybrid in the added-hold world also completes the original target:
`584a88092281437888c93db2eacba5b1`, 1.264 mm error and 6,414 intervals. This is a
separate geometry-bound witness, not qualification of its alternative target.

## Matching GPU Control And Observations

`gpu_target_env.py` uses the full 25-motor, free-root physical model and the new
26th support-intent channel. It does **not** use a source-posture three-contact
torque bank. At each active interval it derives:

- Actual admissible contact-point means, matching Native's allocation inputs.
- Current-pose point Jacobians from COM-centered CDOF and ancestry.
- Current-pose gravity bias, not a frozen pose or measured-velocity Coriolis guess.
- Constrained affine root-balance, foot friction-pyramid, hand-capacity and motor
  estimates using the Native Dykstra scheme in double solver arithmetic.
- Motor-only low/high-support torque blending controlled by the policy's retained
  allocation fraction. No planned reaction or root wrench enters physics.

Physics and actor data remain float32. The observation is the declared 362-feature
Native target-control ABI, including full body/goal/contact/reference information
and actual support-intent state. Absolute guide clocks are not policy inputs.
The old 500-feature GPU checkpoint is not reinterpreted.

CPU comparisons check actual Native Jacobians/gravity and three-/four-contact
projection algebra. Physical conformance then used a fresh integrated GPU source
and replayed **actual qualified Native actions**, never its poses or forces. This
is a control-conformance test, not a new closed-loop GPU expert or learned policy.

| GPU control | Job | Physical result |
| --- | --- | --- |
| First implementation | `d025a5112de8445fbc36ec7e14ba507a` | Program rejection from a single-world advanced-index shape bug; preserved and charged |
| Corrected, one-world Native action replay | `409b975f86a9402a9eb7bc0cb9638120` | Full success, **1.249 mm** target error, completion at the same total tick 6,382 |
| One-world zero action | `b5201797107846e480e66a94fe16761e` | No separation/success/failure; 150.996 mm error after twenty seconds; support fraction stays one |
| 64-world Native action replay | `2826b961c79a4c24b0e0d740c2ed1312` | **64/64** full transfers; errors approximately 1.249-1.251 mm; 1,001 support samples, zero failure codes |

The integrated GPU source differs from the matched Native initial qpos by at most
3.756e-6. Offline aligned observations have maximum reference-rate discrepancy
4.77e-7, joint-position discrepancy 7.34e-5 rad, and root-velocity discrepancy
5.09e-4. Foot-state force differences reach 1.177 N and hand-state differences
0.244 N. Raw target-contact candidate flags differ on five samples near touchdown;
Native default CCD and GPU analytic BOX/BOX are not bit-identical. Persistent
loading and final task completion nevertheless agree. A terminal required-support
observation flag discrepancy was corrected offline, not physically retested.

The 64 vectorized starts are near-identical instances of one task, not 64 heldout
routes or evidence of profile/target generalization.

## Actual Low-Level Learning

| Arm | Job | Sealed completed RL | PPO attempts | Outcome |
| --- | --- | ---: | ---: | --- |
| Scratch, original bounded latent | `3cdc979a4d1a4d1e8d54c3aeeb546864` | 1,048,576 | 512, all accepted | Frozen 0/64 both repeats; stable source stall, no separation, about 148.49 mm error |
| BC with transactional NLL initialization | `1c45de0c70fe4be5b449db09653f7586` | 0 | 0 | All 100 BC proposals rejected; correctly refuses scratch fallback |
| Full-range latent, supervised BC then PPO | `3ec0869c4d8a4f7297d482846d8f86e4` | 909,312 | 444, all accepted | Zero qualified training successes; hard-stopped during final evaluation tail |

BC is explicitly separate. The second initialization used 100 finite-checked
supervised action-MSE updates, not a PPO behavior-policy KL gate. PPO optimizer
moments were newly initialized after imitation, while BC/optimizer counters were
retained. Training action MSE fell from 0.02411 to 0.002422; held-out same-target
GPU action MSE was 0.002465. There were 53,900 supervised sample presentations of
539 Native training samples, not 53,900 RL transitions. Validation uses another
actual GPU conformance episode, not shuffled rows of the Native training episode.

The action-mean experiment addresses a real representational restriction: the
old latent cap maps through tanh to actions below about 0.964, while qualified
Native commands include full-scale requests. The alternative uses a standard
unbounded Gaussian latent followed by the **same bounded physical tanh action**.
No rate, acceleration, torque or ROM limit changes. Historical config/checkpoint
defaults retain the old latent cap.

Scratch's 32-cycle windows record 110, 140, 148 and 134 physical failures and no
successes. BC/PPO's windows record 2,883, 2,640, 2,445 and 1,051 failures (the last
window has only fifteen cycles), again no target successes. Reward improvement is
not promoted to skill success. A BC-only physical evaluation was computed before
PPO but its summary was held in memory until final return; it was not preserved by
the killed worker. **Its physical outcome is unavailable and is not claimed.**

Offline CPU checkpoint inspection, without an environment or optimizer, finds:

| Snapshot | Separate same-target action MSE | Joint-head RMSE | Support-intent RMSE |
| --- | ---: | ---: | ---: |
| BC-only checkpoint | 0.002465 | 0.05042 | 0.02313 |
| After 111 PPO cycles | 0.011879 | 0.10455 | 0.18858 |

These are action-fit diagnostics, not physical policy evaluation. They show that
small average imitation loss is not sufficient for coupled reference-rate
tracking, and PPO did not retain the expert's action fit. No residual/hybrid PPO
comparison or additional action-representation rollout was permitted after the
hard stop. The qualified replay prior and residual interface are implemented,
but their learning outcome is **not executed**, not a hidden success.

## Independent High-Level Alternatives

High-Level work did not wait for learned LL qualification. The campaign added
explicit single-option routes and nominal guide-segment mapping while preserving
the default successful route. A guide can rebase its initial accepted reference
at C0 without adopting a recorded state. New world/recipe manifests bind model,
physical profile, source/history, target and implementation identity.

Actual qualification attempts:

| Alternative | Result |
| --- | --- |
| Original LF target in the two-target near world | Qualified; same compiled model/source as the initial near alternative test |
| Further-left, lower LF alternative | Hits the unselected original target during transit; no target acquisition |
| Geometry-derived whole-shoe overflight, original tempo | Safely rejects because the measured full shoe misses its fade deadline |
| Same overflight at slower explicit tempo 0.85 | Same measured-exit deadline rejection; no fabricated transit completion |
| Forward LF target in another fixed arrangement | Stance RF contacts its unselected future hold; physical rejection |
| RH-first from original eight-hold C0 | Releases/separates, then reference-ROM failure before capture |
| RH-first with accepted-history hand refinement | Same reference-ROM failure, smaller target gap; still unqualified |
| RH-first with direct bounded-rate owner | Gets beyond numerical reference failure, then violates actual motor ROM; no capture |

The overflight correction is opt-in and derives one bounded scalar lift from
actual unselected hold geometry and full rotated shoe extents. It requires measured
full-foot passage before descent and does not extend timing silently. These are
reference-path candidates, not qualified branching skills. Both failed paths and
geometry rejection remain recorded. A flushed per-decision journal was added so
later planning exceptions retain partial physical observations.

The reference failure was reproduced offline at a valid braking history: a
rate-to-stopping-goal-to-rate round trip produced a goal of approximately
-5e-20 or -3e-16 rad at an exact elbow bound. The separately versioned direct-rate
owner uses the existing discrete speed/acceleration/braking envelope without that
round trip. It applies only machine-scale inward reference rounding; it does not
clip live poses, relax actual ROM, filter root state or move endpoints. Its physical
test subsequently failed **actual** ROM, which was retained rather than patched.

There is therefore still **no second qualified outgoing contact choice** from the
matched source. Profile-conditioned Masked PPO, no-profile learning and rule-based
planning comparisons did not run. A single surviving contact chain is not adaptive
planning evidence. Historical hybrid domains remain available as fallback; no new
profile-conditioned adaptation is claimed.

## Naturalness And Surviving Architecture

For the successful new Native transfer, the all-Native-interval QualityMeter
records 54.389 J absolute motor work, 10.823 J upper-joint work, and shoulder/elbow
RMS loads under the original limits. The actual root moves approximately +37.91 mm
X, +10.98 mm Y and +26.55 mm Z, confirming a whole-body task. Zero control uses
only 1.691 J over twenty seconds but does not perform the task; that is not an
efficiency win. Equality-force norms are not signed vertical support or muscle cost.

The box shoe, unilateral feet, friction, force/slip gates and grip/torque limits
were preserved. No prescribed foot angle, force-maximizing reward or foot
attachment was used. The prior loaded inside/outside-edging limitations remain;
no new sustained edging or learned naturalness improvement is claimed.

The strongest surviving architecture is the maintained Native hybrid and the
measured-state motor/support-intent controller now ported to MJX-Warp, with a
qualified whole-body control trace as a positive control. A learned replacement
and a genuinely branching contact strategy are still missing. Next work should
compare posture/reference-target action learning and qualified closed-loop hybrid
residuals on this valid task, not merely increase rate-PPO steps. New strategy
choices need whole-body planning/requalification rather than repeatedly warping a
legacy swing endpoint with incompatible stance history.

## Post-Stop Offline Fixes And Verification

The final checkpoint proves training ended before the watchdog kill. The code
reserved a fixed 240-second evaluation tail, which was insufficient. A concrete
additional defect was found: frozen terminal worlds could continue invoking
physics and constrained support allocation inside scans, even though outputs were
discarded. Constrained-solver runtime can vary; no full runtime profile of the
killed tail exists, so this is a supported contributor, not an exclusive cause.

Offline future-code fixes now:

- Skip native physics/controller work when all worlds are frozen, and disable
  unresolved allocation iterations for terminal worlds in mixed batches.
- Evaluate in fixed 32-decision chunks with measured headroom checks, explicit
  incomplete status and flushed progress instead of one uninterruptible tail.
- Reuse parameterized evaluation kernels and publish BC-only/frozen summaries
  immediately, rather than keeping them until final job return.
- Preserve the same hard watchdog limits; cooperative budget stops do not clear
  or bypass this campaign's resource halt.

These changes passed CPU math/fake-owner tests only. **They were not GPU-tested
after the hard stop**, and no failed or incomplete evaluation was rerun.

The new supervisor was independently verified before heavy execution. Post-stop
verification uses only guarded nonphysical tests, CPU JAX math, read-only artifact
hashing and CPU checkpoint inference. Final artifacts and test counts are listed
at closeout below. Macro 1 and all prior closed ledgers/halts remain unchanged.

Final post-stop checks passed **202 tests**: 153 guarded Native construction,
reference/controller/branch/session/accounting contracts and 49 CPU-JAX learning,
kinematic/allocation and terminal-work tests. Native integration was fenced;
fake-owner optimization is not physical RL. These checks do not qualify the
changed evaluation code on GPU or authorize resuming the account.

The final focused rerun passed all eight support/terminal/evaluation-headroom
regressions, including the corrected terminal observation assertion. Read-only
verification checked all 107 sealed files and 19 historical inventory pins,
parsed the 239-row CSV and SVG, and confirmed the halted ledger hash unchanged.
The frozen Macro 1 worktree is clean. No owned campaign worker or GPU compute
process remains.

## Reproducible Artifacts

- [Raw closeout](../../outputs/macro2-grounded-campaign-v4/analysis-v2/report.json),
  SHA-256 `095600fc21fc253f3753d740f94a9386e5e2e823ad9060b37c777f14a247e51a`.
- [Learning curves CSV](../../outputs/macro2-grounded-campaign-v4/analysis-v2/learning-curves.csv),
  239 fully flushed completed PPO cycles. These rows do not assert a completed
  final evaluation; failed/incomplete job state remains in the ledger.
- [Reward curves](../../outputs/macro2-grounded-campaign-v4/analysis-v2/reward-curves.svg),
  separate scratch/BC panels; no reward-only success claim.
- [Offline CPU policy inspection](../../outputs/macro2-grounded-campaign-v4/analysis-v1/policy-imitation.json),
  SHA-256 `7215d2b180af87db3b93b56bb07cc7150bee55e23f8bae2595857f4c6f476e78`.
- Native and GPU request/config/source inventories, all positive and negative
  results, partial journals, BC data, frozen initializations and checkpoints remain
  in their original job directories. Intermediate source inventories are retained;
  final offline-fixed source is not claimed to match every experiment bit-for-bit.

`scripts/summarize_grounded_campaign.py` verifies sealed files using an immutable
read-only SQLite connection. It never clears or updates the runtime halt.
`scripts/inspect_grounded_checkpoint.py` explicitly selects CPU inference and
performs no optimizer/environment call. The old 512-world OOM and every earlier
halt remain untouched.
