# C core contracts remediation

Base `34bb0878cd63f0516a497b609a65382795305636`, branch `feat/c-core-contracts`.
The source audit is the sibling Connected tree's `outputs/architecture-audit-34bb087/AUDIT.md`
(SHA-256 `b13fbb54309c379523bfa3cb815eaf114b54096e088db0f7ec643b8657364997`).
This is Recommendation C: consolidate the boundary, not the carriers. No real PPO
decisions or BC fitting were performed; no historical outputs were regenerated in
place. Training and high-level integration remain gated.

## Boundaries

```text
Before: carrier tuple -> cached batch endpoint -> copied carrier / old observation
        rollout stats + actor -> checkpoint state hash (manifest mutable)
        readiness summary -> queue

After:  owner step -> applied / endpoint / current -> named tread measurements
        specialist phase gates -> live outcome -> validated forward-only refresh
          -> explicit request and fresh admission -> new observation -> next action
        fixed raw-input policy -> policy digest; manifest + state -> checkpoint identity
        pinned evidence rows + reviewed route/cap -> receipt -> live preflight -> queue
```

| Layer | In scope | Not interchangeable |
| --- | --- | --- |
| Plant and physics owner | Same directional grip, actual Toe-v1 meshes, free root and 27 bounded hinges. Actual Native and Warp solves. | No forced contact, reaction injection, collision removal, or switch between owners in a live episode. |
| Contact measurement | `TreadKinematics` carries per-pair manifold/touch/invalid/load, peak row-point normal approach and tangent, sole pose. Native and Warp share the predicates, not the reducers or solver internals. | Loaded tangential slip is a separate guard. A margin-only, zero-load manifold is not a geometric touch, but can still disallow a phase. |
| Controller and task | Historical release/reverse/Connected specialists remain; core Connected opts into v2 and covers release-only or connected. Reverse landing has a v2 probe only. | Trim, servo, rewards, fatigue and joint/reference histories stay with the appropriate owner/carrier. Same vector width is not an ABI. |
| Live skill | `LiveEndpoint`, `SkillRequest`, `LiveSkill`, `LiveOutcome`; same-owner transfer role change only for the verified RF pair and retained contacts. | Not a serialized bank, a planner, a new skill, a Track B adapter, or a policy checkpoint. |
| Training and evidence | Explicit policy, checkpoint and physical-evidence identities; queue gates exact route/cap. | A controller witness is not a learned result; a static receipt check is not attestation. |

### Measurement and live continuity

Applied is the interval's start solve; endpoint is the solve on the advanced
state; current can alias endpoint or reflect a contact update. Where the row is
new, evaluate the pre-step rigid-body velocity field at its measured point and
project onto its oriented normal. This includes angular motion. v2 measures even
force-free touching rows. It tests both speeds against 10 mm/s on onset; a
force-free or absent predecessor re-arms the next check. The latch is per pair,
not a persistent identity for changing individual mesh rows under continuous
load. Per-row loaded slip still vetoes above 10 mm/s. Nonfinite or inconsistent
touch records fail closed. Operational invalidity is reported separately from
physical guards; existing support, unexpected-contact and ROM faults can take
precedence over impact (code 7).

Connected unload requires the seated manifold in all epochs, less than 20% of
frozen reference for 0.10 s, then zero raw source load, zero manifold and more
than 0.2 mm clearance for 0.20 s. Advancing phases require clean ticks; crossing
checks actual arrival and approach-to-load needs positive load. Stabilization
starts after full ramp and requires at least 12% BW (about 82.404 N), valid support,
calm/retained grip and tread-center registration within 3 mm and 2 degrees across
epochs for 1.0 s. The historical motor aim is not the acceptance target. v1 used
a registration center shifted by (-2, -7) mm in tread coordinates; the two
acceptance disks do not intersect. The absence of a v2 pass does not establish
that any original lane bypassed touchdown.

An endpoint is an in-process full batch in fixed lane order. It binds the exact
owner object, model and contact contract. A refresh checks shape, flags, anchors,
finite inputs and owner identity, forwards without stepping, then checks the
result. Integration, time, anchors, active grippers, stamina/timers and reference
and rate history are preserved; any writes to solver warmstart/history are
restored while keeping refreshed derived quantities. Different solves need not
reproduce derived quantities bitwise. Raw state has no unforgeable origin tag;
the producer supplies live provenance, which is not cryptographic attestation.
The session does not autoreset. Return admission rebuilds the roles, measurements
and observation, preserves the incoming controller history and drops the reset
bank. The diagnostic first action was explicit feedback, not a learned policy.
v2 records the evaluated phase separately and checks consumed phase and physics
clock continuity; this is not a signed chronology or complete per-row event log.

## Zero-update results

Reports are local under `outputs/c-core-verification/`. Some probes precede the
final continuity instrumentation; none is a schema-2 readiness input. RF is the
moving right foot; LF is the retained left foot.

| Report | Result |
| --- | --- |
| Historical Connected train/development | 24/24 each over two IDs per split; roughly 123 mm peak RF excursion, 6.210 s, 102.3 N, 1.0 s historical dwell, 18.8 mm minimum LF wall clearance, 9.13 mm/s peak reported slip. Historical return 0/2 before separation (about 25.08 N source vs 20.45 N gate, ~10.005 mm/s aggregate slip); no original failing row. |
| `release-dev.json` | Core improved-release 2/2 at 1.230 and 1.204 s (542/543); hold 0/2 as intended. Mixed live/frozen selective reset preserved live integration, reference, rate and observation. Two refreshes preserved integration and contact history bitwise; derived-geometry tolerance was used. |
| `connected-dev-final.json` | Unchanged aim 0/2, both reach 8.3 s without a guard fault. About 99.90 N destination, but 6.593 mm canonical lateral error and no dwell. Fresh first approach about 8.17 mm/s; peak reported slip about 9.57 mm/s. Hold 0/2 as intended. |
| `alternate-40.json` / `ankle-off.json` | Compiled 40 mm recess: 0/2, ~6.60 mm canonical error, ~100 N, late code 2 at 8.128-8.132 s; exact row unrecorded. Ankle-off: 0/2, code 1 at 4.052-4.058 s, ~11.4 mm/s peak before destination loading. This removes both prior and clearance control. |
| `alternate-40-inspect.json` | Instrumented 40 mm replay, also 0/2 but not bitwise matched. Case 502 repeats code 2 at 8.132 s: endpoint row 0 `resting_wall_geom` / `left_toe_shoe_geom`, 34.95 N, depth -9.44 um. Case 503 faults earlier at 5.226 s: endpoint row 2 `geom_rf_release_destination` / `right_toe_shoe_geom`, 37.42 N at 10.1837 mm/s. These rows identify the inspected run's faults, not the uninstrumented run's exact rows. |
| `diagnostic-handoff.json` | Moving only the probe's commanded aim gives 2/2 corrected forward passes, 0.140-0.148 mm terminal error. Live rebind preserves inputs and reproduces incoming observation (`atol=2e-7`, `rtol=1e-5`). Both returns fail in unload, code 1. Lane 1 endpoint row 11 `geom_left_foot` / `left_toe_shoe_geom`, point (-0.17216143,-0.01548008,0.45716405) m, depth -0.3759 mm, ~171.154 N, slip 10.0012766 mm/s. Entry/ending clocks ~10.662/11.216 s and ~10.672/11.224 s. A frozen-lane debug callback can reflect discarded work after that lane ended. |
| `scratch-touchdown.json` | Actual Warp scratch contacts in two lanes: zero-force touch followed by loaded rows (83.157/84.357 N), rejected at measured 50 mm/s. Velocity and solve inputs are counterfactual; not an integrated controller episode. Actual Native contact fixtures also test zero-force touch, recontact, valid low-speed onset and invalid or missing evidence. |
| `reverse-v1/report.json` and `reverse-v2/report.json` | Same Warp reverse-loading developmental cases 302/303. Historical 2/2 at 2.366/2.542 s. v2 touch approach about 5.94/5.41 mm/s, peak destination load ~94 N, no qualifying dwell, then code 2 unexpected load at 4.818/4.788 s. There is no accepted landing live handoff from this probe. |
| `native-tread-v2/report.json` | Native hover admission succeeded; descent stopped at 5.656 s, unexpected `resting_wall_geom` / `left_foot_geom` load in endpoint/current. Different fixture/controller from Connected, so these runs cannot establish backend parity. |
| `track-a-core-positive/evals/20261209T091208Z-68520ee0371e/result.json` | Actual production CLI/worker on Warp, improved-release development positive feedback 2/2; zero optimizer attempts/training interactions and zero phase/clock discontinuities. The result is not a receipt. SHA-256 `cacaea4907def45d63778126aa456fa0da8577848d2ca61f14bbcbe63c22e8db`. |

Matched no-update timing: GTX 1660, same compiled Connected model, seed, identity
normalizer, 16 worlds x 8 decisions, three warm synchronized collects, all 50
physics intervals active per decision, zero resets. v1 **116.99 decisions/s**
(5,849 active lane-ticks/s), core **114.63** (5,732/s), about 2% lower in this one
small batch; collect compile 28.29 vs 32.55 s. Warm 16-lane fresh refresh median
3.96 ms host wall (checks and sync included), outside collect timing. No large-batch
extrapolation or warm PPO claim. Historical, differently configured 8,192-decision
collects were ~819/s (256x32), 962/s (512x16), 588/s (128x64).

Selected local report SHA-256s:

| Artifact | SHA-256 |
| --- | --- |
| `connected-dev-final.json` | `1cc3cd0f0b3c9474c336be50ac874992f682f715e657b1e5041faa1d9a067d19` |
| `release-dev.json` | `cdfbf7eb3c940cf607028d0f37277bb9d1bcd28a6d8660cf385b820d3af6082e` |
| `diagnostic-handoff.json` | `6a7064d2a527a4fa8dd279532fc78ad752bccdd8510404f51e5d6395917deb78` |
| `scratch-touchdown.json` | `c087265add7615a65a48ee3ea92fcba9a7083965133b3d271193381939e203bc` |
| `alternate-40-inspect.json` | `acac67c392a1bbeeadd86433f0f6ea525bd5088dcef907a5418acc4a3ec9b3a4` |
| `paired-no-update.json` | `5aa335a1618c7a2eb9915db13ed93b3a39b9fc38b688bb54b52c31132fb3b4f6` |
| `reverse-v1/report.json` | `ca9d11dad4ef675f1af731262e56342cf05644df8f1826144713d789ba22146a` |
| `reverse-v2/report.json` | `42b160dc7f1a35d2f924508a2654edeb1f531aedad0eb9f44b4956a66f98c222` |
| `native-tread-v2/report.json` | `5e29513988fde56f68ee5a250383ba303c42a73b060e67b57709f93b0a358387` |

Default Connected compiled model SHA-256 is unchanged:
`a41bbb4400501fd6611811bc7e5e9b0cb5e730c6b0b9b544b799c6762d1dc44b`.
Historical reports remain in the original Connected worktree:
`outputs/c-connected-verification/{train-interventions,dev-interventions,return,alternate-40,no-clearance}/report.json`.

For local reproduction from the core tree, use the Python and GPU setup in the
[queue protocol](../c-connected-queue.md), set `JAX_DEFAULT_MATMUL_PRECISION=highest`,
`XLA_PYTHON_CLIENT_PREALLOCATE=false` and BLAS/OMP threads to 1. Set
`JAX_PLATFORMS=cuda` for Warp, or `cuda,cpu` when using `--inspect` to capture
original fault rows. Select new output paths: `probe_c_core_contract.py` runs
the unchanged witness by default; `--family improved_release --hold` compares
release controls, and `--diagnostic-aim --return-attempt --inspect` is the
separate handoff diagnostic. Use `probe_c_reverse_loading.py --bank development`
with and without `--corrected-tread` for reverse loading, and
`probe_c_landing.py --corrected-tread` for Native. `benchmark_c_diverse.py
--env connected-pair --worlds 16 --horizon 8 --repeats 3 --no-feedback` runs
the paired no-update collect (supply `--gpu` and `--output`).

Final targeted CPU runs: 18 policy, live-state, Native fixture and release-gate
tests; 22 connected queue/evidence and benchmark tests; 16 legacy transfer queue
tests passed, with the `pidfd` stop-signal test skipped. These suites include
mocked transport/worker cases and do not substitute for the Warp runs above.

## Policy, checkpoint and evidence identity

`unified_c_core_connected_v1` (`core_connected`) uses observation
`c_contact_aware_transfer_obs_v2` (196) and the existing 40-coordinate action
descriptor `c_contact_aware_transfer_action_v1`. `frozen_identity_v1` passes raw
values with no centering, scaling or clipping and requires canonical all-zero
stats leaves. It is not a calibrated fixed normalizer and never merges observations
outside the PPO KL transaction. Historical running stats and checkpoint ABI are
unchanged. The reject-all action regression compares deterministic and same-key
sampled actions, not just actor parameters. No cross-version resume or BC for core.

The core effective `policy_sha256` covers action semantics, observation binding,
actor, exploration and frozen normalization; it is not a critic/optimizer/run
digest. A checkpoint binds those additional fields with separate manifest and
state pins. The worker restores from one verified byte snapshot, checks lineage,
Adam and counters, and publishes digests with the checkpoint and `latest.json`.
Without independent CLI pins, pins inferred from local files are consistency
checks, not external provenance. A resume uses new admitted physics, not exact
replay of the previous simulator state. See the [operator protocol](../c-connected-queue.md).

Historical attribution is separate: [loaded-release attribution](c-release-attribution.md).
On the exact readmitted cohort, actor-only and stats-only swaps did not reproduce
the aggregate Gaussian improvement. Case 420's success also appeared with the
final actor and scale-only stats on the same draw; the six extra case-421 successes
required final actor and full final stats in that cohort. This is not evidence
for PPO alone. An identity-normalized pilot is a different experiment.

## Audit dispositions

| Item | Disposition |
| --- | --- |
| P1 (high) | Core touchdown corrected and checked with actual Native and Warp scratch rows. No claim about a bypass in historical passes. |
| P2 (high) | Same-owner refresh and no-reset return implemented and exercised. Standalone reverse live-bind, isolated versus staggered first-policy-control equivalence and successful unchanged-controller handoff remain unqualified. |
| P3 (high) | Shared tread semantics and canonical target applied to core Warp and optional Native/Warp landing probes. Not a matched Native Connected acceptance campaign or proof of parity. |
| P4 | Stricter core phase/dwell and restored-admission checks. Local v1 controller retained. |
| P5 | Deferred controller feasibility and general backing-distance/derivative model; no changes to plant or motor authority. |
| P6 | Named role loads, evaluated phase, continuity check and selected original-epoch fault rows. Generic row provenance for every guard remains open; instrumented runs are not reconstructions of unobserved rows from earlier runs. |
| L1 (high) | Fixed raw-input normalizer and action stability under rejection for core. No retrospective change to running-stats experiments. |
| L2 (high) | Core manifest/state snapshot pins and effective policy identity. Historical state-only reader remains for old artifacts; only independently recorded pins establish exact identity. |
| L3 | Shared broad collector/evaluator duration, termination and callable contract validation deferred; not a new cross-carrier guarantee. |
| L4 | BC representability and attribution work deferred, core remains teacher-free. |
| L5 (high, legacy H8) | Deferred: invalid mapper parity concerns the optimized H8 integrator, not core Connected. Do not infer H8 safety or parity from these runs. |
| L6 | Scalar std floor and power-loss directory durability outside current behavior change; no durability guarantee. |
| E1 (high) | Schema-2 route/evidence/hash/runtime checks, reconstruction and live physical gate implemented; tamper paths exercised in tests. No production-qualified receipt/handoff published and no conditional launch. A qualifying evidence producer with full provenance and both banks still needs verification. |
| E2 | Mixed blocked in code; do not use combined reward cost as a timing proxy. No campaign promotion. |
| E3 (high) | Scope limited to paired case readouts and descriptive development. Two IDs per split are one hold pair, not diverse targets. Preregister distinct geometry/capability and a one-shot final bank before research claims. |
| S1 (high) | Interface for C carrier only. Track B Native/Macro 2 remain benchmarks with incompatible physics and policy interfaces; no planning or integration justified by failed return. |
| S2 (high) | Relative pinned readiness links and source/runtime version inventory; local reproduction only. Archive still in sibling worktree; no portable evidence bundle, fresh install/container or native binary/driver attestation. |
| S3 | Named measurement/live seams consolidated; no wholesale migration of specialized loops or legacy episode schemas. |
| S4 | Targeted pytest math/mock/Native/subprocess checks and separate real Warp witnesses. No complete-repo or backend parity claim. |
| R1 | No reward retuning; need paired success, guarded time/work and coverage before interpreting learning. |

Recommendation: keep both conditional pilots parked. Next physical work should
check canonical targeting and retained LF slip with a separately reviewed
controller revision, before gathering any qualifying evidence. Do not relax
physical gates to restore old pass counts.
