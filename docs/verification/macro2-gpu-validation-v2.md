# GPU RL Validation V2

Date: 2026-11-05. Base: `8e73233`. This is a runtime assessment, not qualification
of a complete learned climbing agent or financial approval.

## Final Disposition

**The new account is HALTED after confirmed CUDA OOM at 512 environments.** No
GPU dispatch occurred after that failure. Fourteen supervised jobs consumed
854.612302 of the separately approved 1800 aggregate active seconds: 13 succeeded,
one failed, zero uncertain. Unspent time is not permission to retry after the stop.
No paid resources, uploads, provider mutations or full-route Native campaign ran.

All 12 historical ledger/authorization/stop-file inventory entries retain their
original bytes. This includes the previous GPU halt and ledger SHA
`b7b7f00e00824aadbad22fc7864a69c9b2ebe4a25c1d2fb3d86a3376918ada11`.
The original failing v2 job, charge and five artifacts remain unchanged. Its
original supervisor receipt says `hard_limit=false`; that historical fact was
not rewritten. A separate evidence-bound resource-stop entry now blocks admission.

V2 ledger SHA256 after stop:
`8f507ca361a5f13cfa3309ac0b3feb90ce01b4cd9a477d84001eb2b808a960bd`.
Stop receipt SHA256:
`e5666a3e8f16a1f0060f73a3faebd682ac48ed37256805ba1767616d386c75df`.
Receipts and raw measurements remain under `outputs/macro2-gpu-validation-v2/`.

## Independent Supervisor Gate

An independent CPU reviewer reproduced three defects before new authorization:
Linux exit teardown can expose empty executable/argv before zombie state;
self-guardian cleanup could leave a token-free helper alive; and cancellation
could race with launch and release admission while a worker remained running.

Fixes bind each monitor query to its exact Popen/PID/start/executable/argv and a
bounded completion deadline, clean other guardian-group members while preserving
the guardian long enough to seal, and enforce cancellation's unstarted precondition
inside the same state-writing transaction. Unknown helpers remain failures; empty
executables are not generally whitelisted. RSS is sampled before waiting.

A separate independent re-verification passed the original real CPU reproductions,
exec/identity controls, parent death, cancellation ordering, cleanup and fail-closed
tests before `macro2_gpu_validation_authorization_v2.json` was created. The real
empty-executable test observed 52 exit samples without false helper-cap failures.
These results demonstrate a corrected race, not the identity or innocence of the
previous campaign's unidentified helper. All 14 new GPU jobs passed monitoring
without a helper anomaly; the last failure was a distinct CUDA allocator error.

## Corrected Physics Owner

The environment is now `boulder_gpu_motor_v2`, with versioned observation layout,
grip lifecycle and loading-clock contracts. Native CPU, old controllers, geometry,
friction, limits and archived results are untouched. GPU retains analytic BOX/BOX.

Two contact tests found real migration bugs, not controller tuning opportunities:

- Terminal capacity/geometry failure marked done but left hand equalities active.
  Native releases those sampled invalid grips. GPU now releases them as well,
  keeps applied-force/fatigue evidence, and refreshes the terminal observation.
  An explicitly pre-depleted one-interval stress changed GPU active equalities
  from two to zero, matching Native; both fatigue counters advanced exactly once.
- Capture facing had the wrong sign. Native compatibility compares `-site Z`
  against `-outward`, equivalent to positive `site Z dot outward`. The old GPU
  direct dot against outward incorrectly rejected valid palms. The corrected
  helper is tested against the Native scalar function and exercised by actual
  GPU owner capture at a cold detached recorded target pose.

Historical sparse recordings are reused only as **cold diagnostic initial states**:
zero solver warmstart, literal pose/velocity/activation, sample-held controls and
explicit phase flags. They are not complete dynamics checkpoints, continuations,
reproductions of the original successes or new qualified episodes.

## Contact Evidence

BASE and +5% tests span unloading, source separation, touchdown, loading, grip
release, near-capture and captured configurations. Each matched window contains
16 native 2 ms intervals, across widely separated points of the recorded route.
Total CPU integration across all repeated diagnostics/isolated fixtures: 5342
intervals, not a full-route qualification run.

| Final comparison | BASE | +5% |
| --- | ---: | ---: |
| Maximum joint position difference | 2.93e-5 rad | 3.30e-6 rad |
| Maximum hinge velocity difference | 0.00674 rad/s | 0.00140 rad/s |
| Maximum foot normal force difference | 0.755 N | 0.0368 N |
| Maximum hand reaction difference | 0.544 N | 0.291 N |
| Maximum stamina difference | 4.43e-7 | 4.61e-7 |

Supporting decisions matched in these windows. BASE retains a strict raw-slip
comparison failure: 0.002638 m/s versus the declared 0.002 tolerance around a
touchdown/contact-presence disagreement. It is not silently passed or loosened.
On mutually loaded >5 N support, representative slip differences are about
1.5e-6 to 4.4e-6 m/s. First target-contact indices matched in the reported windows;
manifold/presence differences remain. No complete climbing parity is inferred.

Capture probes reject the too-far state (BASE gap 1.336 mm, +5% 1.020 mm), and
admit the cold detached target state (BASE 0.0551 mm, +5% 0.0578 mm), matching
Native candidate geometry/capacity admission. Actual GPU owner capture succeeds
with post-interval failure code zero. These are isolated mechanical-owner probes,
not a learned transfer or demonstrated skill-history qualification.

Isolated 1.2 kg rigid-shoe fixtures use the actual compiled shoe box dimensions
and contact parameters, not a full humanoid:

- Touchdown plus 2.418 continuous seconds of real >5 N, nonslipping loading matched
  Native/GPU; maximum normal-force difference 9.70e-5 N and position 6.65e-9 m.
- Low-friction coefficient 0.2 with an initial 0.25 m/s tangential velocity produced
  slip in both, then stopped. Maximum normal-force difference 0.00124 N and
  velocity difference 4.19e-5; neither backend used an attachment or support force.
- Depleted-grip release matches Native after the lifecycle correction. The failed
  pre-correction comparison is preserved separately.

Key evidence: BASE transitions `1a38210ea86847ed837a97d6116e125b`; +5% transitions
`cc10b27c42fa45f8bb480cf85e30849b`; corrected shoe/grip fixtures
`4f274c5eacb9439b962082252f4f562b`; failed old grip lifecycle
`f55072962eb446a9b3c56be3d0612eb5`.

## Actual Learner Throughput

GTX 1660 6 GiB, final analytic collision configuration, nominal 50 Hz decisions.
These rates include on-policy rollout, inference, observations/contact/reward,
resets, an actual Adam proposal and reporting overhead. First cycle is excluded
from steady rates. One epoch/minibatch per cycle is a performance/validation
configuration, not the proposed substantial PPO hyperparameter comparison.

| Workload | Worlds | Horizon | Accepted PPO updates | Steady decisions/s | Simulated s/real s | Peak tree RSS / total VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| BASE, WARP | 16 | 32 | 3 | 454.0 | 9.08 | 1.942 / 1.254 |
| BASE, staged graphs | 16 | 32 | 3 | 341.9 | 6.84 | 1.740 / 1.251 |
| BASE | 64 | 128 | 6 | 1767.4 | 35.35 | 2.018 / 1.412 |
| Command/release/reset mixture | 48 | 64 | 4 | 1388.6 | 27.77 | 2.287 / 1.264 |
| Three morphology buckets, 16 each | 48 | 64 | 4 | 576.6 | 11.53 | 2.332 / 1.293 |
| BASE | 256 | 128 | 6 | 3292.5 | 65.85 | 2.086 / 2.266 |
| BASE repeated evaluation | 512 | 128 | Not accepted as a complete run | CUDA OOM | Not reported | 2.162 / 3.058 sampled |

Staged mode was slower here and was not selected by assumption. Profile buckets
share a conditioned policy and combined on-policy batch, but execute separately
compiled models; this is not arbitrary heterogeneous model mutation in one batch.
Small buckets pay considerable launch overhead. The phase-mixture run contains
16 real speed failures/resets; its steady snapshots had no detached-hand or
separated flags remaining. It does not establish sustained capture-heavy or
whole-route throughput. Later stimulus/event instrumentation is offline-only.
Rows bind their actual development source snapshots in requests, not a claim of
one byte-identical final revision. The completed 256-world run includes both grip
corrections; earlier rows predate some fixes. Post-OOM allocator/evaluation/accounting
mitigations were not GPU-retested.

At 256 worlds, average steady rollout was 9.938 s versus 0.00812 s for the actual
Adam update; rollout/contact physics dominates. Collection tracing/compilation
was 16.979 s, update compilation 4.116 s, separately recorded from execution.
One-core CPU use was about 100%. Boundary synchronization and warm capture times
are explicit in results, not attributed to the physics kernel alone.

The six completed learner runs contain 273408 actual RL transitions and 26
accepted PPO proposals, plus 12 separate guard proposals. Checkpoint state and
inference restoration passed. Device probes rejected excessive-KL and nonfinite
proposals without committing parameters or moments. Stance success alone is not
learning advantage: the admitted preload baseline already stabilizes stance.

Deterministic checkpoint evaluation at 64 worlds reported maximum repeated qpos
difference 7.75e-6 and return difference 0.000201. Evaluation is not bit-exact.
Current code checks both runs for finite/abort status and declares tolerances
2e-5 qpos / 0.005 return; these stricter checks were CPU-tested after the OOM,
not GPU-retested. Reusable training kernels avoid recompiling every checkpoint
segment. The new deterministic evaluation API never resurrects completed episodes.

Completed 256-world learner: `8004dbf7d37c432c832fc9c5f7749bae`, result SHA256
`ab79d519115b6e8485a3df7f7178ed4b6f3ca33609cd6bdb17c51a414ce07268`.

## Allocator Blocker

Job `f61a4f609a2e4777ac2fff343f98c192` logged **CUDA error 2: out of memory** during
the second `execute(env.reset())` evaluation statement. That statement includes
reset and evaluation; the exact forward sub-operation is not identified. The
stack shows a WARP capture miss allocating collision scratch: 65536 entries times
8 bytes equals the failed 524288-byte allocation. It is not a contact-buffer
overflow. A checkpoint and eight charged proposals were retained; this is not
a successful 512-world training/evaluation benchmark.

WARP capture keys include buffer addresses and retain up to 32 captures per
callable. Changing addresses, retained training/first-evaluation buffers, pool
fragmentation and transient peaks are source-supported candidates, not a proven
complete root cause. JAX recognizes `memory_fraction=0.30` with preallocation off;
that does not define whole-device usage or explain Warp's separate allocator.
Sampled VRAM below 5 GiB proves neither continuous cap compliance nor ample
allocator headroom at failure.

The original classifier missed the wrapped `Failed to allocate ... cuda:0`
exception, despite the raw log saying OOM. No job was dispatched after it. An
append-only stop was added from sealed evidence. Classification now handles
wrapped/chained allocation failures and MemoryError, and latches before receipt
writing. Independent CPU verification confirms restart-sticky admission blocking,
idempotency, earlier-halt preservation and original artifact/charge preservation.

Policy-decision accounting was deferred in that failed run, so reported zero is
not zero exposure: reserved upper bound is 589824 submissions. Future code charges
submissions at each boundary. Offline-only mitigations release redundant rollout/
guard/full-evaluation state and reuse the evaluation input. They are not a GPU-
validated memory fix. No allocator fraction increase, larger batch retry or new
authorization was used. A new reviewed grant is required before any GPU retest.

## Deployment And Learning Levels

`deploy/gpu/` pins Python 3.12.13, uv 0.11.26 and the complete CUDA/JAX/MuJoCo hash
lock. Static preflight, CPU-masked default planning, SSH bootstrap shell syntax,
source-bundle allowlists, checkpoint recovery and fake-provider lifecycle tests
pass. Local Docker permissions were not bypassed. Image build, remote startup,
SSH transfer and actual stop/destroy remain untested; base tags/OS apt state are
not immutable digest/snapshot locks.

`vast_pilot.py` defaults to no credentials/mutations and has no rent/start/upload
method. Future execution requires separate paid approval, fresh quote, exact
instance identity, verified fees, host keys, active independent timers and verified
retrieval. Pull occurs before provider stop removes SSH. Failure stops owned GPU
use but does not destroy unverified data; storage may keep billing. A positive
credit balance or Python exit is not a financial cap or provider auto-TTL.

Public price was reverified at 03:41:16 UTC: offer 59028907, RTX 3060 12 GiB,
$0.0603333/h including 30 GB running disk. The 22-hour/20 GB down/5 GB up envelope
is $1.39895 before unverified taxes/fees/stopped uplift, with a $7 maximum proposal.
Those unknowns are not assumed zero; finance verification remains false. No
financial approval or rental is requested while the resource gate is unresolved.

High-Level graph observation, rule/no-profile comparators, masked categorical PPO
loss/transactional update and asynchronous SMDP option primitives are implemented
and CPU-tested, not trained on GPU. Full HL training is gated on frozen validated
LL skills. BC export to the modern ABI and the Native policy-observation adapter
remain unimplemented; no imitation or old checkpoint is silently substituted.

See the [integrated campaign](../superpowers/plans/2026-11-05-macro2-hierarchical-training-campaign.md)
and its versioned JSON for LL scratch/BC/residual and HL Masked PPO budgets,
evaluation cadence, stopping rules and explicit remaining gates.

## Offline Verification

Final selected regression runs passed 228 tests: 42 CPU JAX/environment/hierarchy/
validation math tests, 122 supervisor/deployment/dispatch/artifact tests, and 64
existing export/renderer tests with Native integration guards and zero violations.
These are not the full repository's Native physical qualification suite. The
independent reviewer separately reproduced the exit-teardown, cancellation and
self-cleanup controls before authorization, then verified the final resource stop
read-only and confirmed no subsequent job or live owned process.

The new account runner is `scripts/validate_gpu_rl.py`; its authorization and all
sealed requests bind the separate 30-minute scope. It currently refuses new
reservations because of the resource stop. Do not copy commands into another
directory/account to evade it. Local file/code preparation, CPU math tests and
public read-only pricing GETs after the stop are not GPU retests.
