# Track A First RTX 5090 Benchmark

**RTX 5090 works with the pinned CUDA 12 stack and highest JAX matmul precision.
This implementation gained only 1.26x at six worlds and 1.18x at twelve versus
the GTX 1660. Do not book a production training run on this evidence.**

## Instance, deployment, and teardown

Vast instance `62621049`, machine `148957`, datacenter `406325`;
`vastai/base-image:cuda-12.8.1-auto`. Verified one RTX 5090, SM 12.0, 32,607 MiB
visible VRAM, driver `580.178.04` (CUDA 13.0 driver capability), 16 logical
CPUs, about 30 GiB host RAM (`free`), and 50 GB container disk. The dashboard
identified the CPU as a Ryzen 7 7800X3D. The runner applied visible container
memory limits; sampled available RAM was materially lower than the host reading.
Provider rental maximum was December 14, 2026 at 15:00 UTC.

SSH used an existing host pin, strict checking, and the local default Ed25519
identity; no new host trust, agent forwarding, or credential transfer. The
archive SHA-256 `3cba9d5c968f799b41ef5a6925e0f98005031ac3f5889b58865128c1194e5f0b`
matched locally and remotely, and all 154 extracted files verified against
commit `1ea3d8f00a885f9d3d8eb6415e8b957a25e0db67`. CUDA 12 lock installation
and `pip check` passed without substitutions. Actual Warp 1.17.0 reported CUDA
toolkit 12.9 and `sm_120`; JAX/jaxlib/CUDA plugin 0.8.2, MuJoCo/MJX/MuJoCo
Warp 3.14.0 and Optax 0.2.8 were the pinned versions. JAX and Warp kernel smoke
passed before running Reach20. The tested archive remains unmodified.

Provider-reported running total was **$0.50259259/h** ($0.49333333 compute,
$0.00925926 allocated storage, already included); storage listing
$0.13333333/GB/month and ingress/egress each $0.00520833/GB. The instance
started at 02:53:21 UTC on November 26. After recovery, Vast accepted
`destroy instance 62621049` around 04:01 UTC; a subsequent direct SSH probe
was refused. Total elapsed rental was about **1 h 8 min**; runner active time
was **2,935.19 s**. Stopping early avoided renting idle time to reach a target
duration. Estimated running cost was **$0.57**, or **about $0.59** including
an allowance for roughly 4 GB ingress and artifact egress. These are estimates,
not invoice or post-destruction storage confirmation. The authenticated instance
CLI was local to the destroyed container; dashboard confirmation remains prudent.
No replacement instance, push, or merge.

## Six-world smoke and precision diagnosis

Default precision was a **physical failure** despite finite raw actions,
rewards and Adam proposals. Each of 576 learner transitions terminated after
one 2 ms interval with reward -1; all six restored-policy eval worlds failed on
step one with `mapper_valid=false`, zero valid fraction, finite input actions,
and valid measured support. The worker's nominal 12.90 transitions/s is a
failure-loop rate, not a hardware comparison. The failed runs and checkpoint
are retained but excluded from scaling and learning.

Using `JAX_DEFAULT_MATMUL_PRECISION=highest` alone, with the same package,
initial checkpoint, dependencies, seeds and original guard predicates, fixed
the degeneracy. Strict FK/orientation checks in the mapper are precision
sensitive; this A/B test identifies the effective setting, not a particular
lowered GPU instruction. No physical tolerances or capture/stability logic were
weakened. The launcher now exports the tested setting, and the benchmark
refuses to quote a rate or scale up when all warm transitions average one
physics interval or less.

The corrected smoke executed 576 PPO transitions, accepted 12/12 proposals,
and averaged 99.65 physics intervals per warm transition. Fresh-process
restoration of checkpoint 23 completed six cold evaluation worlds:
**1/6 stabilized transfer, 4/6 physically valid**, two forbidden recontacts,
and no first-step mapper collapse. This is runtime and physical readiness,
not a learning-improvement claim. Smoke configuration: benchmark template
H32, three cycles, N6, with `--benchmark-evaluate`. Local N6/N12 comparisons
use the same task and PPO benchmark recipe; precision/device differences are
not a pure isolated hardware ablation.

## Scaling and bottleneck

Three cycles per shape, H32, frozen staged20 start, same observed reward and
controller contract. Warm rates exclude cycle one, and use synchronized real
rollout collection and end-to-end update timing. Changing world count changes
the PPO batch size; these are throughput tests, not equal-sample learning curves.

| Worlds | PPO transitions | Warm physics intervals/s | Warm PPO transitions/s | Job-inclusive transitions/s | Charged job time | Speedup vs local |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 576 | 280.4 | 2.810 | 1.788 | 322.23 s | 1.26x vs 2.23 |
| 12 | 1,152 | 296.1 | 2.963 | 2.333 | 493.69 s | 1.18x vs 2.52 |
| 24 | 2,304 | 315.8 | 3.171 | 2.839 | 811.60 s | No local 24-world result |

The sweep stopped at 24 because the gain over 12 was 7.0%, below the prepared
10% rule. No larger batch or diverse layout was attempted. At all three sizes
peak sampled VRAM was 3.99% of device capacity (about 1.27 GiB occupied,
roughly 30.6 GiB remaining); peak process-tree RSS 4.54-4.61 GiB, minimum
available memory about 11.2 GiB, GPU peak 35-36 C. Average whole-job GPU
utilization 39.9%, 45.6%, 50.6% by shape; peaks 96-97%. These are samples, not
proof of instantaneous bounds or a GPU kernel/bandwidth diagnosis.

| Worlds | Init incl. prep | Eval-step / rollout compile | Warm rollout/update | Warm GAE / Adam | Checkpoint write |
|---|---:|---:|---:|---:|---:|
| 6 | 32.34 s | 38.91 / 32.84 s | 67.4-69.0 s | 49-50 ms / 2.2-2.3 ms | 0.022 s |
| 12 | 32.71 s | 39.29 / 31.46 s | 128.9-130.1 s | 48-49 ms / 2.1 ms | 0.020 s |
| 24 | 33.52 s | 40.64 / 32.44 s | 238.0-246.1 s | 49-50 ms / 2.2 ms | 0.021 s |

Separate small eval took 261.50 charged seconds; including six-world smoke
training and this eval gives 0.987 transitions/s. Standalone synchronized zero
step rates of 497.9 / 580.0 / 641.0 physics intervals/s are **not** training
throughput. Synchronized actor batch/host read at 24 was about 102/129 us.
Rollout physics and controller execution were coupled in this instrumented
path; the benchmark did not isolate controller timing or attribute the
bottleneck to CPU, arithmetic, memory bandwidth, or launch scheduling.
Changing batch size has low marginal benefit at 12-24; VRAM is not the observed
limit. Hot rollout, rather than cold compilation, checkpointing, or Adam,
dominates even with those costs excluded. The next targeted local step is a
phase/operation profile of the compiled rollout (reference IK/FK and support
allocation vs simulation) and batching/scheduling work around the measured hot
path, preserving full precision where validity requires it. No paid redesign.

**Use 12 worlds for short readiness pilots; 24 gives the highest measured
throughput but no demonstrated learning-efficiency advantage.** Do not jump to
128+ or assume this benchmark establishes the best batch size on a refactor.

## Bounded hybrid pilot

N12, H32, two cycles, hybrid head initialized from the selected staged20
continuous checkpoint (continuous parameters preserved, Adam reset for the
distinct grip ABI). 768 genuine learner transitions, 8/8 Adam accepted, zero
BC, zero completed transfers within the short training rollouts. Independent
cold evaluation of that pilot checkpoint: **3/12 completed, 9/12 physically
valid**, 8,725 live evaluation inner steps; failures include six horizon misses,
two forbidden recontacts and one grasp failure. No matched equal-sample
continuous-vs-hybrid learning comparison or Native hybrid validation, therefore
no learning advantage claim. The earlier Native diagnosis remains: 285 valid
sub-mm approach opportunities, two acquire requests both admitted then
explicitly reopened, and a best stable window of 0.194 s vs 0.5 s required.

## Economics and recovery

At the actual running rate, 24 worlds measured **11,416 PPO transitions per
warm training hour** or **10,220 per job hour** including compile/checkpoint
overhead. Projections assume constant measured throughput, no failed jobs, and
the same running rate. They are rental-only before transfer and any additional
fees. The right column illustrates deliberately frequent independent eval;
it is not a realistic fixed eval schedule for a long run.

| New transitions | Warm floor | Whole 24-world job rate | Six-world smoke/eval cadence |
|---|---:|---:|---:|
| 1M | $44.03 | $49.18 | $141.48 |
| 5M | $220.13 | $245.89 | $707.41 |
| 20M | $880.54 | $983.56 | $2,829.63 |
| 100M | $4,402.68 | $4,917.80 | $14,148.17 |

Actual campaign yield: 4,800 physically meaningful learner transitions
including the pilot, about 4,254 per rented hour and about **$123/M** at this
short qualification campaign's estimated cost; the additional 576 degenerate
steps are excluded. Rental clock includes setup, failed smoke, idle, eval and
retrieval; it is not comparable to warm throughput. Whole-job 1M at 24 would
take about 98 hours and use nearly the entire proposed $50 before eval/transfer,
so another paid campaign should follow a local performance improvement and a
small measured repeat, not an unrestricted learning launch.

Run artifacts are local at `outputs/track-a-5090-instance-62621049/` (22 MiB,
excluding caches): configs, source provenance, setup/smoke/precision/scale/pilot
logs, resource ledger, profiles, per-world eval results and six checkpoint pairs.
All hashes match their checkpoint manifests, and seven starts/ends reconcile.
The genuine smoke checkpoint was actually reloaded in a fresh process.

| Condition | Recovered run ID | Last checkpoint |
|---|---|---|
| Default precision, **invalid training** | `20261126T030939Z-0d8b61b7f7a7` | `checkpoint-0000000023` (do not resume) |
| Default precision restore, failed physics | `20261126T031410Z-64b4cb18740f` | None |
| Valid N6 smoke | `20261126T031623Z-1b83bb565828` | `checkpoint-0000000023` |
| Valid fresh-process N6 restore/eval | `20261126T032145Z-0d7ab4ebf1d6` | None |
| Valid N12 scaling | `20261126T032625Z-0d68a620843e` | `checkpoint-0000000023` |
| Valid N24 scaling | `20261126T033438Z-d9018bb37518` | `checkpoint-0000000023` |
| Hybrid pilot | `20261126T034830Z-7e0e57876cbd` | `checkpoint-0000000022`, also preserved checkpoint 21 |

To reproduce the measured smoke with the original verified package, export
`JAX_DEFAULT_MATMUL_PRECISION=highest` before the runbook six-world launcher
invocation and include `--benchmark-evaluate`. This environment variable is
recorded in each run receipt. Future packages built from the follow-up source
include it by default. The original SHA-pinned deployment tar, selected
baselines, historical STOPs and frozen Macro 1 were not modified.
