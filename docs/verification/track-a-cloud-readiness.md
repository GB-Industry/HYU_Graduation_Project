# Track A Cloud Readiness

**Recommendation: ready for a separately authorized single-GPU hardware smoke
and bounded scaling benchmark. Not ready for unrestricted diverse-layout PPO.**
The independent local preparation checkout started clean at `1920b97`; no paid
compute, rental, remote write, push or merge was performed. No Track B change.

## Frozen Baselines And Package

The prior [lightweight learning report](track-a-lightweight-learning-results.md)
remains the baseline: NN32 Gaussian release 29/30 vs matched random 10/30,
grip-only noise 17/18 vs no grip noise 0/18, corrected Native release 9/9.
Learned Reach20 used 82,944 PPO transitions, then 15/72 independent complete
GPU transfers across four conditions, including 5/18 on a destination-only
holdout. Native completed 0/6 transfers. That is not broad support-layout
generalization. The Native diagnostic below further distinguishes transient
target grasp from completed stabilization; it does not change the old scores.

`scripts.pack_track_a` builds the approximately 5 MiB deterministic
[deployment archive](../../outputs/track-a-cloud-prep-v1/track-a-5090.tar.gz).
The internal manifest records revision,
working-tree status, and SHA-256 per file. It includes allowlisted application
source, recipes, H8 MJCF embedded in the banks, the pinned cold foundation,
original sole probe bank, and exact NN32, Reach20-00 and staged20 checkpoint
pairs. The destination holdout and authorized baseline banks retain their
relative paths. Compact receipts bind the old policy ABI, environment, seeds,
outcomes and artifact hashes. Historical traces, failures, STOPs and source
captures remain local and unchanged, not deleted or transferred. No secrets,
VCS directory, interpreter, caches or old run logs are needed on the host.

| Frozen state | SHA-256 |
|---|---|
| NN32 release | `86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df` |
| Reach20 checkpoint 00 (untrained initializer) | `c8460a1de900a771688d3240330b2d22369aec1299d251e2861c46fe3e7a59a6` |
| Selected staged20 | `79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9` |

The checkpoint format is numeric NumPy arrays plus a manifest committed last;
there is no pickle. Restore verifies version, contracts, tensor inventory and
state hash. It restores learner/optimizer/statistics/RNG and starts fresh physical
episodes, not the in-flight simulation. The hybrid variant has an explicit
distribution ABI, with a separately reconstructed numeric template on restore.
Neither variant overwrites the historical frozen checkpoint.

## Dependencies And Hardware

The [operator runbook](../../deploy/track_a/README.md) gives setup, secure transfer,
environment verification, runtime, tmux, checkpoint retrieval and teardown commands.
Recommended image: Ubuntu 24.04 x86_64, CPython 3.12 with `venv`, system NVIDIA
driver and device exposed inside the container, `nvidia-smi`, `tmux`, `rsync`.
Local test Python was 3.12.13. Native and GPU share MuJoCo/MJX/MuJoCo Warp 3.14.0;
Warp 1.17.0, JAX/jaxlib and device plugins 0.8.2, Optax 0.2.8, NumPy 2.5.3,
SciPy 1.18.1. Renderer adds Pillow 12.3.0, imageio and bundled ffmpeg; EGL/GLVND
vendor graphics libraries are optional for training, required for EGL render.
OSMesa or local rendering after retrieval are alternatives.

The preferred CUDA 12 lock uses 12.9 wheel libraries, including CUDA runtime,
NVRTC, NVJitLink and NVCC tooling and cuDNN 9.27. CUDA 13 alternative retains the
same learner versions and uses CUDA 13.0 JAX wheels with the Warp PyPI 12.9 build.
Do not mix CUDA wheel sets or override wheel libraries via `LD_LIBRARY_PATH`.
An NVIDIA driver is installed on the host, not by the package. Allocator/solver
requirements are more than `jax.devices()`: compile and execute actual MJX-Warp
through the provided smoke run.

NVIDIA lists the RTX 5090 at SM 12.0. CUDA 12.8 introduced native Blackwell
targets; compatible cubins or forward-compatible PTX are required, not GTX 1660
compiled caches. The runbook cites [NVIDIA's compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/),
[GPU capability table](https://developer.nvidia.com/cuda/gpus),
[JAX installation](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu),
and [Warp's 1.17 installation guide](https://raw.githubusercontent.com/NVIDIA/warp/v1.17.0/docs/user_guide/installation.rst).
Use driver >=575.57.08 for the CUDA 12.9 stack, >=580.95.05 for CUDA 13.0 as the
conservative operator floors; upgrade if the device/driver or resolved libraries
require it. cuDNN locks assume SM >=7.5. The GTX 1660 is SM 7.5, local driver
580.173.02. Driver CUDA label in `nvidia-smi` does not determine wheel CUDA.
**No 5090 execution or throughput has been measured.**

Both manifests resolved as binary distributions for Python 3.12 / Linux x86_64
(39 CUDA 12 pins, 41 CUDA 13 pins). CUDA 12 `setup.sh` installed successfully in a
fresh local venv, `pip check` passed, and the package launch script executed three
real PPO cycles on the GTX 1660 after extraction in an unrelated directory
(`20261125T100425Z-22e645f44f4b`, 192 transitions, 12/12 accepted Adam proposals).
The relocated package also completed a six-world PPO/eval cycle under the
existing local venv, restoring its own new checkpoint in the eval subprocess.
CUDA 13 is resolver-tested only. Verify the exact package hash before running it.

## Pipeline Profiling And Scaling

Active local prep records are under [`outputs/track-a-cloud-prep-v1`](../../outputs/track-a-cloud-prep-v1).
GTX 1660, selected continuous staged20 Reach20, H32, three cycles, same reward,
physical controller and Adam settings, different sample counts per batch.
Sustained rates below exclude the first cycle. Compile times include host
lowering/cache loading; the 12-world preparation benefited from reusable caches.

| Measured quantity | 6 worlds | 12 worlds |
|---|---:|---:|
| Environment init incl. preparation / compile | 81.41 s | 55.17 s |
| Source preparation portion incl. compile | 77.44 s | 51.75 s |
| Eval-step / rollout compile | 58.52 / 49.81 s | 57.83 / 48.11 s |
| Actor compile / warm synchronized batch | 0.172 s / 105 us | 0.168 s / 104 us |
| Warm zero physics intervals/s | 356.4 | 476.8 |
| Actual physics intervals/s in PPO rollout | 223.4 | 252.3 |
| PPO transitions/s incl. optimizer, excluding compile | 2.23 | 2.52 |
| Warm rollout time per update | 84.16-87.75 s | 149.99-153.88 s |
| Warm GAE/batch / four Adam proposals | 0.078-0.081 s / 2.9-3.4 ms | 0.079 s / 3.2-3.5 ms |
| First Adam compile / checkpoint write | 3.57 / 0.125 s | 4.10 / 0.116 s |
| Peak sampled device / process-tree RAM | 1.62 / 4.34 GiB | 1.52 / 4.16 GiB |
| Mean / peak sampled whole-job GPU utilization | 38.5 / 98% | 43.8 / 98% |

Warm actor host round-trip cost on relocated six-world run was 187 us/batch
vs 109 us with device-ready sync only. Rollout time includes synchronized
completion of GPU kernels, not merely dispatch. In that run 576 transitions
took 391.22 charged seconds; a separate 6-world frozen eval took 360.45 s
including preparation and compilation, giving 0.766 training transitions/s
including this deliberately expensive eval cadence. Its 2/6 successes are a
smoke outcome, not a selected improvement. Numerical training is dominated by
the physics/controller rollout, not optimizer or checkpoint I/O. Samples
and throughput indicate the rollout path as the bottleneck, but do not isolate
GPU kernel arithmetic from memory bandwidth or scheduling. No claim of
5090 improvement or of an optimal larger batch follows.

`--benchmark` defaults to 128/256/512/1024/2048/4096; 8192 is unsupported by
the current owner. It stops on failure/deadline, >=78% measured VRAM, or <10%
warm gain. The runner separately guards resource limits including container
memory headroom when visible and requires one device lock per UUID. Compile,
warm rollout, true 2 ms intervals, PPO 200 ms transitions, optimization and
optional eval cost are logged separately. Per-job caps and a <=3 h active
sweep leave room for setup/retrieval in a 2-4 h rental plan. If cold compilation
consumes the plan, test fewer shapes; do not extend by default. Use measured
128 if safe, not the largest dimension by default. Compare world-count
learning curves at equal interactions; the fixed-H sweep changes batch size.

## Geometry And Foot Contact

`diverse_layouts.py` uses shoulder/hip width and arm/leg reach to generate all
four supports and destinations, preserving the baseline rig/actuator limits,
contact parameters and H8 ABI. Families have deterministic disjoint train,
validation and test splits. Includes independent spans and height offsets,
stagger/depth, rise and lateral bias, hand orientation, tread pitch, real
vertical/slab/overhang collision geometry, and test-only cross-body targets.
For example, measured narrow vs wide spans are 0.859 vs 1.219 shoulder widths
and 0.690 vs 1.022 hip widths. The high/low range requests 0.14-0.19 arm reaches
of differential hand height. High-step, side-biased, inclined and cross-body
families are proposals, not proven mechanics. Test families are not used
for qualification-driven training selection.

| Train family | Static admitted / attempted | Dynamic Native support | GPU grouped transfer |
|---|---:|---|---|
| Narrow | 2/2 | Pass, 0.598 s stable task window | Positive 0/4 slip, zero 0/4 support loss |
| Wide | 1/2 | Pass, 0.598 s stable task window | Positive 0/4 slip, zero 0/4 support loss |
| High/low | 0/2 | IK rejection; no integration | Not attempted |
| Stagger | 2/2 | Not attempted (case cap) | Not attempted |

Authoring `20261125T085734Z-3db4dbd170f8` separates proposals, IK, guarded
static capture/preload/QP and actual two short Native all-four zero-action
episodes. Both GPU model groups prepared four sources/goals and executed
left/right goal slots batched over a single model, with failure evidence
`20261125T092407Z-2216dc7cf241` (narrow), `20261125T092926Z-68a95017a88a`
(wide). The diverse path keeps its original contact numerics; no arbitrary
stiffness or friction increase to pass transfer. An alternate controller or
reachable goal may qualify where this positive does not; rest only is not
transfer admission. Warp groups goals/starts with one compile per fixed
geometry and shape; multiple distinct geometries are not yet fused into one
batch. Train-only groups and held-out separation exist, but no mixed-geometry
PPO is enabled. Inclined proposals are kept out of the current GPU worker until
its axis-aligned wall guard is generalized. Revisit stance-foot support and
destination feasibility before D.

Four original-shoe Native probes (right foot, offset start, nominal angle 3 deg)
in `20261125T085857Z-708ecea80cc2` measured shoe-local contact patch, force vectors,
slip, friction, and all motor torques in both measured solves:

| Condition | Qualified task window | Final right sole normal load | Final relevant band fraction | Final slip |
|---|---:|---:|---:|---:|
| Flat control | 0.998 s | 333.8 N | toe 0.330 | 1.96 mm/s |
| Toe-on | 0.998 s | 319.5 N | toe 1.000 | 5.05 mm/s |
| Inside | None | 340.4 N | medial 1.000 | 8.38 mm/s |
| Outside | None | 335.4 N | lateral 1.000 | 6.76 mm/s |

Both edges represent load-bearing patches, but failed the whole-source speed
guard during preparation at 1.330 and 1.710 s, before a qualifying task window.
The model has edge contact authority in momentary support; evidence does not
identify a particular ankle torque limit or justify altering friction, shoe
model or stiffness. Diagnose ankle/hip dynamic coordination under controlled
load redistribution before qualifying edging, backstep-like or flagging-like
strategies. No named technique learning claim and no constraint relaxation.

Inspected sampled views (behind, oblique and side): [narrow](../../outputs/track-a-cloud-prep-v1/20261125T093610Z-16e78044df1a/contact-sheet.png),
[wide](../../outputs/track-a-cloud-prep-v1/20261125T093614Z-1882b273dd0e/contact-sheet.png),
[toe](../../outputs/track-a-cloud-prep-v1/20261125T093619Z-5b32e16005fa/contact-sheet.png),
[inside failure](../../outputs/track-a-cloud-prep-v1/20261125T093623Z-dc26491dd15a/contact-sheet.png),
[outside failure](../../outputs/track-a-cloud-prep-v1/20261125T093626Z-3856d1711875/contact-sheet.png).
MP4s are alongside the sheets. The quantitative sole-band and safety
measurements, not visual appearance or shoe yaw, classify these episodes.

## Curriculum, Contact Decisions, Native Capture

**B, reverse state pilot:** sample same-process live positive continuation
states in <=12, 12-30 and 30-80 mm bands, before acquisition, with the actual
integration rows, controller history and remaining clock. Rebuild derived
Warp data and reject invalid reconstructions; no saved action labels, no
fabricated attachment, no restart from display traces. Collected 14,045 actual
positive physics intervals, both lanes completed the positive task, and both
near-target starts (1.007/1.010 mm) passed fresh reconstruction. The 128-transition
reverse pilot and equally sized cold-start control each accepted 4/8 Adam
proposals. This validates the reset/PPO path only. Current collection capped
at four worlds. Progress to farther bands, then cold-only release and transfer,
only if frozen evaluations show a benefit at matched training interactions.
Count positive-state collection separately from learner and evaluation work.

**C, categorical grip pilot:** the existing continuous head retains control
of body and motor channels; grip uses a three-category head for maintain,
attempt release and attempt acquire. Its thresholds map to ordinary physical
intent, which still cannot attach without passing capture. Combine squashed
Gaussian and categorical log-probs, joint KL and entropy regularization in
PPO. Preserve continuous weights and statistics when initializing; reset
Adam with an explicit hybrid checkpoint contract. 128 transitions, 4/8
accepted, then fresh-process restore and 128 more transitions, 8/8 accepted.
Frozen cold eval was 0/2 both before and after continuation; a pilot, not a
claimed improvement. Compare against the versioned continuous baseline on
the same seed ensembles, and keep full cold-start evaluation independent of
the reverse curriculum.

**Native Reach20:** the six prior learned runs had 0/6 complete, 5/6 physically
valid. Matched GPU batches by checkpoint, seed and cold start (not identical
sampling draws or settled physics) completed 5/12. Four Native reaches that
never acquired had 387 detached sub-mm endpoints; speed and facing passed
and zero had grip >0.5 there. One Native episode transiently attached twice,
then reopened with explicit negative intent. The new instrumented repeat
`20261125T091734Z-53503f795cc3` measured PRE decisions and actual capture
manager admission: 285 detached sub-mm PRE samples passed measured speed,
facing and gap, only two asked for acquire, both accepted (123.1 and 52.0 N
initial reactions), both opened again near 18.60 and 19.00 s. Peak stable
window 0.194 s, not 0.5 s. That strongly implicates intent timing/retention
in these near misses, not an impossible solver gate. One other run failed
support/slip, and some endpoints remain sensitive to physical dynamics.
Compare categorical policies on Native only after implementing/exporting
their distinct inference ABI; currently no Native hybrid deployment claim.

## Launch Decision And Cost

| Order | Recipe | Readiness |
|---|---|---|
| 0 | `track_a_cloud_forward.json --benchmark --worlds 6`, then frozen release/transfer | First 5090 smoke; locally verified |
| A | `track_a_cloud_forward.json` continuous teacher-free continuation | Start ~100k new interactions (106,496 at N128/H64), freeze and compare |
| B | `track_a_cloud_reverse.json` vs `track_a_cloud_reverse_control.json` | Bounded actual GPU pilot; do not set large N before scaling snapshot policy |
| C | `track_a_cloud_hybrid.json` | Bounded GPU and numeric restore verified, no Native hybrid actor |
| D | `track_a_cloud_diverse.json` | Intentionally refuses training until diverse physical transfer admission |

At ~100k and 500k compare held-fixed validation cohorts before scheduling 1M.
Try 5M/20M only for improving curves and a separate cost decision. Save a stable
checkpoint every bounded block, including optimizer/RNG. Use independent
frozen seeds, positive, zero, matched random and prior checkpoint controls.
Evaluate release, capture, stabilized transfer, failures, supports/slip,
both directions, movement time/work/jerk/effort and verified loaded-edge
measurements where applicable. Distinguish cold from positive-initialized
starts. Do not select with final test families. Stop unchanged configurations
on stagnant independently frozen performance, rather than consuming the budget.
BC is not included; any future comparison must be a separately labeled arm.

The prior displayed $0.497/h offer is an example, not a quote or host pin.
At that rate 2-4 hours costs $0.994-$1.988 **for compute alone**; $50 would
buy 100.6 bare hours or 80.5 hours if $10 is reserved, before storage,
egress, ingress, setup/idle and applicable fees. CUDA 12 wheel downloads alone
are multiple GB although the source/baseline tar is about 5 MiB. Storage can
continue accruing while stopped. Use the actual listing's unit rates and
instance billing page; an application deadline is not a provider cap.

Before a paid run: **explicitly authorize spend**, choose a verified reliable
single 5090/32 GB offer with the required driver/CUDA/disk/CPU/RAM, confirm
running and stopped storage plus network prices and expiry, verify the SSH
host key, transfer and hash-check the archive, install the exact lock, run
preflight and the six-world smoke, then choose a safe scaling shape from the
measured results. Run in `tmux` with a short time cap; sync checkpoints and
receipts with `rsync` without `--delete`. Recheck downloaded hashes and the
instance ID before stopping/destroying it, and verify billing/storage afterwards.
No create, restart or destroy command was executed in preparation.

## Local Closeout

19 succeeded runner attempts, 4,850.453155264258 active seconds, 3,008 PPO
transitions (80 optimizer attempts, 68 accepted, 12 rejected, zero BC), 9,947
GPU evaluation inner steps, plus separate prep/positive/probe integrations.
Peak sampled RAM 5,018,370,048 B, VRAM 1,761,607,680 B, 46 C. Probe failures
are scientific outcomes, not successful transfers just because the worker
finished. Focused suites: 72 tests passed; graphics inspected as noted above.
Frozen Macro 1 was verified with its read-only audit, and archived V2/V3
STOP and ledger hashes match prior pins. No historical campaign was reopened.
