# C adaptive goal control

Worktree `boulder_prototype-c-goal-control`, based on `75f3384`. This is **controller-assisted** C/Toe-v1 learning. No actuator acts on the free root, and no force allocation, trajectory target, or reset condition installs a contact or injects a force during an episode. The earlier nominal and diverse policy contracts and archived runs are unchanged.

## Scratch failure

The archived diverse scratch run used 524,288 decisions, no BC, 512 accepted proposals, and never advanced from level 0. Stable optimizer steps were not evidence of movement. The 524,288-decision BC+PPO campaign advanced at 16,384 / 57,344 / 81,920 / 110,592 decisions and completed 164/164 in its final level-4 training rollout. The old fixture campaign and those two archives remain historical baselines; do not compare high training success across them as an adaptation result.

Source-level findings (`gpu_learning.py`, `c_diverse_env.py`, `c_landing_env.py`):

- The historical foot carrier has 181 observations, 30 actions, and 100 ms decisions (50 x 2 ms). The actor starts with a small 0.01-scale final weight matrix and zero biases; `mean = 2*tanh(raw/2)`. Learning uses frozen-in-rollout observation normalization with variance floor `1e-4` and clip `[-10,10]`. The archived config has initial diagonal latent std `.12`, outer `tanh(latent)`, and likelihood over all 30 actions. Its serialized `residual_scale=.1` is **not used** in scratch mode; there is no learner baseline blend. The controller converts the normalized sample to motor references after sampling.
- Actions 0:27 express non-accumulating additive **absolute reference offset spans in radians**, not incremental joint commands. They are `.0006` rad on the RF chain, `.00288` to `.00504` rad elsewhere. The bounded servo still moves much farther than these trims when it has a moving Cartesian reference. Knee slot 22 is overloaded: it contributes that trim and clock progress `clip(p+a[22]*dt/(.8*T),0,1)`. There is no default progress at zero. Negative signs erase positive integrated progress at the lower stop. Joint position, torque, reference rate/acceleration and control saturation are separate constraints.
- Matched level-0 archived deterministic scratch had knee means `-.0173` and `-.00257`, max reference progress `.0136` and `.0193`, and actual travel about 1 mm. Sampled std of executed knee commands was about `.08-.12`; even the largest level-0 sampled progress among the tested scratch lanes was only `.116`. Initial mean commands were near zero. Level-0 initial case vectors (observed chord x10 in tread coordinates, time /3) were `[-.4681,-.2612,.2712,.8667]` and `[-.5040,-.2120,.3049,.8933]`. The archived scratch means did not saturate the clipped normalizer in these traces. Neither likelihood clipping nor a demonstrated conditional failure of observation normalization explains the missing drive.
- **Code 2 is a real wall/shoe collision.** The first failing endpoint for archived mean, case 16: `resting_wall_geom` / `left_toe_shoe_geom`, at world `(-.16872,.000004,.47338)` m, contact normal `(0,-1,0)`, separation `-8.01 um`, normal load `37.25 N`, physical time `6.067925 s` (episode elapsed `4.268 s`, after the 1.8 s preparation). Case 17: same pair at `(-.16867,.0000015,.47337)` m, `-2.95 um`, `36.05 N`, episode elapsed `4.258 s`. This is the retained LF, **not** the moving RF's landing target, a fictitious timeout, or the 10 mm/s slip gate. Original solved Warp rows were recorded at the applied, endpoint, and current epochs where present. Zero and knee-trim-only reproduce the same timing and pair. The powered hover slowly drifts until the shoe runs out of clearance; an admitted start is not an indefinitely stable hold. Prompt reference motion reaches success before that event, and the trajectories need not have the same support drift thereafter.
- The first level-0 zero/mean-scratch cases earn only about `4e-5` progress reward, versus `.375` for rate-only. Alive costs are about `.064` time and `.008` work before the `-.75` guard penalty, with no dwell or success. Reward is informative on paths actually explored, but roughly zero early credit on the tiny commanded cubic phase; nothing in these observations proves that changing reward alone would solve exploration. The confirmed causal comparison is holding hinge trims fixed and intervening on rate. The exact optimization reason scratch settled near zero is not identified.

`historical-evidence/level-{0..4}.json` gives per-case outcomes; `.npz` records latent, transformed action, policy statistics-normalized inputs, reference, qpos/qvel, controls, loads, reward terms, contacts and physical time. Each level contained its two exact development cases, one lane per case per deterministic policy and per Gaussian seed (3101, 3102, 3103). This is a small matched intervention, not a replacement for the user's larger archives.

| Development level | Feedback | Rate only | Fixed rate + sampled residuals | Scratch initial / archived mean | Scratch initial / archived Gaussian | BC+PPO mean / Gaussian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2/2 | 2/2 | 2/2 | 0/2 / 0/2 | 0/6 / 0/6 | 2/2 / 6/6 |
| 1 | 2/2 | 2/2 | 2/2 | 0/2 / 0/2 | 0/6 / 0/6 | 2/2 / 6/6 |
| 2 | 2/2 | 2/2 | 2/2 | 0/2 / 0/2 | 0/6 / 0/6 | 2/2 / 6/6 |
| 3 | 2/2 | 2/2 | 2/2 | 0/2 / 0/2 | 0/6 / 0/6 | 2/2 / 6/6 |
| 4 | 2/2 | 2/2 | 2/2 | 0/2 / 0/2 | 0/6 / 0/6 | 2/2 / 6/6 |

Zero and joint-only were 0/2 at each level. Level-4 matched feedback completed in 2.830 s vs BC+PPO mean 2.690 s and Gaussian 2.756 s. This still does not isolate PPO from BC. The exact BC-only checkpoint was not preserved: the first checkpoint in that archived run was already at 20,480 PPO decisions. The unrelated one-update fixed-L4 BC smoke was not substituted. The larger archived level-0 Gaussian result (57/72 with case dependence) must not be replaced by the small 6/6 replay. Final-test bank was not used for iterative historical diagnosis.

## Controller contracts

| Configuration | Policy output | Controller responsibility |
| --- | --- | --- |
| `unified_c_diverse_foot_v1` | Historical 30 (27 trims, grips, allocation); knee also drives rate | Fixed-family cubic RF swing; zero freezes reference. Historical weights load here only. |
| `unified_c_active_reference_v1` | 31 actions, same 27 independent trims and existing grip/allocator; rate at index 30 | Same admitted RF swing and guards; zero reference-rate action follows the default time, `-1` pauses, `+1` is 1.2x. Pausing does not pause physics and is unsafe indefinitely on this fixture. |
| `unified_c_goal_control_v1` | 40: 0:27 hinge trims, 27 rate, 28:31 pelvis XYZ, 31:34 pelvis rotation XYZ, 34:37 moving waypoint XYZ, 37:39 grip intents, 39 RF load bias | Measured GoalMotor-style bounded IK and contact-conditioned command; solves with virtual root columns but discards those columns. Physical motors receive only hinge commands; simulated contacts determine the achieved motion. |

Goal control has a versioned 206-float observation: true pose/velocity, hinge tracking and reference rates, limb point displacements and measured contact forces, support/normal loads/slip, three bevel-aware forefoot loads per shoe, grip state and capacity, pelvis/COM displacement, family and level, task axis/value, goal error and frame, heel/gap/rotation, load progress, phase and timing. No case ID features are passed to the policy. The 40-action contract is not compatible with the 30- or 31-action checkpoints. Targets are metres/radians relative to the admitted state; full-range spans are pelvis `60/30/55 mm`, rotation `.20/.14/.20 rad`, and moving waypoint `75/55/60 mm`. Hinge trims are `.0432-.0756 rad` absolute offsets before ROM and motor braking. Foot pitch and roll, torso and support posture are also controllable with their own hinge channels. The load-bias slot targets a bounded RF share change using measured loads and hip/knee references, not a force. All-zero drives a task-dependent nominal objective; clock `-1` holds progress while still permitting steering, posture, and load control. The hand fixture uses a local-arm servo and strong retained posture instead of the full-body IK stack; pelvis direct slots and load bias do not drive it. Grip intents go through the original owner; retained links must stay valid, and the detached-hand fixture does not advertise a capture target.

Active-reference Warp interventions: neutral succeeded on all four L0/L4 development samples (58-125 mm), pausing held progress at zero and reproduced Code 2 in ~4.26 s; `+1` ran the clock faster and reduced duration at L0 but not L4 (settling matters). Opposite full knee trims changed the pose slightly without changing clock progress. The diagnostic is in `active-rate/`; no PPO on that ablation was required.

## Physical readiness

| Evidence | Outcome |
| --- | --- |
| Initial geometry | Toe-v1 compact baseline and an actual easy slab (different wall/hold geometry) with `grip_90` were separately motor-admitted on Warp. Terminal entry calm was .908/1.188 s, with entry peak measured slip 7.70/4.11 mm/s. `easy_slab_offset` adds an actual 15 mm lateral/8 mm height/4° RF hold change and is final-only; Native entry and scratch geometry checked, no Warp holdout claim. |
| Known capability | `grip_90` changes the physical directional grip capacity from 850 to 765 N, used in acquisition/fatigue/grip checks and exposed in normalized observed capacity. No tested learned adaptation, lower-capacity failure envelope, actuator strength sweep, or morphology experiment. |
| Compact support skills | Shift witnesses moved pelvis -24/+38 mm and both passed; COM rise witness reached 16.0 mm with 22.0 mm pelvis rise; loaded heel raise reached 28.0 mm while RF carried 292 N, with peak slip 8.48 mm/s. Partial unload reached 20% peak on compact; the near dwell passed but the far dwell did not. |
| Same-start slab interventions | With the nominal clock paused, left/right pelvis commands achieved -41/+42 mm, and an upward command produced +25 mm pelvis / +19 mm COM. Yaw intervention reached .106 rad (~6.1°) peak pelvis rotation with 8.43 mm/s peak slip. These are successful interventions on the intended quantities, not successes on the unchanged shift goal. Slab nominal rise reached 23.3 mm COM and 30.5 mm pelvis with clean dwell. The slab heel goal did not pass from the flat start. |
| Load bias | From the same paused slab state and phase, RF end load changed 295.9 to 283.7 N vs hold, and peak fractional unload changed .15% to 4.28%. The task-specific bias and motor posture can generate stronger shifts; partial unload on slab passed the 12% goal with ~45 N less RF normal load. Neither is near zero load. |
| Detached LH | 8/8 on the separate 3-support `slab_hand` Warp carrier, 71/104 mm travel with .5 s dwell, ~8.1 mm/s peak slip, 2.674/2.768 s. The independent extended probe reached 124 mm at full speed/time, but stopped after .416 s dwell at a retained LF raw tread-row failure (not loss of RH, collision of the swinging hand, or slip). Neither run starts with loaded LH or acquires LH. |
| Full RF transfer attempt | Actual four-contact entry and commanded redistribution; partial unload only. In slab transfer, best of the two tested interventions lowered RF peak load by ~21%, from ~296 N to about 236 N at end; the gate is **below 20% remaining** (~59 N), not a 20% reduction. No RF release, separation, destination contact/acquisition/load or foot transfer qualified. Earlier Native easy-slab controller came closer (61.13 N vs 59.27 N, then retained LF slip); these are different controllers. Scratch endpoint IK shows geometry only. |
| Continuous endpoint | Compact **rise -> heel raise** completed both on the actual same state, time 1.250 -> 3.196 -> 6.118 s; the second skill added 16.3 mm heel lift from its new initial pose. Integration state, references/rates, contact IDs/anchors and fatigue were checked across the handoff. **Shift -> rise** failed retained support during the second action at 4.632 s absolute. Same-owner reconditioning supports unchanged source contacts only; no continuous chain of contact transfers. |

RF continuous phases: redistribute, require 0.10 s below 20% source load, lift, confirm measured manifold absence and conservative source gap >0.2 mm, then enable destination approach and loading. No phase resets. The destination only counts after actual supported tread contact, load at least 12% body weight, proximity and .5 s calm dwell. Premature or unexpected loaded contacts fail; the original directional rules, torque/ROM and loaded-point slip limit of 10 mm/s apply. A hand release/capture phase carrier and reverse foot landing starts are not implemented here. Acquisition of the retained hands during entry is real but is not a transfer. The next physical task is a safe load-shift-to-release and then a reverse-entry loading task; do not present unsolved end-to-end targets as known positive BC demonstrations.

## Reward, curriculum and learning

Goal reward per clean tick is `+.45 max(quality-best,0) + .2 max(dwell_s-best_dwell_s,0) + success - .0007 work_J - .02 dt`. The success term pays once. Failed physical intervals replace the clean reward with `-.8`; operational aborts discard the PPO rollout. New-best potential is actual signed COM progress, heel travel, fractional unload, or hand remaining-error reduction. RF transition progress initially scores up to .25 for redistribution, then proximity and functional load only after verified separation. All are capped at one; oscillations earn no repeat credit. On the smoke's completed failures mean positive progress reward was .094, work cost .0054 and time cost .019 before the guard penalty; it distinguished partial attempts, but does not by itself show learnability.

Training remains diagonal Gaussian latent actions with the existing `tanh` Jacobian and KL gate. Goal and rate mappings are deterministic inside the environment, not a new correlated exploration density. Fresh goal preset std is `.18`; CLI exposes `--stance-initial-std`. The `.12` benchmark is a lower-noise no-update comparator; it is not an optimized setting. Start with a matched action std (e.g. `.12`) across control/initialization ablations. A BC checkpoint contains a feedback-assisted witness fit, not a new motion discovery. For goal control run feedback first; BC collects passing lanes only and is inappropriate for the currently blocked transfer family.

Goal distributions: `fixed` mixes near/far cases of one family. `sequential` chooses a configured stage/family only. `mixed` independently resamples on each lane reset: at stage 2 with retention .4, 60% heel, 20% shift, 20% rise. `adaptive` preserves retention/current group mass, reweights eligible cases by Laplace-smoothed training shortfall at rollout boundaries with a floor of 10% of base weights, and stores counters for resume. It does **not** automatically promote physical task families; stage is operator-controlled. The earlier active-reference comparison inherits the historical single-level progressive promotion. There is one compiled model per batch; launch independent jobs for different fixtures/capabilities or freeze-evaluate a compatible policy across them, not fake layout diversity within one compiled model. Development/final results cannot change training weights.

Exactly **1,024 new PPO decisions** were used for the entire assignment: one 64 x 16 adaptive stage-2 compact smoke, 51,089 intervals, four physical endings/resets, two finite proposals accepted and two rejected by KL; last KL `.02257` against `.02`. Case weights changed (for example case 0 `.10 -> .1352`, case 5 `.30 -> .3386`), persisted in the manifest and were not used for frozen evaluation. Frozen 16-world reduced-grip slab development restore (a different physical model) gave mean 3/16, Gaussian 1/16 and matched random 1/16. Mean successes were case 71 (2/2) and 72 (1/1), stochastic only case 72. This is operational evidence, not improvement over initial scratch or a generalization result. No new BC fitting or substantial training ran. Exact resume restores the same job contract, batch, learner and adaptive history, but starts a new physics batch, not a bit-exact live simulator continuation.

## Scaling

Synchronized 16-decision no-update scans on GTX 1660 6 GiB, JAX 0.8.2/MJX 3.14/Warp 1.17, highest precision, normalization seeded from the initial batch, mixed compact stage 2, std `.12`, three warm timed repetitions. Counters report active lane intervals, not the shared solver allocation for inactive lanes. VRAM is sampled device-wide including desktop.

| Worlds | Decisions/s | Active 2 ms intervals/s | Sampled max VRAM | Mean GPU util | Timed resets (3 calls) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 849 | 42,442 | 1,821 MiB | 95% | 1 |
| 512 | 1,054 | 52,680 | 2,016 MiB | 97% | 4 |
| 1,024 | 1,142 | 57,109 | 2,402 MiB | 98% | 10 |

Setup took 26-38 s and compile 23-25 s separately; active interval fraction exceeded 99.99%, timed CPU use was about one core and maximum process RSS was 1,842-1,873 MiB. These conditions differ from previous narrow-foot figures (751/919/1,027 no-update, 826 scratch/792 BC+PPO warm at 256), so do not read the differences as learning speedups. The cold one-rollout smoke gives no warm optimizer rate. Use **256 x 16** for the first matched comparisons (4,096 decisions/rollout, close to the prior setup and enough lanes for per-case reporting). For delayed phase credit, compare 256 x 32 against 512 x 16 at a fixed batch size; rollout time spans are 3.2 vs 1.6 s, with age carried across rollouts. Measure before assuming equivalence. 1,024 worlds offers a smaller marginal gain and half as many optimizer rounds as 512 for the same budget.

## Runbook

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-goal-control
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
R=outputs/c-goal-user
GOAL=unified_c_goal_control_v1
ACTIVE=unified_c_active_reference_v1
OLD=unified_c_diverse_foot_v1
H=/home/yuchan/Desktop/project/boulder_prototype-c-climbing/outputs/c-diverse-user
SCRATCH="$H/scratch-progressive-w256-seed42/20261203T094151Z-93505f8b3e7a/checkpoint-0000000128"
BCPPO="$H/bcppo-progressive-w256-seed42/20261203T102254Z-cdb1123a742b/checkpoint-0000000128"

# Readiness and matched historical replay, no optimizer. Use a free local GPU.
JAX_PLATFORMS=cuda,cpu WARP_CACHE_PATH="$PWD/$R/warp-cache" JAX_COMPILATION_CACHE_DIR="$PWD/$R/jax-cache" \
  "$PY" -B scripts/diagnose_c_scratch.py --scratch "$SCRATCH" --bcppo "$BCPPO" \
  --levels 0 1 2 3 4 --output "$R/matched-history"
track eval --preset "$GOAL" --initial-policy --mode positive --worlds 16 --unified-layout easy_slab \
  --stance-goal-family rise --stance-eval-bank development --save-traces --run-root "$R/slab-rise-feedback"
track eval --preset "$GOAL" --initial-policy --mode positive --worlds 16 --unified-layout slab_hand \
  --stance-goal-family detached_hand --stance-eval-bank development --save-traces --run-root "$R/hand-feedback"
track eval --preset "$GOAL" --initial-policy --mode positive --worlds 16 --unified-layout easy_slab \
  --stance-goal-family contact_transition --save-traces --run-root "$R/slab-transfer-feedback"

# Missing archived BC-only control: reproduce BC at historical seed, layout and level.
# This is user-operated, keeps PPO at zero, and is not an original pre-PPO checkpoint.
track start --preset "$OLD" --worlds 256 --horizon 16 --seed 42 --stance-distribution progressive \
  --stance-difficulty 4 --stance-bc-steps 24 --stance-bc-only --runtime-s 1200 --run-root "$R/historical-bc-only"
# HIST_BC is the resulting checkpoint-0000000000. Hold level and exact seeded case proportions fixed across checkpoints.
for L in 0 1 2 3 4; do
  track eval --checkpoint "$HIST_BC" --worlds 24 --stance-distribution fixed --stance-difficulty "$L" \
    --stance-eval-bank development --mode gaussian --seeds 3101 3102 3103 --random-seed 3101 \
    --save-traces --run-root "$R/historical-bc-L$L"
done

# Clock semantics ablation: same fixed L0 on historical and new reference ABIs (separate checkpoints).
for P in "$OLD" "$ACTIVE"; do
  track start --preset "$P" --worlds 256 --horizon 16 --seed 42 --stance-distribution fixed \
    --stance-difficulty 0 --stance-initial-std .12 --transitions 100000 --runtime-s 1200 \
    --run-root "$R/clock-$P" || break
done

# First substantive goal experiment: fixed rise, then separate mixed study with the same budget/config.
track start --preset "$GOAL" --unified-layout compact_anchor --stance-goal-family rise \
  --stance-initial-std .12 --worlds 256 --horizon 16 --seed 42 --transitions 100000 \
  --checkpoint-every 5 --runtime-s 1500 --run-root "$R/fixed-rise-scratch" --tmux --session-name c-goal-fixed
track status --run-root "$R/fixed-rise-scratch"
track stop --run-root "$R/fixed-rise-scratch" --timeout-s 120
"$HOME/.venvs/tensorboard/bin/tensorboard" --logdir "$R"

# User-operated BC only; GOAL_BC comes from checkpoint-0000000000 in this run.
track start --preset "$GOAL" --unified-layout compact_anchor --stance-goal-family rise \
  --stance-initial-std .12 --worlds 256 --horizon 16 --seed 42 --stance-bc-steps 24 --stance-bc-only \
  --runtime-s 1200 --run-root "$R/goal-bc"
track start --preset "$GOAL" --resume "$GOAL_BC" --transitions 100000 --checkpoint-every 5 \
  --runtime-s 1500 --run-root "$R/fixed-rise-bcppo" --tmux --session-name c-goal-bcppo

# Mixed/ adaptive and detached hand are distinct experiment conditions. Run only one job at a time.
track start --preset "$GOAL" --unified-layout compact_anchor --stance-distribution mixed --stance-difficulty 2 \
  --stance-retention .4 --stance-initial-std .12 --worlds 256 --horizon 16 --seed 42 --transitions 100000 \
  --runtime-s 1500 --run-root "$R/mixed" --tmux --session-name c-goal-mixed
# For adaptive ablation, replace `mixed` with `adaptive` and choose a fresh run root.
# For detached hand, use `--unified-layout slab_hand --stance-distribution fixed --stance-goal-family detached_hand`.
# Budget candidates after meaningful development results: 100000, 500000, 1000000, 5000000.
# BUDGET is the additional budget; rounded down to full rollouts. LIMIT_S is an explicit local wall limit.
track start --preset "$GOAL" --resume "$CKPT" --transitions "$BUDGET" --runtime-s "$LIMIT_S" \
  --checkpoint-every 10 --run-root "$R/continue-$BUDGET" --tmux --session-name c-goal-resume

# Freeze data collection: same seeds/cases for BC, BC+PPO and scratch. Do not tune from the final bank.
track eval --checkpoint "$CKPT" --unified-layout easy_slab --stance-capability grip_90 \
  --stance-distribution mixed --stance-difficulty 2 --stance-eval-bank development --worlds 24 \
  --mode gaussian --seeds 3101 3102 3103 --random-seed 3101 --save-traces --run-root "$R/dev-frozen"
# After development selection, use `--stance-eval-bank final --unified-layout easy_slab_offset` for the physical holdout.
# No-update reference benchmark. Choose GPU_UUID from `nvidia-smi -L` and check desktop headroom.
WARP_CACHE_PATH="$PWD/$R/warp-cache" JAX_COMPILATION_CACHE_DIR="$PWD/$R/jax-cache" \
  "$PY" -B scripts/benchmark_c_diverse.py --env goal --gpu "$GPU_UUID" --worlds 256 512 \
  --horizon 16 --repeats 3 --normalize-first-batch --no-feedback --output "$R/goal-benchmark.json"
# EXAMPLE is a saved example directory; Pillow setup is in unified-mp4.md.
CUDA_VISIBLE_DEVICES= LP_NUM_THREADS=2 "$PY" -B scripts/render_unified_learning.py \
  --source "$EXAMPLE" --mp4 --fps 25 --speed 1 --output "$R/example-1x.mp4"
```

For a fair PPO comparison, match seed, goals, case proportions, budget, init std and optimizer configuration, keep BC and controller changes separate, and compare positive/initial/BC/frozen checkpoints. Do not present controller/BC positives as learned behavior. Pause/resume jobs with `status`/`stop`; the new worker's SIGUSR1 handling is reused, not separately signal-tested in the one-update smoke. Use `--initialize-from` only for a consciously new optimizer/critic/stats run within a compatible ABI rather than as exact resume. Do not start a large blocked-transfer campaign just because the task compiles.

## Readiness matrix

| Component | Implemented | Physical / GPU evidence | Learned or generalized | Continuous transfer |
| --- | --- | --- | --- | --- |
| Historical diverse | Preserved | Warp, matched policy replay and actual collision | BC+PPO local skill only; scratch failed | No |
| Active reference | 31-action ABI, CLI, historical bank | Warp neutral/pause/independence demonstrated | No new learning | No |
| Goal stance | 40-action ABI, mixed/adaptive, separate physical models | Compact and slab measured authority, step/reset, 256-1,024 benchmark, one PPO smoke and frozen restore | Not established | Rise -> heel on same physical state, unchanged contacts only |
| Detached LH | Actual three-support reverse entry and waypoint actions | 8/8 train feedback; Warp executable through the worker | Not established | No source release or destination acquisition |
| RF contact transition | Phase gates, true loads, source/target physical geometry | Static admission and scratch landing geometry, partial unload, no lift | Outcome beyond release unknown; don't use failed witnesses for BC | No |
| Capability adaptation | Physical grip scale and conditioning; fixture contract hashes | Real lower grip and Warp frozen restore | No policy adaptation claim | No |

Local evidence is in `outputs/c-goal-verification/`: `historical-evidence`, `active-rate`, `authority-compact`, `authority-slab`, `hand-warp`, `hand-qualified`, `sequence`, `sequence-rise-heel`, `goal-smoke`, `frozen`, `goal-scaling.json` and `videos`. Normal-speed H.264 clips include left/right steering, yaw, rise, heel, detached hand, failed RF attempt and no-reset rise-to-heel. Decoded representative hand/rise/sequence frames were inspected. The traces carry actual simulator time, pose, grip flags/anchors and measured load/slip. Goal smoke checkpoint SHA-256 `cd10dae6bea9bbb83ad18d37175baefc319e1ad826192c0f70f186a8ad641b1f`; archive scratch `cb40ed9fcc94721d611eca5dac4de168efd21ec232285c90b6e025e2a768786b`; archive BC+PPO `27e14e50d542a43699b4740b3054fdcd70494b2e6b8efecd247250956cc598b4`. Historical output directories were read only.

Targeted CPU verification: 71 passed and one Warp-only historical reset test skipped in CPU mode; 40 additional GPU-learner unit tests passed on CPU. Physical qualification and selective reset checks used real Warp execution, not CPU stubs.
