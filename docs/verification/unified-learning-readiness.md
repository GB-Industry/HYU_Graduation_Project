# Unified attachment learning v1

**Decision:** The three opt-in presets are usable for bounded near-touch attachment PPO. Do not treat them as Reach20, deploy them for long-horizon transfer, or replace the original Track A default. Use B first for further attachment curriculum development, then C to test directional contact. Keep A as the existing large-scale baseline; neither new variant demonstrated enough frozen-policy reliability to replace it.

## Movement failure

The [previous matched controller](../../scripts/qualify_unified_contact.py) mixed in a three-support torque plan at the *initial* fixed root pose, then released on a clock at 2.850 s, regardless of actual footing. A short replay of the failing left-hand transfer isolated the first failed remaining-support check:

| Variant | First remaining-support loss | Right-foot slip then | Scheduled release | First unexpected loaded pair | Target eligible after source acquisition |
|---|---:|---:|---:|---:|---:|
| A | 2.734 s | 10.052 mm/s | 2.850 s | 4.528 s | 0 |
| B | 2.738 s | 10.027 mm/s | 2.850 s | 4.506 s | 0 |
| C | 2.738 s | 10.061 mm/s | 2.850 s | 4.502 s | 0 |

All three constructed and admitted the nominal initial contacts. The 10 mm/s support limit was crossed **before** the release and long before the later unexpected contact. The target never reached a capture trial, so a C directional rejection cannot explain these misses. A's old local IK search also stalled on a destination reference; B/C resolved that reference but still lost support. Changes in mass affect numerical loads, but this matched experiment does not isolate them as the cause. The earliest observed failure is common to all three under the scripted redistribution, not a new-rig-only regression, joint-order error, or proof that a supported release is infeasible. Cold perturbation sensitivity in C is a separate issue.

The historical A positive is not this controller: the Native `force_feedback_v3` Reach20 case in the original Track A worktree (`outputs/macro2-research-mode-v2/5bbfb4483ab3469aa0ec2a920f65c1f3`) measured acquisition at 13.692 s and completion at 14.220 s with a .526 s landing window. It used its own fixture, contact settings, and closed-loop redistribution. That remains a useful release/transfer acceptance comparator; no historical data or commands were used as learning labels here.

## Interface and physical admission

The existing optimized H8 substep still assumes 25 motors, analytic baseline arm geometry, and site constraints. B/C instead use a versioned [batched attachment carrier](../../src/boulder_v1/unified_learning_env.py) alongside H8, not a shape adapter or a claim that the full H8 movement controller was ported. The carrier reuses Track A's device collector, GAE, fused FP64 support allocator, fused PPO epochs, compact Warp pools, numeric checkpoint integrity, launcher, tmux, and TensorBoard. The allocator uses the compiled motor-row count; the new carrier uses a loop for the motor slabs to limit CUDA compilation time while retaining the same projection math. Track A retains its original unroll choice. All GPU calls use `highest` matmul precision, with no Python per-world or per-interval in the rollout.

- **Mapping:** Joint and actuator addresses are compiled by name. The selected arm uses measured COM-centred point and angular Jacobians in a damped 6D inverse update. The decision specifies local XYZ offset (up to 1.5 mm per axis), local rotation (up to .032 rad per axis), forearm twist posture (up to .075 rad before projection; wrist posture on A), a support-bias input, selected-hand grip, and arm impedance. The remaining motors track the admitted reference; the unselected twist is held by impedance, not locked or removed. Targets pass the existing discrete reference speed, braking, and ROM bounds. This is local authority about the reset, not full-body task-space reach. The 26-wide transport with ten active slots is **not** A's H8 action ABI.
- **Support:** A resolved allocator estimate contributes a bounded motor-only correction around an admitted preload. No root force or estimated reaction is applied. The allocator estimates foot friction cones and hand capacity; C's directional guard is owned by the measured contact solver, not the allocation surrogate. Actual foot support, region forces, slip, signed hand loads, active eq rows, per-world anchors and break/cooldown clocks remain in the unified owner.
- **Reset:** The reverse stage is a detached, near-touch destination configuration built with compiled-model IK, not a saved successful transition. The old source hold remains present and the selected hand starts with no source or target link. A real admission tick acquires only the nonmoving hand. An independently verified motor-only near-touch control is used for the first actor tick regardless of intent; only the actor's acquire command can engage the selected grip. B's nominal hand site is within a micrometre; C starts with roughly 20 micrometres of geometric touch. The deterministic positive capture/stabilization and maintain-only negative are checked before each CUDA job and are never PPO samples. There is no behavior cloning, policy warm start, or forced target attachment.
- **Qualification:** The opposite hand and two feet must stay valid in the applied and endpoint epochs, with no forbidden loaded pair or old-hand source manifold; the target must have a real guarded acquisition and stay attached for .50 s of uninterrupted support and motion limits. Loss of support, collision, or ROM failure terminates; a 1.60 s timeout truncates. Invalid solver state or input fails the operational gate and is not trained as physical failure. Decisions hold for up to .10 s and GAE uses physically elapsed time. Source preparation and learner interactions are separately counted. The policy's `reached` metric is an eligible acquisition request from this near-touch start, not a reaching trajectory.

Native preparation/holding passed A/B/C for both hands on compact, wide, and asymmetric high-step at both 1 ms and 2 ms. On CUDA all measured learning and frozen-eval jobs passed their same-owner source-only admission, positive and negative gates at 2 ms. C continued to use real assembled touch, model-local anchors, explicit intent, separate equality/net force, capacity and directional release. The previous [force, isolation and slip probes](unified-contact-results.md) remain applicable; this pilot did not treat a light contact as a new directional-load benchmark. It tested continuous PPO only. Seed robustness outside nominal near-touch, an independently requalified short flight, and release-to-transfer were not promoted.

## Bounded PPO

GTX 1660, MuJoCo/MJX 3.14.0, Warp 1.17.0, JAX 0.8.2. Matched compact development layout, left hand, 12 worlds, seed 0, horizon 16, three rollouts (576 decisions each); two epochs and two minibatches. No demonstrations and no external-force injection. All 12 optimizer proposals per variant were finite and accepted. The table describes episodes that ended inside the collected batches, not independent frozen evaluation or evidence of improved learning. The number of completed episodes differs because termination times differ.

| Variant | Ended episodes | Eligible / acquired | Stabilized | Selected link releases after start | Physical failures | Mean work / episode | Mean episode peak foot slip |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 230 | 33 / 33 | 15 | 18 | 215 | 3.97 J | 9.54 mm/s |
| B | 384 | 44 / 44 | 24 | 20 | 360 | 2.17 J | 9.62 mm/s |
| C | 384 | 44 / 44 | 24 | 20 | 360 | 2.25 J | 9.65 mm/s |

Release counts refer to the selected grip **after** attachment in this curriculum, not release from the old source or successful hand transfer. No selected-hand trial was rejected in these matched PPO runs. Most episodes ended without completing the stabilization task. There is no claim of a learning improvement from these counts or of better morphology based on raw work across different-duration failed episodes.

| Variant / worlds | Actor transitions | Accepted / attempted | Warm PPO transitions/s | Job-inclusive transitions/s | Physics intervals per decision |
|---|---:|---:|---:|---:|---:|
| A / 12 | 576 | 12/12 | 100.2 | 5.76 | 32.4 |
| B / 12 | 576 | 12/12 | 92.0 | 5.90 | 42.0 |
| C / 12 | 576 | 12/12 | 92.7 | 5.72 | 42.3 |
| B / 64 | 2,048 | 8/8 | 392.4 | 20.68 | 42.2 |
| B / 128 | 4,096 | 8/8 | 621.9 | 38.04 | 42.2 |

Warm rates count complete rollout, batch/GAE, and optimizer work after the first cycle; job-inclusive rates include runner startup, admission, compilation, logging and checkpoints. Compilation dominates these short jobs. The first attempt with the legacy unrolled allocator in the new carrier timed out during CUDA compilation, without generating a valid pilot. The measured rates are for this short attachment task, not the historical Reach20 throughput figures or a fixed-horizon physics speedup. No peak VRAM claim is made.

Frozen C from compact update 3: compact **1/48** (mean 0/12, three sampled seeds 1/36); reserved asymmetric high-step **0/36** (mean 0/12, two sampled seeds 0/24). Frozen B from the same-contract resumed update 4 reached **2/48** on the wide development layout (mean 0/12, sampled 2/36). No run adapted normalization or performed optimizer updates during evaluation. These results show that the carrier can produce guarded learned attachments; they do not establish reliable learning or generalization. Wide is a development layout; asymmetric high-step is excluded from all training reset pools.

The [C compact capture](unified-learning-capture.png), [B wide capture](unified-learning-body-wide.png), and [C high-step failure](unified-learning-failed.png) are inspected, decoded three-view sheets of actual frozen rollout endpoints. The successful C frame series transitions from one active link at .002 s to two by .102 s and retains both through .558 s. The failed high-step mean example still has only the original supporting hand at .090 s. Small hand displacements are expected from a near-touch curriculum. The renderer restores recorded anchors rather than snapping the hand, and the images alone do not prove task success.

## Checkpoints and commands

Verified B resume: 576 to 768 cumulative transitions and 12 to 16 accepted optimizer steps, with the pinned numeric state, normalization, RNG and config restored. Physical episodes start fresh at admission. Tested tmux launch, `status`, and `stop`: the stop signal during preparation checkpointed the prior validated learner without collecting or publishing a partial rollout. Exact continuation requires the same variant, model, task, layout, selected limb and learner config. Frozen inference permits a different declared layout with otherwise identical policy semantics, and still checks digest, leaf inventory and version. Cross-variant optimizer or normalization state is refused. No cross-variant weight transfer was performed; compatible parameter-only or partial initialization would need an explicit named observation/action mapping and fresh optimizer and stats. Old A H8 checkpoints are not attachment-v1 initializers.

Run from `boulder_prototype-body-integration`. The tested presets are `unified_attach_a_v1`, `unified_attach_b_v1`, and `unified_attach_c_v1`; the preset itself selects the variant. Change the run root when switching presets. `--transitions` is a hard limit rounded down to full rollouts (`--worlds * --horizon`). The default Track A preset is unchanged.

```bash
export PYTHONPATH=src
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
RUN=/tmp/opencode/unified-user-b
$PY -B scripts/train_track_a.py start --preset unified_attach_b_v1 --run-root "$RUN" --worlds 12 --horizon 16 --transitions 576 --unified-layout compact_anchor --limb LEFT_HAND --runtime-s 175 --tmux --session-name unified-b
$PY -B scripts/train_track_a.py status --run-root "$RUN"
tensorboard --logdir "$RUN"
$PY -B scripts/train_track_a.py stop --run-root "$RUN" --timeout-s 110
# Set CKPT to the final_checkpoint path reported by status.
$PY -B scripts/train_track_a.py start --preset unified_attach_b_v1 --run-root "$RUN" --worlds 12 --horizon 16 --updates 1 --resume "$CKPT" --runtime-s 175
$PY -B scripts/train_track_a.py eval --run-root "$RUN" --unified-layout wide --mode gaussian --seeds 1103 1104 1105 --save-traces --runtime-s 170
uv run --no-project --with mujoco==3.14.0 --with pillow python -B scripts/train_track_a.py render --unified --run-root "$RUN" --output /tmp/opencode/unified-user-b.png
```

The smallest remaining movement task is to extend the detached start by a measured few millimetres and qualify a motor-only approach on the same carrier. Next, use measured support and unloading to decide when to command departure, rather than repeating the timed offload that slips on all three variants. Do not relax timing, contact, or stabilization guards to make longer starts pass. Advance a curriculum stage only once its physical positive and a bounded frozen learning check both pass.
