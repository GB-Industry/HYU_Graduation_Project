# Whole-body stance v1

**Decision:** The residual interface demonstrates large, useful physical authority and whole-body loaded edging. It does not yet demonstrate a learned stance skill. Keep the compact near-touch B policy as a separate capture primitive. Use B for learning comparisons and C in parallel for physically qualified support and directional-contact tests; neither is a learned climber.

## Control authority

Historical unified attachment observes 154 scalars on B/C (146 on A) and uses 10 active coordinates in a 26-wide action. A selected-hand 6D residual plus arm posture/twist changes that arm's reference; one scalar can bias measured-support allocation, one requests selected-hand grip, and one scales arm stiffness. The detached reach carrier also commands only the selected arm, and blends to a prepared landing reference after verified capture. The waist, opposite arm and legs do not receive independent policy pose targets. The shared allocator can modify their torques, not their desired angles. Body/COM movement from this policy is incidental; the prior compact mean trace moved the pelvis about 1.17 mm.

`unified_stance_{b,c}_v1` adds `q_target = clip(q_source + span * action, joint_ROM)` for every compiled hinge. Coordinates use actuator joint names (not `qpos[7:]`); both 27-motor bodies include three waist, twelve arm including forearm twist, and twelve hip/knee/ankle coordinates. The free root is never actuated. Spans are 0.24-0.42 rad by joint family. The existing discrete motor reference keeps 0.5 rad/s, 2 rad/s^2 and ROM braking; the same impedance, actuator controls, motor gear and physical allocation are retained. Two channels request hand release/acquire or maintain; fixed stance intentionally fails if an original hand is lost. A last channel biases measured support allocation, bounded and motor-only. No force is applied to the pelvis and there is no foot adhesion. The new 224-wide observations include pose and rates, references, limb orientation and displacement, per-foot measured patch loads and slip, hand grip, stamina and cone, and task context. Historical PPO/checkpoint width and presets are unchanged; 30-wide policies are scratch-only and cannot be initialized from a near-touch checkpoint.

An extended task-space map is a sensible future option for deliberate coordinated contacts, but would require prescribing a support Jacobian or posture controller and could hide the actor's authority again. Unrestricted absolute joint targets would discard the verified support start and add a much larger exploration box. Bounded source-relative hinge targets give direct authority while leaving coordination to the policy. `--stance-controller locked` is a matched selected-arm *pose mask* ablation, not a reimplementation of legacy Cartesian mapping; the exact historical attachment preset is also preserved.

### Measured single-coordinate response

These are representative Native B compact trials after guard-checked admission and a 600 ms settle, compared to time-matched neutral, with one constant motor reference residual. No demonstrations were used for learning. Of 22 signed probes, 18 completed; both signs of left hip roll and yaw failed by the unchanged foot slip guard (0.42-0.50 s). Torque is not the same as measured angle: contact reaction can move other joints or produce overshoot.

| Command | Final joint change | Final pelvis delta XYZ |
| --- | ---: | ---: |
| Waist roll -1 | -20.45 deg | +72.0, +7.6, -0.4 mm |
| Left hip pitch +1 | +8.20 deg | -9.7, -20.5, -16.6 mm |
| Left knee +1 | +12.43 deg | -22.3, +53.9, -28.8 mm |
| Left ankle roll +1 | +9.08 deg | -28.3, +0.5, +0.5 mm |
| Left elbow +1 | +11.26 deg | -20.9, +0.7, +1.7 mm |
| Left forearm twist +1 | +18.25 deg | -1.4, -0.06, +0.04 mm |

Pelvis translation and rotation are dynamic outcomes of the joint forces and changing supports; the root pose is also recorded in every trace. Shoulder/forearm angles influence palm orientation, while toe/side-band pressure is a measured result of ankle and hip motion, not a yaw proxy. No joint target guarantees a global displacement or an edge.

## Tasks and physical evidence

- `shift`: move pelvis laterally at least 15 mm toward the chosen side; preserve all exact support pairs and stay calm for 0.50 s. `hold` is the same physical contract without a movement target. On Warp B compact, the right ankle comparison command passed `shift` in **15/16** nominal lanes; one lost the right foot at 0.936 s. A representative successful lane moved pelvis **31.5 mm** laterally (peak displacement **32.9 mm**), COM **28.0 mm**, hands **0.56 mm** each, left shoe **3.8 mm**, right shoe **9.5 mm**; peak waist/hip/ankle motion was **2.8/3.5/8.7 deg**. It used **5.68 J** absolute actuator work (0.72 arm, 4.63 leg, remainder waist) and reached the criterion at **1.808 s** with **7.31 mm/s** peak reported support slip. Right sole carried **302 N inside**, **155 N toe** (overlapping), **0 N outside**, **53 N** tangential load, and **3.83 deg** tilt at the terminal solve.
- `unload`: lower the chosen foot's admissible normal load by at least 20% relative to its settled baseline, while it remains supporting and all other original supports hold. The calm 0.50 s goal is enforced along with the other physical guards. Native hip pitch +0.75 and knee +0.60 on the unloaded side met it on **both sides** in B compact (at least 21.8% for 1.952 s), B wide (at least 20.8% for 2.08 s), and C compact (at least 21.7% for 1.94 s). On left B compact, settled neutral feet averaged 296.5/296.5 N vs 228.7/342.7 N over the unloading window. Hand load magnitudes changed by -8.8/+19.9 N. Final pelvis shift was (-20.4,+13.5,-28.2) mm and COM (-19.9,+12.2,-19.8) mm; peak slip 2.79 mm/s. A terminal contact loss may report a large *peak* unload; only a guarded sustained window is success.
- `edge`: target measured inside-band fraction >=65%, selected foot load >=15% body weight, and signed sole tilt >=3 degrees. All existing supports and the calm 0.50 s window still apply. It is an explicit research goal, not a shaping term on general balance, unload or shift. The independent Native probe also checks shoe-local physical points, summed forces, signed centroid, and at least two distinct band points in both solves. Toe/side bands overlap; toe pressure concentration alone was not a tilted toe technique. The same 10 mm/s loaded-point support slip limit remains in force.
- `hand transfer` and `foot transfer` are separate [development contracts](whole-body-task-contracts.md), not disguised variants of fixed stance. The existing hand primitive begins detached; partial unloading does not authorize lift-off. End-to-end source departure, supported free-space movement and stable destination admission were not implemented or qualified for this interface. Do not infer them from the posture results.

| Native condition, right shoe | Toe / inside / outside N | Signed tilt | Peak slip in window | Continuous tilted window |
| --- | --- | ---: | ---: | ---: |
| B compact inside | 155-158 / 304-305 / 0 | 4.23-4.55 deg | 5.46 mm/s | 1.170 s |
| B high-step inside | 155-160 / 306-307 / 0 | 5.84-6.27 deg | 6.23 mm/s | 1.302 s |
| B compact outside | 154-156 / 0 / 291-292 | 3.00-3.19 deg | 5.24 mm/s | 0.578 s |
| C compact inside | 155-158 / 304-306 / 0 | 4.08-4.42 deg | 5.50 mm/s | 1.152 s |
| C wide inside | 151-155 / 306-307 / 0 | 5.43-5.78 deg | 5.34 mm/s | 1.308 s |

B and C have no changes to friction, shoe adhesion or directional anchors/cone/capacity. Compact and wide are opt-in train/development geometries; exposed high-step and inclined slab/overhang remain development-only. High-step is not unseen. Cross-body and lateral geometry require separate admission; they are not exposed for stance training. No new untouched final bank was opened or tested. Capability parameters were held fixed within each variant and no layout-generalization claim is made. C Native unloading and inside edging demonstrate local readiness, not learned handling of arbitrary cones.

Independent Warp task witnesses: **B wide unload 8/8**, mean peak pelvis/COM excursions **36.7/29.9 mm** and peak slip **3.72 mm/s**; **C compact unload 8/8**, **40.4/33.5 mm** and **2.80 mm/s**. Both ended near **229 N** on the unloaded foot with 0.50 s stable. The B compact `locked` shift ablation with the identical ankle action scored **0/8** with **2.32 mm** peak root movement and no guard failures: those ankle targets are masked, so this is a control-authority check, not a comparison of trained policies. Warp IDs: `20261130T052125Z-d34db43d7e32` (wide), `20261130T052038Z-92f29145f3c3` (C), and `20261130T052212Z-210f00eae107` (locked).

## PPO pilots

All local PPO used B, seed 42, 64 worlds, 16 rollout steps, scratch, no demonstrations, fused updates and Warp. `standard` uses 100 ms policy decisions and a difference-of-progress reward; `coherent` is an opt-in comparison with 300 ms decisions and an extra bounded time-integral reward for signed progress, no change to the 3 s simulation limit or guards. The two changes are not isolated. The substantial motions in sampled policies were mostly excursions, not stable task completion.

| Task and schedule | Decisions | Accepted Adam | Stable task / endings | Physical failures | Active intervals | Warm PPO decisions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact shift, standard | 24,576 | 96/96 | 0/816 | 59 | 1,225,916 | 423.9 |
| Compact shift, coherent | 16,384 | 64/64 | 0/1,674 | 165 | 2,442,987 | 144.3 |
| Wide unload, coherent | 12,288 | 48/48 | 0/1,250 | 121 | 1,832,098 | 144.0 |

All delivered about 21k active physics intervals/s warm. The higher decision rate is not a speedup in physical simulation. Coherent shift mean signed terminal displacement in successive 4-update blocks was **1.4, 4.3, 7.7, 6.8 mm**; all blocks had zero completion. Neither shift schedule produced any frozen completion (0/32 final mean and 0/96 each for final Gaussian, initial Gaussian and matched-scale random). Standard sampled terminal displacement averaged +1.9 mm final vs +0.8 mm initial and +0.2 mm random, with ~20-22 mm peak excursions. Coherent sampled terminal displacement averaged **+8.5 mm** final vs **+1.2 mm** initial and **+0.6 mm** random; final mean displaced **4.3 mm**. Coherent final Gaussian physical failures numbered 17/96 vs 12/96 for each control. This is directional bias without a sustained skill, not a learning-success claim.

Wide unload also froze at **0/32 mean and 0/96 Gaussian**, with 0/96 for each control. Final Gaussian terminal foot load averaged **292.5 N** vs **296.2 N** initial and **295.9 N** random, far from the verified motor witness (~229 N). The next experiment should compare **temporally correlated exploration in a few measured posture directions** (e.g. paired hip/knee flexion and waist/ankle shift, preserving an independent residual path) against full-coordinate noise. The basis is not an action sequence or a demonstration. First measure attained and sustained target coverage in matched random controls, then make a short PPO comparison on B unloading before scaling or attempting transfer. Keep C as a parallel physical validation case.

Keep raw `events.jsonl`, checkpoints, and per-seed frozen rows. Benchmark artifacts are under `outputs/whole-body-v1/` (ignored); shift standard, shift coherent and unload train IDs are `20261130T045950Z-e2501b8af07b`, `20261130T051523Z-4a8829652ed1` and `20261130T052303Z-e4ad60086dee`. Coherent shift evals are `evals/20261130T051841Z-d2aabccf388a` and `evals/20261130T051945Z-0e8cca7bc941`; unload evals are `evals/20261130T052521Z-1febad79bc7c` and `evals/20261130T052633Z-06952cc9db83`.

## Reproduction

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R="$PWD/outputs/stance-replay"
track() { "$PY" -B scripts/train_track_a.py "$@"; }
track eval --run-root "$R" --initial-policy --preset unified_stance_b_v1 \
  --stance-task shift --worlds 16 --mode positive --save-traces --runtime-s 320
track eval --run-root "$R" --initial-policy --preset unified_stance_b_v1 \
  --stance-task shift --stance-controller locked --worlds 8 --mode positive --runtime-s 220
track eval --run-root "$R" --initial-policy --preset unified_stance_b_v1 \
  --unified-layout wide --stance-task unload --worlds 8 --mode positive --save-traces --runtime-s 220
track eval --run-root "$R" --initial-policy --preset unified_stance_c_v1 \
  --stance-task unload --worlds 8 --mode positive --save-traces --runtime-s 220
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_stance_authority.py --also B-wide --also C-compact
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_whole_body_edging.py --ankle-deg 24 --budget-s 90
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_whole_body_edging.py --variant directional-v1 \
  --layout compact_anchor --layout wide --ankle-deg 24 --hip-deg 0 --budget-s 60
```

For a bounded control repeat of the physically witnessed unload task, use a fresh run root. `--stance-schedule coherent` reproduces the tested reward/cadence (omit the flag for standard). Use a new seed, not the old near-touch checkpoint. 12,288 wide unload decisions took 133 s worker wall time; the watchdog includes startup and is not a promised GPU rate. This is a baseline command, not a recommendation to scale the current learning setup.

```bash
RUN="$PWD/outputs/whole-body-unload-seed43"
track start --preset unified_stance_b_v1 --stance-task unload --stance-side right \
  --stance-schedule coherent --unified-layout wide --worlds 64 --horizon 16 \
  --transitions 12288 --checkpoint-every 4 --seed 43 --runtime-s 480 --tmux \
  --session-name whole-body-unload-seed43 --run-root "$RUN"
track status --run-root "$RUN"
# If needed: track stop --run-root "$RUN" --timeout-s 120
# Optional TensorBoard: tensorboard --logdir "$RUN"
# CKPT is the exact checkpoint directory from status/latest.json, not a run root.
track eval --run-root "$RUN" --checkpoint "$CKPT" --worlds 32 --mode gaussian \
  --seeds 3101 3102 3103 --random-seed 3101 --random-seed 3102 --random-seed 3103 \
  --save-traces --runtime-s 220
track eval --run-root "$RUN" --initial-policy --preset unified_stance_b_v1 \
  --stance-schedule coherent --stance-task unload --unified-layout wide --seed 43 --worlds 32 --mode gaussian \
  --seeds 3101 3102 3103 --save-traces --runtime-s 220
# Exact learner continuation if needed; explicitly preserve the training world count and horizon.
# track start --preset unified_stance_b_v1 --run-root "$RUN-resume" --resume "$CKPT" \
#   --worlds 64 --horizon 16 --updates 1 --runtime-s 320
```

## Video evidence

`outputs/whole-body-v1/videos/attachment-vs-shift-1x.mp4` and `attachment-vs-shift-quarter.mp4` show the historical B learned attachment on the left and new B physical motor witness on the right. The historical clip ends sooner and holds its last measured frame in the comparison. Each side has behind, rear-oblique and side cameras. The witness is **not** learned. It shows the measured pelvis and COM displacement plus toe/inside/outside loads without simulating any intermediate state at render time. Render the archived stance witness at either speed from `outputs/whole-body-v1/evals/20261130T045751Z-f8d455f46a36/example-positive-success` with the [MP4 environment setup](unified-mp4.md):

```bash
track render --unified --mp4 --speed 0.25 --video-fps 50 \
  --run-root "$PWD/outputs/whole-body-v1/evals/20261130T045751Z-f8d455f46a36/example-positive-success" \
  --output "$PWD/outputs/stance-replayed-quarter.mp4"
ffmpeg -n -nostdin -loglevel error \
  -i outputs/frozen-c205-20261130/videos/mean-success-0.25x.mp4 \
  -i outputs/stance-replayed-quarter.mp4 -filter_complex hstack=inputs=2:shortest=0 \
  -an -c:v libx264 -threads 2 -pix_fmt yuv420p outputs/stance-comparison-replayed.mp4
```

The C unload witness has a separate comparison clip at `outputs/whole-body-v1/videos/c-unload-witness-quarter.mp4`.
