# C-first stance and landing

C (`directional-v1`) is the primary development model. B is a simplified-contact comparison and A remains historical. No original checkpoint or contact guard was changed. All trials below are local development trials, not untouched final-test evidence.

## C unloading

The new `unified_stance_c_unload_v1` preset selects compact right-foot unloading, the existing 300 ms coherent cadence, the coordinated 30-coordinate action map and PPO learning rate `4e-5`. BC is explicit. On its own C motor witness, training recorded 384 actual decisions, of which 378 were used for BC and six were held out from the same nominal reset. There was no B checkpoint, optimizer state, or normalization transfer.

The nominal C PPO run resumed the frozen BC checkpoint, retained the actor and observation contract, and collected 10,240 further decisions. All 40 proposals passed the KL guard; 175 of 1,064 training endings sustained the target and 27 failed a physical guard. Throughput was approximately 148 warm PPO decisions/s, 22,000 active Warp intervals/s and 86 worker-inclusive decisions/s. The learned policy's mean displaced the pelvis by about 41 mm, reached 228 N terminal right-foot load and kept peak reported foot slip near 2.86 mm/s. No foot was released. A success requires 20% measured relative unloading, calm motion and every expected contact still valid for 0.50 s.

| C policy and condition | Frozen mean | Frozen Gaussian | Matched random |
| --- | ---: | ---: | ---: |
| Compact, BC only | 24/24 | 1/72 | 0/72 |
| Compact, coordinated BC + PPO | 24/24 | 19/72 | 0/72 |
| Compact held-out posture bank, nominal-trained BC + PPO | 6/24 | 7/72 | 0/72 |
| Compact held-out posture bank, varied-start BC + PPO | 24/24 | 25/72 | 0/72 |
| Wide nominal reset, compact-trained BC + PPO | 0/24 | 0/72 | 0/72 |

Gaussian seeds 3101, 3102 and 3103 produced 7, 7 and 5 completions in the trained arm, with one physical failure; the other noncompletions were timeouts. The old B-wide result (33/72 both training seeds) is useful evidence for the recipe, **not** a matched B/C contact-model effect: supporting layouts differ. This is one C training seed so far.

All 24 held-out cases were physically admitted. Pelvis displacement from the corresponding nominal admission was approximately +/-12.1 or +/-13.8 mm laterally, with two different hip-pitch offsets. Settled right-foot support loads spanned 294.1-301.8 N and net hand loads spanned about 120-125 N. All six deterministic successes came from a single one of four cases; pooled Gaussian successes by case were 3, 3, 0 and 1. The wide test also admitted physical starts; zero completion is a frozen policy failure to transfer, not a reset failure. Each test had only one Gaussian guard breach. Most misses were valid noncompletions. Seed 3101's rendered nominal success reached 223.7 N terminal target-foot loading with 32.9 mm peak pelvis motion, 26.6 mm COM travel, 3.2 mm right-shoe displacement, 3.58 mm/s peak slip and 18.36 J absolute work over 1.562 s. Its matched profile's rendered timeout briefly unloaded by 26% but held the target only 0.08 s.

The varied-start seed-43 run used separate C demonstrations from four measured training states (about +/-10.1 and +/-13.0 mm lateral displacement) and completed 10,240 PPO decisions, with **40/40** optimizer proposals accepted and **222/1,083** sustained successes (28 physical failures). It ran at 148 warm PPO decisions/s, 21,957 warm physics intervals/s and approximately 67 worker-inclusive decisions/s. On the independent reset cases, the deterministic mean passed 6/6 in each of the four cases; Gaussian success counts were 10, 9 and 6 across evaluation seeds, with one physical guard failure and 25/72 total completions. A fixed-command witness acting about each prepared reference also passed 24/24 with no physical failures on those same starts. This shows improved robustness of the learned policy, not learned feedback superiority or arbitrary layout generalization. The nominal and varied-start arms used different seeds; the difference does not isolate the bank from seed effects.

Artifacts under `outputs/c-first-v1/`: nominal BC is `20261201T015046Z-b1517b5d1783/checkpoint-0000000000`, nominal PPO is `20261201T015319Z-35d1757e60e5/checkpoint-0000000010`, and varied PPO is `20261201T020043Z-057f13a03acb/checkpoint-0000000010`. Named JSON receipts at that root identify every frozen evaluation. Videos under `videos/` distinguish C learned unloading, its timeout, held-out success, and the Native landing witness.

## Reset-bank contract

`--stance-reset-bank perturbed` uses four reproducible waist-roll/bilateral hip-pitch patterns. `heldout` uses four disjoint patterns and is C evaluation-only. The latter does not reserve an entire new layout and is not an untouched final bank. Both use real motor preconditioning after source capture, with a 0.6 s ramp and 0.8 s settlement, no integration-state edits, all physical guards on each interval and each contact epoch, and a calm dwell. Each lane must move at least 5 mm in the commanded lateral direction, no more than 20 mm total, and no joint may differ by more than 5 degrees. If a lane fails, the job rejects admission rather than substituting nominal starts. References and unloading baselines remain per lane. Reports record signed pelvis/COM and joint displacement, actual contact loads, recipe digest, assigned case IDs and case-wise frozen outcomes. Training resume still binds the exact bank and lane assignment; frozen evaluation may override the bank but cannot change task, side, action map or body variant.

These variations exercise body posture, pelvis, support loads, and both signed initial displacements; they do not randomize friction, body capabilities, pull cones or contact identities. Layout is fixed per batched job. Because the BC witness remains a fixed policy-coordinate command relative to each settled reference, multiple demonstration starts do not by themselves prove learned feedback. To isolate state-conditioned adaptation, compare the actor against BC-only and a matched clock-only or fixed-command policy on each bank case and on another layout before claiming robust generalization.

## C transfer and landing

The archived C high-step right-foot crossing struck a destination side face at 4.290 s during horizontal travel, before the lowering phase. The archived force and slip were 117 N and 204 mm/s. Endpoint kinematic reconstruction identifies two side rows with zero tread-normal alignment and approximately 210-213 mm/s side closing speed, while the shoe was moving away along the tread normal at approximately 185 mm/s. This is a geometry/approach-phase failure, not evidence that a normal descent onto the tread is impossible. Slower horizontal travel alone did not qualify a landing.

The C-only Native reverse witness builds a scratch IK pose with an airborne right shoe aligned above the named target, then settles on the other three supports using motor torques. At admission it held 9.00-9.48 mm of destination clearance through 0.20 s and had no source or destination manifold. Once admitted, measured pose feedback moves the sole along the tread normal; a post-touch motor torque ramp progressively loads it. First touch had about 4.14 mm/s normal closing speed, 0.19 mm/s loaded slip, and 0.08 degrees orientation error. The destination then held approximately 22 N in a valid calm four-contact 0.50 s window. Peak retained left-foot slip was 9.37 mm/s; absolute work 20.41 J. A stronger press failed on forbidden left-foot wall load and remains a regression witness. The 10 mm/s slip guard, directional grip, capacity, fatigue, recovery and cooldown were not relaxed. The start is a separately initialized three-contact condition, not recovered from the continuous failed crossing. Neither a Warp landing carrier nor a transfer-training preset is qualified.

C right-hand probes on compact and wide held valid directional grips at entry. Compact scratch IK verified assembled destination touch geometry for a 72.1 mm source-to-destination hand target, not live grip capture or load. Actual unloading reached about 71 N on compact and 67 N on wide before retained-foot slip exceeded 10 mm/s, while the release gates were about 25 and 24 N respectively. Slowing the ramp delayed the same failure. No release was commanded. Both directional grip margins remained valid until the stance foot broke the guard. The next hand experiment should reduce retained-foot shear under live support before considering release. Prior C large-excursion clock-only evidence remains a 125 mm four-contact imitation, not reinforcement-learned transfer.

For future High-Level use, bind a skill to the live owner's state, actual supporting pairs, the moving limb and named destination. The landing witness archives physical states, motor inputs, support pairs, elapsed time, grip fatigue/violation, work, loaded local geometry, and explicit failure categories; video traces are not substitutes for a live owner snapshot. Reverse curriculum is a separate admission path; continuous skill composition must not reset or replace the live contact state.

## User workflow

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-progressive-curriculum
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
R="$PWD/outputs/c-first-replay"

# C-only BC initialization; use the absolute checkpoint directory from the receipt.
track start --preset unified_stance_c_unload_v1 --run-root "$R/bc" \
  --stance-bc-steps 280 --stance-bc-only --worlds 64 --horizon 16 --seed 42 --runtime-s 350
# Set BC to checkpoint-0000000000 from that run.
track start --preset unified_stance_c_unload_v1 --run-root "$R/ppo" --resume "$BC" \
  --worlds 64 --horizon 16 --transitions 10240 --checkpoint-every 5 --runtime-s 450
# Alternatively collect C demonstrations then PPO in one independent perturbed job.
track start --preset unified_stance_c_unload_v1 --run-root "$R/perturbed" \
  --stance-reset-bank perturbed --stance-bc-steps 280 --worlds 64 --horizon 16 \
  --seed 43 --transitions 10240 --checkpoint-every 5 --runtime-s 440 --tmux --session-name c-unload-replay
track status --run-root "$R/perturbed"
# To stop early: track stop --run-root "$R/perturbed" --timeout-s 120
# Optional: tensorboard --logdir "$R"
# Set FINAL to a verified checkpoint; no learning or normalization adaptation occurs.
track eval --run-root "$R/novel-starts" --checkpoint "$FINAL" --stance-reset-bank heldout \
  --worlds 24 --mode gaussian --seeds 3101 3102 3103 \
  --random-seed 3101 --random-seed 3102 --random-seed 3103 --save-traces --runtime-s 360

# C larger movement: compare Motor Witness or prior clock-only imitation, not a qualified RL transfer.
track eval --run-root "$R/large-witness" --initial-policy --preset unified_stance_c_v1 \
  --stance-task excursion --stance-schedule coherent --worlds 24 --mode positive --save-traces --runtime-s 300
# C landing: Native CPU physical witness, not a training preset.
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_c_landing.py --out "$R-landing" --hand-entry
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_c_hand_release.py --layout wide --hand RH
```

The [three-view MP4 setup](unified-mp4.md) supplies the optional Pillow environment. Use `track render --unified --mp4 --speed .25 --video-fps 10 --run-root "$R-landing/landing-RF" --output "$R-landing-quarter.mp4"` for the 2 ms landing trace. Learned unload traces come from the Gaussian success/failure example directories in the frozen evaluation. The original B-wide learned checkpoint and C directional physical evidence remain separate.

## Next budget

Keep C as the main program. First use 10,240-20,480 decisions each for a second varied-start compact seed and for a C-wide trained arm, with fresh C demonstrations; use `--unified-layout wide` for the latter and retain fixed-command controls. The reported cross-layout test was zero-shot from compact, not a C-wide training run. Do not start 50k-100k on nominal compact alone. A larger C campaign is justified only after a varied-start result replicates and at least one second layout has a measured learning signal. In parallel, port the confirmed Native landing admission and first-touch guards to the live Warp carrier, then qualify positive and negative controls before landing PPO. Continuous transfer still needs a motor-controlled crossing that clears the side face and preserves retained contact shear margins.
