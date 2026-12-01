# C integrated training handoff

Base: `83a11849e6bd4d69dc8df6c3f356e881bb4b847e`. C is primary. No new B or A learning run. The 2 ms body, directional grip law, fatigue/cooldown, shoe friction, guard limits and compiled torque limits were not changed. See [C-first stance evidence](c-first-learning.md) for the prior 125 mm pelvis excursion (clock-only imitation), loaded edging, and learned unloading across compact postures. Neither that excursion nor unloading is a transfer.

## Carrier and limits

`unified_c_landing_v1` adds a separate observation/action ABI to the existing unified worker. It is specific to C, its authored high-step right-foothold, and a calibrated 10 mm reverse start with both hands and the left foot retaining real support. The stance presets remain independently selectable. This design shares PPO, BC, logging, checkpointing and contacts, not policy weights. The new policy observes actual articulation, joint velocities and target tracking, tread-relative pose and velocity, source/destination clearance, forces, shoe load patches, support flags and grip history. No root actuator or external forces. Both grip axes remain explicit. `bind_live_hover` can prepare an episode from the same carrier's live Warp endpoint and motor state with no physics reset; it checks current hover geometry and retained support history. The upstream carrier still owns continuous clearance history. `live_outcome` returns the live resulting state, motor reference/rate, observed supports, measured time, work, fatigue change, and failure. This is a handoff interface, not a demonstrated continuous transfer.

The small-task landed workspace is intentional: the retained foot has less than 1 mm/s slip margin in the reverse witness. The legacy stance controller commands residuals about its admitted reference, clips to ROM, and brakes at 0.5 rad/s and 2 rad/s^2. The landing controller uses tread-relative damped pose feedback at physics cadence, re-evaluating the actual shoe Jacobian rather than being confined to the initial leg angles. A right-knee policy slot integrates desired tread height at up to 5 mm/s (`[-2.5,14]` mm goal bounds); all 27 hinge trims, two grip intents and the support allocation bias remain available. The other hinges act around the calibrated stationary-support reference with deliberately small trims. The right leg follows the moving Cartesian target through physical motors. This integrates a descent reference, not broad free-space hip or pelvis goals. A prior loaded-foot allocator is retained as a small policy-controlled motor correction, not a source of physical reaction forces. The current linear feedforward press is a Jacobian-transposed actuator torque, not an external force. Body capability and geometry are fixed by the pinned task model; the new carrier does not yet generalize calibration across morphology or goal slots.

## Physical findings

| Evidence | Result and boundary |
| --- | --- |
| Native authored tape, 2 ms | 2,741 motor commands match the stored Native qpos/qvel endpoints exactly. Three-contact hover, tread-normal descent, 0.50 s calm destination load around 22 N. |
| Same initial pose and motor tape on Warp | Final phase-aware comparison: retained-support breach at tick 814 (1.628 s), about 10.017 mm/s slip. No destination touch, 8.00 mm gap. An earlier diagnostic failed at tick 956; neither is backend parity. |
| Warp closed-loop transport of Native feedback | Initial slower witness (4 mm/s and 20 N motor press request) touched correctly but failed forbidden load after 0.48 s calm support. Shallower press reference alone did not fix it. |
| Warp calibrated feedback | 8/8 at 4.65 mm/s requested descent and 2.5 mm maximum virtual press depth. First measured manifold ~4.57 mm/s normal, 0.23 mm/s tangential, 0.50 s calm interval, ~21.45 N final destination load, 9.44 mm/s peak reported supporting slip. Absolute work ~13.96 J. |

The loaded-row guard checks all three Warp epochs, forbids side load and loaded destination slip above 10 mm/s, requires all retained supports, and detects source recontact. First-touch row velocity has its own 10 mm/s limits. A destination load gate requires all epochs to show at least 15 N and valid tread support. Success requires a full press and half a second in the calm motion window. The stricter rerun includes 2 degree full-frame and 3 mm tread-center limits at every epoch once the descent begins, plus the 5 mm/s sole-center speed check during the hover dwell. It also passed 8/8 calibrated witnesses. The frozen model hash pins 2 ms; other timesteps are not qualified. The difference between matched open-loop replay and independent feedback qualification is intentional.

[Continuous clearance probe](c-transfer-clearance.md): a collision lookahead flagged the earlier destination side strike 22 ms before impact. Scratch geometry found a detour with 2.745 mm minimum sampled clearance; this is geometry, not achievable travel. A live continuation retained both grips but hit 10.006 mm/s on the left shoe during lift after clearing the source. It never entered the landing hover envelope. The original crossing's 67 mm travel and its strike are not erased. C hand release likewise remains blocked: nominal wide retained-foot slip crossed 10 mm/s before the right grip met its unload threshold. No release was commanded and no destination capture occurred. Decimetre foothold spacing, release and crossing, transfer-to-transfer continuity, and adaptive use of particular techniques are not qualified. The next intervention should target retained-foot shear while moving the free limb, not ease contact guards. Do not splice the two physically independent foot witnesses into a transfer.

## Learning and readiness

64-world seed 42, horizon 16, 100 ms policy cadence. Under the final three-epoch alignment contract, BC recorded 2,240 executed decision rows from same-carrier feedback witnesses. 2,205 were used for fit and 35 held out (one lane on the same fixture). The witness supplies a constant rate command to a closed-loop shoe controller; the demonstration corpus does not cover disturbances, different targets, or support geometries. PPO resumed that checkpoint in a fresh process, accepted 40/40 Adam proposals at `4e-5`, and recorded 256/256 successful training episode endings. The 10,240 PPO decisions generated 505,340 actual 2 ms intervals (49.35 intervals/decision). Measured 387.4 warm PPO decisions/s, 19,120 warm rollout intervals/s (38.2 simulated world-seconds/s), 124.2 worker-inclusive decisions/s (~82.5 s, including initialization/compilation but not the separate BC job). Approx. 388 MiB compute-process memory sampled in the first run, not measured peak. Do not compare decisions/s against 300 ms stance or unqualified crossing without also comparing physical time. Full curves are in `outputs/c-landing-strict/20261201T042154Z-7a0ccaed29df/events.jsonl`. The BC and PPO checkpoints use the final landing ABI only; no restoration from the earlier alignment probe, B, C stance, or detached hand reach.

| Frozen condition (same calibrated fixture) | Mean | Gaussian | Notes |
| --- | ---: | ---: | --- |
| Physical feedback | 8/8 | Not sampled | 0.50 s four-contact dwell |
| Neutral hover | 0/8 | Not sampled | No destination touch; forbidden load at 3.736 s |
| Seed-42 initial policy | 0/24 | 0/72 | Forbidden load, no destination contact |
| BC only | 24/24 | 72/72 | Mean time 3.392 s |
| BC + PPO | 24/24 | 72/72 | Mean time 3.408 s |
| Zero-mean random at final latent scale | Not applicable | 0/72 | Forbidden load, no destination contact |

The sampled evaluation uses fixed seeds 3101-3103 and 24 lanes per seed on one nominal admission. **No measured PPO benefit over BC or case-level robustness.** Pick BC or the physical controller for this fixture. BC wins against initial/random because it reproduces a useful goal command, not because it learned the entire contact controller. Target load stays around 21.45 N, and actual foot motion is about 9.7 mm; this is a landing-only phase, not meaningful free-flight reach in its own right. The time and guard margins are reasons to prioritize broader starts and live connection before longer training.

Artifacts under `outputs/c-landing-strict`: final BC at `20261201T042024Z-2186941ae5ac/checkpoint-0000000000`, PPO at `20261201T042154Z-7a0ccaed29df/checkpoint-0000000010`, their frozen scores in `bc-frozen.json` and `ppo-frozen.json`. The two landing videos replay the sample `evals/20261201T042321Z-2bc1feb947e9/example-gaussian-success`: `videos/landing-ppo-1x.mp4` and `videos/landing-ppo-quarter.mp4`. The neutral stop is `videos/neutral-failure-quarter.mp4` from `evals/20261201T042706Z-840a81d43437/example-neutral-failure`.

Graceful stop and checkpoint continuation were exercised using `outputs/c-landing-stop-test/20261201T083129Z-4b96a239f6f4`: restore the final PPO learner, commit one new rollout (1,024 decisions, 4/4 Adam proposals), discard an in-flight rollout, and save `checkpoint-0000000011`. Raw actor calls (2,048) are not a committed-training budget. The targeted CPU suite ran 47 tests with one archive-dependent skip.

The no-reset API smoke (`outputs/c-landing-strict/live-hover.log`) bound the actual motor-settled hover at simulator time 1.800 s, rejected autoreset, and reached successful load at 5.206 s with 13.959 J work and a 0.50 s stable interval. This validates continuity from the hover endpoint only; the detour probe never reached that endpoint.

| Task | Physically feasible | GPU-trainable | Learned evidence | Posture robust | Layout generalization | Continuous transfer |
| --- | --- | --- | --- | --- | --- | --- |
| C compact partial unload | Yes | Ready | BC + PPO, prior work | Four compact posture cases | Zero-shot wide failed | No |
| C wide partial unload | Yes | Ready on nominal wide | BC + PPO, trained on wide | Not tested | Not tested | No |
| C compact 125 mm pelvis excursion | Yes | Experimental | Clock-only imitation | Not established | No | No |
| C high-step right-foot landing | Yes, Native and Warp | Experimental, one calibrated reverse reset | BC + PPO evaluated on one layout | Not established | Not established | No |
| C high-step detached crossing | Partial live prefix | Blocked | None | No | No | No |
| C hand release/transfer | Loaded entry only | Blocked | None | No | No | No |

`nominal`, `perturbed` and evaluation-only `heldout` banks from the stance carrier remain usable for their admitted C layouts as documented in the prior report. Landing deliberately fails closed on other layouts, sides or reset banks. No promotion from reverse landing to full transfer or hidden final-test use. The existing C unloading policy is useful for its tested scenario, but not a substitute for a full carrier. No learning benefit should be inferred solely from finite optimizer updates or from a perfect training rollout.

The separate C-wide nominal unload run used C-specific BC and 10,240 PPO decisions. It recorded 298/1,104 sustained endings, 18 physical failures, 40/40 accepted proposals, and about 145.4 warm decisions/s. Frozen mean was 24/24 and Gaussian 35/72 (15, 9, 11; one physical guard failure), versus 0/72 random. The old B-wide small-step recipe scored 33/72 per seed; these results do not establish a C-vs-B effect. Compact-to-wide transfer remained unqualified; this is separate training on wide. Artifacts: `outputs/c-wide-unload/20261201T083502Z-f1ee882b5a7c`, `outputs/c-wide-unload/frozen.json`. The saved Gaussian example (3.5 cm peak COM motion, 224 N terminal load, 0.50 s sustained) renders as `outputs/c-landing-strict/videos/wide-unload-ppo-quarter.mp4`. No foot lift-off or technique classification follows.

## Commands

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-training
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
R="$PWD/outputs/c-landing-user"

# Readiness: step the closed-loop physical witness on all 8 lanes.
track eval --initial-policy --preset unified_c_landing_v1 --run-root "$R/smoke" \
  --mode positive --worlds 8 --save-traces --runtime-s 350
track eval --initial-policy --preset unified_c_landing_v1 --run-root "$R/negative" \
  --mode neutral --worlds 8 --runtime-s 300

# Initial learning: initialize from C demonstrations, then 10,240 PPO decisions.
track start --preset unified_c_landing_v1 --run-root "$R/train" --stance-bc-steps 280 \
  --worlds 64 --horizon 16 --seed 42 --transitions 10240 --checkpoint-every 5 \
  --runtime-s 480 --tmux --session-name c-landing-user
# To compare BC alone, add --stance-bc-only and use a distinct run root.
track status --run-root "$R/train"
track stop --run-root "$R/train" --timeout-s 120
tensorboard --logdir "$R"

# Set CKPT to the absolute final checkpoint from status. Resume retains the exact ABI.
track start --preset unified_c_landing_v1 --run-root "$R/continue" --resume "$CKPT" \
  --worlds 64 --horizon 16 --transitions 10240 --checkpoint-every 5 --runtime-s 480
track eval --run-root "$R/frozen" --checkpoint "$CKPT" --worlds 24 --mode gaussian \
  --seeds 3101 3102 3103 --random-seed 3101 --random-seed 3102 --random-seed 3103 \
  --save-traces --runtime-s 400

# Separate C-wide stance baseline, not a landing checkpoint or transfer run.
track start --preset unified_stance_c_unload_v1 --unified-layout wide --run-root "$R/wide-unload" \
  --worlds 64 --horizon 16 --seed 42 --stance-bc-steps 280 \
  --transitions 10240 --checkpoint-every 5 --runtime-s 440

# CPU, read-only reference tape, at the exact calibrated timestep.
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/diagnose_c_warp_landing.py
# Same recorded action tape on Warp, on a free GPU:
"$PY" -B scripts/diagnose_c_warp_landing.py --warp
# No-reset handoff smoke from a motor-settled hover, not a completed crossing:
"$PY" -B scripts/diagnose_c_warp_landing.py --live-hover
```

For rendering, supply the Pillow path as in [MP4 setup](unified-mp4.md) and use `track render --unified --mp4 --speed 0.25 --run-root "$EVAL_EXAMPLE" --output "$R/landing-quarter.mp4"`; `--speed 1` is normal speed. Both rendered and numerical records use actual simulator endpoints; the successful carrier does not play the Native tape.

**Budget gates:** The bounded 10,240-decision recipe and workflows above were exercised locally. 100k/500k/1M were not run and are not recommendations for one calibrated hover. After another guarded initial-state bank and target qualify and frozen tests show improvement beyond BC and the physical feedback baseline, the same continuation command accepts larger budgets (rounded down to full 1,024-decision rolls):

```bash
# Conditional templates only; do not queue these on the current nominal fixture.
track start --preset unified_c_landing_v1 --run-root "$R/100k" --resume "$CKPT" --worlds 64 --horizon 16 --transitions 100000 --checkpoint-every 10 --runtime-s 600
track start --preset unified_c_landing_v1 --run-root "$R/500k" --resume "$CKPT" --worlds 64 --horizon 16 --transitions 500000 --checkpoint-every 20 --runtime-s 2400
track start --preset unified_c_landing_v1 --run-root "$R/1m" --resume "$CKPT" --worlds 64 --horizon 16 --transitions 1000000 --checkpoint-every 20 --runtime-s 3900
```

At the measured warm rate those amounts are roughly 4.3, 21.5 and 43 minutes plus setup and writing, conditional on similar physical duration per decision. Runtime-limited jobs save at validated boundaries; do not kill a worker to hurry checkpointing. Changing task, contact model, or motor semantics is not exact continuation. For meaningful next work, broaden the calibrated landing starting states first, while using the retained-foot slip evidence to design a live crossing. Full-transfer and sequential transfer training commands are intentionally not exposed.
