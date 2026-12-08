# C support equilibrium and source release

Base `0e004eb`. The goal is a real source departure before connected motion, not another landing campaign. Historical records and checkpoint ABIs are unchanged. [Matched landing baseline](c-release-landing-baseline.md): both 98,304-decision pilots preserved their success counts and made modest changes, including 0.48-1.27% less mean time and 0.67-2.26% less work across deterministic cases. Terminal load increased slightly and dwell did not change. Neither met the 5% efficiency-at-ceiling gate. No larger landing pilot was started.

## Physical Results

The new `c_release_high_step` plant uses the existing directional C / Toe-v1 model with a real source tread inserted under the calibrated detached hover and a separate destination tread, both compiled before simulation. The simulated episode begins after live motor preparation, not after a contact-state edit. The `release_loaded` band is a **loaded source on this fixture**, not the previous 296 N RF stance on the easy slab. Both feet remain ordinary unilateral contacts. The fixture variants move compiled holds; a +1 mm source-normal variant was separately tested. The present carrier has only RF release; it does not claim mixed moving limbs, favorable new slab geometry, or morphology adaptation.

| Family / evidence | Measured entry RF load | Result |
| --- | ---: | --- |
| Release-ready, development | 17.6 / 20.6 N | Neutral 2/2, 0.808 / 0.950 s; rate/depth intervention 2/2, 0.742 / 0.862 s. Both hold controls failed without departure. Terminal RF gap about 2.9 mm. |
| Light, train | 30.6 / 36.5 N | 2/2, 1.108 / 1.156 s; source clear about 3.0 mm. |
| Moderate, train | 52.4 / 61.4 N | 2/2, 1.228 / 1.252 s; source clear about 3.1 mm. |
| Loaded, train | 81.9 / 84.8 N | 1/2, case 419 passed in 0.994 s with 2.08 mm gap and 9.97 mm/s peak slip. Case 418 unloaded, but the tread guard stopped the first part of lift with a small remaining source row and about 10.38 mm/s peak slip. |
| Offset variant, light (separate XML) | 30.6 / 36.5 N | 2/2; source clearance about 3.0 mm and peak slip 9.18 / 9.21 mm/s. |
| Native fixture | 83.64 N median during final loaded window | Actual mesh and enclosing-box separation, .20 s clear, completed at 6.116 s; not a Warp surrogate. Matched Native powered hold measured ~79.6 N in its final .50 s. |

The fixed Warp comparator is prepared at 94 N **motor press request** and mechanically settles. Actual three-epoch measured source normal averaged **85.44 N** during its terminal window. Every lane in a bank uses that comparator, not its own starting load; 20% is about **17.09 N**. Near-threshold starts can still be above it and must unload physically. Across the release-only passes, the owner measured zero source force and actual source-manifold absence plus a positive conservative box gap for .20 s. Both real hands and the retained LF remained valid. On release-ready case 402, retained LF was about 487 N at departure; peak retained slip was near 9.13 mm/s. Source normal and work differ under the rate intervention; its lower work is not evidence of a policy improvement. Selective reset was tested with live negative-control lanes and finished positive lanes in one Warp batch; live integration fields, contact state, observation, and RNG were not reset.

### Equilibrium and Reachability

The independent Native LP uses actual measured Toe-v1 contact points and friction-pyramid coefficients, held hand anchors, directional cone inner approximation with a relaxed outer check, fatigue-adjusted caps, transformed gravity and passive terms, all six free-root balance rows, ROM, and asymmetric motor torque bounds with 10% reserve. On the dynamically loaded pose it found fixed-pose witnesses for all four supports and for omission of RF, LH, or RH. It also found a retained-three witness at the Native departure endpoint, with maximum absolute free-root residual below `7e-13` in generalized force coordinates. These are conservative point-reaction solutions under that model; they are **not** contact commands or proof a stable dynamic path exists. An outer LP failure is a fixed-pose negative, a conservative-only miss is inconclusive, and a missing contact row is missing evidence. The solver's hypothetical reactions are never sent to either physics backend.

### Connected Attempt

The optional `step_connected` witness carries the state on **one Warp owner** from loaded source to unload, lift, swing and a destination approach command modeled on the qualified balanced-press landing. No reset or restore occurs at phase boundaries. The first route (case 419) achieved source separation and **56 mm** peak travel, then made forbidden early contact with `geom_rf_release_destination` / `right_toe_shoe_geom` (49 N). The overhead waypoint avoided that strike but hit `resting_wall_geom` / `left_toe_shoe_geom` at 1.936 s into the release episode. The original endpoint row measured **36.25 N** at `(-0.166878, 0.000000257, 0.473356)` m. No new destination load or stable dwell qualified. Earlier `land_near`, `land_approach`, and `land_move` remain independently qualified from reverse entries on their historical model; the connected witness is not a claim that those old presets can consume any release endpoint. Do not use a reset at their start to complete this witness. No second transfer was attempted because no first transfer qualified. Hand omission was screened statically; no new hand release or capture qualified. The next physical target is a retained LF posture with more wall and loaded-slip margin during crossing, not an increased optimizer budget.

## Carrier and Learning

`unified_c_release_v1` has its own 183-observation / 31-action ABI. Observation includes measured source normal, fixed comparator normal, initial normal, source clearance, low-load timer, phase/lift progression, tread slip and shoe speed in addition to the measured state, references and forces. The 27 limited hinge trims, two grip intents, bounded release depth relief, and independent rate go through physical motor/control limits. Zero follows the neutral unloading controller; rate `-1` holds the reference, not physics. Servo press uses a root-balanced reaction estimate only to compute hinge torques. All four contact-state clocks, equality anchors, fatigue, actual velocities, reference and rate propagate through the connected witness. Old landing checkpoints cannot initialize this ABI.

In every original applied, endpoint, and current solve, release requires a seated low-load interval below 20% for .10 s, then zero positive raw normal, no source manifold, and a >0.2 mm conservative separation for .20 s. Invalid loaded tread rows, unwanted collision, retained-contact/grip/ROM failures and the 10 mm/s loaded slip limit remain faults. No force is applied to the root. The clean per-tick reward is `.43 * new_best_fractional_unload + .25 * first_verified_separation + completion - .0007 * absolute_work_J - .022 * dt`. Repeated progress does not pay. Failure overrides that tick with `-.8`; an operational abort stops the learner. Preparation retains a physical positive source load even in the lightest band. Preparation and evaluation are separately accounted from learning.

Exactly **1,024 PPO decisions** were used, one 32 x 32 rollout on release-ready, not a hyperparameter sweep. There were 99 successful episode endings, 0 failures, 48,417 active 2 ms intervals, 2 accepted and 2 finite KL-rejected proposals (max `.02658`, gate `.02`). Fresh grouped exploration used scalar `.07`, grips `.02`, and release depth/rate `.15`, with the existing tanh likelihood. Frozen restore succeeded: 8/8 mean, 24/24 Gaussian and 24/24 matched random, also the initial release-ready counts. No BC fitting, learned improvement or generalization claim. Loaded development feedback was 4/8 with only one of two cases passing; initial mean 4/8 and Gaussian/random each 6/24. That is a non-ceiling bounded experiment candidate, not a controller-qualified bank.

| No-update GTX 1660 scan | Decisions/s | Active intervals/s | Device-wide sampled peak | Timed resets |
| --- | ---: | ---: | ---: | ---: |
| 256 x 32 | 744 | 34,956 | 1,794 MiB | 2,416 |
| 512 x 16 | 889 | 42,236 | 2,011 MiB | 1,952 |

Each scan used an 8,192-decision batch, seeded normalized starting data, synchronized warm repetitions, and no optimizer. These are not PPO rates or a learning-efficiency comparison. Use 256 x 32 for the primary learning comparison. Physical evidence is local to one favorable fixture family and does not prove learned adaptation, sequential climbing, or robustness across load ranges.

## Operator Queue

Run in `/home/yuchan/Desktop/project/boulder_prototype-c-release`. Default release mode requires positive feedback on every development case; no automatic escalation or landing jobs run in this mode. The bounded loaded mode instead requires the exact Native equilibrium/departure and no-update Warp observations below; the queue pins both evidence files and verifies the plant and comparable load/cohort. It never allows more than 32,768 committed decisions for that experiment. Historical landing promotion rules are unchanged.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export BOULDER_LOCAL_CACHE_ROOT="$PWD/outputs/c-release-cache"
R=outputs/c-release-verification
Q=outputs/c-release-user/ready
"$PY" -B scripts/run_c_transfer_queue.py --release --queue-root "$Q" --worlds 256 --horizon 32 --readiness-only
# Omit --readiness-only to start the user-operated 100k tier (98,304 rounded/committed if completed).
"$PY" -B scripts/run_c_transfer_queue.py --release --queue-root "$Q" --worlds 256 --horizon 32

# Alternative capped loaded pilot (run separately, not concurrently):
"$PY" -B scripts/run_c_transfer_queue.py --release --queue-root outputs/c-release-user/loaded \
  --worlds 256 --horizon 32 --release-evidence "$R/native-equilibrium/report.json" "$R/loaded-pilot-evidence/report.json"

# Monitor: queue.jsonl, attempt logs, completed.json, and TensorBoard.
"$HOME/.venvs/tensorboard/bin/tensorboard" --logdir outputs/c-release-user
# To stop a queue, touch "$Q/STOP" (or send SIGTERM to that queue process).
# Remove STOP after shutdown, then repeat the same options to resume unfinished stages.

# CKPT must be a real release checkpoint. Final is not used for promotion.
"$PY" -B scripts/train_track_a.py eval --checkpoint "$CKPT" --stance-eval-bank development --worlds 24 \
  --mode gaussian --seeds 3101 3102 3103 --random-seed 3101 --save-traces --run-root outputs/c-release-frozen
```

Both queue modes were verified through real readiness and pinned cohort checks; the smoke was a separate manual Track A run. No user-budget queue was started. Persistent restart/stop, accounting and corruption protection are inherited from the tested transfer queue; exact learner resume intentionally starts fresh admitted physics. Release-loaded never reuses landing or release-ready weights. Do not run staged learning and readiness jobs concurrently on this GPU.

Local artifacts: `outputs/c-release-verification/` includes `native-equilibrium`, `ready-dev`, `light`, `moderate`, `offset-light`, `loaded-pilot-evidence`, `loaded-rows`, `overhead-route`, the no-update `scaling-*.json`, `queue-ready`, `queue-loaded`, `smoke`, `frozen`, and `videos`. Smoke state SHA-256 `6a5531438f8a954c7dc3fb028c424e3e31e28c20dae24908bde34cef980b6c2b`. Videos are normal-speed saved endpoints with force and clearance overlays. Release, hold negative, faster intervention and connected failure are separate recordings; there is no claimed complete or sequential transfer clip.

## Readiness Matrix

| Outcome | Physically Admitted | Dynamic Evidence | Learner / Generalization |
| --- | --- | --- | --- |
| Three retained contacts | Yes | Native and Warp, while RF separated | Fixed-pose LP gives capacity evidence, not a learned adaptation result |
| RF release-ready | Yes | Matched positive and hold control; selective reset | PPO plumbing and frozen restore only; no improvement |
| RF light / moderate | Yes | 2/2 each on train; additional geometry for light | GPU carrier executable; no PPO or held-out result |
| RF loaded | Yes | 1/2 on train and 4/8 development feedback | Bounded evidence-gated pilot, not resolved |
| Connected destination | Source yes | Actual departure and travel; forbidden contact during crossing | No complete transfer, no second transfer |
| Hand release | Fixed-pose wrench screen only | No newly qualified hand release or acquisition | Not ready |

Verification: 39 targeted CPU tests passed and one was skipped. All success and contact observations above came from physical runs, not test stubs. Representative decoded release frame inspected at 0.90 s recorded elapsed time.
