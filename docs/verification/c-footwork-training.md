# C toe work and detached-motion training

Base `c5a9450fe76dac7130425f500466b848267ed786`. C remains primary. The stock `directional-v1` model, validated stance/landing checkpoints, slip threshold, and actuator limits are unchanged. No paid compute or substantial training was run.

## Shoe and contact decision

The stock collision shape is a flat 80 x 190 x 36 mm box, not the rendered upper. It has constant width and permits heel and midfoot collision. Its compiled axes are `+Y` forward and `-Z` toward the sole; medial is positive X on LF and negative X on RF. Stock inside/outside labels refer to lateral bands that span the entire bottom: they are not exclusively forefoot. In the prior C clips, tilted inside on all three layouts and tilted outside on compact were actual loaded side support, with about half the bottom load in intersecting toe rows and headings within about 2.5 degrees of frontal. Slab and wide outside concentrated load laterally but did not pass the tilt gate. Neither neutral flat support nor the previous edge attempts demonstrate a toe-centered turn, heel-hook, smear, or full climbing technique. No heel-band load in those specific traces does not make the entire rear half of the box non-load-bearing. See [contact and joint audit](c-slip-and-shoe-audit.md) for same-row reductions and comparative raw values.

`boulder_v1.toe_shoe.toe_shoe_xml` provides an opt-in **diagnostic** collision substitution: one mirrored asymmetric convex mesh per foot, 28 mm toe width and a 12 mm bevel over the forward 35 mm, with the old boxes retaining exact compiled mass/inertia and supplying anatomical frames but not collisions. Explicit contact pairs are moved, not duplicated; friction parameters are unchanged. MuJoCo can recenter/rotate the compiled mesh, so its local coordinates cannot be used as shoe coordinates. The Native body probe adapts row lookup to physical mesh IDs while retaining anatomical frames and unchanged support calculations. It does not install a production mesh preparation or clearance contract. Warp toe mesh is **not qualified**: compiled margin/multicontact compatibility and candidate geometry need separate validation before using it in any GPU run. The 30-wide Warp motion task uses the original boxes.

The body drives hip pitch/roll/yaw, knee flexion, ankle pitch/roll, and waist yaw/pitch/roll; there is no independent ankle yaw. Heel direction under load therefore depends on the full articulated chain. The full-body yaw reset stalled at the RF ankle roll limit on that fixed stance; the live motor attempt instead stopped on slip after 4.81 degrees, despite viable scratch waypoints. These are pose/control/contact limits in the measured cases, not a reason to add a toe hinge or lock a toe to the tread.

## Toe witnesses and limits

| Test | Physical result | Scope |
| --- | --- | --- |
| Native C pointed RF support | 264 N at first endpoint, 284 N at 1.25 s; both measured endpoints 100% toe band. Longest calm guard-clean window 0.908 s, peak slip 7.65 mm/s. | Full body, adapted mesh, both hand grips and both shoes supported. A stock box at the same reset pose would penetrate about 9.1 mm; not stepped at that pose. |
| Isolated LF and RF toe pivots | About 110 N on a 16 mm square tread while turning roughly 30 to 60 degrees in 3 s, peak slip 3.22/3.25 mm/s. Heel clearance >48 mm, tracked forefoot-point drift <0.7 mm. | Mechanism fixture, actual collision, externally applied compressive load and bounded orientation torque. No weld, horizontal push or live pose edit. Not a climbing witness. |
| Isolated medial/lateral forefoot | Same-row intersections carried approximately 110 N near +/-45 degrees yaw; two sides demonstrated on both shoes. | Separate fixture rests; each is a corner contact, not an edge-transition trajectory. |
| Fast pivot contrast | Same isolated LF command swept in 0.5 s, still about 110 N, peak slip 17.90 mm/s. | Failed the unchanged limit; physical contact alone is not a pass. |
| Native whole-body RF turn | 4.81 degrees clean, toe-point drift 6.60 mm at stop, 281 N at failed endpoint, 10.0017 mm/s endpoint slip. | No qualified 30 degree whole-body pivot, inside/outside transition, or transfer. |

[Fixture protocol and measured contact/COP rows](c-toe-support.md) and [whole-body adapter/replay](c-body-toe.md) contain exact CPU commands and traces. The fixture and the full-body body-inertia/collision checks do not establish mesh generalization or Warp support parity.

## Unchanged slip guard

Both original backends measure each contacting body's velocity at the same solver contact location, subtract them, and take the norm of the relative tangent component. Angular velocity is included. This is not shoe-center speed, COP migration, a closest-point airborne velocity, or a normal impact speed. A rolling toe point can remain still while the heel moves; other loaded points can still slide. Guard reductions include a broader set of positive-load rows than the reported slip telemetry. No slip semantic correction was needed. Native replay reproduced both the 9.469 mm/s passing reversal and the long reversal's endpoint change from 8.459 to 22.372 mm/s with 578 N of load. Pairing integrated velocity with the applied geometry would have wrongly failed the applied solve. The current task checks all three solve epochs and leaves the 10 mm/s limit intact.

## Motion timing

Physical durations below are simulated time after admission, not encoded video duration or the command ramp alone. Goal smoothstep accelerates and decelerates the **reference**; post-ramp tracking and the 0.50 s calm dwell remain necessary. The controlled hinges still use the same 0.5 rad/s and 2 rad/s2 reference brake and original torque range. Native legacy motion updates goals at every 2 ms interval; Warp holds a policy command for 100 ms but integrates path progress and updates the measured Jacobian at 2 ms. The 5 mm/s calm/landing gates are separate from free-flight speed, as is the loaded-contact veto. No claim that these speeds are human norms or dynamic transfers.

| Detached motion | Command ramp | Peak actual speed | Arrival/dwell |
| --- | ---: | ---: | --- |
| Native RF comparison | 3.0 -> 1.2 s | 69 -> 159 mm/s | Final 10 mm band at 2.932 -> 1.730 s; dwell by 3.680 -> 3.586 s. The 1.8 s ramp qualified earliest, at 3.490 s. |
| Native slab LH comparison | 2.2 -> 1.0 s | 78 -> 108 mm/s | Final 10 mm band at 2.330 -> 2.170 s; dwell by 3.146 -> 2.958 s. Measured distance about 123 mm. |
| Warp stock-shoe RF feedback, 140 mm goal | 1.8 s | 106 mm/s | 8/8; about 137 mm actual peak; 2.864 s including settling/dwell; 9.37 mm/s reported retained slip. |
| Warp stock-shoe RF feedback, 140 mm goal | 1.2 s | 150 mm/s | 8/8; about 137 mm actual peak; 3.388 s including settling/dwell; 9.40 mm/s reported retained slip. |

The shorter Warp command ramp increases physical travel speed but **lengthens total completion** because settling dominates. Start with 1.8 s; keep 1.2 s as a separately scored challenge. Neither test includes continuous lift-off, approach-to-contact, or landing. The older isolated landing task remains independently selectable, with its slow first-touch guard. [Native timing details](c-detached-motion-duration.md) contain repeatable hand/foot commands. Warp hand motion remains unqualified.

## GPU carrier and validation

`unified_c_foot_motion_v1` is for the calibrated C high-step right-foot reverse hover only, using a stock shoe. The learner sees live state, qpos/qvel, reference errors, tread-relative sole pose and velocity, both hold gaps, final goal offset, displacement goal, path progress, loaded foot bands, current support forces, grip flags and clocks. The knee coordinate drives signed progress; positive moves, zero pauses, negative reverses toward the start. All 27 joint trims, both grip intent channels and a bounded support-allocation channel remain available. The support trims are deliberately small: margin in the retained LF is less than 1 mm/s. This is an independent residual/trainable progress contract, not a new coordinated toe pivot policy. The existing coordinated stance presets are preserved.

The reverse carrier uses a motor-admitted hover, no live state writes, checks source and destination gaps/manifolds and prohibits contacts on the moving leg during the motion. Actual retained contacts must remain valid at all epochs. Success requires directional travel, at most 10 mm goal error, calm articulation, a slow sole and a continuous 0.50 s dwell. The neutral drive had no qualifying movement and hit forbidden load in all 8 lanes after about 3.734 s, so this is not an indefinitely stable neutral stance. A stance neither counts as moving nor bypasses admission. Checkpoint observation/action ABI differs from landing, hand reach, and unloading, even where motor/action count matches. Exact resume keeps the saved shape/condition; frozen evaluation can change configured distance (0.08-0.14 m) and ramp duration (1.2-3.0 s), not layout or reset. Physical results cover the 140 mm target at both tested timings and the 100 mm target at 1.8 s. Unsupported combinations fail closed; this is not a curriculum over many layouts.

**Operational smoke only:** 64 worlds x 16 horizon, one 1,024-decision PPO rollout, 51,200 active physics intervals, 4/4 accepted Adam proposals with the unchanged KL cap. The 40-step BC fit archived actual same-carrier commands and states: 1,856 executed demonstration decisions, 1,827 used for fit and 29 held out from a lane on the same start. No Native motor commands were used as PPO action labels. Fresh process restore evaluated 8/8 mean, 8/8 Gaussian and 0/8 random on the same nominal fixture; there is no pre/post or held-out learning claim. A second process resumed and stopped gracefully before collecting any new PPO decision (`interrupted_checkpointed`). A separate BC-only check at the 100 mm target and 1.8 s ramp captured 8/8 passing physical witnesses (232 decision rows), performed two optimizer proposals and saved `checkpoint-0000000000` with zero PPO decisions. Total **1,024 new PPO decisions**. First-rollout PPO was 32.2 decisions/s including compile; complete BC+PPO worker about 119 s. A single cold update cannot estimate warm throughput or the wall time of a substantial campaign.

| Task | Usable scope |
| --- | --- |
| Detached RF stock shoe | Physically qualified for 140 mm at 1.8 and 1.2 s, and 100 mm at 1.8 s, on one reset; GPU operational, movement preset experimental. |
| Detached LH | Faster Native physical candidate only; no new GPU preset. |
| Toe-on and forefoot edges | Isolated Native fixture; pointed full-body support prototype. No mesh BC/PPO. |
| Loaded toe pivot / edge transition | Loaded fixture pivot qualified only at 3 s; live full-body pivot stopped. Transition not qualified. |
| Whole-body posture / landing | Existing C presets retain their previously measured scope. Neither is a continuous transfer. |
| Continuous transfer | Blocked; no release-to-flight-to-loading chain qualified. |

## User-operated GPU workflow

Run from the C worktree on a free local GPU. Scripts use the installed environment read-only. Separate run roots and set `CKPT` to the recorded checkpoint directory (the exact `latest.json` path is printed by `status`). The smoke ran BC and PPO in one job, then tested physical witnesses, checkpoint restore and `stop`. BC-only and scratch are supported by the same CLI; no independent training sweep was run. Use `track presets` to list stance, reach, landing and foot-motion presets. Stance alone supports wider layouts and posture banks where documented; `unified_c_foot_motion_v1` is restricted to right foot, `asymmetric_high_step`, nominal hover and independent residual exploration. Do not select the diagnostic mesh in a production task.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-training
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
R="$PWD/outputs/c-foot-motion-user"

# Feedback and neutral prerequisites, not training.
track eval --preset unified_c_foot_motion_v1 --initial-policy --mode positive --worlds 8 \
  --stance-motion-duration 1.8 --save-traces --runtime-s 320 --run-root "$R/witness"
track eval --preset unified_c_foot_motion_v1 --initial-policy --mode neutral --worlds 8 \
  --save-traces --runtime-s 300 --run-root "$R/neutral"

# Gather guarded demonstrations and save BC-only. No Native tape is imported.
track start --preset unified_c_foot_motion_v1 --worlds 64 --horizon 16 --seed 42 \
  --stance-motion-duration 1.8 --stance-motion-distance .14 --stance-bc-steps 40 --stance-bc-only \
  --run-root "$R/bc" --runtime-s 420
# Exact lightweight BC-only plumbing reproduction on the shorter goal:
track start --preset unified_c_foot_motion_v1 --worlds 8 --horizon 16 --seed 42 \
  --stance-motion-duration 1.8 --stance-motion-distance .10 --stance-bc-steps 2 --stance-bc-only \
  --run-root "$R/bc-smoke" --runtime-s 320
track status --run-root "$R/bc"
# Set BC to the verified BC-only checkpoint, then freeze before further learning.
track eval --checkpoint "$BC" --worlds 24 --mode gaussian --seeds 3101 3102 3103 \
  --random-seed 3101 --random-seed 3102 --random-seed 3103 --save-traces --run-root "$R/bc-eval"

# User-operated initial 10,240 PPO decisions from the BC optimizer state.
track start --preset unified_c_foot_motion_v1 --resume "$BC" --worlds 64 --horizon 16 \
  --transitions 10240 --checkpoint-every 5 --runtime-s 600 --run-root "$R/train" \
  --tmux --session-name c-foot-user
track status --run-root "$R/train"
tensorboard --logdir "$R"
# If needed:
track stop --run-root "$R/train" --timeout-s 120

# Teacher-free scratch ablation, NOT a continuation. Use a separate root.
track start --preset unified_c_foot_motion_v1 --worlds 64 --horizon 16 --seed 42 \
  --transitions 10240 --runtime-s 600 --run-root "$R/scratch"

# CKPT is a committed checkpoint. One example of independent frozen challenge.
track eval --checkpoint "$CKPT" --worlds 24 --stance-motion-duration 1.2 \
  --mode gaussian --seeds 3101 3102 3103 --random-seed 3101 --random-seed 3102 \
  --random-seed 3103 --save-traces --run-root "$R/fast-frozen"
```

**Budget gate:** At most start around 10k decisions on this fixture, and skip PPO if the frozen BC controller already meets the intended outcome. Before scaling, admit and score genuinely different goals/starts, and compare to the already successful feedback baseline. Do not queue 100k+ on repetitive nominal successes. These are **conditional CLI templates**, not experiments validated at those budgets. Budget rounds down to whole 1,024-decision rollouts; runtime-limited jobs may finish fewer. Keep the continuation root independent of the source checkpoint, select an unused tmux session name, and use the exact saved condition. No reliable runtime extrapolation is available from the single cold smoke.

```bash
track start --preset unified_c_foot_motion_v1 --resume "$CKPT" --worlds 64 --horizon 16 \
  --transitions 100000 --runtime-s 1800 --checkpoint-every 10 --run-root "$R/100k"
track start --preset unified_c_foot_motion_v1 --resume "$CKPT" --worlds 64 --horizon 16 \
  --transitions 500000 --runtime-s 7200 --checkpoint-every 20 --run-root "$R/500k"
track start --preset unified_c_foot_motion_v1 --resume "$CKPT" --worlds 64 --horizon 16 \
  --transitions 1000000 --runtime-s 14400 --checkpoint-every 40 --run-root "$R/1m"
```

For checkpoint ABI details, stance/landing, and their exact tested CLI, see [integrated training](c-integrated-training.md) and [C stance](c-first-learning.md). Continuous transfer is not enabled. The remaining engineering priorities are pressure/pose control through a full-body pivot, valid mesh clearance and Warp admission, and deceleration into an independently guarded landing from a real crossing rather than a reset.

## Saved evidence

GPU outputs under `outputs/c-natural-foot`: smoke `20261202T040421Z-55a1e36d440f/checkpoint-0000000001`, graceful stop `20261202T041600Z-6cb1a558d0ae`, shorter goal BC-only `20261202T093153Z-02c7ff43802b/checkpoint-0000000000`, feedback default `evals/20261202T040224Z-5f2b293d1008`, restored smoke `evals/20261202T041210Z-7fec88b8daa5`, fast feedback `evals/20261202T041325Z-e17d82ae7ece`, and neutral `evals/20261202T041444Z-7970b8b3119b`. See `environment.json`, `events.jsonl`, `evaluation.json` and the `example-*` trace directories. The yellow hold marker in the detached-foot videos labels the **hold the foot must stay clear of**, not the free-space goal. Close-up cameras remain fixed and timestamps are from saved endpoints.

Render from a frozen example directory using the Pillow setup in [MP4 reproduction](unified-mp4.md); set `EXAMPLE` to that directory:

```bash
"$PY" -B scripts/render_unified_learning.py --source "$EXAMPLE" --mp4 --fps 25 \
  --speed 1 --focus-geom right_foot_geom --output "$R/foot-1x.mp4"
"$PY" -B scripts/render_unified_learning.py --source "$EXAMPLE" --mp4 --fps 25 \
  --speed .25 --focus-geom right_foot_geom --output "$R/foot-quarter.mp4"
```
