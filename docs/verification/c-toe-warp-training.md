# C toe-v1 Warp movement

Base `a893c033c18cd8ab2ac6ac2fabe7342093dfe2bc`. C remains primary. `unified_c_toe_foot_motion_v1` uses the actual asymmetric beveled meshes on **both** feet. `unified_c_foot_motion_v1` retains the stock boxes. No stock-shoe checkpoint is a toe checkpoint. The 27-hinge body, compiled inertias, friction, 2 ms physics, directional grip and loaded-point slip law are unchanged. No substantial training was run.

## Backend and support

Production `build_contact_model(..., shoe="toe-v1")` binds physical collider IDs separately from anatomical frame IDs. Native and Warp attribute solver rows to the mesh, while anatomical boxes provide axes and extents for tread alignment and regional measurement. Those boxes are noncolliding inertia/frame references. All current toe layouts have zero compiled geom and pair margins/gaps; no multicontact workaround is needed on the foothold pair. Warp warns that **capsule/mesh** pairs have at most one point. This warning does not concern the shoe/tread box pair and does not justify ignoring colliding limbs. Compiled frame, mass, torque, collision-pair and mirrored hull tests are in `test_unified_contact_shoe.py` and `test_toe_shoe.py`.

The stock high-step hover preload failed on toe-v1 at tick 3 (6 ms): the retained LF forefoot row carried 243.6 N but exceeded 10 mm/s at endpoint/current (10.362 mm/s Warp, 10.361 mm/s Native; 6.915 mm/s stock Native). This is a changed contact-mechanics/reset interaction, not a missing row, invalid grip, or conversion error. A first calibration lowered early retained slip but let the moving toe contact the wall at 0.504 s, 27.81 N. The final version pins heelward_v1: calibrated cold RF/LF hinges and bounded motor preload, with a **12 mm heelward RF hover offset** from the stock goal. No hold, collider, threshold, or live state was repositioned. Both variants require actual retained grips/support and no forbidden loads. For foot-motion source and target clearance the anatomical box is a conservative envelope of the measured convex hull, supplemented by actual moving-leg manifolds; it is not an exact mesh distance or a whole-scene clearance certificate. Static toe-source preparation remains unqualified on other layouts.

The calibrated pose has about -0.605 mm deepest measured LF reset penetration (inside -1 mm) and no unexpected reset manifold; static preflight still reports unsupported distance queries for 57 other pairs. Both Native diagnostics and Warp passed the nominal 1.8 s hover and 140 mm cubic motion (2.860 s plus the preceding hover; peak loaded LF slip about 9.143 mm/s). Warp had 305 consecutive qualifying hover ticks against 100 required in the heelward diagnostic. Both hands and LF carry load; RF is detached. Do not interpret the independently prepared heelward reset as a completed crossing.

### Pointed and rotating foot

Native stock-model API with `toe-v1` collision binding reproduces the compact pointed full-body 1.25 s rest; the toe carried about 284 N at the end. Matched open-loop Warp replay generated **actual forefoot support** through 608 clean intervals, with a 0.544 s clean calm window, but **failed** the fixed 1.25 s qualification. At 1.218 s, RF slip was 9.95 mm/s applied and 11.07 mm/s endpoint/current; the toe still carried 236 N. This is not a backend qualification for the pointed rest. That normal load was forward of 57 mm, but only 19.9 N counted in the old sole-bottom toe band at the stop: most rows were on the bevel above its height cutoff. Use same-row location and measured normal load, not independent yaw/edge-band totals, to describe it. A one-tick mixed hand-intent check on Warp withheld a link in one world without changing the other world's discrete decisions/anchors; numerical differences were within unchanged-input repeat tolerance, not bitwise equality.

[Whole-body reorientation probes](c-toe-rotation.md) preserved the original 10 mm/s material-point guard. Leg shortening removed only 6.1% of load; no yaw entry. Reaction-balanced hinge feedforward reduced RF load from 284.3 to 158.7 N but left about 58.7 N of tangential shear and 8.73 mm/s point speed at entry. The turning attempt stopped after only 0.73 degrees of clean yaw when one loaded toe row reached 10.0046 mm/s. The friction budget was about 50% utilized, there was no motor saturation, and other supports remained valid. Partial unloading alone did not control the finite forefoot patch. Neither the earlier 4.81 degree loaded attempt nor this unload-based proposal qualified a whole-body pivot, transition or landing. Do not treat isolated fixture rotation as a completed climbing technique. Full separation followed by reorientation remains a candidate rather than a pass.

## Timing and movement task

The 30-wide interface uses live tread-relative goal feedback and all hinge trims, explicit grip intents, and the motor-only support correction. The stock and toe presets keep independent residual exploration for foot motion; the coordinated exploration of other supported tasks is unchanged. The signed rate channel drives bounded path progress with cubic or quintic acceleration/deceleration shaped at 2 ms. The learner acts every 100 ms. No changes to the 0.5 rad/s, 2 rad/s^2 reference brake or actual contact guards. The horizontal/vertical route, initial-state family, and right foot are pinned to the calibrated high-step example. Try other admitted goals before scaling. The movement fixture cannot silently switch to landing or adopt an arbitrary new layout/reset.

Every listed condition passed **8/8** feedback trials. Timing uses world-space anatomical sole-center samples from one saved lane (100 ms arrival quantization); onset is first 1 mm displacement, arrival first at most 10 mm from the final goal. Travel averages use successive measured samples, peak is from the physics-cadence carrier, and settling is completion minus arrival and the required 0.50 s dwell. All times start at admitted hover, not cold reset.

| Goal / profile / command ramp | Onset (s) | First arrival (s) | Travel (s), avg / peak (mm/s) | Settle (s) | Total incl. dwell (s) | Peak LF slip (mm/s) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 140 mm / cubic / 1.8 s | 0.30 | 2.20 | 1.90, 77 / 105 | 0.16 | **2.860** | 9.143 |
| 140 mm / cubic / 1.2 s | 0.20 | 1.90 | 1.70, 103 / 148 | 0.93 | 3.328 | 9.265 |
| 140 mm / quintic / 1.2 s | 0.30 | 2.00 | 1.70, 107 / 162 | 0.91 | 3.406 | 9.339 |
| 140 mm / quintic / 1.8 s | 0.40 | 2.20 | 1.80, 88 / 129 | 0.50 | 3.196 | 9.211 |
| 100 mm / cubic / 1.8 s | 0.30 | 1.80 | 1.50, 62 / 81 | 0.52 | 2.816 | 9.105 |

The 140 mm requests produced roughly 136-137 mm peak actual displacement. Quintic has zero reference acceleration at the endpoints, but still increased peak speed and settling in these runs. Cubic 1.8 s is the fastest *complete* 140 mm condition, not merely the slowest-looking one. Arrival and settling differences are consistent with nonmonotonic tracking near the target; do not count the planned ramp end as achieved posture. There is no confirmed faster continuous transfer or toe-pivot transition. Warp hand motion with this shoe remains unqualified; the earlier 123 mm result is a separate Native stock-shoe hand witness. Existing stock landing and its guarded handoff are preserved, but no live toe-mesh crossing-to-landing qualified.

## Smoke and ABI

One 64-world x 16-horizon smoke recorded 1,856 executed toe-specific demonstration decisions (1,827 fit and 29 held out on the same fixture), made 24 BC optimizer proposals and collected **1,024 new PPO decisions**. Of four PPO proposals, three passed and one was rejected with KL 0.021647 at the unchanged 0.02 cap. Fresh-process restore gave 8/8 mean and 8/8 Gaussian on this same fixture, vs 0/8 random. This validates operational plumbing only; no learning improvement, robust correction, or separate long BC experiment follows. Cold-run throughput including compile is not a reliable warm rate. Checkpoint `outputs/c-toe-warp/20261203T020746Z-532b3d58699d/checkpoint-0000000001` preserves BC lineage and the actual model/timing condition. `--resume` inherits that condition; frozen eval can vary distance/duration, not shoe/profile. Do not initialize toe from stock or hand/landing/stance checkpoints. No second PPO rollout was run.

## User workflow

Commands below use an installed read-only environment, fresh output roots and a free GPU. Feedback, combined BC/PPO smoke, and frozen restore were exercised. The BC-only and continuation templates use the same archive and CLI paths; fitting and PPO budgets beyond the smoke are user-operated. Toe work and transfer remain research, not training presets. `--stance-shoe stock` plus the stock foot-motion preset selects the box control.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-training
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
track() { "$PY" -B scripts/train_track_a.py "$@"; }
R=outputs/c-toe-user

# Physically qualified default and alternate goal; real feedback, no actor fit.
track eval --preset unified_c_toe_foot_motion_v1 --initial-policy --mode positive \
  --worlds 8 --save-traces --runtime-s 320 --run-root "$R/feedback"
track eval --preset unified_c_toe_foot_motion_v1 --initial-policy --mode positive \
  --stance-motion-distance .10 --stance-motion-duration 1.8 --worlds 8 \
  --save-traces --runtime-s 320 --run-root "$R/feedback-short"

# C toe-shoe demonstrations and BC-only. Conditions for BC and PPO must match.
track start --preset unified_c_toe_foot_motion_v1 --worlds 64 --horizon 16 --seed 42 \
  --stance-motion-distance .14 --stance-motion-duration 1.8 --stance-motion-profile cubic \
  --stance-bc-steps 24 --stance-bc-only --runtime-s 420 --run-root "$R/bc"
track status --run-root "$R/bc"
# Set BC to the reported checkpoint-0000000000 directory.
track eval --checkpoint "$BC" --worlds 24 --mode gaussian --seeds 3101 3102 3103 \
  --random-seed 3101 --random-seed 3102 --random-seed 3103 --save-traces --run-root "$R/frozen-bc"

# Only if the baseline falls short on a meaningful goal/timing comparison:
track start --preset unified_c_toe_foot_motion_v1 --resume "$BC" --worlds 64 --horizon 16 \
  --transitions 10240 --checkpoint-every 5 --runtime-s 600 --run-root "$R/train" \
  --tmux --session-name c-toe-user
track status --run-root "$R/train"
tensorboard --logdir "$R"
# To stop gracefully:
track stop --run-root "$R/train" --timeout-s 120

# CKPT is the committed training checkpoint. Frozen challenge changes duration only.
track eval --checkpoint "$CKPT" --worlds 24 --stance-motion-duration 1.2 --mode gaussian \
  --seeds 3101 3102 3103 --random-seed 3101 --random-seed 3102 --random-seed 3103 \
  --save-traces --run-root "$R/fast-frozen"
# Scratch ablation: use the same start flags without --resume or --stance-bc-steps.

# Conditional template only. 100000/500000/1000000 are rounded to whole rollouts.
# Do not run a large continuation on repetitive successes on this fixture alone.
track start --preset unified_c_toe_foot_motion_v1 --resume "$CKPT" --worlds 64 --horizon 16 \
  --transitions "$BUDGET" --checkpoint-every 10 --runtime-s "$LIMIT_S" --run-root "$R/continue-$BUDGET"
```

Start with feedback vs frozen BC at 140 mm/1.8 s and the shorter/faster conditions. Use at most about 10k user-operated PPO decisions for a first signal, only if BC/feedback leaves a meaningful gap. Ground the next curriculum in genuinely different guarded starts and boundary goals; don't expand to 100k+ based on one successful uniform fixture. A single cold smoke does not estimate a warm rate. Reset/layout options are intentionally restricted for toe motion; do not request the held-out stance bank on this carrier. More timing examples and preserved stock recipes: [C footwork training](c-footwork-training.md).

## Artifacts and verification

Under `outputs/c-toe-warp/`, feedback baseline is `evals/20261203T020614Z-705ef697c0fd`, learned smoke restore is `evals/20261203T021000Z-6dec735f24fc`, and the other four conditions are identified by `cubic-1.2-0.14.json`, `quintic-1.2-0.14.json`, `quintic-1.8-0.14.json`, and `cubic-1.8-0.10.json`. Diagnostic reports are in `probe-admission/`; `scripts/probe_c_toe_warp_admission.py --stock-seed --out <fresh.json>` checks the old calibration on the toe mesh. The same probe without `--stock-seed` checks the product calibration. The retained-contact/independence stop is in `outputs/c-toe-warp-support-verified`. Recreate it with `PYTHONPATH=src:. "$PY" -B scripts/probe_c_toe_warp_support.py --out outputs/repro-toe-support` using the preserved Native trace from [body toe probe](c-body-toe.md). The [Native rotation report](c-toe-rotation.md) includes full 1x/quarter-speed commands and actual states.

```bash
# EVAL is an evaluation directory from the JSON receipt, not its root.
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/summarize_c_foot_motion.py "$EVAL"
# Pillow environment as in unified-mp4.md. Choose a fresh file for each speed.
"$PY" -B scripts/render_unified_learning.py --source "$EVAL/example-positive-success" \
  --mp4 --speed 1 --fps 25 --focus-geom right_toe_shoe_geom --output "$R/toe-1x.mp4"
"$PY" -B scripts/render_unified_learning.py --source "$EVAL/example-positive-success" \
  --mp4 --speed .25 --fps 25 --focus-geom right_toe_shoe_geom --output "$R/toe-quarter.mp4"
```

Render overlays use actual saved normal loads/timing where available, and distinguish close-up geom velocity **between saved states** from physics-tick peak velocity. The highlighted hold in the detached task is an obstacle the moving limb must stay clear of, not a capture goal. Static clearance on untested mesh pairs, live toe-mesh landing/transfer, and a Warp toe-shoe hand-motion task remain blocked or unqualified. The stock comparison is preserved, not recommended as the default campaign.
