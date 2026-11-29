# Unified body/contact research qualification v1

Follow-up: [unified attachment learning v1](unified-learning-readiness.md) adds opt-in B/C near-touch PPO and frozen evaluation. This report remains the historical physical qualification and does not describe the newer attachment presets.

**Decision:** Keep the current Track A default and its existing training workflow. Use `directional-v1` for mechanics experiments and `body-v1` as the body-only control, not for large-scale training. The new model passes scoped resting and foot-unloading tests on Native and CUDA. It does not pass the hand-release/transfer, foot-transfer, or perturbation gates. No PPO pilot, optimizer resume, integrated training preset, or deployment package was produced. This is not a claim of physical impossibility: the tested controller was a bounded local pose-reference controller, not the complete Track A H8 controller or an optimal feedback controller.

[Comparative source audit](unified-source-audit.md) | [Numerical runs](unified-contact-results.json) | [Inspected three-view frames](unified-contact-frames.png)

## Revisions and variants

- Original Track A base: `6abe9c39251b845f0ab2b94491d1e6375cfc4ea2` (optimized implementation at `d181522`, followed by the report). Existing source, trainer, CLI, TensorBoard, allocator, pools, PPO, checkpoints, and frozen evidence are unchanged.
- Teammate GitHub default `main` and `kgb-dev`: `a9c6587400ad2782d8b9c5aeefa78d331283ba83`. The other branch `feat/stage5.3-demo-import` is `f8f528b5edf05de9624fc0e9d4b993cae0a3d85f`, also the original local teammate checkout. Neither original worktree was modified.
- `track-a-v1`: unchanged default builder for an otherwise unchanged scene, 25 hinges, hand site connects. In this study it uses the same new research fixture/controller as the other variants; this is **not** the historical H8 rollout benchmark.
- `body-v1`: preserves Track A torso hierarchy, shoe and limb collision design, canonical sites, friction and hand site connects. Uses the teammate proportions, de Leva-inspired mass weights, and a 27-motor free-root rig. Twist hinges follow the elbows in joint order; their actuator slots are appended after the original 25. Hand and sole anatomical sites are added, not substituted. ROM and strength scales affect compiled ranges/gears; they do not estimate muscle mechanics. Optional explicit nonadjacent pairs are compile-tested; no new self-collision policy is promoted.
- `directional-v1`: same body as B; `build_contact_model` switches to body connects and adds per-hold local direction/cone metadata. The capture frame uses the stock palm collider approach, not the teammate mannequin's medial palm facing. No teammate auto-grab, near-margin attachment, time-in-steps, friction-as-slip or strongest-foot-point predicate was imported. Feet never have equalities.

| Compiled baseline body | Mass | Neutral height | Geometric straight-arm span | Neutral COM world XYZ |
|---|---:|---:|---:|---|
| A | 78.3 kg | 1.6095 m | 1.6720 m | `(0, -.45787, 1.26026) m` |
| B/C | 70.0 kg | 1.7382 m | 1.6520 m | `(0, -.45801, 1.23823) m` |

Height is shoe bottom to head collider; span is a geometry bound, not a ROM-limited reach result. Principal inertias are positive; the neutral generalized mass matrices are positive definite. Tests verify named joint order, scaled signed motor torque (zero root actuation), pose mapping, bilateral twist authority, shared hip/knee/ankle ranges and frame conventions. B/C default arm links are .325/.255 m and legs .430/.430 m; the shorter/longer presets scale those four lengths by +/-5% at the same nominal mass. This is a proxy, not validation of human inertia or anthropometric distributions.

## Contact conventions and backend validation

`ContactSample` is a limb-by-hold table (plus world on CUDA), with force-weighted point and collider-local position in metres, a right-handed representative contact frame with normal toward the limb, and collision force **on the limb** in world axes. Normal/tangential loads, actual relative tangent speed, raw manifold count and overlapping shoe-local toe/heel/inside/outside load bands are separate. A hand link's reaction is `+efc_force_xyz` on the hand (`J_hand - J_hold`); its signed load **on the hold** is the negative of that reaction plus the same-pair collision reaction on the hand. The pull axis is transformed from hold-local axes to world before testing. A pull cone is a break criterion on measured forces, not collision geometry or an in-solver clamp.

C acquisition requires an explicit target and acquire intent, real assembled touch (distance <= 0 and penetration < 1 mm), matching facing within 30 degrees, approach speed <= .05 m/s, not separating, and a trial solve with adequate capacity and admissible direction. Hold retention checks structure and both capacity measures immediately. Persistent wrong-direction load (>30 N) releases after .020 s; cooldown is .30 s. Applied and fresh endpoint solves both inform release; only the applied solve spends stamina. Neutral intent is maintain, not attach. GPU simultaneous bilateral trials are atomic per world; Native trials are left then right, so simultaneous asymmetric trial arbitration is not claimed equivalent. The low-level owners are not full task controllers: source separation, remaining support and terminal cause attribution belong to the task wrapper.

The `probe_unified_warp_anchors.py` test passed on CUDA (`WARP` and `WARP_STAGED` primitive probes) against Native Jacobians. `mjx.forward` and `mjx.step` accept per-world `Model.replace(eq_data=rows)` inside the existing `vmap` pattern. Changing one world flipped its X reaction from +3.571 to -3.083 N without moving other worlds; a site connect ignored `eq_data` as expected. C keeps `[world, neq, 11]` anchor state, with the first six entries being the two body-local anchor points. Native uses an independently compiled model per session. GPU pools are compact, shared, and reduced on device; overflow and numerical failures are surfaced. All new GPU linear algebra is run with `highest` matmul precision. A same-process multi-model CUDA capture run aborted on this version; use **one variant/layout per GPU process** for qualification. Reported scan timings use `--graph-mode warp`.

The isolated actual contact probe passed at 2 ms hybrid and 1 ms continuous. Two simultaneous worlds acquired at different hand-local anchor X positions (+.020, -.030 m); speculative, separating, and maintain-only worlds stayed detached. First signed equality X reactions were about -75.50/-75.53 N, with Native/Warp vector agreement within .01 N. One world released after .020 s of wrong-direction loading, the other stayed attached. Cooldown blocked regrip; independent fatigue/recovery was measured with deliberately accelerated fixture rates, not a full-body endurance calibration. A numeric snapshot round-trip preserved active links, anchors, stamina, clocks, position and time, and the next step agreed within 2 micrometres in generalized position tolerance. This snapshot is not a policy checkpoint.

## Physical runs

Matched starts were generated using compiled model/actuator names, bounded local whole-body IK, and motor-only support feedforward. An IK or support-allocation candidate did not count as a physical result. The measured guard included appropriate applied/endpoint contacts, loaded unexpected pair checks, .01 m/s foot slip, ROM, and a .50 s consecutive stability window. Stability requires <=.02 m/s root linear, <=.05 rad/s root angular and <=.10 rad/s hinge speed. C uses a pyramidal (L1) sliding friction check; the legacy support comparator retains its circular check. Raw contact-region telemetry is not removed when a point fails the support predicate. The qualification owner still uses the legacy .90 alignment threshold; it does not assert support for steeper whole-shoe roll.

| Task | Native A / B / C | Warp |
|---|---|---|
| Compact four-contact rest | all pass | 12/12 for each variant |
| Wide, asymmetrical high-step, slab and overhang resting | all pass on all four | C: 12/12 on wide, asymmetrical high-step and overhang; slab not run on CUDA |
| Cross-body fixture resting | all fail requested window; unintended loaded contact | not run |
| Lateral three-contact fixture startup | preparation refuses this four-contact-only startup | not run |
| Left / right foot unload and three-contact support | both pass for each variant | C: 12/12 each, 1.982 s stable |
| Four-contact weight redistribution | C changed loading but did not keep a stable .50 s window after ramp | not run |
| Left / right hand release | command disabled the link; no support-preserving separation | left transfer also did not find support-preserving separation |
| Actual hand / foot destination transfer | no qualified transfer, either side; several local IK searches stalled | C left hand 0/12; other transfers not run |
| C compact at 1 ms / perturbed 2 ms cold pose | 1 ms passes; +.5 mm lateral and +.01 m/s vertical reset misses both captures | full-body perturbation not qualified |

Native compact terminal Z reaction per hand/foot respectively (N): A **72.16/311.90**, B **64.53/278.82**, C **64.04/279.31**. C peak foot slip **2.20 mm/s**, peak motor utilization **50.97%**, peak root drift **2.31 mm**, absolute work **1.06 J**, integrated arm/leg normalized torque-squared effort **.089/1.501 s**. For A the corresponding values are **2.47 mm/s**, **69.25%**, **2.43 mm**, **.89 J**, **.062/1.842 s**. C took more absolute work over this short transient despite lower peak motor usage. Lower mass, different joint configurations, and anchor dynamics all matter. These tests do not establish that either body is better at climbing.

**Edging:** The isolated 15-degree ledge rig used unmodified Track A shoes/friction, a fixed attitude and free translations. At 8 degrees of toe-down, medial or lateral tilt and 115.218 N normal load, two points carried the load, versus four on the flat comparator. At 20% shear, peak tilted slip was 8.019 mm/s versus 4.407 flat; 100% of tilted tread load was in the intended band. At 25% shear all six tilted trials failed the 10 mm/s speed guard at 10.024 mm/s although the alignment cosine was .9903. Reflected left/right loads matched, and pull-off yielded clearance and zero support. This makes edging observable without calling alignment or friction utilization alone proof of support. It is not whole-body high-angle edging or ankle/hip coordination qualification.

**Frames:** The decoded 1020 x 2079 sheet shows back, oblique and opposite side views, including the actual teammate model on its own unmatched wall. In the integrated rows the asymmetric high-step stance, a lifted left foot with a loaded right foot, and the failed left hand reach are visible. Green is force-on-limb, cyan is normal, magenta is preferred load on the hold, yellow is a contact point and orange is palm-site orientation; some arrows are occluded or foreshortened. A visible foot near a ledge in the failed frame is not support. No successful destination transfer exists to render.

## GPU throughput and training decision

GTX 1660, MuJoCo/MJX 3.14.0, Warp 1.17.0, JAX 0.8.2. Matched warm 1.5 s physics scans, including control and full contact telemetry, JIT kernel dispatch, and device synchronization, not report generation or compilation. All worlds passed the scoped compact rest checks. These results are **world physics intervals/s, not PPO transitions/s**, and are not claimed to preserve the integrated model's end-to-end training throughput.

| Worlds | A intervals/s | C intervals/s |
|---:|---:|---:|
| 12 | 6,307 | 6,221 |
| 64 | 25,026 | 24,044 |
| 128 | 37,884 | 36,734 |
| 256 | 51,947 | 48,812 |
| 512 | 62,073 | 56,702 |

The historical A warm PPO figures (36.79 / 150.22 / 226.23 / 377.80 at 12 / 64 / 128 / 512; ~2.42 GB peak at 512) remain the separate [optimized report](track-a-high-throughput-rollout.md). The ~9% C interval overhead at 512 includes the larger body, runtime equality data, and measurement changes; it is not an isolated profiling attribution. No peak VRAM or end-to-end PPO for C was measured. Rest and foot unloading alone do not qualify a reach-policy pilot. There were no optimizer updates, learning curves, or checkpoint-resume trials on C.

## Operation and migration

From the integration worktree, use the pinned Track A GPU venv (or install the same versions from its lock). Pass an output path if retaining JSON. `--backend native` does not use JAX/Warp.

```bash
export PYTHONPATH=src
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
$PY scripts/qualify_unified_contact.py --layout compact_anchor --layout wide --layout asymmetric_high_step
$PY scripts/qualify_unified_contact.py --backend warp --graph-mode warp --variant directional-v1 --worlds 12 --task unload --moving LEFT_FOOT
$PY scripts/qualify_unified_contact.py --backend warp --graph-mode warp --variant directional-v1 --worlds 512 --settle 1.5
$PY scripts/probe_unified_warp_anchors.py --graph-mode WARP
$PY scripts/probe_unified_grip.py
$PY scripts/probe_unified_grip.py --dt .001 --mode continuous
$PY scripts/probe_unified_edging.py --degrees 8 --shear-fraction .20
```

Direct user API: `build_contact_model(make_unified_layout(...), variant, profile)` -> `prepare_unified_source(...)` -> `NativeContactEnv` or `WarpContactEnv`; reset detached, then request the actual start contacts with `source[:2]` and give bounded controls in compiled actuator order. No learned action is silently replaced by automatic acquisition. For existing **A** training use the unchanged [Track A CLI runbook](../../deploy/track_a/README.md#optimized-rollout-backend-and-user-operated-cli-v2). There is deliberately no training command or deployment package advertised for B/C.

**Checkpoint boundary:** A -> A exact learner continuation follows the old manifest and fresh physical reset semantics. A -> B/C is **not** an exact continuation: qpos/qvel widths and joint/observation meaning change, the high-level allocator/mapper is still hard-coded for the 25-motor legacy ABI, and task termination and reward are not wired into the unified owner. A name-based pose transfer is supported and tested, with twist at target neutral and no inferred contact validity. Later use a versioned observation adapter and test compatible parameter-only transfer, or partial initialization with named input blocks; reset normalization, optimizer and counters unless an exact contract is demonstrated. Start-from-scratch remains the control. Unified snapshots are separately hashed by model/runtime contract, and restore fresh forward; do not use them as historical checkpoints.

**Track B migration:** Keep Native Hybrid as the historical executor. In a new worktree, implement `OptionExecutor` over the current Native Hybrid first, with `Capability`, `CurrentContacts`, `ContactTarget`, real hold geometry plus `pull_local`, and `OptionOutcome` duration/work/capacity/failure-time fields. Validate unchanged historical option traces and distinguish timeouts, physical failures, and operational aborts. Then add adapters for unified Native and Warp; pass actual support observations, never populate them from requested contacts. Qualify robust cold starts and deterministic bilateral releases and destination landings on at least two physically distinct layouts, including a three-contact start, before exposing new options to the planner. After that, port the compiled body-aware IK and batched allocator into the existing fast rollout, verify policy observations/reward/termination and guards, then run bounded continuous and hybrid PPO with frozen evaluation, checkpoint resume, and end-to-end throughput. Do not replace Track B or Track A defaults on the basis of this report.
