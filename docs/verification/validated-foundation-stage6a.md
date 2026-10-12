# Stage 6A Fatigue And Environment Foundation

## Verdict

**COMPLETE for the bounded Stage 6A native foundation, not for PPO training or a
learned climbing policy.** Opt-in per-hand fatigue and a profile-conditioned
Gymnasium contact environment are implemented. The final unfiltered native bank
passes both meaningful baseline strategies at 2 ms and 1 ms, the bounded
WAIT/invalid-action checks, three-profile interface checks, and a native
fatigue-capacity release challenge. No PPO package, training, or policy result is
included.

Authoritative evidence is `outputs/stage6a-final/report.json`, with:

- `suite="all"`, no route or timestep filter, and `requested_checks_passed=true`.
- `native_complete=true`, `native_acceptance=true`, and
  `two_meaningful_native_strategies=true`.
- `source_hashes_stable=true` during the evidence run and no reported errors.
- **`training_ready=false`**, deliberately separate from native acceptance.

The main implementation owner's final full discovery result is **579 tests in
8697.856 s: 578 passed, one skipped, exit 0**. The earlier 579-test run had four
failures: two legacy all-positive schema assertions needed the new nonnegative
rate semantics, and two resume checks needed the worktree-local canonical
interpreter path. These were corrected and full discovery was rerun; no physical
threshold was relaxed. This documentation-only task did not rerun those tests or
native matrices.

Stage 5 statements that fatigue or RL had not started remain historical statements
about those stages. Stage 6A starts the environment foundation, **not learning**.

## Preservation

The clean foundation baseline is commit `4082f95`. Stage 6A is in the separate
authorized worktree `/home/yuchan/Desktop/project/boulder_prototype-stage6`.
Historical Stage 5.3 saved traces under the sibling
`boulder_prototype-gpt61/outputs/ascent-stage5.3-final` were read only; their
original profile metadata has no fatigue fields. Missing rate fields use the
schema defaults when parsed, without rewriting the archives.

The independent fatigue-disabled preservation run is
`outputs/stage6a-ascent-preservation/report.json`, produced by
`scripts/validate_ascent.py --suite all`. All **14 native cases** pass, including
baseline timing trials, baseline/longer authority at both timesteps, the shorter
profile's honest three-candidate local ROM exhaustion, and the accepted negative
cases. The report has `passed=true`, `authority_acceptance=true`,
`negative_acceptance=true`, and stable source hashes during that run.

Disabled native metrics retain the Stage 5.3 gains, timings, and capture errors:
baseline 2 ms pelvis gain is **88.5409667539 mm**, COM gain about **83.534 mm**,
and the selected chain lasts **26.794 s**. Baseline/longer authority passes;
shorter-profile global feasibility remains unknown. These are results for the
original Stage 5.3 fixture, not the separate Stage 6A scene below.

The unchanged interactive viewer also passes actual saved-state loading via
`scripts/view_ascent.py --input outputs/stage6a-ascent-preservation --check`:
13403 baseline 2 ms rows, native time 2.000 to 28.794 s. Current source hashes
deliberately differ from historical archives; use the newly captured preservation
bank in this worktree rather than modifying the original recording provenance.

Preservation evidence also includes exact native state, force, and command
comparisons for fatigue OFF versus zero-fatigue-rate ON, and the full foundation
regression, including model tests. Stage 1 `validate_model` passed before the
implementation edits. Separate post-edit reruns of every older CLI matrix are
not claimed here unless independently supplied by the main owner. The Stage 6A
report's conservative readiness text does not itself certify Stage 5.3
preservation; the independent 14-case report above supplies that evidence.

Production MJCF generation, body/mass definitions, motor gears/torque ceilings,
core PD control, and `contact.py` are unchanged. Schema/profile metadata and
grasp/planning interfaces did change to add opt-in fatigue. **This is not a claim
that all current source or metadata hashes are byte-identical to historical
ones.** With fatigue disabled, historical static snapshot JSON does not acquire
fatigue event keys. Numerical preservation is supported by the comparisons and
native regression, not by pretending the implementation was untouched.

## Fatigue Contract

`ClimberProfile` adds two phenomenological rates, in seconds^-1:

| Field | Default | Validation |
| --- | ---: | --- |
| `grip_fatigue_rate` | 0.01 | Finite and nonnegative |
| `grip_recovery_rate` | 0.05 | Finite and nonnegative |

Zero is legal for these new scalars only. Existing positive physical dimensions,
mass/capability scales, and base grip capacity still require values greater than
zero. These rates are not patient-calibrated physiology.

For each hand independently, let `S` be stamina in `[0,1]`, `L` the magnitude of
the native applied point-grasp reaction, `Q` hold grip quality, and
`Cbase = profile.grip_capacity * Q`. The capacity used by physical guards is
`Ceff = S * Cbase`, never greater than canonical base capacity.

```text
Attached: dS/dt = -f * (L / Cbase)^2
          S_next = max(0, S - f * (L / Cbase)^2 * dt)
Detached: S_next = 1 - (1 - S) * exp(-r * dt)
```

Attached fatigue uses explicit Euler with a zero floor; detached recovery is the
exact exponential update. The denominator is **base capacity**, not depleted
effective capacity. Attached zero load stops depletion but does not recover.
Recovery happens only during completed detached native intervals, including
detached phases of maintained transfers.

`GraspManager` defaults to `fatigue_enabled=False`; `BoulderEnv` enables fatigue
by default. Per-hand runtime states and their shared completed-interval count
belong to the manager. `stamina` and `fatigue_snapshot()` expose read-only
mappings of immutable values. The snapshot describes the last completed interval,
not necessarily the contact activation after a subsequent release guard.

Every maintained native owner calls
`completed_native_step(before_time, applied_data=data)` immediately after each
valid `mj_step`, **before post-step release guards**. Reaction magnitude is the
norm of the three Cartesian physical equality rows from the applied
pre-integration constraint solve. Planned force allocations, fresh endpoint
solves, action labels, root displacement, and inferred body weight do not drive
the fatigue update.

The callback validates authoritative model/data ownership, native clock
continuity, unchanged timestep and numerical-warning state, then commits both
hand updates together. Duplicate updates, skipped intervals, wrong data and clock
gaps are rejected. Arbitrary direct `mj_step` calls are not silently reconstructed
by querying the manager. Snapshots, evaluation, scratch IK, `mj_forward`, rendering
and repeated enabling cannot advance fatigue or erase exposure.

An explicit episode initialization resets `S=1` and count zero only after
admissible scratch/source reset. There is no between-action reset. In the
environment, the two-second native source settling occurs **with fatigue ON**:
the returned baseline source stamina is about **0.9999414832**, with counts
**1000 at 2 ms** or **2000 at 1 ms**. Returning exactly one after those loaded
intervals would discard real exposure.

Fatigue-bounded capacity reaches attachment admission, maintenance before
integration, applied-interval checks, fresh endpoint checks and newly activated
grasp guards. Strict source/endpoint scratch assessment and IK receive the same
per-limb capacity bounds. A supplied planning capacity can only reduce canonical
capacity; it is not a profile ceiling override or an invented applied force.
Original distance, orientation, friction, ROM, collision, capture and readiness
rules remain in force. Fatigue changes capacity and possible release, not motor
strength, root forces, joint limits, or artificial toe/foot constraints.

## Environment Contract

`boulder_v1.rl_env.BoulderEnv` provides Gymnasium
`reset(seed=..., options=...)` and `step(action)`. Profile is fixed for an
environment instance; nonempty reset options are unsupported. Reset constructs
fresh native data/manager state, admits and settles a physical source, and starts
episode budgets after settling. Seeded resets are deterministic, not randomized
future-force or target-feasibility labels.

### Actions And Masks

The scene exposes **nine holds: five GRASP and four STEP**. With four limbs,
`Discrete(4 * 9 + 1)` has **37 indices**:

```text
transfer = limb_index * len(hold_ids) + hold_index
WAIT     = env.wait_action
```

The source structural mask admits **11 indices**, including WAIT. It checks actual
complete source contacts, limb affordance and occupancy, not dynamic distance,
ROM, scratch admission or predicted success. Far/unreachable candidates and
eligible cross-column choices remain visible. A masked-in action is **not** a
promise of feasibility or goal progress, and the environment does not prescribe a
three-action sequence.

Each transfer delegates to the maintained physical primitive from the current
native state/reference. An atomic pre-integration local rejection consumes an
action, but no native time or fatigue update, and can be retried with another
target. Failure after native execution or release is terminal. The executor does
not reset, teleport, replay saved states, adopt a scratch state, or inject support
forces to repair an episode.

WAIT executes **one native second** with the unchanged complete current reference
and four actual contacts. It verifies physical hand capacity, admissible native
foot support, no slip/unexpected loaded contacts, torque bounds and sustained
readiness. WAIT after the first changed hand contact is separately checked; it
does not glue a partial body back to the original source pose. Both attached
hands continue working, so WAIT is **not rest or recovery**. REST/RELEASE actions
are unsupported: the existing primitive needs a complete four-contact source and
has no maintained detached-rest/recapture contract.

### Observations

The observation is a `spaces.Dict`. Continuous arrays use `float32`; contact,
mask and validity arrays use `MultiBinary` integer values. All measurements come
from the current native state and read-only fresh FK/force snapshots, with no
future success label or hidden feasible-route oracle.

| Key | Shape | Meaning And Normalization |
| --- | --- | --- |
| `profile` | 14 | Torso length, shoulder/hip widths, two arm and two leg lengths; mass, ROM, strength, power scales; base grip / 1000; fatigue and recovery rates / 0.1 |
| `qpos` | 32 | Root translation relative to source / leg reach, root quaternion, actuated hinges centered at ROM midpoint / half-range |
| `qvel` | 31 | Root linear velocity / leg reach; angular and hinge velocities in rad/s |
| `motor_limits` | 25 | Compiled motor gear torque limits / 100 |
| `control` | 25 | Actual normalized motor `ctrl` in `[-1,1]`; gear maps it to torque |
| `contacts` | `(4, N+1)` | One-hot current hold per limb; final column denotes no hold |
| `hands` | `(2,6)` | `S`, actual load / profile base grip, effective capacity / profile base grip, effective utilization, active, valid |
| `feet` | `(2,5)` | Native normal and tangential force / body weight, tangential speed / 0.01, supporting, slipping |
| `holds` | `(N,12)` | Hold xyz relative to pelvis / arm reach, normal xyz, radius / arm reach, quality, friction, GRASP/STEP flags, box x half-size / leg reach |
| `progress` | 4 | Net and high-water pelvis gain / leg reach, elapsed time / budget, remaining action fraction |
| `action_mask` | 37 | Structural eligibility only |
| `observation_valid` | 1 | Whether this is a current available finite physical observation |

For a detached hand, the observation capacity fallback is nominal potential
`profile.grip_capacity * S` with quality one, not an existing attachment or a new
physical hold. Effective utilization uses the current measured hand load and
capacity; interval fatigue evidence remains separately available in `info`.

Several normalized Boxes are unbounded because physical failures can exceed
nominal ROM or force ranges. Measurements are not clipped to make a failed state
look valid. The Gym checker can warn about infinite Box bounds; finite
observations are checked against the declared space. On numerical corruption,
the episode terminates and returns the last finite observation with
`observation_valid=0` and a zero mask, explicitly unavailable rather than falsely
current feedback. `info.native_state` retains the actual failure state, including
nonfinite values when present, rather than manufacturing a healthy measurement.

### Goal, Reward And Endings

Goal requires actual pelvis rise of at least **70 mm**, both hands on their own
upper targets, at least one foot on a declared higher step, valid native contacts
and sustained readiness. Readiness includes the maintained 0.5-second window and
dynamic hand capacity. Two raised hands or high-water rise alone are insufficient.

Reward terms are explicit in `info.reward_terms`:

- `+10 * newly gained pelvis high-water meters`, only for a successful safe action.
- `-0.05 * actual native action seconds`; successful transfers receive `+0.25`.
- One terminal goal bonus of `+5`; invalid actions cost `-0.5`, atomic rejected
  transfers `-1`, physical failures `-3`, or `-5` for nonfinite state/large fall.
- Fatigue risk costs `-0.1 * duration * max(0, effective_utilization - 0.5)^2`.

High-water progress cannot be collected again by moving down and back up. WAIT
has no transfer bonus; invalid/rejected actions cannot farm reward. Goal bonus is
terminal and cannot be collected repeatedly without reset. A step after an ended
episode raises Gymnasium `ResetNeeded`.

Defaults are **12 high-level actions** and **120 native episode seconds**, checked
at action boundaries. Invalid/atomic rejected actions spend action budget even
when native time is zero. A final indivisible transfer may overrun the time
budget. Goal and physical failure terminate; budget exhaustion truncates. A
pelvis drop more than 0.15 m below source is a physical failure. `info` includes
native/episode time, action duration, contacts/native state, readiness, fatigue,
reward terms and termination reason.

## Native Evidence

The following eight evidence categories summarize the bounded foundation gates;
none certifies generalized route planning or a learned policy.

| Category | Evidence | Result And Scope |
| --- | --- | --- |
| A: Mechanics preservation | Full discovery and independent Stage 5.3 matrix | PASS; disabled numerical behavior, not bytewise source identity |
| B: Fatigue law/ownership | Scalar and native tests, interval JSONL | PASS; applied native loads, exact detached recovery, one update per owned interval |
| C: Physical fatigue release | `challenge_2ms.json`, `challenge_1ms.json` | PASS; native capacity release below original base grip |
| D: Gym/profile interface | `contracts.json` | PASS; three admitted sources, distinct observations, common world geometry, checker and atomic rejection |
| E: Two physical strategies | Four `native_*step_*ms.json` records | PASS; different moving hands/feet and terminal support configurations |
| F: Bounded action behavior | `bounded_2ms.json`, `bounded_1ms.json` | PASS; WAIT, invalid action, WAIT after changed hand contact |
| G: Timestep agreement | `report.json.timestep_comparisons` | PASS; same contacts/goals, small stamina differences, unchanged slip gate |
| H: Evidence/readiness accounting | Final complete report and throughput | PASS for truthful accounting; training readiness remains false |

### Separate Physical Scene

`rl_fixture.py` builds a separate experimental scene, leaving the Stage 5.3
fixture unchanged. All profiles share its world geometry; their source seed is
retargeted and independently admitted. The upper hand targets remain declared,
and a second higher foot step permits a mirrored physical strategy.

Both upper steps are now **145 mm outward** from their source feet: the old
105 mm offset plus the **40 mm compiled shoe half-width**. Their x coordinates
are **-0.2725 m and +0.2725 m**; height stays **82 mm** above source. This is not
the earlier experimental right-only 185 mm offset or a 0.3125 m target coordinate.

Bounded geometry trials exposed real loaded collisions: the original/asymmetric
scene allowed one route but the stance shoe struck the unused higher ledge on the
mirror route. A full-shoe-width 80 mm clearance produced native support/slip
failure; quarter-width 20 mm clearance still allowed unintended raised-hold
contact. The selected half-width 40 mm clearance permits both witnesses under
unchanged rules. These are disclosed physical scene adjustments, not collision
exclusions, relaxed foot constraints, or proof of success for every morphology.

### Strategy Witnesses

The validation agent supplies external scripted witnesses; `BoulderEnv` does not
hard-code their order:

- `left_step`: RH to `reach_target`, LF to `foot_target`, LH to `left_reach_target`.
- `right_step`: LH to `left_reach_target`, RF to `right_foot_target`, RH to
  `reach_target`.

Each uses one model/data/manager throughout and preserves exact integration state,
fatigue state and the preceding immutable reference at handoffs. No foot equality
is activated, no root force is applied, and compiled model hashes stay unchanged
within each episode. This is two mirror strategies with genuinely different
support redistribution, **not broad multi-route coverage**.

| Route | dt | Action Native Time (s) | Action Intervals | Pelvis High-Water Gain (mm) | Episode Wall Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left step | 2 ms | 26.808 | 13404 | 88.550935 | 361.749 |
| Right step | 2 ms | 26.808 | 13404 | 88.550935 | 356.021 |
| Left step | 1 ms | 26.803 | 26803 | 88.551541 | 690.787 |
| Right step | 1 ms | 26.803 | 26803 | 88.551541 | 700.266 |

Source settling adds two native seconds and 1000/2000 intervals. Thus left-step
2 ms ends at native time **28.808 s**, count **14404**, with online applied-force
stamina **LH 0.9988014360, RH 0.9981819744**. The mirrored route exchanges their
roles. Source and action ledgers are separate
`native_*_source_intervals.jsonl` and `native_*_intervals.jsonl`, with hashes in
the records. They check actual reaction norm, count/time continuity, the stamina
law, and observer nonmutation of `qpos`, `qvel`, and `ctrl` at every interval.

Peak foot slip is about **0.00973968 m/s at 2 ms** and **0.00963057 m/s at 1 ms**,
below the unchanged 0.01 m/s gate. Maximum paired final-stamina difference is
about **2.11e-7**. Native warnings remain zero. Small margins should not be
presented as robustness over arbitrary tasks.

An earlier hands-first RH -> LH -> LF experiment was honestly rejected locally
on the third action as `REACH_INFEASIBLE`, with zero native intervals for that
action. Prior hand actions had already produced about 78.99 mm high-water rise,
but no upper foot and therefore no goal. That exploratory failure is not a final
bank success or proof that all hands-first routes are impossible.

### Capacity Release

The weak-hold challenge uses profile grip **850 N**, hold quality **0.15**,
`Cbase=127.5 N`, fatigue rate **0.2**, recovery rate **0.05**. Quality/rate are
declared phenomenological capacity parameters, not weakened collision geometry
or a recompiled body. Native source settling is included, with initial stamina
about 0.95395. Both hands release at about **21.102 native seconds**:

| dt | Completed Count Including Source | Final LH S | Effective Capacity (N) | Endpoint Guard Load (N) | Last Applied Interval Load (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 ms | 10551 | 0.411896596 | 52.516816 | 52.523760 | 52.494333 |
| 1 ms | 21102 | 0.411872272 | 52.513715 | 52.513880 | 52.401443 |

**The fresh endpoint guard load exceeds depleted capacity but is below original
127.5 N capacity.** Fatigue itself integrates the distinct native applied load,
not that endpoint load. The 2 ms release event has null applied-force fields;
the last-interval snapshot/ledger supplies the applied measurement. It would be
incorrect to claim the displayed endpoint load was the applied dose or that the
last applied load exceeded capacity. Final fatigue snapshots still report
attached for that completed interval; current manager contact state records the
subsequent release. No fake post-release depletion is added.

### Profile Coverage

Baseline, longer and shorter source/interface checks pass with identical world
geometry and distinct profile observations. Unreachable targets stay structurally
admitted and fail atomically without corrupting native state or stamina. The
shorter profile still exhausts all three ROM-limited first-hand candidates; no
geometry rescaling or relaxed gates converts this into a success.

The final four dynamic goal witnesses are **baseline only**. Longer-profile
Stage 5.3 preservation is not three-profile goal coverage in the new RL scene.
Neither generalized morphology adaptation nor fatigue-driven strategy learning
has been demonstrated.

## Offline Diagnostics

The CLI analyzes historical traces before running native gates. This separate
diagnostic projects fatigue from archived **fresh endpoint reactions**, not the
online applied-interval force stream. It starts `S=1` after historical source
settling, whose intervals were not recorded, and never invents those intervals.
Historical files remain unchanged. Every counterfactual reuses the original
forces; altered-capacity physics is **not** recomputed and
`physical_acceptance=false`.

| Projection At 2 ms | Final LH S | Final RH S |
| --- | ---: | ---: |
| Default rate 0.01, grip 850 N | 0.998865199 | 0.998291224 |
| Low rate 0.005 | 0.999432599 | 0.999145612 |
| High rate 2.0 | 0.773039749 | 0.658244741 |
| Half grip 425 N, or synthetic quality 0.5 | 0.995460795 | 0.993164895 |

Default 1 ms projection gives LH **0.9988652125**, RH **0.9982913682**. Half grip
or half quality quadruples the attached squared-utilization dose for the same
archived forces; that does not predict a physically valid lower-grip deployment.
The large-rate scenario is sensitivity analysis, not a tuned physiological claim.

Archived phase means show roughly 78/95 N hand loads during foot lift, rising to
about 83/99 N during foot reach, then falling to about 44/47 N after reloading.
The total hand-load/foot-normal correlation is about **-0.755**. These are native
force observations and descriptive covariance, not a causal or patient model.
Foot pressure comes from real collisions and weight redistribution, not hold
radius alone; mass and support influence fatigue indirectly through actual hand
loads. Default depletion on this short, strong-grip task is intentionally small.

## Runtime And Reproduction

The Stage 6 worktree has its **own** `.venv`: Python **3.12.13**, MuJoCo **3.14**,
NumPy **2.5.3**, Pillow **12.3**, Gymnasium **1.4.0**. The older shared/sibling
project interpreter was not modified. Optional dependency metadata is
`rl = ["gymnasium>=1.1,<2"]`; no PPO dependency is installed as part of Stage 6A.

`scripts/validate_transition.py` uses `ROOT/.venv/bin/python` as
`CANONICAL_PYTHON` when present, otherwise the earlier shared canonical path.
Resume validation still requires the same executable/path, versions, code and
inputs; wrong-interpreter resumes remain rejected and resume tests pass.

Run from `/home/yuchan/Desktop/project/boulder_prototype-stage6`, not a sibling
worktree. These are reproduction instructions, not additional runs performed by
this documentation edit:

```bash
source .venv/bin/activate
uv pip install --python .venv/bin/python -e '.[rl]'
MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH="$PWD/src" .venv/bin/python scripts/validate_stage6a.py --suite all --output outputs/stage6a-new
PYTHONPATH="$PWD/src" .venv/bin/python -c "from boulder_v1.rl_env import BoulderEnv; from gymnasium.utils.env_checker import check_env; e=BoulderEnv(); check_env(e, skip_render_check=True); e.close()"
```

`--suite traces` only analyzes archived endpoint evidence. Filtered `--route` or
`--dt` native runs can pass their requested checks but cannot certify the complete
native bank. `progress.json` is explicitly incomplete and is not acceptance;
the earlier interrupted/partial native run was not the final verdict. Reproduce
into a new output directory, retaining the final and historical evidence banks.

## Stage 6B Conditions

Native gates pass, but practical throughput and meaningful multi-profile task
coverage are not yet certified. REST is optional future work, not a hidden
Stage 6A action. No PPO run is authorized by this document, and no learned policy
is implied by scripted witness success.

Measured cost includes construction/reset, native API work and interval-ledger
overhead; concurrent regression load can affect wall time. These are workload
measurements, not isolated primitive-only timing or measured parallel scaling:

| dt | Mean Wall Seconds / Three-Action Episode | Episodes / Hour, One Worker | 10,000 Episodes, One Worker | 1 Million High-Level Transitions, One Worker |
| --- | ---: | ---: | ---: | ---: |
| 2 ms | 358.885 | 10.031 | 41.538 days | 1384.588 days |
| 1 ms | 695.526 | 5.176 | 80.501 days | 2683.358 days |

The left-step 2 ms action walls are **89.533 / 176.410 / 84.247 s**, plus
**11.518 s** construction/reset. A Gym step is a high-level variable-duration
primitive, **not a MuJoCo tick**. One million PPO transitions must not be priced
as one million 2 ms native steps. At the measured 2 ms cost, four ideal workers
with 32 decisions each would collect 128 decisions in roughly **64 minutes**,
before PPO optimization; ideal four-way scaling would still put 10,000 episodes
near **10.4 days**. CPU/memory contention and real scaling are unmeasured.

Before training, measure no-ledger rollout cost and parallel memory/throughput,
seek a practical 5-10x improvement without changing gates, and establish a
reachable, useful goal envelope across the intended profiles. Negative evidence
on the shorter profile must remain negative; a curriculum needs separately
declared physical tasks, not feasibility labels leaked through masks. Fatigue
adaptation also needs tasks where the default law affects useful choices; this
short task alone does not establish a learned endurance/rest strategy.

Only after those decisions, a provisional small Stage 6B experiment could use:

| Setting | Proposed Starting Value, Not Executed |
| --- | --- |
| Algorithm/policy | Maskable PPO with custom multi-input masked categorical policy, or separately installed SB3-Contrib |
| Workers / rollout | 4 CPU environments, `n_steps=32` each, 128 high-level decisions |
| Batch / epochs | `batch_size=64`, `n_epochs=3` |
| Learning rate | `3e-4` |
| Gamma / GAE lambda | `0.99` / `0.95`, subject to duration-discount decision |
| Clip / entropy | `0.2` / `0.01` |
| Value coefficient / max grad norm | `0.5` / `0.5` |
| Policy hidden layers | 64 x 64 |
| Initial budget | At most 20,000-50,000 high-level decisions after throughput acceptance |

Transfers and WAIT have different physical durations, while atomic rejection has
zero native duration. This is a semi-MDP. Vanilla PPO's `gamma` per action is not
physical-time discounting; decide explicitly between that objective and a custom
duration-aware discount such as `gamma0 ** (action_duration_s / tau)` before
training. Duration is already available in `info`; an elapsed-time reward penalty
does not remove the discount bias. Any future rollout optimization must preserve
native state continuity, physical force provenance, fatigue clock ownership and
all existing safety/capture/readiness gates.
