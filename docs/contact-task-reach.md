# Bounded Reach Experiment

`task_space_reach` / `contact_task_reach_motor_v1` is a separately versioned,
opt-in ten-active-action controller in the existing 26-wide carrier with 636
observations. Its explicit current controller descriptor is
`contact_task_controller_reach20_v1`, with `task_budget_s=20.0` and an exact
20-second NN environment contract. The earlier 12-second prototype failures
remain failures, not 20-second qualifications.

Fresh Reach20 positive hand transfer is qualified on the stated movement-anchor
sources: Native 3/3 and GPU 6/6, including real capture and stable target support.
This is not learned reaching. The copied-NN32 data initializer's Gaussian seed-0
transfer baseline is 0/6. Actual teacher-free PPO logged 5120 of the requested
8192 transitions before a **genuine supervision-loss hard stop**. No learned
checkpoint was published, and post-training evaluation/Native inference/video
are blocked. The existing account remains stopped; do not reserve further work.

The existing 12-second `task_space_target` math is unchanged. Reach inherits its absolute
support target, `f_star=(1-a7)/2`, with symmetric 0.5/s slew. Raw zero still means
half support, not hold. Channel 9 still enables the existing bounded motor-only
sole impedance.

For nonzero selected-arm progress/clearance/tangent commands only, reach uses
the existing full-SO(3), measured-root END IK candidate. The selected arm tracks
that candidate with a 0.25 s reference time constant; all other motors retain
the stance-v2 bounded virtual-body goal and 1.5 s reference time constant. Both
geometric candidates must pass the existing FK/ROM/backtracking checks. Zero
selected geometry commands and moving-foot commands retain exact stance math.
Named arm motors are selected by name, not assumed array order.

Reference requests remain bounded by the original effective 0.125 rad/s motor
reference authority, 0.5 rad/s integrator limit, 2 rad/s^2 acceleration limit,
ROM limits and original total motor torque clamp. This changes reference
tracking, not physical hinge gains. There are no root writes, external root
wrenches, injected contact forces, attached feet or forced hand capture.

The independent positive comparator starts hand transit only after measured
source separation and an actual conservative both-epoch source gap of at least
5 mm. It uses bounded progress/clearance rates, not an elapsed-time trajectory.
The legacy progress fallback cannot bypass that clearance gate. Retraction and
grip requests use progress/proximity; the real 1 mm grasp capture condition,
collision/contact guards and 0.5 s stable support window remain authoritative.
These comparator gates are not actor masks, teacher labels or BC targets.

`scripts.research_reach` implements explicit `initialize_reach` from sealed
target NN32 as numeric data: all actor/hidden/scaled-critic/log-std parameters and
observation statistics copied exactly, fresh optimizer/RNG/counters, reset
qualification history and explicit historical-data exposure. It does not claim
those parameters trained the new selected-arm tracking or 20-second semantics.
Raw zero remains a half-support target, not HOLD. A complete current initializer
baseline is mandatory before training.

The portable adapter admits only Reach20 hand transfer under its actual ABI,
horizon, fresh physical qualification and actual trained-checkpoint contracts.
Old target-mode transfer rejection remains. Native observations use the actual
manager assignment, capture/load/forbidden state, release/landing/readiness
clocks and transfer completion; no zero-filled moving state or action replay is
used. Pure all-636 parity covers both hands through completion, but actual
learned Reach20 export/inference was not exercised because of the hard stop.

See [the consolidated results](verification/macro2-coordinated-stance-results.md)
for exact source epochs, retained failures and current-account accounting.
