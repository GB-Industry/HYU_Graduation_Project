# Opt-In Support Target

`task_space_target` / `contact_task_target_motor_v1` retains stance-v2 body
references, sole impedance, 10 active actions, the 26-wide carrier and 636
observations. Only action 7 changes: `f_star = (1 - a7) / 2`. Each physical
interval slews the previous support fraction toward that target at at most
`0.5/s`, bounded to `[0, 1]`. Raw zero targets `0.5`; it is **not hold**.
Rest always retains fraction `1`. Actors have no eligibility mask.

The independent positive comparator retains brake preparation, the sole-enable
latch and measured grip/geometric gates. It encodes support targets as
`a7 = 1 - 2*f_star`: source preparation `1` (`-1`), gated unload desired ratio
(`0` for `0.5`), release `0` (`1`). Lost readiness holds the current fraction,
not raw zero. Comparator actions are never teacher/BC labels.

`configs/contact_task_target_initializer.example.json` is a numeric-only CPU
operation, not a launch request. It requires the sealed value78 checkpoint0
and authenticates its pinned source94 lineage. Hidden layers, already-scaled
critic, other actor columns/log standard deviations and observation statistics
are copied exactly. Channel 7 weights/bias are zeroed and its standard deviation
is `0.5`. This is an **untrained new channel**, not reuse of a trained rate.
Optimizer, RNG and counters are fresh; no inference, BC or physical work occurs.
The only contract changes are the action ABI/interface and target-controller
descriptor. Reward-v3 `0.01` units and contact100 are retained unchanged.

Before training, run a complete frozen initializer baseline evaluation under
the current source epoch. Training resolution enforces this separately from
the usual fresh Native/GPU qualification. Repeat positive Native/GPU physical
qualification for this source epoch and mode; historical stance/contact proofs
are motivation only. Success predicates, contact limits, learner core, locks
and authorization rules are unchanged. No learned Native adapter is added.

No jobs or qualifications are launched by these changes. The intended next
experiment, after qualification and baseline, remains H64/N8 with 8192 actual
RL transitions, not an automatic continuation.
