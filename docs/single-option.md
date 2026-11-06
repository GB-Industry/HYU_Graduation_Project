# Single Next-Limb Candidate

```python
from boulder_v1.single_option import build_single_hybrid_owner

env, guide, manifest = build_single_hybrid_owner(
    library, domain, budget,
    limb="RIGHT_HAND", target="reach_target", nominal_move_index=1,
)
# Parent-owned, authorized/metered execution only:
obs, info = env.reset()
rebase_receipt = guide.rebase_at_admitted_source(env)
# Parent may now request guide.action(env) and pass it to env.step(...).
```

The factory does not reset, rebase, integrate, train or qualify anything. It uses
the unchanged case fixture, its static seed, exactly the original eight holds and
four C0 source contacts. Model XML and physical profile must match the supplied
domain witness, so this is the same physical world/source construction as its
original LF control, not an extra-hold branch world. The budget still requires
the external campaign's global Native meter; it is not installed here.

`MotorEnv(mode="single", route=((Limb.RIGHT_HAND, "reach_target"),), ...)`
requires exactly one explicit valid limb/target pair. All other limbs keep their
source goals. Existing physical source/target validation, contact auditing,
designated-hand release/separation/capture, foot acquisition/loading, fatigue,
motor limits and actual readiness remain authoritative. A single transfer has
no route-wide pelvis-rise requirement. Success reports `single_success=True`,
not `climb_success` or legacy `foot_success`. Default modes/observations/info
remain unchanged.

`CommandGuide(..., nominal_move_indices=(1,))` selects historical RH segment 1
for live option 0. This intentionally supports exactly one historical index,
not arbitrary route reordering. Its windows, events, release/capture times,
support-feedback phases and nominal Cartesian target ID are all selected
together. Dense motor/full-pose guide arrays remain pinned and unmodified.
The selected segment must correspond to the actual moving limb.

Mapped guide use requires the explicit `rebase_at_admitted_source(env)` call.
Only a successfully admitted, untouched `SOURCE` with zero decisions/ticks and
exactly zero accepted reference velocity is eligible. Its accepted `q_ref` must
still be the source control reference. The guide pins owner/model/data/scene/
profile/manager/source-reference identity and the initial state/control history.
Repeated rebasing, moving handoffs, substituted owners/references and initial
history drift are rejected. The method changes guide caches only, never native
state, `q_ref`, `qd_ref`, fatigue, contacts or event timers.

For nominal segment start `t0`, every motor target is rebased as:

```text
accepted_source_motor_reference + nominal_motor_reference(t)
                                - nominal_motor_reference(t0)
```

Thus stance motors follow only segment deltas. The historical post-LF motor pose
and root state are not adopted. Existing optional event seams retain their
incoming zero-rate behavior without overwriting the accepted source rate.
Moving-hand Cartesian feedback still uses the historical RH world path and
actual selected target. Capture is attempted only through the maintained owner's
real geometry/speed/facing/capacity gates; guide time cannot certify capture.

The manifest schema is `boulder_single_hybrid_owner_v1`. It records full world,
profile, static-source and recipe data with SHA256 identities; original XML and
compiled-model identity; current implementation pins/fingerprint; the selected
limb, target and nominal segment in `recipe`; and the required rebase protocol
`explicit_admitted_C0_motor_deltas_v1`. `episodes` and `native_steps` are zero,
`controller_qualified` and `physical_success` are false. The separate rebase
receipt records admitted time, nominal start time, accepted references and the
motor offset, with `native_state_adoption=False`.

This is an unqualified candidate for a different contact destination from C0.
The historical RH segment was executed after LF, not RH-first: its stance deltas
or Cartesian path can fail support, collision, reach, grip or readiness checks
when started at C0. No historical source/history equivalence is claimed. There
is no added clearance tuning, force injection, scripted successful capture,
threshold relaxation or qualified graph edge. Parent-owned metered Native
positive controls are still required; a tempo variant alone is not another
contact-planning choice.
