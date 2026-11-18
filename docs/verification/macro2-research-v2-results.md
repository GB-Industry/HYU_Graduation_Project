# Research V2 Interim Results

This is an interim record, not completion of the contact-transition objective or
permission to reopen any historical account. All job paths below are relative to
`outputs/macro2-research-mode-v2/`. The independent 48-active-hour account remains
available; no expensive job is left running at this snapshot.

## Frozen Learned Preparation

Original checkpoint 169 was imported as numeric data in
`01d2f044cb514899adde1be3199f3d36`, not promoted from its failed V1 producer.
Original prior41 was independently imported in `c26f4d8bc0c74817b776a4752e7f73e3`.
No optimizer, observation adaptation or teacher work occurred in evaluation.

| Frozen comparison | LH preparation | RH preparation |
| --- | --- | --- |
| Zero | 0/6 task, 6/6 physical | 0/6 task, 6/6 physical |
| Independent positive | 6/6 task, 6/6 physical | 6/6 task, 6/6 physical |
| Checkpoint 169 | **6/6 task, 6/6 physical** | **2/6 task, 6/6 physical** |
| Actual prior41 | 2/6 task, 6/6 physical | 0/6 task, 0/6 physical |

LH evaluation: `ab33d89afbcf40bf8062f8bf9daf1f64`; RH evaluation:
`57bea06b3faa4d69b94624f44e3e99d5`. Each covers two repeats of nominal, offset and
held-out posture, seed 0, on the same movement-anchor geometry. Pose holdout is
not unseen-layout generalization. Checkpoint 169 LH qualifying durations range
1.450-3.934 s; selected-hand force ratios remain 0.8383-0.9660. All four supports
remain attached. This is preparation, not unloading, release or arrival.

## Braking And Numeric Initialization

The opt-in controller has ten active actions in the unchanged 26-wide carrier
and 636-wide observation, ABI `contact_task_brake_motor_v1`. Original nine-action
task-space arithmetic and all physical limits remain unchanged. Braking removes
continued virtual-body reference demand; it does not freeze physical state.

Initializer `a4d26829a0c342afa684b9fa8903c7c2` failed recoverably on three stale
reviewed-source hashes. Original archive members, checkpoint bytes and import
seals verified intact. After semantic review and exact target-hash correction,
`02ec1ffff78a47c0879f2538cba31028` produced `checkpoint-0000000000` with status
`BRAKE_INITIALIZED`: preserved first nine actor channels/hidden/critic/stats,
neutral tenth action, fresh optimizer/RNG, zero new counters and zero BC.
It grants **no physical qualification or permission to start PPO**.

## Physical Contact Experiments

The initial brake release `44127607e67548ce8ea7eddf2e46b308` failed at task
4.416-4.418 s on required RIGHT_FOOT slip, applied/endpoint speeds
0.010014583/0.010014958 m/s, above the unchanged 0.010 m/s ceiling. RF still
carried 357.282/357.324 N, friction utilization about 0.263. LH remained attached,
59.721 N, ratio 0.436915, with one grasp equality/three rows and only micrometre
source gaps. Grip, clearance and progress commands were zero.

The comparator had overridden the requested force feedback with fraction-v1
support intent. The corrected brake comparator retains witnessed preparation,
but after braking uses requested force-feedback support channel 7 only. Its
maximum offload rate is 0.125/s rather than 0.5/s, with unchanged live readiness,
stability and geometry gates. Learned actions are not masked or supervised.

Matched corrected release `e92469fca67846a1a5c94fd62efdfde5` still failed RF slip,
now at 9.304-9.306 s. Minimum LH load was **51.258625 N, ratio 0.375005**, above
the departure alternatives 20 N or ratio 0.2. Final RF slip was
0.01512105/0.02169822 m/s, with friction utilization 0.47444/0.22165.
All 238 allocations were valid; no recorded motor saturation. Target-END
feasibility remained true after braking. Neither job opened grip, detached LH,
qualified a release window or established actual three-contact support.

Fresh brake Native unloading, fraction-v1 context, same source epoch:

| Start | Job | Outcome | Task Duration | Final LH Ratio |
| --- | --- | --- | --- | --- |
| Nominal | `174b90b8d65443ccbdcc80fa6267bfac` | TASK_SUCCESS | 6.592 s | 0.491368 |
| Offset | `43282bd293f34485aaa524e3fc2ac893` | TASK_SUCCESS | 5.750 s | 0.488096 |
| Held-out posture | `c1972ff4fd964dfda9e196b4004ef9e0` | PHYSICAL_FAILURE | 3.212 s | 0.528306 |

The successes retain all four contacts and a full 0.5 s task window. They do not
qualify the failed posture or release. Earlier nominal brake success
`ec8b0bd7cf6d484ea01dd2c24297837d` belongs to the preceding comparator epoch.

The corresponding fresh force-feedback unloading task also failed all starts:

| Start | Job | Outcome | Task Duration | Final LH Ratio |
| --- | --- | --- | --- | --- |
| Nominal | `01e2e0b9d14e469ab07f055d364eb67d` | PHYSICAL_FAILURE | 9.410 s | 0.505589 |
| Offset | `3c6d2c49f8a649579ca3b462298a2cc9` | PHYSICAL_FAILURE | 9.522 s | 0.504923 |
| Held-out posture | `e3dcec88228748e4b6b8d55e3498a953` | PHYSICAL_FAILURE | 6.420 s | 0.609278 |

Each stopped on the original required/global loaded-foot support guard. No
failed start was filtered out, and no sustained unloading/release PPO was
started on this evidence.

Earlier ordinary nine-action GPU unloading `d14fef1f060446fbb721397fcf0d6574`
was UNQUALIFIED: positive 4/6, only offset passed both repeats. Nominal lost a
stance foot at 5.748 s; one held-out world failed bad-contact at 4.366 s. The other
four positives succeeded. One held-out zero-control world also failed contact
at 5.026 s. These are actual execution failures, not source-reset rejection, and
are not matching brake-controller evidence.

Fresh actual ten-action brake GPU validation
`d0cb35138f8b4b90915b232dc8fedc2d` is also **UNQUALIFIED**, positive **3/6**:

| Start / World | Result | Task Duration | Final LH Ratio |
| --- | --- | --- | --- |
| Nominal / 0 | TASK_SUCCESS | 6.390 s | 0.491281 |
| Nominal / 1 | TASK_SUCCESS | 6.472 s | 0.491280 |
| Offset / 2 | Bad-contact, code 5, LF invalid | 5.214 s | 0.493913 |
| Offset / 3 | TASK_SUCCESS | 5.648 s | 0.490344 |
| Held-out / 4 | Slip, code 6, RF invalid | 3.212 s | 0.528046 |
| Held-out / 5 | Slip, code 6, RF invalid | 3.212 s | 0.528148 |

All six zero rows remained physically valid through 12 s but did not unload.
All source preparations passed. The brake physics kernels and comparator ran
on the real GPU; this was not actor training. Held-out RF failure agrees with
the current Native trial's 3.212 s endpoint, without claiming backend identity.
One offset row reached below half force but failed before the sustained window;
it remains a failure. No row was discarded and the training gate remains false.
The preceding ordinary-controller 4/6 result is not an improvement claim for
this 3/6 controller or evidence that its zero-control changes are causal.

The next scientific change needs coordinated stance/body/sole-contact control
or a justified richer action abstraction. More elapsed horizon or blindly
repeated scalar-fraction PPO is not supported by these results. Physical
infeasibility is **not** proved, and no safety/contact threshold was relaxed.

## Supervision Verification

The current cooperative-reader incident retains its original STOP, failed job
and charge. Its additive review proves 223 continuous independent P/G sequences,
maximum observed sample age 1.078158131 s, watchdog gap 55.718136 ms and verified
cleanup. It does not clear any genuine mandatory expiry or later hard event.

The corrected worker can use P's accepted identity-bound sample BEGIN/sequence
even when its own RAM read raises BusyError/ValueError. The launcher performs a
final independent lease check before shutdown; the sampler adjudicates expiry
before worker-death/STOP, including STOP during a query. Genuine expiry remains
hard at >=12 s. Late safe frames and completed cleanup cannot clear that finding.
Unsupported brake runtime probes are rejected before reservation.

Two real nine-action runtime probes exercised the final lifecycle fixes with
optional diagnostics delayed 30 s. Each performed 128 real transitions, four
accepted optimizer proposals and zero BC; these are readiness, not skill proof.

| Probe | Job | Max Sample Age | Max Watchdog Gap | Result |
| --- | --- | --- | --- | --- |
| Fresh initialization | `7a0fe5ed9b07460995d0e9ffbde3b583` | 1.046703048 s | 52.613898 ms | checkpoint 1 |
| Fresh-process restore | `1a2498b1dae249d388dbb6dcdd85dfb3` | 0.940301432 s | 53.273914 ms | checkpoint 2 |

Both worker/sampler returncodes were 0, cleanup verified, no hard limit, and
optional diagnostic staleness was only a warning. These probes do not demonstrate
brake GPU kernels or unlimited future reliability. The separate ten-action GPU
validation above exercised brake kernels but remained physically unqualified;
its 518 accepted mandatory samples had maximum age 0.953459455 s and watchdog
gap 53.103661 ms, worker/sampler returncodes 0 and no hard limit.

## Actual Pixel Inspection

Export `ed601b26bf2544149158bb0f10d55e24` renders the sealed LH evaluation in
behind-climber, rear-oblique and side comparison MP4s. Actual MP4-decoded mid
and final PNGs in all three views, plus behind initial, were opened and inspected.
The opaque wall is preserved, the figure stays framed, and the nominal positive
and checkpoint 169 panels show modest supported body preparation rather than a
hand departing to the prospective hold. Behind view shows bilateral stance;
rear/side views have arm/body and bilateral self-occlusion and cannot establish
micrometre contact gaps. Four-support overlays agree with the recorded task.
Successful event panels visibly freeze at their actual terminal 3.156/3.934 s,
not simulated continuation through 12 s. No artifact flags or camera defaults
were rewritten based on this separate human-readable inspection.

## Verification And Account Snapshot

Focused test suites pass: 30 controller/comparator/initializer tests, 41
safety/V2/import tests, 124 worker/fenced-GPU tests, seven targeted Native tests.
Early combined runs timed out; the completed split suites are the evidence.
The full slow Native suite was not completed. CPU math/fake-owner tests do not
prove physical task performance. `git diff --check` passes.

All **28687 historical preservation pins** were rehashed successfully. Frozen
Macro 1 remains clean at `b20be17585041e6558db4be42f48ad0c7bb8a925`.
Snapshot: 40 terminal jobs, 35 host-succeeded/five host-failed, no open jobs,
no current halt; **6626.595271172933 s charged**, 166173.40472882707 s unreserved.
Host success means a sealed completed experiment, not scientific task success.
Known counter sums: 19 episodes, 79975 Native intervals, 58880 policy decisions,
33 optimizer proposals, zero teacher/evaluation counters. Job
`8bdf7be8375c48fd8411966a185a0d6e` has unknown actuals, so these are known sums,
not fabricated complete totals. Quota counters are not unique learned-transition
counts. The initialization contributes zero; the latest probes contribute 256
readiness transitions, not a trained unloading/release policy.
