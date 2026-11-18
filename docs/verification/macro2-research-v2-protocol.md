# Research V2 Protocol

This prospective source implements one new, independent 48-active-hour grant
after `e8b99019e89dbb76cd0d743ea2f1a01513289a39`. It does not reopen Research V1
or reinterpret its genuine supervision-loss hard stop.

## Safety Boundary

The previous final complete mandatory observation preceded a long publication
delay. Optional NVML had finished quickly; peaks/log publication was 20-31 seconds
late. The exact blocked syscall is not recorded. Removing runtime JSON fsync is
useful but cannot make regular-file operations reliable safety signalling.

V2 uses anonymous, size-sealed RAM memfds and nonblocking kernel `flock` ordering:

- The mandatory sampler alone writes sample state. Launcher and worker receive
  separately reopened read-only descriptors. Python's GIL is not an IPC ordering
  primitive; kernel locks protect bounded payload copies.
- The launcher alone writes control/monotonic heartbeat state. It admits the
  worker only after a complete fresh mandatory sample. Its active watchdog loop
  performs no ordinary file, SQL, trace, NVML or artifact operations.
- Mandatory CPU/process/cgroup and device memory/temperature/ECC sampling runs
  independently. Observation age is measured from sample BEGIN, not late read or
  publication. Liveness/failure ticks do not renew last-good sampling freshness.
- Optional diagnostics run in a separate disposable process. NVML attribution,
  syscall traces, provenance diagnostics and JSON/log/peak publication cannot
  block mandatory sampling. Delayed diagnostics are warnings, not fresh safety.
- The unchanged 12-second safety ceiling applies to original observation age.
  Unsafe resources or actual supervision loss stops verified-owned compute
  before durable event/SQL/artifact publication. No timeout inflation, helper
  argv allowlist or normal child-count cap is introduced.

Userspace supervision cannot guarantee hard real time under simultaneous kernel
or scheduler starvation. Complete ownership telemetry has a bounded RAM record;
overflow means incomplete supervision, not permission to omit resource users.
PPO/scientific artifacts retain durable writes and exact hash verification.

The cooperative worker may use the launcher's identity-bound, accepted mandatory
sample sequence and original BEGIN, including when its own sample read is busy.
This is not heartbeat-based freshness. The launcher independently adjudicates a
final sample at RUN exit before STOP/cleanup. The sampler checks expiry before
normal worker-death/STOP handling, including queries completing during shutdown;
late query results cannot retroactively renew an expired active lease. Optional
diagnostic teardown does not extend the active lease boundary. Cleanup remains
bounded and fully charged, and unsafe/hard terminal events remain sticky.

The V2 cooperative-cache incident has an additive, narrowly verified review:
every independent launcher/sampler observation remained fresh and cleanup was
verified. Its original STOP, failed receipt and charge remain unchanged. That
review cannot clear genuine mandatory expiry, unsafe resources, or a later hard
event. No historical account is reviewed or reopened by this mechanism.

## Frozen Candidate

`prepare169` imports only authorization-pinned original checkpoint bytes from
the failed Research V1 producer, as data. It verifies full archived source,
exact 41-leaf finite numeric layout, zero BC, versions and compatible 636-input /
nine-active-channel / 26-carrier contracts. No old producer is promoted and no
old physical qualification is transferred. `prior41` is a separate frozen prior.

Fresh source/task qualification and complete independent frozen evaluation of
checkpoint 169 precede sustained training. A bounded one-cycle real GPU probe
and checkpoint restore first validate safety transport, cold compilation, actual
physics, inference, optimization and durable checkpoint I/O. Deliberately delayed
optional diagnostics test isolation under that same budget. CPU tests alone
establish no hardware reliability or learned competence.

All prior account files, stops, reviews, charges and partial artifacts are pinned
and read as data only. New quota V1 arithmetic remains frozen; the new account
has its own 172800 cleanup-inclusive active seconds and no historical credit.

## Opt-In Braking Experiment

`task_space_brake` has a distinct ten-active-channel action ABI. Channel 9 >0.5
holds support references; selected-limb motion is solved at measured full root
XYZ/SO(3), through the original geometric, motor-rate and acceleration limits.
Neutral braking preserves legacy task-space arithmetic. It is a freely selected
actor action, not an automatic feasibility mask or physical-body freeze.

`initialize_brake` first requires a completed frozen evaluation of the imported
169 candidate. It copies hidden/critic weights, actor channels 0-8 and observation
statistics, initializes channel 9 neutrally, and creates fresh optimizer/RNG and
zero learner counters under the explicit new contract. It neither resumes the
old ABI nor inherits physical admission. Exact reviewed source bridges are
pinned and tested against the checked-out files; arbitrary learner, dependency
or controller changes remain rejected.

The independent positive reference preserves fraction-v1 preparation. After its
measured readiness latch, a requested force-feedback controller governs support
channel 7 with the original live gates. This is neither a learned-action rule
nor a teacher target. Legacy runtime readiness remains nine-action only; brake
runtime probes are rejected rather than mislabeled.

See [V2 Results](macro2-research-v2-results.md) for actual successes, failures,
source-epoch limits, decoded-pixel inspection and the current training blocker.
