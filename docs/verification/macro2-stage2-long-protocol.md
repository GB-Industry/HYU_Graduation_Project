# Long Stage 2 Protocol

The campaign is now halted. See the [consolidated results](macro2-stage2-long-campaign.md)
for executed evidence, the admission-quota regression, remaining objectives and
the offline-only prospective versioning fix. The protocol below is not authority
to clear or reopen a halted account.

Base `52dc48d`. The current user grant authorizes one new account,
`outputs/macro2-stage2-long-v1`, with 86400 aggregate active expensive seconds.
Previous accounts, their halts, input bytes and Macro1 remain immutable.

Training jobs default to 7200 seconds, ordinarily 3600-10800 seconds. Each retains
at least 360 seconds cooperative publication reserve, periodic checkpoints and
frozen posture validations. The backend-free runner resumes normally published
checkpoints automatically. Scientific failures retain a valid checkpoint but do
not trigger unchanged retries; hard safety/accounting/ownership failures stop all
further expensive work. There is no independent Native episode-start cap; Native
time and bounded per-job intervals remain charged.

Verified host RAM is 67369472000 bytes, with about 38 GB initially available and no
swap. Monitoring retains 8 GiB process-tree RSS and 8 GiB available-system-memory
reserves, respecting any stricter visible cgroup. One GPU job and two application
processes are allowed, with 5 GiB device VRAM, at least 1 GiB free and an 83 C
thermal stop. ECC is explicitly unsupported on this GTX 1660 where reported N/A;
XID visibility is unavailable, not presumed error-free. All enforcement is sampled.

Preflight reproduced legacy SQLite contention under CPU/IO pressure. Short-read
snapshots now release SQL before decoding/validation. Historical 0.75-second
SQLite and 3-second startup limits remain unchanged. The new account alone uses
a bounded 3-second transaction/busy deadline and 15-second startup proof budget,
justified by measured 0.3-0.4-second durable commits with concurrent writers. True
expiry/corruption remains fatal. Two independent pressure runs each passed twenty
real CPU-only toy worker/guardian launches plus concurrent readers and digest load.
Every reservation preserves exact source bytes in `source.zip`, not hashes alone.

The prior policy sampled both feet equally, but started with nearly identical
world-X actions and eventually retained support fractions around 0.95-1 on the
left, versus 0.18-0.31 on the right. A new incompatible 671-feature interface adds
task-first measured load ratios and target/stationary geometry. Positive lateral
action means toward the remaining foot on either side. Training reset pools pair
starts across feet and exclude held-out postures. The old 635-feature policy is
kept as an independent frozen baseline, not silently resumed under new semantics.

The strict-release controller adds internal normal-direction END tracking through
the existing 25 motor torques only. No floating-root wrench, physical pose write,
foot equality or injected ground reaction is allowed. Force/contact/gap, slip,
friction, ROM, motor and readiness gates are unchanged. Partial redistribution is
separately identified from actual contact-free unloading. Positive controls are
independent constant-goal feedback, not PPO demonstrations.

The V2 layout registry freezes disjoint train/validation/test geometry regions,
including spacing, heights, asymmetry, orientation and tread dimensions. Every
exact randomized geometry needs admission and sustained physical validation.
Independent held-out-geometry feasibility probes may precede policy selection;
learned final-test rollouts may not. Selection ends training before testing.

Compare zero, frozen Stage1, prior Stage2, positive controls and current PPO from
matched physical states, with original cold references retained. Record both
feet, postures, perturbations, seen/unseen layouts, failed trials, effort, work,
jerk, forces, slip, saturation and actual support windows. Native closed-loop
inference and command/control reproduction remain distinct claims. No Stage3,
HL, BC, paid/cloud, push or merge is authorized.
