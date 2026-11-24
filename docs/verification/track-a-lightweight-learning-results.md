# Track A Lightweight Learning Results

Campaign base `ef54396`, GTX 1660, November 20-24, 2026. **Teacher-free PPO
produced repeatable but low-reliability GPU Reach20 hand transfer, including
on a new destination. Native release ported; Native Reach20 did not.** The
checkpoint is useful for research, not ready for integration as a reliable
climbing primitive.

All paths below are under [`outputs/track-a-local-v1`](../../outputs/track-a-local-v1)
unless stated otherwise. [`index.json`](../../outputs/track-a-local-v1/index.json)
maps recipe names to exact runs. Run JSON stores the configuration, source hashes,
base Git commit, seed and environment; later jobs have a `source.zip` for the
dirty development epoch. Checkpoint manifests and numeric state files are separate
from that source capture. Historical reports describe different campaigns; their
outcomes and STOPs have not been rewritten.

## Runner And Recovery

`scripts/local_training_runner.py` launches trusted local commands in their own
process group. It attempts a delegated user cgroup, uses a Linux subreaper and
bounded TERM/KILL cleanup, and serializes execution using the device UUID lock.
Preflight checks external device compute, RAM, VRAM, temperature, and disk;
periodic resource polls can stop an affected job. This is sampled monitoring,
not a system-wide hard memory cap or a sandbox. There is no ownership-token
census, freshness lease, SQLite quota, or permanent ordinary-failure STOP in the
active path. The old supervisors and their records remain archival.

| Actual GPU Readiness Job | Active Seconds | Evidence |
|---|---:|---|
| `20261120T023655Z-4991f3443db4` | 222.470 | Cold CUDA/Warp, compiled 2 ms physics, real policy inference, 64 PPO transitions, 4 optimizer attempts, checkpoint 1 |
| `20261120T024038Z-8d34cd4e9930` | 303.315 | Fresh process restored checkpoint 1, performed another update cycle, handled planned SIGUSR1 and exited with checkpoint 2 |
| `20261120T024542Z-c699b5fc8381` | 154.551 | Real update and checkpoint 3, then deliberate exit 23 with a live child; cleanup succeeded |
| `20261120T024817Z-616bd11510f3` | 153.107 | Fresh process restored checkpoint 3 and completed another cycle, checkpoint 4 |

The numeric checkpoint commits its manifest last, verifies the state digest and
array inventory, and retains model, optimizer, statistics, RNG, and counters.
Restore starts fresh physical episodes, not a byte-for-byte dynamics continuation.
Scientific recovery launches a new run with an explicit valid checkpoint rather
than guessing or overwriting. Generic command retry is bounded (0-2, off in
these recipes), and is for commands that can rerun in the same output directory.
The first Native recipe had a deterministic missing source import in 12 attempts,
all before physics; the import path and stop-on-startup-error behavior were fixed.
Ordinary failures and recovery are visible separately from task outcomes.

## Frozen Release

NN32 state: `86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df`.
The left-hand anchor experiment `20261120T025500Z-c53416929b9d` used one compiled
environment and identical indexed physical starts across profiles. Five action
seeds, `1103, 2207, 3301, 4409, 5501`, each covered six worlds grouped into
three authored start poses. Multiple sampling seeds are not multiple geometries.

| 12 s Anchor Profile | Qualified Release | Physically Valid |
|---|---:|---:|
| NN32 Gaussian | 29/30 | 29/30 |
| Same standard deviations, zero-mean random | 10/30 | 18/30 |
| NN32 mean | 0/6 | 6/6 |
| Gaussian standard deviation x0.5 | 15/18 | 17/18 |
| Gaussian standard deviation x1.5 | 15/18 | 15/18 |
| NN32 means, noise only on grip | 17/18 | 18/18 |
| NN32 means, no grip noise | 0/18 | 18/18 |
| Independent positive | 6/6 | 6/6 |
| Zero action | 0/6 | 6/6 |
| Previous NN16 Gaussian, same seed/start recipe | 19/30 | 21/30 |
| Previous NN16 mean | 0/6 | 6/6 |

Original Gaussian versus matched random: +63.3 percentage points, 19
Gaussian-only pairs and zero random-only pairs. Descriptive Wilson 95% intervals
are 83.3-99.4% and 19.2-51.2%; the five-seed cluster bootstrap interval for the
difference is +46.7 to +83.3 points. These are conditional on this checkpoint and
three repeated start poses, not independent training or layout replicates.
Gaussian successes by seed were 5, 6, 6, 6, 6; random successes 1, 3, 0, 4, 2.
The lone original-Gaussian failure was seed 1103, world 3, grasp lifecycle.
The prior policy used a separate process and a matched recipe, not an identical
settled-state batch. The previously inspected lateral geometry `20261124T025744Z-c8388f36d510`
gave 15/18 Gaussian versus 4/18 random, and 6/6 positive versus 0/6 zero.

The learned means materially improve success over random perturbations alone;
they are jointly tested, not attributed to one individual motor channel. Grip
noise is necessary in these tested interventions, and grip-only noise is
sufficient for almost all successes with the learned means retained. Mean grip
never crosses the -0.5 release threshold on the measured mean trajectories.
The learned active latent standard deviations are 0.498-0.510, close to the 0.5
initial scale; scale ablations do not isolate whether learned variance itself is
better than a separately matched fixed-variance actor. Zero action retains the
downstream motor controller and maps support intent to one half, not HOLD.

Release qualification is genuine source clearance, zero load/contact and grasp
rows, legitimate three-contact support and a continuous 0.5 s task window.
The offline audit checked all 150 outcome rows and the available 20 ms traces;
successful saved windows had selected equality off, the remaining hand with
three constraint rows, two loaded stance feet, and sampled peak slip <=0.000201
m/s. The physical owner evaluates guards at 2 ms. The per-seed failure list,
forces, effort, work, jerk, action saturation and clearance are in the [release
audit](../../outputs/track-a-local-analysis/release-initial.json). This is a
qualified stochastic left-hand release on the tested sources, not bilateral
release or a hand-transfer claim.

## Native Portability

Actual corrected-encoder NN32 runs (labels `native-corrected-v2-*`) completed
**9/9 stochastic release**, **0/3 mean release**, and 12/12 physical validity.
They call the frozen NumPy actor on the current Native observation at 0.2 s;
no command replay. Historical 8/9 on the old encoder remains separate. Native
Gaussian seed success durations were 4.194/2.720/1.420, 4.676/3.944/3.946, and
6.200/2.834/1.900 s in nominal/offset/alternate-start order.

Real GPU parity run `20261120T040637Z-c07142197a32` evaluated 343 recorded Native
inputs, with max latent-mean discrepancy `2.38419e-7`, squashed mean discrepancy
`2.08616e-7`, and exact clipped log standard deviations (`atol=2e-6`, `rtol=2e-5`).
It compares the distributions, not JAX versus PCG64 random draws. Allocator-only
feedforward max error was `2.97707e-8`; all nine Gaussian episodes exercised at
least one of 42 distinguishable nonzero sole-correction cases, with no observed
leak into observation features. Recorded command integration, clamp, gear, and
applied torque checks passed; exact previous reference/rate, full contact
reconstruction and trajectory equivalence remain unverified. The initial
feature-block comparison is same-start, not bitwise settled-state identity.

The selected Reach20 actor's separation-gated intent mapping is shared by the
GPU and Native paths. Native runs `native-reach-staged20-*` had **0/6 attachment
or transfer**. All six measured separation, five survived 20 s without landing,
and one failed the required support/contact guard. No new full-model parity
claim is made for that actor. Release portability does not establish transfer
portability.

## Learned Reach20

Reach20 is explicitly a 20 s task. The independent anchor baseline
`20261120T040703Z-6a9da38103e4` yielded 6/6 positive transfer and 0/6 each for
zero, untrained Reach20 initializer mean/Gaussian, and matched random. The
historical 12 s failures remain 12 s failures. Training used real physical
resets, no demonstrations, copied positive trajectories, residual teachers,
or BC. Controller actions remain bounded motor-reference, support and grip
intents. No root wrench, fabricated state, or relaxed capture gate was used.

| Training Block | PPO Interactions | Adam Attempts (Accepted) | Training Successes | Frozen Outcome |
|---|---:|---:|---:|---|
| Distance 50, longer GAE, H64 | 6,144 | 64 (63) | 0 | 0/6 Gaussian; release improved, missed capture |
| Distance 500, near potential and distance cost, H128 | 18,432 | 96 (96) | 0 | 0/6; persistent integrated offsets |
| Absolute endpoint intents | 18,432 | 96 (96) | 0 | 0/6; closest sample 2.09 mm |
| Millimetre potential and acquisition reward | 12,288 | 64 (64) | 0 | 0/6; 5/6 physically valid |
| Precision deadband from start | 12,288 | 64 (64) | 15 | 0/6; 1/6 physically valid, 4.59 mm at horizon |
| Precision after actual source separation | 6,144 | 32 (32) | 2 | 0/6; 6/6 physically valid, all reached <=1 mm at sampled times |
| Staged acquisition continuation | 9,216 | 48 (48) | 19 | 6/18 frozen Gaussian, 0/6 mean |

The initial reward/credit changes did not remove centimetre-scale integrated
normal/tangent offsets. Absolute position intents improved approach but could
interfere with release. The final action profile keeps the original rate map
until measured separation, then applies slew-limited hand position intents;
it does not choose the hand path or close grip. Early in this profile, all six
frozen worlds reached <=1 mm at a sampled time, but none requested positive
grip at those samples. Strengthening the one-time reward for real target
acquisition from 20 to 80 raw units produced the selected continuation. This
is a sequence of diagnostic interventions, not a factorial isolation of the
reward and action effects. Training successes are not counted as independent
evaluation.

Selected checkpoint `20261124T100754Z-2c0bc45705d0/checkpoint-0000000020`:

| Artifact | SHA-256 |
|---|---|
| `manifest.json` | `3b4771c38faf47154b405a3cb59b45b2617610d5afec04d826a25f6553f00c45` |
| `state.npz` | `79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9` |

The selected lineage's 15,360 interactions and 80 Adam attempts were all
teacher-free. The table above counts the other explored lineages separately.
The successful terminal requires the actual destination grasp equality and load,
opposite hand and both feet supported, original 1 mm capture, speed, facing,
gap and force admission, and 0.5 s simultaneous valid supported stability.
The 10 mm final task-distance tolerance is not the capture tolerance.

## Layouts And Quality

All checkpoint selection stopped before evaluation of the new destination test.
Independent frozen Gaussian and zero-mean matched-random policies on the same
prepared state within each job:

| Geometry | Learned Transfer (Wilson 95%, Descriptive) | Physical Valid | Random Transfer | Run |
|---|---:|---:|---:|---|
| Anchor confirmation | 4/18 (9.0-45.2%) | 12/18 | 0/18 | `20261124T121622Z-ad22954d7ed7` |
| Lateral, previously inspected | 3/18 (5.8-39.2%) | 12/18 | 0/18 | `20261124T115520Z-7b40a394865f` |
| Validation, previously inspected | 3/18 (5.8-39.2%) | 6/18 | 0/18 | `20261124T123402Z-db0e17878489` |
| New destination, frozen test | 5/18 (12.5-50.9%) | 17/18 | 0/18 | `20261124T130522Z-bfae0c0e961f` |

The new destination changes the hand offset to 52 mm outward/55 mm up, keeps
the four supporting holds and cold poses unchanged, and does not reuse the
historical protected `test_support` layout. Checkpoint identity was recorded
at bank creation `20261124T125532Z-79e87b336f73`. Bank SHA-256
`5a21d72767a6602b8670ab84ad93837d3489c98530acbdb1cda54583a8cee17d`.
Independent positive/zero feasibility `20261124T125544Z-db50df9a5aef` gave 6/6
and 0/6 on all three start poses. Held-out learned successes by new seed
`13513, 14621, 15727` were 1, 2, 2; the thirteen failures were twelve horizon
misses and one foot-slip failure. This establishes limited new destination
generalization, not robust unseen support-geometry or right-hand competence.
Earlier lateral/validation release evidence is not blanket positive qualification
for transfer on those banks. No loaded-edge or foot-transfer skill was qualified.

Five successful held-out learned movements finished in 14.838-19.712 s with
target load 55.2-77.2 N, endpoint distance 4.59-6.46 micrometres, landing windows
0.506-1.300 s, and stable windows of 0.500 s. Sampled peak foot slip across these
successes was 0.000210 m/s. Peak active absolute action was <=0.974, below 0.999
saturation. The root rotated 2.65-6.02 degrees between endpoints; no universal
posture or style was imposed. In the nominal displayed success, source separation
was first recorded at 0.84 s, target attachment at 17.50 s, and success at
18.006 s. Termination does not demonstrate indefinite supported rest.

Successful left-hand movements on the same new layout, excluding source
preparation, averaged:

| Group | n | Time (s) | Work (J) | Arms / Legs Squared Torque (Nm^2 s) | Squared Jerk Integral (rad^2/s^5) |
|---|---:|---:|---:|---:|---:|
| Learned | 5 | 17.476 | 107.58 | 18,139 / 525,013 | 1.029e8 |
| Positive | 6 | 14.470 | 45.34 | 12,520 / 344,652 | 3.996e8 |

Different success subsets and durations limit this descriptive comparison; it
is not an efficiency or naturalness win. The same nominal source comparison
also uses more work (127.86 vs 48.09 J) and less integrated square jerk
(7.84e7 vs 3.93e8) for the displayed learned movement. The separate prepared
batches have identical initial equalities but max qpos/qvel/feature differences
`6.97e-6`, `1.21e-4`, `2.37e-3`, respectively. The within-run Gaussian/random
comparison uses identical prepared states. Slow hovering, late grip, and uneven
survival are more important bottlenecks than cosmetic motion.

## Three-View Evidence

Rendered only from saved literal states; no new physics, no inferred attachment.
Inspected sampled frames in each of the behind-climber, rear-oblique and side
views. MP4s and frame receipts are alongside the sheets:

| Example | Inspected Contact Sheet | Views |
|---|---|---|
| Frozen NN32 release | [Sheet](../../outputs/track-a-local-v1/20261124T012528Z-52252ca18eee/contact-sheet.png) | [Behind](../../outputs/track-a-local-v1/20261124T012528Z-52252ca18eee/behind_climber.mp4), [Oblique](../../outputs/track-a-local-v1/20261124T012528Z-52252ca18eee/rear_oblique.mp4), [Side](../../outputs/track-a-local-v1/20261124T012528Z-52252ca18eee/side.mp4) |
| Learned held-out transfer | [Sheet](../../outputs/track-a-local-v1/20261124T132704Z-bbab2f1ac095/contact-sheet.png) | [Behind](../../outputs/track-a-local-v1/20261124T132704Z-bbab2f1ac095/behind_climber.mp4), [Oblique](../../outputs/track-a-local-v1/20261124T132704Z-bbab2f1ac095/rear_oblique.mp4), [Side](../../outputs/track-a-local-v1/20261124T132704Z-bbab2f1ac095/side.mp4) |
| Positive held-out transfer | [Sheet](../../outputs/track-a-local-v1/20261124T132529Z-d50890bbed9a/contact-sheet.png) | [Behind](../../outputs/track-a-local-v1/20261124T132529Z-d50890bbed9a/behind_climber.mp4), [Oblique](../../outputs/track-a-local-v1/20261124T132529Z-d50890bbed9a/rear_oblique.mp4), [Side](../../outputs/track-a-local-v1/20261124T132529Z-d50890bbed9a/side.mp4) |
| Random held-out failure | [Sheet](../../outputs/track-a-local-v1/20261124T132716Z-cc7e334e52d0/contact-sheet.png) | [Behind](../../outputs/track-a-local-v1/20261124T132716Z-cc7e334e52d0/behind_climber.mp4), [Oblique](../../outputs/track-a-local-v1/20261124T132716Z-cc7e334e52d0/rear_oblique.mp4), [Side](../../outputs/track-a-local-v1/20261124T132716Z-cc7e334e52d0/side.mp4) |

## Accounting And Readiness

- [Active log](../../outputs/track-a-local-v1/runs.jsonl): **50,087.48429865111 s**
  (13 h 54 min 47.484 s), leaving 122,712.5157013489 s of the 48-hour authorization
  unused. 58 attempts: 44 succeeded, 13 crashed (one deliberate readiness test),
  one planned interruption. No unmatched start/end or malformed ledger line.
- **82,944 Reach20 PPO transitions**, 464 Adam attempts, 463 accepted and 1
  rejected. Including 256 readiness transitions: 83,200 PPO transitions, 480
  attempts, 479 accepted, 1 rejected. Zero BC samples. Historical checkpoint
  counters are not added. Crash readiness counts come from its last saved
  checkpoint/progress, not an invented zero.
- **259,931 live GPU evaluation inner steps** at 20 ms, separate from up-to-200
  ms PPO transitions; 140,000 GPU source-preparation integration slots. 18
  recorded Native episodes, 111,050 Native intervals (including preparation),
  890 actual actor calls. Twelve Native startup failures have no terminal
  resource counter payload; the import error preceded physics. Parity and
  rendering are charged to active time and not counted as training.
- 23,853 accepted periodic samples: peak tracked RSS 4,979,134,464 B, peak
  device use 2,273,312,768 B, peak GPU temperature 48 C, minimum available RAM
  17,021,837,312 B and disk 298,044,731,392 B. No logged resource-warning or
  cleanup-pending events. Sampled limits do not prove unsampled resource bounds.
- V2/V3 STOP and ledger bytes match their prior pins. Frozen Macro 1 and older
  evidence were read-only. No old supervisor, paid compute, push, or merge ran.
- Verification: 161 focused worker, runner, historical Native/layout and
  analysis tests passed in the GPU venv; 25 renderer/camera CPU tests passed
  in the Native venv. Physics/GPU/Native and rendering results above were
  produced in real runner jobs, not fake tests.

Reproduction example, using an unused recipe label in the same local root:

```bash
.venv/bin/python -B -m scripts.run_local_track_a --stage frozen-reach --reach \
  --checkpoint outputs/track-a-local-v1/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020 \
  --bank outputs/track-a-local-v1/20261124T125532Z-79e87b336f73/bank.json \
  --label repeat-frozen-holdout --extra-seeds 13513 14621 15727 --random-controls
```

The research runner is usable for bounded local continuation. Learn or improve
early release and late capture robustness before integrating Reach20. The next
scientific checks are Native capture diagnostics with the measured post-release
state, and bilateral/generalized success on independent support geometries.
Do not infer them, a sequence of climbing skills, or natural foot placement
from these individual successful left-hand moves.
