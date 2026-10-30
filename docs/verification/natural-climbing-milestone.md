# Natural Whole-Body Climbing Milestone

## Current Qualification

The baseline high-reach fixture completes LF -> RH -> RF -> LH without reset at
both native clocks. This is a qualified coordinated physical ascent, not finished
human naturalness or generalized morphology/route planning.

| Profile | Clock | Native/Fatigue Intervals | Pelvis Rise | Result |
| --- | --- | --- | --- | --- |
| Baseline | 2 ms | 23,926 / 23,926 | 88.959 mm | Four moves, strict capture/loading, final readiness |
| Baseline | 1 ms | 47,846 / 47,846 | 88.965 mm | Four moves, strict capture/loading, final readiness |
| +5% arm/leg lengths, same world | 2 ms | 4,762 / 4,762 | -3.952 mm | Rejected during first foot REACH; local leg IK unresolved |

The two successful clocks differ in measured pelvis rise by only 5.989 micrometres.
All controller `src/` hashes match between the successful recordings. Both have
zero physical validation problems and exact integration/reference handoffs.
The morphology negative also respects physical guards, but is not a completed
transfer, a qualified profile, or proof of global physical impossibility.

The final selected 51-module guarded regression in `reliability-selected51-v2`
passes **1,059/1,059**, with zero failures/errors/skips and unchanged sources.
Its elapsed time is 1,665.28 s and sampled peak process-tree RSS 1,785,364,480 bytes.
This is the selected nonphysical regression, not the full repository suite.

The exclusive evidence summary `outputs/natural-climbing-v1/milestone-v1.json`
checks native result/request checksums, exact boundaries, measured palm separation,
fixed-world identity, unchanged controller hashes, regression results and all
three video identities/timing reports. Its SHA256 is
`8f905ca7edfa870f2814eae37700ccfbd1a634efd9e6b7e493be8315af8106cd`.
There are ten renewed native dispatches and no active attempts at closeout.
The old Macro ledger SHA256 remains
`7d71762f7a521e4b002c8b38fd20c3ce452f1e7a2cecc0b29ff17ba90f621185`.

## Purpose And Correction

The project targets physically valid, profile-dependent climbing characters with
natural coordinated movement, then adaptation, recovery/dynamic skills and useful
learning. A faster or more permissive low-level solver is not that milestone.
The prior Macro 1 native budget and all negative/unsealed evidence stay closed.

The renewed user instruction authorizes further local development and validation
without the prior total execution ceiling, and permits considering MJX/MJWarp.
It does not authorize paid compute. New runs use separate authority, immutable
attempt directories, source/configuration fingerprints and write-ahead records.
Operational protection remains: serial native runs, <=4 GiB process-tree RSS,
90 minutes per native job and bounded nonphysical checks. No shared Stage 6
runtime modification, untracked retries or historical result replacement.

## Single Milestone

Generate and freshly validate one coordinated continuous ascent containing real
hand and foot transitions, >=80 mm measured pelvis rise and final >=0.5 s native
readiness. Retain the original actual speed, actuator, ROM, force, slip, capture,
fatigue and no-reset continuation rules. Planned root/force trajectories are not
physical success. The new movement backend is explicit impedance trajectory
control, not inherited qualification for the experimental DynamicsSpec backend.

Compare an incumbent based on the previously validated Stage 5.3 algorithm with
the new contact-aware trajectory planner. Motion quality is evaluated separately:
anticipatory weight shift, leg-led rise, visible hip/torso participation, restrained
arm strain, no unnecessary oscillation, native velocity/acceleration/jerk/torque
statistics, and scene-only 1x videos from multiple cameras. Do not label native
goal success alone human naturalness. Verify 1/2 ms and a second morphology after
the initial successful baseline, plus honest negative cases.

## Backend Decision

The host has a GTX 1660 (6 GiB); the existing read-only environment contains CPU
MuJoCo 3.14.0/NumPy 2.5.3 and CPU Torch, but no MJX, MJWarp, JAX or SciPy.
Native CPU MuJoCo remains the acceptance oracle. A GPU pilot must establish
model/contact/point-grasp activation and force-epoch parity before it can replace
that oracle. New GPU dependencies, if useful, belong in an isolated environment
with explicit memory limits. Backend migration must not displace the movement
milestone or be reported as natural movement.

## Fresh Baseline Findings

The first fresh historical 2 ms incumbent reproduces all three primitive
successes and 88.541 mm measured pelvis rise in 28.794 s including source hold,
with exact state/reference handoffs. It is NOT accepted as the new milestone:
full-period source instrumentation exposes startup speed/ROM excursions that
the historical steady-source acceptance did not cover. All movement-period
speed/ROM/motor limits pass. The new trial enables the maintained explicit
motor-torque source preload rather than hiding those initial intervals.

Two audit incompatibilities are corrected without weakening physical gates:
fatigue-dependent capture decisions use capacity at the activation epoch, not
the lower capacity after subsequent settling; a two-second LOAD is proven by
integer native intervals when a long floating-point clock differs by picoseconds.
An underlength interval-count counterexample still rejects. The first baseline
remains an immutable negative under the new full-source contract.

The high-reach source uses a declared 1 micrometre initial compression to avoid
zero-gap contact classification ambiguity. No forces are injected and no live
movement state is changed to manufacture support. This is a new frozen source
condition, not a retrofit of the old Macro 1 worlds. Geometry, visible-wall
clearance and instantaneous preload checks pass; actual native execution is
still required. Six guarded source/coordination/timing tests pass.

The first planned foot step now checks the full flat-shoe landing geometry,
not merely source preparation. It selects the required stance-leg extension
when zero-rise landing exhausts ankle workspace. Weight transfer is lateral;
approach toward the wall follows the leg push instead of straining planted
wrists first. Source feet retain the previously used 10 mm tangential placement
offset, avoiding an accidental 50 mm backward target displacement.

Support planning explicitly solves with a 2% motor reserve. Rejecting an arbitrary
nearest-nominal force distribution on the physical torque boundary would not
prove that a reserved distribution is absent. Actual model motor limits remain
unchanged, and planned reactions are never injected. Seven guarded checks pass,
including source/model immutability, future flat landing and integer LOAD timing.

The fresh preloaded historical incumbent (`baseline-historical-2ms-v2`, producer
`3bc67b2`) passes the stricter full-source contract: 14,397 native/fatigue
intervals, three real transfers and 88.553 mm measured pelvis rise, with no
physical validation problems. This is a qualified incumbent, not the new
high-reach natural route or verified visual naturalness.

The first high-reach run (`natural-high-reach-2ms-v1`) completes the actual left
foot lifecycle and fresh readiness, then rejects the right-hand preparation at
the wrist ROM boundary without taking another native step. Its 6,778 native
intervals and 26.266 mm pelvis rise are partial progress, not ascent success.

## Coordinated Reach Correction

The opt-in impedance hand policy transfers laterally first, then combines leg
extension, torso rotation and the detached hand reach. A point grasp does not
weld the palm orientation: nominal held normals may swing inside a 15-degree
planning cone, with a small wrist posture reserve. Acquisition geometry, native
reaction capacity and all physical gates remain unchanged. The free palm opens
during clearance/reach and restores strict target facing at the endpoint.

Sampled whole-body geometry and explicit five-second reach timing are checked
before execution. Runtime body motor knots must execute exactly through the
existing inverse stopping-goal shaper; measured-body moving-arm compensation is
shaped separately under the same fixed motor bounds. No root is actuated or
adopted. Legacy/default policies do not opt into this path, and contact-tracked
execution explicitly rejects this unsupported combination.

Eleven guarded checks pass in `unit-check-v17`, including the recorded first-foot
endpoint regression, strict moving-hand facing, unchanged live state, C2 palm
endpoints and invalid/orphaned waist-goal rejection. Earlier failed geometry and
timing checks remain in the renewed journal; they are not native runs or proof
of completed movement. A fresh native run is still required for this correction.

`natural-high-reach-2ms-v2` retains the successful first foot and reaches hand
release, but rejects the subsequent timing join at the right elbow acceleration
bound (9,029 native/fatigue intervals total, no physical validation problems).
Its terminal supervisor was interrupted by the tool's 120-second timeout; an
external monitor finished reconciliation with an explicitly recorded resource
monitoring gap. Neither that attempt nor its native negative is promoted.

The join correction checks the open-loop body clock independently of the
hypothetical free-arm guide. The compensated arm continues from its actual
accepted position/rate history through unchanged online shaping. Zero arm rates
in the BODY-ONLY planning workspace are not an executed history reset. The
combined issued body/arm knot still passes the original exact inverse-shaper
check before every native interval.

The fully supervised `natural-high-reach-2ms-v3` passes hand release, coordinated
reach and actual strict target capture (15.47 micrometre gap, no penetration,
bounded activation load). The legacy post-capture canonical-normal solve then
drives the held left wrist to its limit: whole-route acceptance rejects the
32.55 microradian actual ROM excursion. All 11,905 native/fatigue intervals and
the negative outcome remain recorded. Post-capture admission now retains the
bounded tilted support-hand posture instead of reimposing canonical facing;
13 guarded checks pass, including this captured-state regression. Native
completion/readiness of this new correction remains to be demonstrated.

`natural-high-reach-2ms-v4` completes LF -> RH -> RF continuously with fresh
readiness and zero physical validation problems (17,839 native/fatigue intervals).
The remaining LH plan rejects before another native step. Foot settlement lowers
the pelvis slightly; the measured rise after those three moves is 53.494 mm.

Planning now considers both hip approach and bounded retreat, because the foot
centroid is not always the correct wall-normal cue for a raised arm. The support
wrist can extend gradually while retaining 0.05 rad nominal ROM reserve. The
held-normal cone remains 15 degrees; a temporary 25-degree planning-only probe
was rejected as unnecessary and is not used by the final candidate. Free-palm
articulation is increased during transit, with exact strict-facing endpoints.
The explicit hand duration is six seconds. Both offline and runtime timing
checks now clearly cover the body motors only; hypothetical moving-arm guide
rates are not misreported as the actually executed compensated motor rates.
The existing online arm shaper and native capture checks remain authoritative.
Fourteen guarded checks pass in `unit-check-v27`, including the final-hand plan
against the actual three-transfer endpoint. This is still nonphysical evidence.

`natural-high-reach-2ms-v5` again completes three moves and admits the final hand
plan. It stops on native residual source-palm compression immediately after
detachment, before three-point support (20,354 native/fatigue intervals, no
physical validation problems). This exposes an instantaneous-release assumption
in the incumbent owner, not a failed new-hold capture.

Coordinated hands now author a bounded <=0.5 s `SOURCE_PEEL` transition after
grasp detachment. Only that palm/source pair is declared during this transition;
no source-palm support is allocated and this phase is not credited as three-point
support. Other contacts, native speed/ROM/motor/grip guards remain unchanged.
The owner must observe zero applied source contacts AND >0.2 mm fresh endpoint
geom separation before entering `THREE_POINT`; failure to separate rejects.
Source recontact after that phase again uses the original unintended-load guard.
The natural validator independently requires the ordered measured separation
event for every completed coordinated hand. Fifteen guarded checks pass in
`unit-check-v29`, including negative separation evidence and actual-history
motor bounds. No native success is inferred from these checks.

## First Qualified Natural Ascent

`natural-high-reach-2ms-v6` (producer `5bedd4f`) completes all four moves without
reset: LF -> RH -> RF -> LH. Measured pelvis rise is **88.959 mm**, with final
0.5 s actual readiness. All 23,926 native intervals have exactly one fatigue
update; every state/reference boundary is exact. Full source and action auditing
finds no physical validation problems, ROM/motor violation, external/root force,
clock error or warning. Minimum visible-rig wall clearance is 50.656 mm.

Action maxima: root speed 0.07634 m/s, angular speed 0.08162 rad/s, hinge speed
0.53447 rad/s. Actual hand capture gaps are 12.11 and 38.65 micrometres. Both
hands have measured source separation before three-point support. The fully
supervised worker takes 570.69 s with 206,430,208 bytes sampled peak tree RSS.
This qualifies this baseline morphology at 2 ms only, not yet the 1 ms clock,
second morphology or visual naturalness.

The selected 51-module guarded regression passes **1,059/1,059** checks in
`reliability-selected51-v1`. It includes the new scene-only sparse-display views;
it is not the entire repository suite or a substitute for native validation.

Offline views preserve exact recorded sample-and-hold states at 1x with separate
exact endpoint images. Rear/side/front display options add no physics or force
refresh. The front view hides wall alpha in the display-owned model only, with
the exact hidden names recorded; holds and original XML remain unchanged. A
renewed render attempt uses the same write-ahead/resource supervisor, installs
native/actor guards before application imports and permits only the known
FFmpeg/ffprobe child executables. Rendering is not physical certification.

## Visual And Motion Limits

The three scene-only 1280x720 videos in `scene-{rear,side,front}-v1` use identical
saved-state indices, 30 fps and 1x native time. Each decodes to 1,436 frames and
47.8667 s, within one frame of the 47.852 s recording. Separate endpoint images
contain the exact final sample rather than substituting a future video state.
The front display hides `bench_wall_geom` only. Native input XML is untouched.

Inspection covers decoded endpoints and three-second contact sheets from all
three views, not an independent continuous human rating. Weight transfer, separate
foot placement and torso/hip participation are visible, and the full rig remains
in frame. The motion is still deliberately slow and phase-separated, with long
pauses. Therefore `visual_naturalness_verified` remains false even though the
physical ascent succeeds.

Action-only quality measurements are retained, including unfavorable transients:

| Measurement | 2 ms | 1 ms |
| --- | --- | --- |
| Maximum per-hinge finite-difference acceleration RMS | 1.267 rad/s^2 | 1.094 rad/s^2 |
| Maximum per-hinge finite-difference jerk RMS | 951.03 rad/s^3 | 1583.64 rad/s^3 |
| Peak finite-difference jerk | 78,331 rad/s^3 | 151,749 rad/s^3 |
| Absolute mechanical joint work | 200.824 J | 200.771 J |
| Left/right endpoint hand-load maxima | 273.93 / 137.60 N | 273.79 / 137.57 N |

Contact impulses make these unfiltered native derivatives timestep-sensitive.
C2 authored reference paths do not certify smooth physical accelerations, low
jerk or human naturalness. Endpoint required-stance coverage is complete and
valid; the separate applied-foot QualityMeter aggregate covers about 50.4% of
action intervals and must not be presented as a complete applied-force series.
The authoritative native owner/audit evidence remains separate from that metric.
The historical incumbent uses another fixture/route, so its lower duration or
work and different jerk statistics are not a matched causal policy comparison.

## Backend And Follow-Up

The successful 2 ms job spends only 1.3813 s inside raw CPU `mj_step`, versus
570.69 s supervised worker wall time. Host planning/control/contact/audit work,
not raw physics integration, dominates this single-climber loop. An isolated
MuJoCo 3.14.0 / MuJoCo-Warp 3.14.0 / Warp 1.15.0 environment and GTX 1660
enumeration are available, but no GPU physics kernel or contact/grip parity
qualification was run. Shared Stage 6 dependencies remain untouched. GPU
migration is consequently not represented as either the solution or a speedup.

The next engineering targets are the longer-profile airborne leg-reference
failure, shorter phase pauses and a more expressive torso/pelvis motion policy.
They require fresh native evidence; current success must not be generalized to
unseen profiles, arbitrary routes, dynamic climbing or learned policies.

The 1 ms worker uses 1,002.50 s and 230,215,680 bytes sampled peak tree RSS.
The longer-profile negative uses 83.19 s and 188,248,064 bytes. Each offline view
uses under 11 s and 438 MB sampled tree RSS. All are serial, local jobs. There
are no remaining workers, no training, no paid compute, and no push or merge.
