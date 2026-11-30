# Progressive curriculum: frozen c205 baseline

**Decision:** Keep the user B seed-42 checkpoint as the reference for **compact left-hand near-touch attachment**. It improves sharply over initialization and zero-mean random actions on the identical reset, but shows no reliable wide-layout transfer. Do not promote it to approach, release-to-transfer, or climbing, or replace the legacy Track A default. This report covers historical evidence only; the active workflow and new results are maintained separately by main.

## What c205 qualified

The source pin is `c205cd4f834dd9d5263e9cee586f22aeb77305f5`. [Physical qualification](unified-contact-results.md) and [attachment readiness](unified-learning-readiness.md) separate three variants: A (`track-a-v1`, legacy body/contact control), B (`body-v1`, 27 motors with teammate-inspired body proportions and forearm twists, retaining legacy contact), and C (`directional-v1`, the B body with contact-local anchors and directional grip). The matched scripted transfer lost right-foot support at 2.734-2.738 s, before its scheduled 2.850 s release in all three variants; none reached an eligible target request. That does not isolate a body or cone effect. The separate historical Native `force_feedback_v3` Reach20 positive used its own fixture and closed-loop support redistribution, not this carrier.

- `near_touch_attachment_v1` starts with the selected hand already detached and near the destination, with the opposite hand and both feet supporting. Native IK/preload and a real Warp source-only admission tick prepare the reset. A motor-only control is shared for the first physics tick, not a forced grip. The acquire-and-stabilize positive and maintain-only no-capture negative pass before rollout; neither contributes learning samples.
- B's 154 observations and 10 active channels in a 26-wide action vector are not the legacy H8 ABI. Local hand offsets, rotation, twist posture, support bias, grip intent and impedance act through bounded motor control. No injected root/contact force or foot attachment. Grip intent requests release below -0.5 or acquire above +0.5, otherwise maintain; capture still requires geometric and trial-solve checks. C changes the contact law; the user B checkpoint does not test C's cone behavior.
- The applied, endpoint and post-release states must retain the other hand and both feet, with no forbidden loaded contact or old-source manifold and more than 0.2 mm old-source clearance. Success requires a real target attachment and 0.50 s of uninterrupted support and bounded motion. The foot-slip limit is 10 mm/s. At 2 ms physics, a decision lasts up to 0.10 s and an episode up to 1.60 s. Support/separation, forbidden contact and ROM/reference failures terminate; timeouts truncate; invalid input or solver state aborts operationally rather than becoming a training failure. `reached` means an eligible request, not a reach trajectory. `release_events` counts selected target-link releases **after** capture, not departure from the old source; the aggregate does not distinguish commanded from guard-triggered releases.

Earlier 12-world PPO pilots were smoke tests, not evidence of reliable learning. Frozen C update 3 scored compact mean **0/12**, Gaussian **1/36**, and `asymmetric_high_step` mean **0/12**, Gaussian **0/24**. High-step was excluded from c205 training pools, but was already used for physical qualification and seen in that C evaluation. The frozen B comparison below did not revisit it; it is not an untouched holdout and there is no final-B score on it. Wide was an allowed development layout, but neither B checkpoint below trained on it.

## User B training endpoint

Scratch `unified_attach_b_v1`, seed 42, compact left hand: 64 worlds x 16 decisions x 100 rollouts = **102,400 actor transitions** (4,494,883 physics intervals; 19,008 separate preparation/check intervals). No behavior cloning, warm start or in-job evaluation. The clean c205 run completed in 335.1 s (306 transitions/s worker-inclusive; 423/s across cycles 2-100). The optimizer accepted **399/400** proposals. The single rejection was finite at cycle 81 (proposal KL 0.02121 vs cap 0.02).

| Training cycle | Successes / episode endings | Mean reward / transition | PPO loss | Value loss | Latent entropy (nats) |
|---|---:|---:|---:|---:|---:|
| 1 | 37/645 | -0.3828 | 0.1123 | 0.3781 | 7.2610 |
| 50 | 122/242 | 0.0905 | 0.0858 | 0.2865 | 7.2665 |
| 80 | 128/128 | 0.1864 | -0.0713 | 0.0077 | 7.2644 |
| 100 | 94/97 | 0.1439 | -0.0287 | 0.0094 | 7.2733 |

Cycle 100 had 96 eligible/acquired, zero releases or trial rejections, one physical failure and two truncations; the last ten cycles had 959/994 successes. These are on-policy episode endings, not a frozen test. Episode lengths and batch composition changed. Across all 100 logged cycles latent entropy stayed in 7.252-7.287 nats, not an exploration-scale collapse. The signed objective is `policy_loss + 0.5 * value_loss - 0.005 * latent_entropy`; a negative loss is not itself a success criterion. Entropy is for the ten active **pre-tanh** Gaussian channels, not the executed actions.

## Frozen comparison, 2026-11-30

Each arm within a layout reused the same admitted reset, with no optimizer update or normalization adaptation; Gaussian arms used the same action RNG seed schedules. Mean is `tanh` of the latent mean, not the expected squashed action. Compact controls were the exact seed-42 scratch initialization and a zero-mean actor with the final checkpoint's noise scale (and saved normalizer). Final active latent standard deviations were 0.480-0.509 vs 0.500 at initialization (joint latent entropy 7.273 vs 7.258 nats, computed from the protocol). The earlier wide comparator was the seed-0, 12-world B checkpoint at rollout 4 (768 transitions, 16 accepted optimizer proposals), not an earlier snapshot of seed 42.

| Layout / arm | Mean success | Gaussian success | Gaussian successes by seed | Gaussian acquired / release events |
|---|---:|---:|---|---:|
| Compact / final B | **64/64** | **310/320 (96.9%)** | 62, 63, 63, 61, 61 | 317 / 1 |
| Compact / initial B | 0/64 | 13/320 (4.1%) | 3, 1, 5, 3, 1 | 49 / 36 |
| Compact / zero mean, final scale | not run | 16/320 (5.0%) | 2, 2, 6, 4, 2 | 46 / 30 |
| Wide / final B | **0/12** | **0/36** | 0, 0, 0 | 2 / 2 |
| Wide / earlier B | 0/12 | 2/36 | 1, 0, 1 | 7 / 5 |

Compact seeds were 1103-1107 (64 lanes each), wide 1103-1105 (12 lanes each). Every lane completed, with no operational abort or trial rejection. In final compact Gaussian, four failures tripped the support/separation guard and six exhausted the time limit after acquiring, without a release. Of the 36 final wide Gaussian episodes, 34 never acquired and two acquired then released; all 36 tripped the support/separation guard. Every frozen failure with that code exceeded 10 mm/s recorded peak foot slip; this is consistent with the slip guard, not a full causal or per-contact attribution.

CPU aggregation of the per-world Gaussian rows, median [5th, 95th percentile] (linear interpolation, all outcomes):

| Arm | Elapsed sim s | Episode return | Peak foot slip, mm/s |
|---|---:|---:|---:|
| Compact final | 1.002 [0.512, 1.303] | 1.538 [1.389, 1.669] | 2.63 [2.63, 2.65] |
| Compact initial | 0.080 [0.080, 0.512] | -0.756 [-0.756, -0.392] | 10.11 [10.00, 10.13] |
| Compact zero mean, final scale | 0.080 [0.080, 0.512] | -0.756 [-0.756, -0.221] | 10.11 [9.63, 10.13] |
| Wide final | 0.080 [0.080, 0.107] | -0.756 [-0.757, -0.724] | 10.07 [10.02, 10.13] |

The matched-scale control rules out the final Gaussian scale alone as an explanation for compact performance; it does not isolate the effect of normalization or any action channel. The 64 mean lanes repeat a nominal reset, not 64 independent starts. Gaussian seeds vary actions, not stances; neither pooled binomial precision nor the 0-vs-2 wide difference establishes a population rate or regression across training seeds. No claim on right hand, reset perturbations, new morphologies, or longer stages follows.

## Evidence and next decision

Artifacts are local, not tracked in Git. In `boulder_prototype-progressive-curriculum`, under **`outputs/frozen-c205-20261130/`**:

| Path under frozen root | Evidence |
|---|---|
| `compact_anchor-retry/{protocol.json,evaluation.json,model.xml}` | Completed compact arms and all per-world rows. `compact_anchor/` only contains XML; do not count it as an evaluation. |
| `wide/{protocol.json,evaluation.json,model.xml}` | Completed final/earlier wide arms. Protocols pin checkpoint state, model, ABI, seeds, admission and reset hashes. |
| `frozen.py`, `run.sh`, `compact.log`, `wide.log` | Historical evaluator, launcher and admission/outcome logs. These are provenance, not the current runbook. |
| `compact_anchor-retry/{final-success,final-failed,initial-failed}.png`, `wide/{final-failed,earlier-success}.png`, `earlier-wide-archived-success.png` | Inspected rear, oblique and side sheets. Saved arms/statuses also have `<arm>-<status>/{unified-trace.npz,model.xml}` for selected examples, not every world. |

The compact final mean trace shows one link at reset (model time 0.002 s), two by 0.102 s, still two at 0.998 s, and about 1.17 mm net root displacement. The compact failure examples and wide final mean failure keep one link through the 0.082 s endpoint. The earlier wide sampled positive shows two by 0.102 s and retains them at 0.512 s. Those small motions are consistent with near-touch; the images show recorded link state, not force or guard validity. The score comes from the per-interval guards and per-world outcomes.

User training evidence (`run.json`, `result.json`, `events.jsonl`, `latest.json`, `tb/`) is in the `boulder_prototype-body-integration` worktree at `outputs/unified-learning-b-v1-seed42/20261129T193116Z-d5be7fc51d5d/`. The final `checkpoint-0000000100/state.npz` SHA-256 is `34e95bfd733e1678addc619bd123cd77dee549d7231773e0e4d3df63242cfb75`. The earlier wide comparator is `/tmp/opencode/unified-learn-final-b12/20261129T095719Z-393846ef42dd/checkpoint-0000000004`; its state SHA-256 is `c033fd336fac17fff129f13e5818e602db834cda4f2e3fc56b080f1a64853804`. Both state digests and the frozen model XML digests were checked on CPU.

Use the frozen compact checkpoint, seed-matched scratch and noise-scale control as comparators, and wide as a development stress test. Treat a measured few-millimetre detached approach and, separately, measured unloading and support-preserving departure as new research. First qualify their physical positives and no-capture negatives without weakening guards, then compare frozen policies over multiple training seeds, reset perturbations and a genuinely unexposed layout. A new carrier or changed task contract is not an exact learner resume.

## Long B learning curves (CPU extraction)

The full 100-cycle curve is `outputs/frozen-c205-20261130/progressive-baseline-learning.tsv` (ignored by Git). From the progressive worktree, extract it with `jq`; the original run is input only:

```bash
run=../boulder_prototype-body-integration/outputs/unified-learning-b-v1-seed42/20261129T193116Z-d5be7fc51d5d
out=outputs/frozen-c205-20261130/progressive-baseline-learning.tsv
jq -r '
  def count($mean; $n): ($mean * $n | round);
  (["cycle", "decisions", "cumulative_decisions", "ended", "successes",
    "physical_failures", "truncations", "eligible", "acquired", "success_rate",
    "eligibility_rate", "release_events", "trial_rejections", "physics_intervals",
    "physics_ms_per_decision", "mean_reward", "ppo_loss", "policy_loss", "value_loss",
    "latent_entropy_nats", "proposal_kl", "optimizer_attempts", "optimizer_accepted",
    "optimizer_rejected", "ppo_decisions_per_wall_s"] | @tsv),
  (inputs | select(.event == "ppo_update")
   | .task_summary as $p | .optimizer_metrics as $o
   | $p.episode_resets as $n | $p.episode_metrics as $m
   | count($m.reached; $n) as $eligible
   | ($p.simulated_seconds / 0.002 | round) as $ticks
   | [.cycle, 1024, (.cycle * 1024), $n, $p.success_episodes, $p.failure_episodes,
      $p.truncated_episodes, $eligible, count($m.attached; $n), $p.success_rate,
      ($eligible / $n), count($m.release_events; $n), count($m.trial_rejections; $n),
      $ticks, ($ticks * 2 / 1024), .mean_reward, $o.loss, $o.policy_loss, $o.value_loss,
      $o.latent_entropy, $o.proposal_kl, $o.attempts, $o.accepted_count, $o.rejected_count,
      .throughput_summary.ppo_transitions_per_s] | @tsv)
' -n "$run/events.jsonl" > "$out"
```

`episode_resets` counts endings within the batch, including episodes started in earlier cycles. `reached` and `attached` are ever-eligible and ever-acquired flags averaged over those endings; multiply by that cycle's ending count and round before summing. Release and trial counts are likewise recovered from terminal means, but count events. Window rates divide summed counts by summed endings. Physics elapsed uses all training decisions, including live tails and shortened terminal decisions; it excludes preparation, and is not wall time. Rounded 2 ms intervals recovered from `simulated_seconds` sum to 4,494,883, matching `result.json`.

| Cycles | Ended | Successes (%) | Physical failures | Truncations | Eligible (%) | Physics ms / decision | Mean decisions / ended episode, bounds | Mean sim s / ended episode, bounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1-10 | 6,707 | 433 (6.5%) | 6,274 | 0 | 819 (12.2%) | 84.296 | 1.38-1.53 | 0.11-0.13 |
| 11-20 | 6,176 | 474 (7.7%) | 5,702 | 0 | 1,042 (16.9%) | 85.043 | 1.50-1.82 | 0.12-0.16 |
| 21-30 | 5,434 | 584 (10.7%) | 4,848 | 2 | 1,211 (22.3%) | 85.774 | 1.70-2.07 | 0.14-0.18 |
| 31-40 | 4,169 | 808 (19.4%) | 3,359 | 2 | 1,477 (35.4%) | 86.832 | 2.22-2.69 | 0.19-0.24 |
| 41-50 | 2,968 | 1,089 (36.7%) | 1,878 | 1 | 1,667 (56.2%) | 87.366 | 3.12-3.78 | 0.26-0.34 |
| 51-60 | 2,059 | 1,408 (68.4%) | 649 | 2 | 1,643 (79.8%) | 87.120 | 4.50-5.44 | 0.38-0.48 |
| 61-70 | 1,691 | 1,547 (91.5%) | 141 | 3 | 1,602 (94.7%) | 87.038 | 5.60-6.63 | 0.47-0.59 |
| 71-80 | 1,556 | 1,523 (97.9%) | 31 | 2 | 1,533 (98.5%) | 87.780 | 5.96-7.20 | 0.51-0.64 |
| 81-90 | 1,168 | 1,134 (97.1%) | 21 | 13 | 1,151 (98.5%) | 92.344 | 7.94-9.59 | 0.72-0.90 |
| 91-100 | 994 | 959 (96.5%) | 11 | 24 | 985 (99.1%) | 94.313 | 9.33-11.27 | 0.87-1.07 |
| All 100 | 32,922 | 9,959 (30.3%) | 22,914 | 49 | 13,130 (39.9%) | 87.791 | 3.08-3.12 | 0.27-0.28 |

For a window with `D = 1,024 * cycles` decisions and `E = S + F + T` endings (success, physical failure, timeout), the completed episodes account for `D + in_tail - out_tail` decisions. Done lanes reset immediately. At a boundary each of 64 lanes can carry at most 15 decisions or 1.50 simulated seconds, so each tail is at most 960 decisions or 96 simulated seconds; the incoming tail is zero at scratch. The count bounds are `max(D - 960, 6*S + F + 16*T) / E` and `min(D + in_cap, 16*E) / E`, with `in_cap = 0` at scratch and 960 otherwise. Apply the same accounting to summed physics time with the time tail caps, a minimum `0.502*S + 0.002*F + 1.60*T` seconds and a maximum `1.60*E` seconds before dividing by `E`. Success needs 251 physics intervals to span 0.50 s, hence at least six decisions; a timeout uses all 16. Bounds are rounded outward; they are not a length histogram or confidence interval. Fewer endings late in training do not mean fewer decisions were sampled. The last window has higher eligibility and longer episodes, but slightly lower success and more timeouts than cycles 71-80.

### Older pilots: first-decision endings

These are exact counts from the archived **frozen** per-world rows (`.[] | .rows[] | select(.done and .decisions == 1)` in each `evaluation.json`). Every counted row was a support/separation failure (code 1), not a success or timeout. The ranges are simulated elapsed times among those rows only.

| Archived checkpoint / layout | Mean first-decision endings | Gaussian first-decision endings | Gaussian counts by seed (1103 onward) | First-decision elapsed |
|---|---:|---:|---|---:|
| B update 4 / wide | 12/12 | 29/36 (80.6%) | 9, 10, 10 | 80-82 ms |
| C update 3 / compact | 12/12 | 30/36 (83.3%) | 10, 10, 10 | 78-80 ms |
| C update 3 / asymmetric high-step | 12/12 | 20/24 (83.3%) | 10, 10 | 86-88 ms |

Under `/tmp/opencode/`, the archives are `unified-learn-final-b12/evals/20261129T095839Z-bfa5497f7e3f/evaluation.json` (wide), `unified-learn-final-c12/evals/20261129T095545Z-849e5eab01b3/evaluation.json` (compact), and `unified-learn-final-c12/evals/20261129T095253Z-8befab37d9ce/evaluation.json` (high-step). These nominal starts and frozen policies are not the training batches. For the matched 12-world scratch B and C **training** pilots, each logged 576 decisions, 384 endings, 24 successes and zero truncations. If `K` endings took one decision, the completed episodes used at least `2*384 - K + 4*24` decisions: at least two for all other endings and at least six for successes. Thus at least 288/384 (75%) ended on decision one in each of those training pilots; their exact counts are not logged. The same argument gives no positive lower bound for A (230 endings, 15 successes). Neither the frozen fractions nor the training bounds provide a first-decision histogram for the 100-cycle seed-42 run.
