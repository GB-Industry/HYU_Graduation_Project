# Frozen Gaussian Inference Protocol

Implementation and CPU/fake tests only. No reservation, job, training, physical
qualification, ledger write, authorization change or commit is part of this work.
Preregistered sampling seeds are **0, 1, 2**, without seed selection or dropping
failed rows. The environment/qualification seed stays **0**.

## Exact Requests

These are exact config transformations, not executable job-launch instructions.
`fresh_release_bank_job` must be the newly validated release bank with current
source hashes and fresh positive Native witnesses for every cold source. An old
bank ID is deliberately not substituted. `fresh_export_job` must be the succeeded
current-epoch Gaussian export with the identical sampling mode and sampling seed.

```python
import json
from pathlib import Path

root = Path("outputs/macro2-research-mode-v2")
base = json.loads((root / "e56a9b1d997b4e5da41d3e3f913a87df" / "request.json").read_text())["config"]

def evaluation_configs(fresh_release_bank_job):
    common = dict(base, bank_job=fresh_release_bank_job, seed=0,
        checkpoint_job="9b0307fc56c54b3aafb95a1c0d154d72",
        checkpoint="checkpoint-0000000032",
        prior_job="59b0d97f30a34ce2aaf64f5b6185ed48",
        prior_checkpoint="checkpoint-0000000016",
        operation="evaluate", mode="gpu_eval", updates=0, decisions=600,
        nworld=6, horizon_s=12.0, trace_job=None)
    mean = dict(common, policy_sampling="mean")
    mean.pop("policy_sampling_seed", None)
    gaussian = [dict(common, policy_sampling="frozen_gaussian",
        policy_sampling_seed=seed) for seed in (0, 1, 2)]
    return [mean, *gaussian]

def export_config(fresh_release_bank_job, sampling_seed):
    assert type(sampling_seed) is int and sampling_seed in (0, 1, 2)
    return dict(base, bank_job=fresh_release_bank_job, seed=0,
        operation="export", mode="pose_opt", native_control="closed_loop",
        prior_job=None, prior_checkpoint=None, trace_job=None,
        nworld=1, updates=0, decisions=0,
        policy_sampling="frozen_gaussian", policy_sampling_seed=sampling_seed)

def native_config(fresh_release_bank_job, fresh_export_job, sampling_seed, candidate):
    assert type(candidate) is int and candidate in (0, 1, 2)
    return dict(export_config(fresh_release_bank_job, sampling_seed),
        operation="native", mode="native_qual", trace_job=fresh_export_job,
        decisions=60, candidate=candidate)
```

The retained task is the exact `B_release_LH_event` from the original mean
evaluation: selected LEFT_HAND, target `left_reach_target`, required RIGHT_HAND,
LEFT_FOOT, RIGHT_FOOT, force ratio 0, stable window 0.5 s, no landing requirement.
The pre-release NN16 comparator is explicitly **inference-only**, not a claim that
it trained on release. Exact archived sources and same cold geometry/source
inventory are checked; current task qualification remains mandatory.

## Metadata And Limits

- Config modes: `mean` or `frozen_gaussian`. Gaussian requires an explicit integer
  sampling seed in `[0, 4294967295]`; booleans, floats, missing or negative seeds
  are rejected. Mean may omit its unused sampling seed. Absent fields stay absent
  in normalized legacy configs.
- No new training settings, physics/profile binding fields, learning, observation
  statistics adaptation, imitation, or positive-controller actions in either NN.
- GPU evaluation retains zero/positive arms, all failed NN/prior rows, matched
  initial-state hashes, declared sampling mode/seed, learned `log_std`, per-world
  actor counts, and initial/final JAX PRNG keys in catalog batch statuses. Separate
  candidate/prior stream state uses the same seed/common random numbers.
- The JAX stream splits once each 0.2 s actor decision, folds in the original
  world index, and draws only for live worlds. The learner's key, parameters,
  statistics and optimizer are not advanced. Physics/quota accounting remains
  the existing 0.02 s evaluator accounting.
- Gaussian packets use `contact_task_target_gaussian_policy_v1`, include the
  sealed float32 `log_std[26]` from `leaf_0008`, and declare bounded latent mean
  `2*tanh(raw/2)`, log-std clip `[-7, 0.5]`, tanh-squashed Gaussian sampling,
  10 active actions, and exactly zero inactive carrier channels.
- CPU export parity compares actual JAX and NumPy bounded latent means and clipped
  learned log standard deviations. It does not claim JAX/NumPy PRNG bit equality
  or physical conformance. Export performs zero physics, optimizer updates and
  sampled policy actions; Gaussian parity accounts for four NN parameter/action
  calls. Its fixed probe observations are not policy samples.
- Native uses an independent NumPy PCG64 float32 normal stream, current 636-wide
  observations, a 0.2 s decision clock, and zero preparation actor calls. Same
  seed and same observation sequence replay; GPU and Native trajectories are not
  expected to be bitwise equal.
- Native supports rest and hand prepare/unload/release. Transfer and moving feet
  remain rejected. Release clocks and required fields have CPU JAX reference and
  real-manager-state tests; the fake release episode is not physical evidence.
- Export resource quota remains all-zero. GPU evaluation with six worlds retains
  its 28,800 decision quota. Native keeps one episode, at most 30,000 intervals,
  a 1,800 s runtime cap, 60 decisions for the requested 12 s task, and the existing
  1,250-interval preparation. No new physics model is allocated by the adapter.
- Historical mean packets are readable only at their exact reviewed source epoch.
  They cannot supply current-epoch Native qualification; a new export is required.

## Unchanged Results

NN32 release training (9b0307fc56c54b3aafb95a1c0d154d72) reported 8,192 release
transitions, 236 stochastic success transitions and 81 failures. These are training
counts, not independent evaluation results. Its historical frozen mean evaluation
(e56a9b1d997b4e5da41d3e3f913a87df) remains **0/6 task success, 6/6 physically
valid**, with no grip threshold crossing below -0.5. Historical NN16 unload
mean results remain **6/6 GPU and 3/3 Native**. No Gaussian physical results or
current-epoch Native success have been produced by this implementation task.

Run the fenced tests without a supervisor or account:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s newtests -p test_contact_task_target_policy.py
```
