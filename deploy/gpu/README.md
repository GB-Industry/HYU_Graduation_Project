# Supervised GPU Training

`scripts/train_gpu_climbing.py` is an executable scratch-PPO pipeline for an
already allocated single-GPU machine, including Vast. It stays closed unless an
explicit new user-approved grant is supplied. No such grant is included here:
the existing local 45-minute smoke authorization does not authorize external or
substantial training. By default the container prints a proposal/source inventory
and does no training. There is no unsafe/direct flag, instance rental API,
credential discovery, provisioning, or automatic upload.

Approval is a trusted-local operator assertion, `approval: {"by": "user",
"approved": true}`, not cryptographic verification. The operator must obtain the
user's actual approval of the full document before supplying it. This program
does not mint approval files, infer approval from proposals, or require a signing
authority. Protect the grant and account from edits/deletion. Forging an approval
assertion is outside this trusted-local runner's threat model.

## External Execution

First inspect the proposal on the actual prepared host/container. Its `sources`,
`requirements_sha256`, `worktree`, and `python` fields describe that installation:

```bash
python -B scripts/train_gpu_climbing.py --proposal
```

Supply the approved grant outside the hashed source directories, for example as
a read-only `/run/approved-training.json` mount. Putting it under `configs` would
introduce a self-referential source hash and is not supported.

After separate explicit user approval, execute one supervised segment or inspect
the same persistent account. These paths are examples, not a supplied grant:

```bash
/opt/venv/bin/python -B /app/scripts/train_gpu_climbing.py \
  --authorization /run/approved-training.json --output /artifacts/approved-account
/opt/venv/bin/python -B /app/scripts/train_gpu_climbing.py \
  --authorization /run/approved-training.json --output /artifacts/approved-account --status
```

The approved JSON document must contain these fields:

| Fields | Contract |
| --- | --- |
| `schema`, `grant_id`, `approval` | Schema `boulder_gpu_external_training_v1`, a new nonempty grant ID, and explicit user approval as above. |
| `kind`, `provider`, `cloud_authorized`, `currency` | `paid_gpu` / `vast.ai` / true / `USD`, or a new `large_local` / `local` / false grant with all monetary fields zero. |
| `account`, `worktree`, `python` | One canonical absolute persistent account directory, this installation's absolute source root, and its exact Python executable path. Container defaults are `/app` and `/opt/venv/bin/python`. Old accounts/source directories cannot be used as training accounts. |
| `sources`, `requirements_sha256` | Complete source inventory printed by the proposal and the SHA256 of `requirements-gpu.lock`. Sources stay fixed for this grant, including across segments. |
| `allowed_gpu_models`, `selected_gpu_model` | Explicit model list and selected exact `nvidia-smi --query-gpu=name` name. Exactly one GPU must be exposed to the container. |
| `max_runtime_s`, `per_job_runtime_s`, `expires_at_utc` | Positive cumulative active runtime, per-segment cap between 6 seconds and the cumulative cap, and an aware ISO-8601 expiry. Runtime includes process startup through cleanup; five seconds are reserved for cleanup. |
| `hourly_price_usd`, `max_total_cost_usd`, `storage_cost_ceiling_usd` | Finite nonnegative ceilings. The selected hourly price times cumulative runtime / 3600 plus storage ceiling must not exceed the approved total. Paid grants need positive price and total. |
| `gpu_vram_bytes`, `gpu_capacity_reserve_bytes`, `aggregate_cpu_tree_rss_bytes` | Explicit positive byte caps. GPU reserve must be at least 1 GiB; cap plus reserve cannot exceed actual device capacity. RSS cannot exceed actual host capacity. |
| `job_config` | The full exact config described below; it is not inferred from CLI defaults. |
| `old_account_sha256` | Optional read-only hashes for any prior accounts deliberately mounted. There is no dependency on old absolute host paths in a container. |

`job_config` contains exactly `gpu_model`, `backend`, `profile`, `task`, `mode`,
`seed`, `nworld`, `decimation`, `updates`, `updates_per_job`, `horizon`, `epochs`,
`minibatches`, `checkpoint_every`, `learning_rate`, `max_kl`, and `collision_mode`. Use the exact
selected GPU model, backend `mjx-warp`, a known profile, task `stance`, `transfer`
or `route`, and CLI mode `scratch`. Counts must be positive integers (seed may be
zero); worlds are limited to the environment's 4096, decimation to 10, rollout
samples must divide into minibatches, and cumulative counters must fit int32.
The selected `collision_mode` is `analytic_box`: GPU BOX/BOX collision uses the
backend's analytic primitive path. Other collisions, geometry and force/contact
thresholds are unchanged; Native evaluation retains its original default options.
The default convex BOX/BOX path missed a brief supporting contact in the known
+5% morphology diagnostic. Tightening CCD tolerance did not fix it. Exact option
overrides and both successful and failed comparisons are preserved in the evidence.

`updates` is the cumulative authorized rollout-cycle target. `updates_per_job`
bounds one worker segment; `checkpoint_every` controls checkpoint/log periods
within it. Epochs/minibatches determine actual Adam calls, with a cumulative
ceiling of `updates * epochs * minibatches`, including rejected proposals and
known failed work. CLI flags such as `--task`, `--seed`, `--mode`, `--updates`,
`--updates-per-job`, `--horizon`, `--epochs`, `--minibatches`, `--nworld`,
`--decimation`, and `--checkpoint-every` are assertions of the approved values,
not overrides. `--runtime-cap-s` may only reduce the remaining admitted cap.
BC/residual are library-only until a grant-bound validated-data/baseline adapter
is supplied; the CLI rejects those modes rather than silently falling back.

Reinvoke the same command to continue the same target. The grant hash is pinned
in `ledger.sqlite3`; changing it cannot reopen that account. Only the latest
checkpoint sealed by that ledger may resume. Arbitrary checkpoint selection,
rollback, resetting the ledger, and changing output paths are not supported.
Keep the **whole account volume**, including ledger, requests, logs, receipts and
checkpoints, across container restarts. A nonempty directory without its ledger
is refused, not treated as a fresh budget. Completed runtime and optimizer exposure
remain spent. Unknown startup/cleanup or unreported optimizer exposure blocks
retries; source/hash changes and resource hard stops fail closed. Known optimizer
work without any sealed checkpoint is not silently restarted from scratch.

The supervisor reuses `gpu_budget`/`active_budget` atomic accounting, independent
watchdog, parent-death worker proof, device-wide VRAM/RSS checks and whole-group
cleanup. There is one learner and at most two application processes including a
serial compiler helper. Token-free watchdog/query helpers are excluded from that
count but included in RSS. Exact GPU identity and actual hardware capacity are
checked before readiness permits backend/environment initialization. Device-wide
VRAM/free checks include unrelated applications. An expiring guardian can still
open its ledger and clean up; it cannot approve fresh work.

Each segment writes finite `metrics.jsonl`, exclusive periodic
`checkpoint-NNNNNNNNNN` directories, a result/failure file and the supervisor's
artifact inventory. `complete` means the segment finished; only
`training_target_complete` means the full approved cycle target was reached.
Checkpoint cost totals are explicitly cumulative **active-runtime estimates at
the snapshot**, while the ledger records final start-through-cleanup charges.
They are not a provider invoice or a claim of successful climbing.

**Stopping owned jobs does not stop cloud rental or storage billing.** The
financial check bounds planned active compute at the approved rate, not idle,
startup, post-job, storage growth, taxes, or provider rate changes. The operator
and provider must independently enforce the actual total financial ceiling and
destroy/stop the instance and storage when required. This CLI never calls rental,
shutdown, billing, or upload APIs. Do not leave a rented instance running because
the supervised worker exited.

## Local Smoke Integration

Only the existing `gpu_budget.py` `train_smoke` worker may invoke local smoke. The
worker must prove its budget before importing GPU libraries or this learner.

```python
from boulder_v1.gpu_learning import smoke_update

state, metrics = smoke_update(env, state, updates=1, horizon=8, budget=budget)
```

`smoke_update` uses scratch PPO with exactly one epoch and one minibatch per
rollout. At most two rollout/update cycles, horizon 32, and 1024 worlds are
accepted. Every actual Adam proposal charges `optimizer_updates`, including a
proposal rejected by KL/finite checks. Rollout collection, inference, and critic
evaluation do not charge optimizer calls. Main must materialize metrics only at
an explicit reporting boundary; metrics are JAX arrays, not JSON scalars.

`train(env, state, *, updates, horizon, budget, learner=None, config=PPOConfig(),
baseline=None, demonstrations=None, bc_updates=0)` returns
`(env_state, learner_state, metrics)`. It is an executable library pipeline, not
an authorization bypass. The external CLI invokes it only inside its proven,
grant-bound worker. In this API, `updates` means rollout/update cycles; the Adam call
count is `updates * epochs * minibatches + bc_updates`.

The environment must expose `action_size=26`, `observation_size`, pure
`step(state, actions)` and `reset_done(state)` methods. State has batched `obs`,
`reward`, `done`, `success`, `failure` and `elapsed` arrays. `elapsed` is actual
simulated seconds for the just-completed decision, **not cumulative episode age**.
Observations used for bootstrapping are read before reset. `done` is the reset
mask; optional `terminated` distinguishes an intrinsic terminal from a time-limit
truncation. Without it every `done` is intrinsic. Physics, inference, contact,
reward and reset kernels execute on device inside the rollout scan. One necessary
scalar operational-abort check at the rollout boundary rejects contact/constraint
buffer overflow before any Adam proposal. It is not a physical-failure sample.

## Policy and Updates

The shared actor/critic trunk is two 128-unit tanh layers with plain parameter
dictionaries. Latent Gaussian means are bounded, initial standard deviation is
0.05, and actions are tanh-squashed. Log probabilities use stable pre-tanh
Jacobians. GAE uses `gamma ** (actual_duration / discount_dt)` and likewise
duration-scaled lambda; the default gamma is per 20 ms, not per arbitrary step.

Normalization is updated at each rollout admission from its initial observations
and frozen through collection and all update epochs. No normalization change is
applied after an update. The learner stores count/mean/M2 for inference/resume.
Minibatches use a fresh on-device permutation each epoch, clipped PPO/value
losses, gradient-norm clipping, and Adam. Every candidate is checked for finite
gradients, parameters, moments and loss, plus full-rollout mean analytic Gaussian
KL against the behavior policy. Rejected candidates commit neither parameters
nor moments. Attempted/accepted/rejected totals remain separate. The KL is a mean
over all rollout states, not a per-state maximum. The entropy bonus, if enabled,
is explicitly latent Gaussian entropy.
The default learning rate is `1e-5`. A real `3e-4` smoke produced excessive KL and
both proposals were rejected transactionally, rather than committed and merely
stopped afterward. The conservative-rate smoke accepted two finite proposals.

Modes are `scratch`, `bc_initialized`, and `residual`. Residual mode requires an
explicit constant action or pure `obs -> actions` baseline hook. The final action
is `clip(baseline + residual_scale * tanh(latent), -1, 1)`; the baseline may never
change attachments secretly. Residual likelihoods/KL refer to the sampled latent
policy, not an invented density for the many-to-one clipped final action. Bind
the baseline's identity and source hash in checkpoint contracts. BC is optional,
never inferred from a saved recording, and never silently replaced by scratch.

## Demonstrations

`load_demonstrations(manifest_path, expected_contracts=contracts)` accepts only a
`boulder_gpu_demonstrations_v1` JSON manifest with `accepted: true`,
`export_kind: validated_control_demonstrations`, exact `contracts`, hashed `data`
and `validation` entries (`file`, `sha256`), disjoint nonempty
`split.train_episode_ids` / `split.validation_episode_ids`, and separate
`collection_cost` (`native_intervals`, `active_seconds`, `usd`).

The data NPZ must contain only aligned float32 `observations`, float32 `actions`
in [-1, 1], and integer `episode_id`. A bare trajectory NPZ is rejected. The
hashed validation JSON must have schema
`boulder_gpu_demonstration_validation_v1`, acceptance, matching contracts and
`data_sha256`, and an `episodes` map keyed by episode ID. Every episode must
report `physical_success`, `action_alignment_verified`, and
`no_scripted_attachments` as true. This validates the export contract, not the
truth of forged trusted-local provenance; an independent exporter/validator is
still required and is not implemented here.

`bc_initialize` uses only training episodes, reports held-out action MSE and
optimizer attempts separately from collection cost, and applies the same
transactional finite/KL guard. BC collection itself is not authorized or performed
by this learner.

## Checkpoints

`save_checkpoint(new_directory, learner, config=config, contracts=contracts,
curriculum=stage_metadata, external_cost_totals=supervisor_totals)` exclusively
creates a new directory. `state.npz` holds parameters, all Adam state, RNG,
normalization and cumulative counters without pickle. The hash-bearing
`manifest.json` is published last as the atomic commit marker. Failed/incomplete
directories are retained as evidence and cannot be overwritten. Use a new name
for every checkpoint. Pin the manifest hash externally in the supervisor's
artifact inventory; the pair is not a signed authenticity mechanism.

Contracts require `model_abi` (nonempty explicit model identity), `observation`
and `action` dictionaries with `id` and `size`, `profile` (`baseline`, `longer`,
`shorter`), and a nonempty `environment` contract (task, backend, physics dt,
decision duration/decimation, reward/termination version). Action size is 26.
Residual checkpoints also require `baseline` identity. Include curriculum stage,
source/lock hashes and BC exporter identity in the supplied metadata/contracts.

`load_checkpoint(directory, expected_contracts=contracts)` returns
`(learner, config, manifest)` and checks the state hash, exact ABI/profile
contracts, JAX/Optax versions, array inventory/shapes/dtypes, and finite values.
`infer(learner, obs, config=restored_config)` performs deterministic inference;
adding `key=key` samples. Residual inference requires the bound `baseline` and
uses the restored residual scale. The lower-level `policy_action` also returns
latents, log probabilities, values, means and log standard deviations.

Dynamics/environment state is **not saved**. Resumption preserves the optimizer,
RNG, normalization, counters, curriculum metadata and supplied cost totals, but
requires fresh separately admitted episode resets. It is not bit-exact rollout
or physics resumption. Device reward, BC MSE, and an accepted optimizer proposal
are not native physical qualification or proof of improved climbing.

## Container Preparation

The Dockerfile uses CUDA 12.9.1 runtime on Ubuntu 24.04, Ubuntu Python 3.12, and
uv 0.11.26. Dependency installation uses the existing full hash lock with
`uv pip install --require-hashes --only-binary :all:`. It copies only `src`,
`configs`, `scripts`, and the GPU requirements; never `.git`, `.venv`, outputs,
or credentials. The root `.dockerignore` whitelists only the training build
context, so historical recordings, environments and credentials are not sent:

```bash
docker build -f deploy/gpu/Dockerfile -t boulder-gpu:prepare .
```

No build or container/GPU execution is claimed tested: the local Docker daemon
socket denies this user's access. Base images are pinned
version tags, not verified immutable digests; OS apt packages are not a snapshot
lock. Resolve/review image digests, drivers, compiler-helper requirements and
package provenance before any separately approved deployment. No runtime JIT
compiler toolchain beyond installed package contents is promised by this runtime
image. The default container command is proposal-only; pass the separately
approved grant explicitly to enable supervised training. No container build,
real external training run, or provider billing enforcement has been verified.

For an approved SSH-enabled Vast template, environment-only preparation is also
supported: use Python 3.12 and uv 0.11.26 to create an isolated environment and
`uv pip sync --python .venv/bin/python requirements-gpu.lock`. Verify NVIDIA
driver/CUDA availability before dispatch. This path does not depend on nested
Docker or assume that this application image starts a Vast SSH daemon.

## Artifact Pull

`scripts/sync_gpu_artifacts.py` is pull-only and defaults to an rsync dry-run.
It requires an explicit remote account path, verified known_hosts file, strict
host-key checking, and a new local destination outside protected account trees.
No credentials, source history, cache or arbitrary files are uploaded/downloaded.
Both endpoints need rsync and SSH access prepared by the approved operator.

```bash
python -B scripts/sync_gpu_artifacts.py --host researcher@approved-host \
  --source /artifacts/approved-account --destination outputs/vast-download-v1 \
  --known-hosts /absolute/verified_known_hosts
```

Add `--execute` only after inspecting the dry-run and stopping the remote account.
The script checks terminal ledger states and sealed file hashes after download,
retaining failed and uncertain evidence as well as checkpoints. A live account,
missing artifact, sealing error or changed file fails verification. A partial
download is retained, never silently certified. No network sync was run locally.
