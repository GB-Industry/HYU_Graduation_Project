# Supervised GPU Training

`scripts/train_gpu_climbing.py` is an executable scratch-PPO pipeline for an
already allocated single-GPU machine, including Vast. It stays closed unless an
explicit new user-approved grant is supplied. No such grant is included here:
the existing local 45-minute smoke authorization does not authorize external or
substantial training. By default the container prints the offline Vast pilot plan
and does no training. The training CLI's `--proposal` separately prints its actual
source inventory. There is no instance rental API, credential discovery, or upload.

Approval is a trusted-local operator assertion, `approval: {"by": "user",
"approved": true}`, not cryptographic verification. The operator must obtain the
user's actual approval of the full document before supplying it. This program
does not mint approval files, infer approval from proposals, or require a signing
authority. Protect the grant and account from edits/deletion. Forging an approval
assertion is outside this trusted-local runner's threat model.

## Vast Pilot Readiness

`scripts/vast_pilot.py` is a stdlib-only planner and future, explicitly approved
**decommissioning client**, not an instance provisioner or training launcher.
`configs/macro2_vast_pilot_plan_v1.json` is `proposal_only`, `approved: false`.
No paid grant, account, credential or timer is supplied or created by these files.
No live provider mutation, SSH transfer, image build, installation or remote GPU
integration has been tested. Tests use fake HTTP/processes and CPU-only snapshots.

```bash
python3 -B scripts/vast_pilot.py
python3 -B scripts/vast_pilot.py --plan
python3 -B scripts/vast_pilot.py --dry-run
python3 -B scripts/vast_pilot.py --preflight
# Optional live public GET only. No credentials, login, reservation or paid API.
python3 -B scripts/vast_pilot.py --refresh-quote
```

`--preflight` inspects source-side container defaults, the build-context whitelist
and lock hash only. It does not contact Docker, install packages, initialize a
backend, or claim that an image built successfully. Run it in the operator source
bundle, where the Dockerfile is present.

The selected public observation is **2026-11-05 03:33:57 UTC**, reverified at
03:41:16 UTC, offer **59028907**, machine **149635**, host **513248**: one RTX 3060
with **12,288 MB VRAM**, Xeon E5-2680 v4, 9.33 effective vCPU and 42,881 MB RAM.
It reported 169.67GB available SSD. An earlier observed offer 57597617 became
unavailable; it was not silently reused or rented.
The selected allocation is **30GB**, not the whole available disk. Training should
use at least this 12 GiB GPU class; the local 6 GiB/1024-world measurement does not
validate remote paid-training capacity. Actual provider allocation and the exact
backend-reported model must be checked independently by the training supervisor.

The proposal pins the exact unauthenticated listing URL and sanitized hardware,
storage and price fields. The GET implementation comes from the public console
client at `https://cloud.vast.ai/assets/index-DF6afzTx.js`. It uses
`https://console.vast.ai/api/v0/bundles/?q=...`. A refresh never substitutes another
offer ID silently. Re-review a new offer if the selected offer disappears.
Quotes must be refreshed within **15 minutes before user signoff**. Availability
and prices are not reserved by inspection. Public price refresh can explicitly
report missing control identity, but a lifecycle grant cannot validate without it.

### Costs And Unknowns

The observed GPU price was **$0.052/h**, plus **$0.0083333333/h** for 30GB
disk, total **$0.0603333333/h**. Storage was **$0.20/GB/month**, using 720 hours
for the API's monthly-to-hourly conversion. Download/upload were **$2.6666667/$4
per TB**, or **$0.0026041667/$0.00390625 per billed GB** (TB divided by 1024).
Download is traffic into the instance, including image/package/code downloads;
upload includes artifacts leaving it. Traffic is additional to the hourly total.

The conditional planning envelope is **2 billed GPU-hours pilot + 18 campaign +
2 setup/idle/cleanup = 22 hours**, 30GB disk, 20GB inbound, 5GB outbound, and no
planned stopped retention. At the historical rates, GPU plus active disk is
**$1.3273333**, traffic **$0.0716146**, subtotal **$1.3989479**. This is not an
all-in verified quote and not authorization for the 18-hour campaign.

Current local status is a confirmed CUDA allocator OOM at 512 worlds during
repeated evaluation. The 256-world learner run completed, but the memory
mitigations have only CPU verification. Do not rent or launch training until a
separately authorized GPU retest resolves that gate. The historical and v2 local
halts remain intact; this deployment package does not reopen either account.

The **$0.25/h planning ceiling includes GPU and allocated active disk**, never
just the GPU. Approval additionally bounds tax-adjusted hourly cost and the whole
schedule, including metered traffic, stopped-transition storage and fees, at
**$7 maximum**. The code funds up to 120 seconds of stop-to-destroy transition;
that is cleanup allowance, not permission for planned stopped storage.

Approval requires finite, explicitly verified `tax_rate`, all-in
`payment_fee_usd`, `additional_platform_fee_usd` and
`stopped_storage_usd_per_gb_hour`, plus their evidence. Unknown is **not zero**.
Even with zero planned retention, the stopped rate is required for the transition.
`finance()` computes `(active GPU+disk + transfer + stopped storage + platform
fees) * (1 + tax_rate) + all-in payment fees`. The archived quote does not verify
these four fields or minimum account funding. They remain approval blockers.

Billing references, retrieved 2026-11-05:

- https://docs.vast.ai/guides/reference/billing.md
- https://docs.vast.ai/guides/instances/pricing.md
- https://docs.vast.ai/guides/instances/storage/types.md
- https://vast.ai/terms (version date September 1, 2026; required sales tax added)

**A credit balance of zero is not a spend cap.** Storage can continue while
stopped or the balance is negative; saved cards may be charged. Provider invoices
can lag. Network/API outages or preserved unverified data can exceed the bounded
schedule estimate. Every lifecycle result therefore says `billing_closed: false`:
a stop/destroy acknowledgement is not a final invoice or a guaranteed $7 cap.
Persistent volumes are outside this client and must not be attached to this plan.

### Separate Lifecycle Grant

The training grant described below does not authorize provider mutations. A new
trusted-local, user-signed-off lifecycle JSON must contain these fields; this is
a schema description, **not an approved grant template**:

| Field | Required Binding |
| --- | --- |
| `schema`, `status`, `kind`, `provider`, `currency` | `boulder_vast_pilot_lifecycle_v1`, `approved`, `paid_gpu`, `vast.ai`, `USD`. |
| `grant_id`, `approval`, `actions` | New safe grant ID; actual user approval `by: user`, `approved: true`; exact actions `pull`, `stop`, `destroy`. No rental/start/training permission. |
| `plan_sha256`, `approved_at_utc`, `expires_at_utc` | Exact proposal bytes and timezone-aware times; quote fresh at signoff. Keep this operator bundle and grant immutable for the lease. |
| `quote` | Exact sanitized output of `--refresh-quote`, including offer, machine and host IDs, GPU/VRAM/CPU/RAM/disk, price components and URL/time provenance. |
| `limits`, `finance_verification` | Explicit limits no larger than the plan and all four verified tax/fee/stopped-rate values with evidence. `planned_stopped_s` must be zero; cleanup reserve at least 900s. |
| `instance` | Exact provider `id`, `machine_id`, `host_id`, `gpu_name`, `gpu_ram`, `num_gpus: 1`, `disk_space: 30`, `start_date` and label `boulder:GRANT_ID:32_lowercase_hex_characters`. Record these from the authenticated user's own instance, not an offer or guessed schema. |
| `schedule` | `retrieve_by_utc`, `stop_by_utc`, `destroy_by_utc`; retrieval starts at least 900s before stop, stop fits the 22-hour billed window, destruction is at most 120s later and before grant expiry. |
| `watchdog` | `independently_armed_by_operator: true`; exact `boulder-vast-stop-GRANT_ID.timer` and `boulder-vast-destroy-GRANT_ID.timer` on an independent operator machine. The assertion includes operator verification of timer contents and deadline bindings, not just an active unit name. |
| `artifact` | `source: /artifacts/ACCOUNT_NAME`, new canonical local `destination` below this operator installation's `outputs`, `remote_account_closed_by_operator: true`, `training_grant_sha256`, explicit `remote_python` (the approved Python 3.12.13 training interpreter), `ssh_host: USER@HOST`, `ssh_port`, `known_hosts`, `known_hosts_sha256`, and `identity_file`. |

The API's `gpu_name` class (`RTX 3060`) need not have the same spelling as the
driver's exact `nvidia-smi` model string in the separate training grant. Neither
check substitutes for the other. API inspection must return the documented
`{"instances": {...}}` envelope and the exact approved identity. Schema/rate/host
key discrepancies fail closed; there is no compatibility fallback to arbitrary
machine control. The label and start time add lease identity; they are not a
cryptographic ownership proof. Authentication restricts GET to the user's instance.

Only a future `--execute` reads an explicitly specified API credential file, after
grant validation. It must be canonical, caller-owned, regular, non-hardlinked and
mode 0600. There is no default key path, environment-key discovery, authentication
in URLs, redirect following, proxy credential inheritance, or raw provider/error
logging. SSH likewise uses an explicit mode-0600 identity, `-F /dev/null`, strict
host-key checking and the SHA-pinned known_hosts file. Verify host keys out of band;
`ssh-keyscan` alone is not verification.

```bash
# Future reviewed commands only. This repository supplies no approved JSON/key.
python3 -B scripts/vast_pilot.py --grant /run/approved-lifecycle.json \
  --instance-id "$APPROVED_INSTANCE_ID" --dry-run
python3 -B scripts/vast_pilot.py --grant /run/approved-lifecycle.json \
  --instance-id "$APPROVED_INSTANCE_ID" --execute --action finalize \
  --credential-file /run/vast-key
```

### Retrieval And Shutdown

1. Reserve cleanup time and finish the bounded training segment. Do not admit new
   work after closure. SSH must still be available; do not stop the provider first.
2. The client checks the remote ledger read-only: all jobs terminal, authority hash
   matches the approved training grant, no SQLite write sidecars, and no live owned
   process group/token. This runs with the explicitly approved remote Python,
   not an assumed system `python3`. It refuses snapshots exceeding 90% of the outbound byte
   allowance, leaving transfer overhead headroom; this is not an invoice meter.
3. Pull via `sync_gpu_artifacts.pull_command`, with the approved source path,
   new local output and strict SSH options. The existing 600-second pull timeout
   and filename allowlist remain. Verify the entire sealed account with
   `verify_snapshot`, its authority/output bindings, and matching remote ledger
   hashes before/after the pull. A sealed file outside the existing allowlist
   causes failure, not silent acceptance. Partial downloads are retained.
4. A small adjacent `SNAPSHOT.retrieval.json` binds the verified ledger to this
   grant and instance. Stop the exact owned instance and poll for actual
   stopped/exited plus intended stopped. Only then mark the receipt stopped and
   request destruction; confirm the authenticated GET reports the instance absent.
5. If retrieval fails, stop with bounded retries, **never destroy unverified
   data**, and report that storage billing may continue. Independent operator
   intervention is required; there is no automatic claim of financial closure.

The independent timer actions are `--execute --action stop` and
`--execute --action destroy`, with the same grant, ID and explicit key file.
Stop does not require working SSH and preserves data. Recovery destroy requires a
bound, unchanged retrieval receipt and already-stopped provider state; it refuses
a running instance or an arbitrary older snapshot. A stop timer can finish the
receipt's stop acknowledgement after a crash following a successful pull.
Expired grants permit only decommissioning this exact instance, never new
retrieval/training/spend. No instance start, restart or rental method is exposed.

There is **no documented renter-selected provider auto-destroy TTL**. Rental
expiry stops the instance; delayed deletion is not a two-hour budget keeper.
Provider API semantics are documented at:

- https://docs.vast.ai/api-reference/instances/show-instance.md
- https://docs.vast.ai/api-reference/instances/manage-instance.md (`PUT`, stopped)
- https://docs.vast.ai/api-reference/instances/destroy-instance.md (`DELETE`)
- https://docs.vast.ai/guides/reference/faq/instances.md (expiry and restart)

An operator may arm user-level timers on a separate always-on machine after
approval, for example the following **unexecuted** commands. Bind all variables
to the reviewed grant and use absolute paths to that immutable operator bundle:
use systemd calendar strings `YYYY-MM-DD HH:MM:SS UTC` for `STOP_UTC` and
`DESTROY_UTC`, matching the grant's ISO timestamps exactly.

```bash
systemd-run --user --unit="boulder-vast-stop-$GRANT_ID" --on-calendar="$STOP_UTC" \
  /usr/bin/python3 -B /operator/bundle/scripts/vast_pilot.py \
  --execute --action stop --grant /run/approved-lifecycle.json \
  --instance-id "$APPROVED_INSTANCE_ID" --credential-file /run/vast-key
systemd-run --user --unit="boulder-vast-destroy-$GRANT_ID" --on-calendar="$DESTROY_UTC" \
  /usr/bin/python3 -B /operator/bundle/scripts/vast_pilot.py \
  --execute --action destroy --grant /run/approved-lifecycle.json \
  --instance-id "$APPROVED_INSTANCE_ID" --credential-file /run/vast-key
```

The normal finalize CLI checks both timer units are active before reading the
API key. Active-unit checks do not prove their contents: the approved operator
attests correct scheduling and bindings. Ensure the user manager survives logout
and the operator host remains powered/networked. No timer is installed here and
no privilege or Docker socket bypass is attempted. If recovery refuses destroy,
the timer does not discard evidence merely to meet an estimated budget.

### Reviewed Source Bundle

Bundle only an explicitly reviewed, full immutable commit containing this
deployment revision. The current dirty working tree is not a deployable approved
revision. Do not replace the reviewed hash with `HEAD` or silently include edits.

```bash
python3 -B scripts/vast_pilot.py --bundle-commit "$APPROVED_COMMIT"
# Explicit local file creation only, no upload or provider action:
python3 -B scripts/vast_pilot.py --bundle-commit "$APPROVED_COMMIT" \
  --write-bundle /operator/new/source.tar
```

The helper uses `git ls-tree` and `git archive` at that exact commit, allows only
regular whitelisted source/config/test/deployment files, excludes authorization,
credential/secret/key/token names, outputs, environments and history, and writes
`source.tar.manifest.json` with the archive and every member's SHA256. It refuses
symlinks, missing deployment files, existing destinations and unexpected archive
members. Review committed code for embedded secrets; filename filtering is not a
secret scanner. There is no upload path. Build from the reviewed extracted bundle,
not an unreviewed worktree. Preserve the manifest independently.

Container source inventories can differ from the original worktree because
authorizations and non-source files are excluded. Generate the training proposal
inside the actual prepared installation and approve its complete inventory and
lock hash; do not reuse host paths/hashes blindly. The lifecycle grant separately
pins the final training grant hash for artifact verification.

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

The Dockerfile uses CUDA 12.9.1 runtime on Ubuntu 24.04, managed Python 3.12.13,
and uv 0.11.26. Dependency installation uses the existing full hash lock with
`uv pip install --require-hashes --only-binary :all:`. It copies only `src`,
`configs`, `scripts`, tests and the GPU requirements; never `.git`, `.venv`, outputs,
or credentials. `deploy/gpu/Dockerfile.dockerignore` is the Dockerfile-specific
whitelist, overriding the broader root ignore file for this build:

```bash
docker build -f deploy/gpu/Dockerfile -t boulder-gpu:prepare .
```

No build or container/GPU execution is claimed tested: the local Docker daemon
socket denies this user's access. Base images are pinned
version tags, not verified immutable digests; OS apt packages are not a snapshot
lock. Resolve/review image digests, drivers, compiler-helper requirements and
package provenance before any separately approved deployment. No runtime JIT
compiler toolchain beyond installed package contents is promised by this runtime
image. CPU/masked-CUDA defaults and the default `vast_pilot.py --plan` do not import
backends. Invoke `train_gpu_climbing.py` explicitly with its separately approved
grant to enable supervised training. No container build,
real external training run, or provider billing enforcement has been verified.

For an approved SSH-enabled Vast template, environment-only preparation is also
supported by `bash deploy/gpu/bootstrap_vast_ssh.sh` in a reviewed extracted source
bundle. It requires operator-provisioned uv 0.11.26, installs managed Python
3.12.13, creates a new `.venv`, and hash-syncs binary wheels before printing only
the training proposal. It never imports a backend or launches training. This
bootstrap performs downloads/installation only when explicitly invoked later on
an approved host; it was not run here. Source archives include this script.

For a Vast **interactive SSH** template, run the bootstrap explicitly after source
placement, or call it from `/root/onstart.sh` with an approved fixed working path
and a guard against rerunning installation. Do not assume Docker ENTRYPOINT runs:
Vast replaces it in SSH/Jupyter mode. Keep onstart proposal/environment-only, not
an automatic training/retry loop. Actual GPU/backend checks belong exclusively to
the main supervised worker after authorization. This path needs no nested Docker
and does not assume that the application image starts a Vast SSH daemon.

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
