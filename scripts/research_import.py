"""V2-only, authorization-pinned numeric initializers. Never execute old sources.

The host owns authorization creation, normalization and resource/result sealing.
``rules['source_spec'][import_key]`` contains source_root (old job directory),
job, checkpoint, state, sources (509 prepare169 / 508 prior41 members), and files
(six relative pins).
Every file pin must also occur identically in rules['old_account_sha256'].
No historical Supervisor or ledger is opened, and no old success is inferred.
"""
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile

import numpy as np

from scripts import contact_task_policy as policy
from scripts import contact_task_worker as w
from scripts.stage1_campaign import checked, read_json

AUTH_ID = "macro2-research-mode-v2"
WORKER = "scripts.contact_task_worker"
SOURCES = {"prepare169": 509, "prior41": 508}
APPROVED = {
    "prepare169": ("a787402aff1a4a0e81b2b0ec18209e5b", "checkpoint-0000000169", "failed"),
    "prior41": ("aeae840d921a448481d27b7d406a8b03", "checkpoint-0000000041", "succeeded"),
}
# Reviewed owner-only changes: authority/nominal scope, PPO horizon and scientific
# admission. These epochs do not alter physics, controller math, observation, reward, learner or locks.
REVIEWED_OWNER_SOURCES = {"scripts/contact_task_worker.py": frozenset((
    "0e75812108e8a21b587655aceda91fe7daf56cca614830ad79eab2ca1cf61292",
    "d5077743b554ee88d783a3dc3c08fc40d99d32c11e0f69501d95df1ff091cd65"))}
# Reviewed against those exact archived epochs: only opt-in brake dispatch/ABI
# and brake-only metrics; legacy task_space arithmetic and observations unchanged.
# The new pure module has no archived counterpart. No other source gets an exception.
REVIEWED_BRAKE_SOURCES = {
    "scripts/contact_task_native.py": "93c4a43a4c57415a95976be39afb258d17c7dd8cbaafa8eb69a78b8f6fdebabe",
    "src/boulder_v1/gpu_contact_task_env.py": "c42d909d15a4edb86db863adab1bd93feae3d99528a83346494429dac6b4e2e9"}
REVIEWED_BRAKE_BRIDGES = {
    "scripts/contact_task_native.py": "8eef854b964ae0e6d2f823083bcedbfcdd2e4c855a6f59f6b71fb9b4ae07ee7c",
    "src/boulder_v1/gpu_contact_task_env.py": "2aa2d787dcdd4a32d9f153b1a12f049d7c64eff1e0021ee5cfc8bb5b6f716ce5",
    "src/boulder_v1/contact_task_brake.py": "0928daf3625092250aeb0b59462142218c78f1e2e654ca0939cf5b916b3f440a"}
BRAKE_COMPATIBILITY = "reviewed_v2_brake_extension_unchanged_legacy9_environment"
BRAKE_REASON = ("Research V2 scientific architecture authority: explicit new 10-action task_space_brake controller; "
    "reviewed bridge preserves the conditional legacy9 environment, learner, observation, task, old controller math "
    "and requirements exactly. Numeric initialization is not checkpoint resumption, producer promotion or physical qualification.")
BRAKE_CHECKPOINT = "checkpoint-0000000000"
ZERO = dict.fromkeys(("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates"), 0)


def _authority(supervisor):
    rules = getattr(supervisor, "rules", {})
    if (getattr(supervisor, "authorization_id", None) != AUTH_ID
            or getattr(supervisor, "worker_module", None) != WORKER
            or rules.get("schema") != "research_local_v2"
            or rules.get("authorization_id") != AUTH_ID or rules.get("worker_module") != WORKER
            or rules.get("approval", {}).get("approved") is not True):
        raise ValueError("Checkpoint import requires actual approved Research V2 identity")


def _relative(name):
    return (isinstance(name, str) and bool(name) and "\\" not in name and "\0" not in name
        and not PurePosixPath(name).is_absolute() and str(PurePosixPath(name)) == name
        and not any(part in ("", ".", "..") for part in name.split("/")))


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _source_spec(supervisor, key):
    _authority(supervisor)
    if not isinstance(key, str) or key not in APPROVED:
        raise ValueError("Require approved import_key prepare169 or prior41")
    spec = deepcopy(supervisor.rules.get("source_spec", {}).get(key))
    if (not isinstance(spec, dict) or set(spec) != {"source_root", "job", "checkpoint", "state", "sources", "files"}
            or not isinstance(spec["source_root"], str)):
        raise ValueError("Missing bounded authorization source_spec")
    identity, name, state = APPROVED[key]
    root = Path(spec["source_root"])
    required = {"supervisor.json", "request.json", "source.zip", "sourcezip.json", name + "/manifest.json", name + "/state.npz"}
    pins, sources = spec["files"], spec["sources"]
    if ((spec["job"], spec["checkpoint"], spec["state"]) != (identity, name, state)
            or not root.is_absolute() or root != root.resolve() or root.name != identity
            or root.is_relative_to(Path(supervisor.directory)) or Path(supervisor.directory).is_relative_to(root)
            or not isinstance(pins, dict) or set(pins) != required or not all(_hash(v) for v in pins.values())
            or not isinstance(sources, dict) or len(sources) != SOURCES[key]
            or not all(_relative(n) and _hash(v) for n, v in sources.items())
            or any(supervisor.rules.get("old_account_sha256", {}).get(str(root / n)) != v for n, v in pins.items())):
        raise ValueError("Source specification differs from approved identity/inventory/old-account pins")
    current = w._physical_sources()
    if any(sources.get(n) != sha and sources.get(n) not in REVIEWED_OWNER_SOURCES.get(n, ())
            and not (n in REVIEWED_BRAKE_BRIDGES and sha == REVIEWED_BRAKE_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n)) for n, sha in current.items()):
        raise ValueError("Archived nonowner physical/NN source mismatch or unreviewed owner source")
    return spec


def _pinned(path, sha):
    before = checked(path)
    if before.st_size > 128 * 1024**2 or w._sha(path) != sha:
        raise ValueError("Import source hash/size mismatch: " + str(path))
    after = checked(path)
    fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, n) != getattr(after, n) for n in fields):
        raise ValueError("Import file identity changed during verification")


def _archive(path, sources, budget):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) != len(sources) or len({m.filename for m in members}) != len(sources)
                or {m.filename for m in members} != set(sources)
                or sum(m.file_size for m in members) > 128 * 1024**2):
            raise ValueError("Require exact authorized archived source inventory")
        for member in members:
            budget.check()
            kind = stat.S_IFMT(member.external_attr >> 16)
            if (not _relative(member.filename) or member.is_dir() or member.flag_bits & 1
                    or kind not in (0, stat.S_IFREG) or member.file_size > 16 * 1024**2):
                raise ValueError("Unsafe archived source member")
            digest = hashlib.sha256()
            with archive.open(member) as stream:
                while block := stream.read(1024 * 1024):
                    budget.check()
                    digest.update(block)
            if digest.hexdigest() != sources[member.filename]:
                raise ValueError("Archived source member hash mismatch")


def _numeric(path, pins, *, original=None):
    for name in ("manifest.json", "state.npz"):
        _pinned(path / name, pins[name])
    manifest = read_json(path / "manifest.json")
    if original is None:
        policy._contract(manifest)
    else:
        legacy = deepcopy(manifest)
        legacy.update(contracts=original["contracts"], config=w._ppo_profile(9))
        policy._contract(legacy)
        if (manifest.get("config") != w._ppo_profile(10)
                or manifest.get("contracts") != _brake().initializer_contract(original["contracts"])):
            raise ValueError("Require exact new brake10 contracts, not a shape-only legacy9 promotion")
    inventory = policy.numeric_inventory()
    history = manifest.get("curriculum", {})
    if (manifest.get("arrays") != inventory or manifest.get("state_sha256") != pins["state.npz"]
            or not isinstance(history.get("jobs"), list) or not isinstance(history.get("qualification_history"), list)
            or not isinstance(history.get("trained_geometry_ids"), list)
            or not all(isinstance(v, str) for v in history["trained_geometry_ids"])):
        raise ValueError("Require full 41-leaf inventory and original curriculum/exposure data")
    with zipfile.ZipFile(path / "state.npz") as archive:
        members = archive.infolist()
        if len(members) != 41 or {m.filename for m in members} != {n + ".npy" for n in inventory}:
            raise ValueError("Invalid numeric archive inventory")
        for member in members:
            entry = inventory[member.filename[:-4]]
            size = int(np.prod(entry["shape"])) * np.dtype(entry["dtype"]).itemsize
            if member.file_size > size + 512 or member.flag_bits & 1:
                raise ValueError("Oversized/encrypted numeric leaf")
    w._numeric_state(path / "state.npz", manifest)
    with np.load(path / "state.npz", allow_pickle=False) as arrays:
        if (float(arrays["leaf_0029"]) < 0 or np.any(arrays["leaf_0031"] < 0) or float(arrays["leaf_0037"]) < 0
                or any(int(arrays[f"leaf_{i:04d}"]) < 0 for i in (9, 32, 33, 34, 35, 36))):
            raise ValueError("Invalid observation statistics or learner counters")
    for name in ("manifest.json", "state.npz"):
        _pinned(path / name, pins[name])
    return manifest


def _provenance(job, key, spec):
    result = dict(schema="research_checkpoint_import_v2", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], import_job=job["id"], import_key=key,
        source_spec=spec, original_bytes_unchanged=True, old_producer_state=spec["state"],
        old_producer_promoted=False, inherited_qualification=False, historical_refund=False,
        initializer_only=True, fresh_physical_admission_required=True)
    bridges = {n: sha for n, sha in REVIEWED_BRAKE_BRIDGES.items() if job.get("sources", {}).get(n) == sha
        and spec["sources"].get(n) != sha}
    if bridges:
        result.update(source_compatibility=BRAKE_COMPATIBILITY, compatibility_reason=BRAKE_REASON,
            reviewed_bridge_sources=bridges)
    return result


def _receipt(key, name, provenance_sha256):
    return dict(complete=True, status="CHECKPOINT_IMPORTED", import_key=key, checkpoint=name,
        final_checkpoint=name, provenance_sha256=provenance_sha256, initializer_only=True,
        training_gate=False, physical_policy_qualification=False, stats_adaptation=False,
        optimizer_updates=0, physics_steps=0, actor_calls=0, BC_attempts=0, actual_resources=deepcopy(ZERO))


def import_checkpoint(c, budget, output, supervisor):
    """Copy only authorized original bytes; host adds/seals the zero-resource result."""
    _authority(supervisor)
    w._request_guard(c)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("id") != job["id"]
            or live.get("state") != "running" or live.get("output") != str(output)
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory) / job["id"]
            or c.get("operation") != "import_checkpoint" or c.get("mode") != "pose_opt"
            or type(c.get("updates")) is not int or c["updates"] != 0
            or type(c.get("decisions")) is not int or c["decisions"] != 0
            or any(k in c for k in ("source_spec", "source_root", "sources", "files"))
            or job.get("quota") != ZERO or budget.actual != ZERO
            or not _hash(job.get("authorization_sha256"))
            or job["authorization_sha256"] != getattr(supervisor, "_authorization_sha256", None)
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT import job/config/output")
    checked(output, directory=True)
    supervisor.integrity(job)
    key = c.get("import_key")
    spec = _source_spec(supervisor, key)
    root, name = Path(spec["source_root"]), spec["checkpoint"]
    checked(root, directory=True)
    for artifact, sha in spec["files"].items():
        budget.check()
        _pinned(root / artifact, sha)
    request, terminal, bundle = (read_json(root / n) for n in ("request.json", "supervisor.json", "sourcezip.json"))
    fingerprint = hashlib.sha256(json.dumps(dict(config=request.get("config"), sources=spec["sources"]), sort_keys=True).encode()).hexdigest()
    keys = ("id", "output", "config", "sources", "fingerprint", "authorization_sha256")
    if (any(request.get(k) != terminal.get(k) for k in keys) or request.get("id") != spec["job"]
            or request.get("output") != str(root) or request.get("sources") != spec["sources"]
            or request.get("fingerprint") != fingerprint or terminal.get("state") != spec["state"]
            or request.get("config", {}).get("mode") != "gpu_train" or request["config"].get("operation") != "train"
            or key == "prepare169" and terminal.get("details", {}).get("failure_category") != "hard_stop"
            or bundle != dict(schema="long_stage2_sourcezip_v1", sha256=spec["files"]["source.zip"], sources=spec["sources"])
            or any(terminal.get("details", {}).get("files", {}).get(n) != sha for n, sha in spec["files"].items()
                if n != "supervisor.json")):
        raise ValueError("Original terminal/request/archive/checkpoint seals differ from authorization")
    _archive(root / "source.zip", spec["sources"], budget)
    pins = {n: spec["files"][name + "/" + n] for n in ("manifest.json", "state.npz")}
    manifest = _numeric(root / name, pins)
    destination = output / name
    destination.mkdir(mode=0o700)
    for artifact, sha in pins.items():
        with (root / name / artifact).open("rb") as source, (destination / artifact).open("xb") as target:
            while block := source.read(1024 * 1024):
                budget.check()
                target.write(block)
        _pinned(destination / artifact, sha)
    if _numeric(destination, pins) != manifest:
        raise ValueError("Copied checkpoint metadata changed")
    for artifact, sha in spec["files"].items():
        _pinned(root / artifact, sha)
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Numeric import consumed forbidden execution resources")
    w._write(output / "provenance.json", _provenance(job, key, spec))
    receipt = _receipt(key, name, w._sha(output / "provenance.json"))
    w._write(output / "import.json", receipt)
    return receipt


def imported_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Resolve only a new sealed import producer, never the failed old producer."""
    _authority(supervisor)
    job = supervisor.get(c.get("checkpoint_job"))
    key = job.get("config", {}).get("import_key")
    spec = _source_spec(supervisor, key)
    name = spec["checkpoint"]
    if (job.get("config", {}).get("operation") != "import_checkpoint" or job["config"].get("mode") != "pose_opt"
            or job["config"].get("updates") != 0 or job["config"].get("decisions") != 0
            or not _hash(job.get("authorization_sha256"))
            or job.get("authorization_sha256") != getattr(supervisor, "_authorization_sha256", None)
            or job.get("details", {}).get("failure_category") == "hard_stop"
            or c.get("checkpoint") != name or c.get("controller") != "task_space"
            or purpose not in ("evaluate", "train", "export", "runtime_probe")):
        raise ValueError("Require explicit new V2 imported checkpoint producer/name/purpose")
    job = w._producer(supervisor, job["id"], ("pose_opt",),
        ("provenance.json", "import.json", name + "/manifest.json", name + "/state.npz"))
    directory = Path(job["output"])
    provenance = read_json(directory / "provenance.json")
    receipt = _receipt(key, name, w._sha(directory / "provenance.json"))
    result = read_json(directory / "result.json")
    if (provenance != _provenance(job, key, spec) or read_json(directory / "import.json") != receipt
            or any(result.get(k) != v for k, v in receipt.items()) or job.get("quota") != ZERO):
        raise ValueError("New import provenance/zero-resource receipt mismatch")
    path = directory / name
    manifest = _numeric(path, {n: spec["files"][name + "/" + n] for n in ("manifest.json", "state.npz")})
    if contract is not None and manifest["contracts"] != contract:
        raise ValueError("Imported checkpoint requires exact current NN/physical/backend contracts")
    if purpose == "runtime_probe" and (c.get("updates") != 1 or c.get("horizon") != 64 or not 1 <= c.get("nworld", 0) <= 8):
        raise ValueError("Imported runtime probe is bounded to one H64 cycle and <=8 worlds")
    if purpose == "train":
        if key != "prepare169":
            raise ValueError("prior41 is a frozen comparator, not a continuation source")
        evaluated = False
        for candidate in w._own_jobs(supervisor):
            ec = candidate["config"]
            if (candidate["state"] != "succeeded" or ec.get("operation") != "evaluate"
                    or ec.get("checkpoint_job") != job["id"] or ec.get("checkpoint") != name
                    or ec.get("phase") == "research_nominal"):
                continue
            sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json",))
            report = read_json(Path(sealed["output"]) / "evaluation.json")
            evaluated |= (report.get("schema") == "contact_task_evaluation_v1" and report.get("complete") is True
                and report.get("catalog_complete") is True and "research_scope" not in report
                and report.get("stats_adaptation") is False and report.get("optimizer_updates") == 0
                and report.get("contracts") == manifest["contracts"] and report.get("frozen_checkpoint") ==
                    dict(job=job["id"], artifact=name, sha256=manifest["state_sha256"]))
        if not evaluated:
            raise ValueError("Continuation requires complete independent new-account frozen prepare169 evaluation first")
    return path, manifest


def _brake():
    # The private pure package never executes boulder_v1.__init__ or an engine.
    return importlib.import_module(w._pure().task.__package__ + ".contact_task_brake")


def _cpu_learning():
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise ValueError("Brake initialization requires explicit CPU-only JAX selection before backend discovery")
    import jax
    if any(device.platform != "cpu" for device in jax.devices()):
        raise ValueError("Brake initialization requires CPU-only JAX selected by the V2 launcher")
    return jax, importlib.import_module(w._pure().task.__package__ + ".gpu_learning")


def _brake_config(c, supervisor):
    if (c.get("operation") != "initialize_brake" or c.get("controller") != "task_space_brake"
            or c.get("mode") != "pose_opt" or c != supervisor.validate_config(c)):
        raise ValueError("Require normalized numeric-only V2 initialize_brake config")


def _frozen_evaluation(c, supervisor, original, identity=None):
    """Authenticate current-account frozen evaluation, never historical qualification."""
    for candidate in w._own_jobs(supervisor):
        ec = candidate["config"]
        if (identity is not None and candidate["id"] != identity or candidate["state"] != "succeeded"
                or candidate.get("authorization_sha256") != supervisor._authorization_sha256
                or candidate.get("details", {}).get("failure_category") == "hard_stop"
                or ec.get("operation") != "evaluate" or ec.get("controller") != "task_space"
                or ec.get("checkpoint_job") != c["checkpoint_job"] or ec.get("checkpoint") != c["checkpoint"]
                or ec.get("phase") == "research_nominal"):
            continue
        sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json",))
        report = read_json(Path(sealed["output"]) / "evaluation.json")
        if (report.get("schema") == "contact_task_evaluation_v1" and report.get("complete") is True
                and report.get("catalog_complete") is True and "research_scope" not in report
                and report.get("stats_adaptation") is False and report.get("optimizer_updates") == 0
                and report.get("contracts") == original["contracts"] and report.get("frozen_checkpoint") ==
                    dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=original["state_sha256"])):
            return dict(job=sealed["id"], artifact="evaluation.json",
                sha256=sealed["details"]["files"]["evaluation.json"], authorization_sha256=sealed["authorization_sha256"])
    raise ValueError("Brake initialization requires complete authenticated current-account frozen prepare169 evaluation first")


def _brake_provenance(job, c, path, original, evaluation):
    return dict(schema="research_brake_initializer_v2", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], initializer_job=job["id"],
        import_job=c["checkpoint_job"], import_key="prepare169", checkpoint=c["checkpoint"],
        original_manifest_sha256=w._sha(path / "manifest.json"), original_state_sha256=original["state_sha256"],
        import_provenance_sha256=w._sha(path.parent / "provenance.json"), frozen_evaluation=evaluation,
        source_compatibility=BRAKE_COMPATIBILITY, compatibility_reason=BRAKE_REASON,
        reviewed_archived_sources=REVIEWED_BRAKE_SOURCES, reviewed_bridge_sources=REVIEWED_BRAKE_BRIDGES,
        transformation=dict(from_active_actions=9, to_active_actions=10, carrier_size=26, observation_size=636,
            copied="hidden_layers_critic_actor_channels_0_to_8_log_std_0_to_8_observation_stats_exact",
            reset_channel=9, actor_column=0., actor_bias=0., log_std=math.log(.5),
            inactive_channels="original_parameters_retained_effective_exact_zero_mask",
            optimizer="fresh_init_on_new_parameters", rng="fresh_init_learner", seed=c["seed"], counters="fresh_zero"),
        original_bytes_unchanged=True, old_producer_promoted=False, inherited_qualification=False,
        checkpoint_resume=False, initializer_only=True, fresh_physical_admission_required=True,
        teacher_targets=False, external_learning=False, physical_policy_qualification=False)


def _brake_history(original, provenance, digest):
    return dict(stage=policy.FAMILY, teacher_free=True, jobs=[], qualification_history=[],
        trained_geometry_ids=deepcopy(original["curriculum"]["trained_geometry_ids"]),
        data_initializer=dict(kind="explicit_9_to_10_brake_initialization", import_job=provenance["import_job"],
            original_manifest_sha256=provenance["original_manifest_sha256"],
            original_state_sha256=provenance["original_state_sha256"], provenance_sha256=digest,
            transformation=provenance["transformation"], historical_exposure_only=True, inherited_qualification=False))


def _brake_receipt(provenance_sha256, manifest):
    return dict(complete=True, status="BRAKE_INITIALIZED", checkpoint=BRAKE_CHECKPOINT,
        final_checkpoint=BRAKE_CHECKPOINT, provenance_sha256=provenance_sha256,
        contracts=manifest["contracts"], initializer_only=True, checkpoint_resume=False,
        training_gate=False, physical_policy_qualification=False, stats_adaptation=False,
        optimizer_updates=0, physics_steps=0, actor_calls=0, BC_attempts=0,
        learner_counters=dict.fromkeys(("step", "accepted", "rejected", "rollouts", "environment_transitions",
            "simulated_seconds", "bc_attempts", "bc_accepted", "bc_samples"), 0), actual_resources=deepcopy(ZERO))


def _brake_numeric(path, pins, source, original):
    manifest = _numeric(path, pins, original=original)
    # Validate the semantic transformation as well as the full unchanged 41-leaf ABI.
    with np.load(source / "state.npz", allow_pickle=False) as old, np.load(path / "state.npz", allow_pickle=False) as new:
        for i in (*range(9), 29, 30, 31):
            name = f"leaf_{i:04d}"
            expected = old[name].copy()
            if i == 0:
                expected[9] = 0.
            elif i == 1:
                expected[:, 9] = 0.
            elif i == 8:
                expected[9] = np.float32(math.log(.5))
            if not np.array_equal(new[name], expected):
                raise ValueError("Brake initialization did not preserve original parameters/statistics exactly")
        if any(np.any(new[f"leaf_{i:04d}"] != 0) for i in (*range(9, 28), *range(32, 41))):
            raise ValueError("Brake initializer optimizer/counters/BC must be entirely fresh zero")
    return manifest


def initialize_brake(c, budget, output, supervisor):
    """CPU numeric initialization only; no actor calls, learning or physical admission."""
    _authority(supervisor)
    _brake_config(c, supervisor)
    w._request_guard(c)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("id") != job["id"]
            or live.get("state") != "running" or live.get("output") != str(output)
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory) / job["id"]
            or job.get("quota") != ZERO or budget.actual != ZERO
            or not _hash(job.get("authorization_sha256"))
            or job["authorization_sha256"] != supervisor._authorization_sha256
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT brake initializer job/config/output")
    checked(output, directory=True)
    supervisor.integrity(job)
    source_c = c | dict(controller="task_space")
    source, original = imported_checkpoint(source_c, supervisor)
    if supervisor.get(c["checkpoint_job"])["config"].get("import_key") != "prepare169":
        raise ValueError("Brake initialization requires imported prepare169, never prior41")
    evaluation = _frozen_evaluation(source_c, supervisor, original)
    jax, g = _cpu_learning()
    with jax.default_device(jax.devices("cpu")[0]):
        budget.check()
        old, old_cfg, restored = g.load_checkpoint(source, expected_contracts=original["contracts"])
        if (restored != original or vars(old_cfg) != w._ppo_profile(9)
                or any(int(getattr(old, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Original CPU restore/config/zero-BC differs from authenticated full learner")
        cfg = g.PPOConfig(**w._ppo_profile(10))
        fresh = g.init_learner(636, seed=c["seed"], config=cfg)
        params = dict(hidden=old.params["hidden"], critic=old.params["critic"],
            actor=dict(w=old.params["actor"]["w"].at[:, 9].set(0.), b=old.params["actor"]["b"].at[9].set(0.)),
            log_std=old.params["log_std"].at[9].set(math.log(.5)))
        learner = fresh._replace(params=params, stats=old.stats, opt_state=g.optimizer(cfg).init(params))
        jax.block_until_ready(learner)
        budget.check()
        if imported_checkpoint(source_c, supervisor) != (source, original):
            raise ValueError("Imported source changed during brake initialization")
        if _frozen_evaluation(source_c, supervisor, original, evaluation["job"]) != evaluation:
            raise ValueError("Frozen evaluation changed during brake initialization")
        supervisor.integrity(job)
        if budget.actual != ZERO:
            raise ValueError("Numeric brake initialization consumed forbidden execution resources")
        provenance = _brake_provenance(job, c, source, original, evaluation)
        w._write(output / "provenance.json", provenance)
        digest = w._sha(output / "provenance.json")
        manifest = g.save_checkpoint(output / BRAKE_CHECKPOINT, learner, config=cfg,
            contracts=_brake().initializer_contract(original["contracts"]), curriculum=_brake_history(original, provenance, digest))
    path = output / BRAKE_CHECKPOINT
    pins = {n: w._sha(path / n) for n in ("manifest.json", "state.npz")}
    if _brake_numeric(path, pins, source, original) != manifest:
        raise ValueError("Saved brake initializer differs from CPU numeric learner")
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Numeric brake initialization consumed forbidden execution resources")
    receipt = _brake_receipt(digest, manifest)
    w._write(output / "initializer.json", receipt)
    return receipt


def initialized_brake_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Resolve only a sealed fresh initializer. Native/GPU training gates stay with the caller."""
    _authority(supervisor)
    if (c.get("controller") != "task_space_brake" or c.get("checkpoint") != BRAKE_CHECKPOINT
            or purpose not in ("evaluate", "train")):
        raise ValueError("Require explicit brake10 initializer checkpoint/name/evaluate-or-train purpose")
    job = w._producer(supervisor, c.get("checkpoint_job"), ("pose_opt",),
        ("provenance.json", "initializer.json", BRAKE_CHECKPOINT + "/manifest.json", BRAKE_CHECKPOINT + "/state.npz"))
    _brake_config(job["config"], supervisor)
    if (job.get("authorization_sha256") != supervisor._authorization_sha256 or job.get("quota") != ZERO
            or job.get("details", {}).get("failure_category") == "hard_stop"):
        raise ValueError("Require actual current V2 initializer producer, never old/hard-stopped promotion")
    directory = Path(job["output"])
    provenance = read_json(directory / "provenance.json")
    source_c = job["config"] | dict(controller="task_space")
    source, original = imported_checkpoint(source_c, supervisor)
    evaluation = _frozen_evaluation(source_c, supervisor, original, provenance.get("frozen_evaluation", {}).get("job"))
    if provenance != _brake_provenance(job, job["config"], source, original, evaluation):
        raise ValueError("Brake initializer provenance mismatch")
    path = directory / BRAKE_CHECKPOINT
    pins = {n: job["details"]["files"][BRAKE_CHECKPOINT + "/" + n] for n in ("manifest.json", "state.npz")}
    manifest = _brake_numeric(path, pins, source, original)
    digest = w._sha(directory / "provenance.json")
    receipt = _brake_receipt(digest, manifest)
    result = read_json(directory / "result.json")
    if (read_json(directory / "initializer.json") != receipt or any(result.get(k) != v for k, v in receipt.items())
            or manifest.get("curriculum") != _brake_history(original, provenance, digest)
            or manifest.get("external_cost_totals") is not None
            or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Brake initializer exact contracts/history/zero-resource receipt mismatch")
    return path, manifest
