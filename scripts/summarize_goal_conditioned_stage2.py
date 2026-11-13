#!/usr/bin/env python3
"""Read-only goal-conditioned Stage2 ledger audit, using only the standard library.

analyze(account, authorization) returns data and never publishes. The CLI writes
only with an explicit --output naming a new direct ACCOUNT/analysis-* directory.
Archived Python is parsed as data, never imported. Numeric NPY scalar counters
are read directly from NPZ; no learner, engine, supervisor, or pickle is loaded.
Hard-failed training observations preserve current bytes only, never finalized
resource counters, producer qualification, or permission to resume.
"""
import argparse
import ast
from collections import Counter
from copy import deepcopy
import csv
import hashlib
from html import escape
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sqlite3
import stat
import struct
import zipfile


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/macro2-stage2-goal-conditioned-v1"
AUTH = ROOT / "configs/macro2_stage2_goal_conditioned_authorization_v1.json"
AUTH_ID = "macro2-stage2-goal-conditioned-v1"
QUOTA_CONTRACT = "goal_conditioned_stage2_quota_v1"
COUNTERS = ("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates")
FINAL = {"succeeded", "failed", "cancelled", "uncertain"}
STATES = FINAL | {"reserved", "running"}
ABI = "movement_preparation_motor_v1"
CANONICAL_ABI = "movement_preparation_canonical_lf_motor_v2"
FAMILY = "movement_preparation_policy_v1"
PHASES = ("movement_preparation", "contact_transition", "post_movement_stabilization")
SIGNATURE = ("start_state_sha256", "movement_goal_sha256", "layout_geometry_id", "physical_constraints_sha256")
LEARNER_TAIL = ("step", "accepted", "rejected", "rollouts", "environment_transitions",
                "simulated_seconds", "bc_attempts", "bc_accepted", "bc_samples")
METRIC_COUNTERS = ("optimizer_attempted", "optimizer_accepted", "optimizer_rejected", "environment_transitions")
ACTOR_SHAPES = dict(hidden0_w=[718, 128], hidden0_b=[128], hidden1_w=[128, 128], hidden1_b=[128],
    actor_w=[128, 26], actor_b=[26], stats_count=[], stats_mean=[718], stats_m2=[718], actor_mean_bound=[])
SNAPSHOT_STAT = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
OBSERVATION_FILE_LIMIT = 256 * 1024 * 1024


class AuditError(ValueError):
    """Missing, changed, ambiguous, or inconsistent evidence; no partial report."""


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def number(value, label, *, integer=False):
    if not finite(value) or value < 0 or (integer and type(value) is not int):
        raise AuditError("Invalid nonnegative " + label)
    return value


def digest_value(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise AuditError("Invalid SHA256: " + str(value))
    return value


def checked(path, *, directory=False):
    path = Path(path).absolute()
    if path != path.resolve():
        raise AuditError("Aliased evidence path: " + str(path))
    info = path.lstat()
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        raise AuditError("Nonregular/linked evidence: " + str(path))
    return path


def safe_name(name):
    if (not isinstance(name, str) or not name or name == "." or "\\" in name or "\0" in name
            or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
            or str(PurePosixPath(name)) != name):
        raise AuditError("Unsafe artifact/member name: " + str(name))
    return name


def sha256(path):
    with checked(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _invalid_constant(value):
    raise AuditError("Nonfinite JSON constant: " + value)


def loads(text):
    value = json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_constant)
    # JSON's exponent parser can overflow without invoking parse_constant.
    json.dumps(value, allow_nan=False)
    return value


def read_json(path):
    with checked(path).open(encoding="utf-8") as stream:
        value = loads(stream.read())
    if not isinstance(value, dict):
        raise AuditError("Require a JSON object: " + str(path))
    return value


def no_sidecars(path):
    for suffix in ("-wal", "-shm", "-journal"):
        other = Path(str(path) + suffix)
        if other.exists() or other.is_symlink():
            raise AuditError("Unsealed SQLite sidecar: " + str(other))


def verify_hashes(pins):
    for name, expected in sorted(pins.items()):
        if sha256(name) != digest_value(expected):
            raise AuditError("Preservation/historical hash mismatch: " + name)
        if name.endswith(".sqlite3"):
            no_sidecars(Path(name))


def verify_preservation(report):
    verify_hashes(report["historical_pins"])
    verify_hashes(report["preservation_sha256"])
    account = Path(report["account"])
    for name, present in report["lifecycle_files_present"].items():
        path = account / name
        if (path.exists() or path.is_symlink()) != present:
            raise AuditError("Account lifecycle changed: " + name)
    for observation in report["unsealed_training_observations"]:
        directory = account / observation["job"]
        if observation_inventory(directory) != observation["inventory"]:
            raise AuditError("Unsealed training inventory changed: " + str(directory))
        for name, expected in observation["files"].items():
            actual, _ = snapshot_file(Path(name))
            if actual != expected:
                raise AuditError("Unsealed training snapshot changed: " + name)


def snapshot_file(path, *, retain=False, limit=OBSERVATION_FILE_LIMIT):
    """Bounded current-byte observation, not a producer seal or receipt."""
    path = checked(path)
    before = path.lstat()
    expected = {key: getattr(before, key) for key in SNAPSHOT_STAT}
    if before.st_size > limit:
        raise AuditError("Unsealed observation file exceeds byte bound: " + str(path))
    digest, data, size = hashlib.sha256(), io.BytesIO() if retain else None, 0
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if {key: getattr(opened, key) for key in SNAPSHOT_STAT} != expected:
            raise AuditError("Unstable unsealed observation: " + str(path))
        while chunk := stream.read(min(1024 * 1024, limit + 1 - size)):
            size += len(chunk)
            if size > limit:
                raise AuditError("Unsealed observation file exceeds byte bound: " + str(path))
            digest.update(chunk)
            if data is not None:
                data.write(chunk)
        after = os.fstat(stream.fileno())
    current = checked(path).lstat()
    if (size != before.st_size or {key: getattr(after, key) for key in SNAPSHOT_STAT} != expected
            or {key: getattr(current, key) for key in SNAPSHOT_STAT} != expected):
        raise AuditError("Unstable unsealed observation: " + str(path))
    return dict(sha256=digest.hexdigest(), bytes=size, stat=expected), data.getvalue() if data is not None else None


def observation_inventory(directory):
    """Only the ledger-identified job's diagnostic files; never walk runtime caches."""
    files, checkpoints = [], []
    selected = {"metrics.jsonl", "preparation.json", "model.xml", "request.json", "source.zip",
        "sourcezip.json", "worker.log", "result.json", "failure.json"}
    for index, path in enumerate(checked(directory, directory=True).iterdir()):
        if index >= 4096:
            raise AuditError("Unsealed training inventory exceeds entry bound")
        if path.name.startswith("checkpoint-"):
            suffix = path.name[len("checkpoint-"):]
            if len(suffix) != 10 or not suffix.isascii() or not suffix.isdigit():
                raise AuditError("Invalid unsealed checkpoint name")
            checkpoints.append(path.name)
            for child in checked(path, directory=True).iterdir():
                files.append(str(checked(child)))
                if len(files) > 4096:
                    raise AuditError("Unsealed training inventory exceeds entry bound")
        elif path.name in selected:
            files.append(str(checked(path)))
    return dict(files=sorted(files), checkpoints=sorted(checkpoints))


class Evidence:
    """Sealed JSON and source bytes only, with a preservation inventory."""

    def __init__(self, account, preservation):
        self.account, self.preservation = account, preservation

    def path(self, job, name, *, required=True):
        safe_name(name)
        files = job.get("details", {}).get("files", {})
        trusted = job["state"] in FINAL and not (job.get("hard_limit") or job.get("details", {}).get("hard_limit"))
        if not trusted or name not in files:
            if required:
                raise AuditError("Missing trusted sealed artifact: " + job["id"] + "/" + name)
            return None
        path = checked(self.account / job["id"] / name)
        if self.preservation.get(str(path)) != files[name]:
            raise AuditError("Artifact not verified: " + str(path))
        return path

    def json(self, job, name, *, required=False):
        path = self.path(job, name, required=required)
        return read_json(path) if path else None


def source_archive(evidence, job):
    directory = evidence.account / job["id"]
    # Open jobs have reservation-bound source manifests but no final file seal.
    manifest_path, archive_path = directory / "sourcezip.json", directory / "source.zip"
    if (job["state"] in FINAL and not (job.get("hard_limit") or job.get("details", {}).get("hard_limit"))
            and not {"sourcezip.json", "source.zip"} <= job.get("details", {}).get("files", {}).keys()):
        raise AuditError("Final job missing source archive seals")
    for path in (manifest_path, archive_path):
        evidence.preservation.setdefault(str(path), sha256(path))
    manifest = read_json(manifest_path)
    sources = job.get("sources")
    if (not isinstance(sources, dict) or not sources or manifest.get("schema") != "long_stage2_sourcezip_v1"
            or manifest.get("sources") != sources or manifest.get("sha256") != sha256(archive_path)):
        raise AuditError("Source archive manifest/inventory mismatch: " + job["id"])
    members, learner_fields = [], None
    with zipfile.ZipFile(checked(archive_path)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(set(names)) != len(names) or set(names) != set(sources):
            raise AuditError("Source archive duplicate/missing/extra members")
        for entry in sorted(entries, key=lambda e: e.filename):
            name = safe_name(entry.filename)
            if entry.is_dir() or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG) or entry.flag_bits & 1:
                raise AuditError("Unsafe source archive member: " + name)
            with archive.open(entry) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest_value(sources[name]):
                raise AuditError("Source member hash mismatch: " + name)
            members.append(dict(path=name, sha256=actual, bytes=entry.file_size))
            if name == "src/boulder_v1/gpu_learning.py":
                tree = ast.parse(archive.read(entry))
                classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LearnerState"]
                if len(classes) == 1:
                    learner_fields = [n.target.id for n in classes[0].body
                        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
    return dict(job=job["id"], archive_sha256=manifest["sha256"],
        manifest_sha256=sha256(manifest_path), members=members, member_count=len(members),
        final_sealed=bool(job.get("details", {}).get("files")) and job["state"] in FINAL
            and not (job.get("hard_limit") or job.get("details", {}).get("hard_limit"))), learner_fields


def abi718(contracts):
    action, obs = contracts.get("action", {}), contracts.get("observation", {})
    interface = action.get("interface")
    active = 26 if interface == "motor_rates" else 3
    if (contracts.get("model_abi", {}).get("family") != FAMILY or obs.get("size") != 718
            or action.get("id") not in (ABI, CANONICAL_ABI) or action.get("size") != 26
            or interface not in ("motor_rates", "posture_goals", "posture_rates")
            or action.get("active_actions") != active):
        raise AuditError("Require exact movement718 observation/action ABI")
    if action["id"] == CANONICAL_ABI:
        controller = contracts.get("environment", {}).get("controller", {})
        if (obs.get("id") != "movement_preparation_canonical_lf_observation_v2"
                or controller.get("id") != CANONICAL_ABI or controller.get("revision") != 2
                or controller.get("canonical_input") != "LF"
                or controller.get("command_frame") != "canonical_LF_actor_to_physical_world_once"):
            raise AuditError("Require sealed canonical LF observation/controller ABI")


def numeric_npz(path, inventory):
    """Validate numeric NPY headers/lengths, read scalar values, never deserialize objects.

    This intentionally does not reconstruct parameter trees or infer counter
    positions from tensor shapes. The caller binds scalar names to archived ABI.
    """
    scalars = {}
    if not isinstance(inventory, dict) or not inventory or len(inventory) > 4096:
        raise AuditError("Missing checkpoint array inventory")
    with zipfile.ZipFile(checked(path)) as archive:
        names = [entry.filename for entry in archive.infolist()]
        if len(set(names)) != len(names) or set(names) != {key + ".npy" for key in inventory}:
            raise AuditError("Numeric NPZ array inventory mismatch")
        for key, spec in inventory.items():
            safe_name(key)
            if not isinstance(spec, dict):
                raise AuditError("Invalid checkpoint array specification")
            entry = archive.getinfo(key + ".npy")
            if entry.flag_bits & 1 or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                raise AuditError("Unsafe numeric NPZ member")
            with archive.open(entry) as stream:
                if stream.read(6) != b"\x93NUMPY":
                    raise AuditError("Invalid numeric NPY magic")
                version = stream.read(2)
                if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
                    raise AuditError("Unsupported numeric NPY version")
                size = 2 if version == b"\x01\x00" else 4
                header_length = int.from_bytes(stream.read(size), "little")
                if not 0 < header_length <= 65536:
                    raise AuditError("Invalid numeric NPY header length")
                header = ast.literal_eval(stream.read(header_length).decode("utf-8" if version == b"\x03\x00" else "latin1"))
                if not isinstance(header, dict) or set(header) != {"descr", "shape", "fortran_order"}:
                    raise AuditError("Malformed numeric NPY header")
                descr, shape = header.get("descr"), header.get("shape")
                if (not isinstance(descr, str) or len(descr) < 3 or descr[0] not in "<>=|"
                        or descr[1] not in "biufc" or not descr[2:].isdigit()
                        or not isinstance(shape, tuple) or any(type(n) is not int or n < 0 for n in shape)
                        or type(header.get("fortran_order")) is not bool):
                    raise AuditError("Non-numeric/object or malformed NPY array")
                kind, width = descr[1], int(descr[2:])
                dtype = {"b": "bool", "i": "int", "u": "uint", "f": "float", "c": "complex"}[kind]
                dtype += "" if kind == "b" else str(width * 8)
                expected_dtype = spec.get("dtype")
                normalized = expected_dtype[1:] if isinstance(expected_dtype, str) and expected_dtype[:1] in "<>=|" else expected_dtype
                if list(shape) != spec.get("shape") or normalized not in (dtype, descr[1:]):
                    raise AuditError("NPY/manifest shape or dtype mismatch: " + key)
                if width not in ({1} if kind == "b" else {1, 2, 4, 8} if kind in "iu" else {2, 4, 8} if kind == "f" else {8, 16}):
                    raise AuditError("Unsupported numeric NPY dtype")
                body_size = math.prod(shape) * width
                if entry.file_size != 8 + size + header_length + body_size:
                    raise AuditError("Numeric NPY body length mismatch")
                if not shape:
                    body = stream.read(width)
                    if kind in "iu":
                        value = int.from_bytes(body, "big" if descr[0] == ">" else "little", signed=kind == "i")
                    elif kind == "f":
                        value = struct.unpack((">" if descr[0] == ">" else "<") + {2: "e", 4: "f", 8: "d"}[width], body)[0]
                    else:
                        continue
                    scalars[key] = value
    return scalars


def checkpoint_counters(manifest, state, learner_fields):
    abi718(manifest.get("contracts", {}))
    cfg, history = manifest.get("config", {}), manifest.get("curriculum", {})
    if (manifest.get("schema") != "boulder_gpu_learner_v1" or manifest.get("dynamics_state_saved") is not False
            or cfg.get("mode") != "scratch" or history.get("teacher_free") is not True
            or cfg.get("active_actions") != manifest["contracts"]["action"]["active_actions"]):
        raise AuditError("Checkpoint is not exact teacher-free movement718 state")
    scalars = numeric_npz(state, manifest.get("arrays"))
    counters = None
    if learner_fields == ["params", "opt_state", "key", "stats", *LEARNER_TAIL]:
        keys = list(manifest["arrays"])
        if set(keys) != {f"leaf_{i:04d}" for i in range(len(keys))} or len(keys) < len(LEARNER_TAIL):
            raise AuditError("Archived learner leaf inventory mismatch")
        keys = sorted(keys)[-len(LEARNER_TAIL):]
        if any(key not in scalars for key in keys):
            raise AuditError("Archived learner counters must be numeric scalars")
        counters = dict(zip(LEARNER_TAIL, (scalars[key] for key in keys)))
        for key, value in counters.items():
            number(value, key, integer=key != "simulated_seconds")
        if counters["step"] != counters["accepted"] + counters["rejected"]:
            raise AuditError("Checkpoint accepted/rejected counters mismatch")
        if any(counters[key] != 0 for key in ("bc_attempts", "bc_accepted", "bc_samples")):
            raise AuditError("Forbidden actual BC counters")
    return counters


def checkpoint(evidence, jobs, fields, identity, name, expected=None):
    job = jobs.get(identity)
    if not job or job["state"] != "succeeded" or job["config"]["mode"] != "gpu_train":
        raise AuditError("Checkpoint lacks a sealed succeeded training producer")
    if "/" in safe_name(name):
        raise AuditError("Invalid checkpoint name")
    manifest = evidence.json(job, name + "/manifest.json", required=True)
    state = evidence.path(job, name + "/state.npz")
    state_sha = job["details"]["files"][name + "/state.npz"]
    reference = dict(policy_job=identity, checkpoint=name, state_sha256=state_sha,
        checkpoint_manifest_sha256=job["details"]["files"][name + "/manifest.json"])
    if manifest.get("state_sha256") != state_sha or expected is not None and reference != expected:
        raise AuditError("Frozen checkpoint manifest/state binding mismatch")
    counters = checkpoint_counters(manifest, state, fields[identity])
    return dict(reference=reference, manifest=manifest, counters=counters,
        counter_scope="archived_LearnerState_numeric_tail" if counters is not None else "unknown_archived_state_ABI")


def parameter_initialization(account, job, initial, final):
    """Authenticate a new reset profile, not an inherited flag on a normal resume."""
    variant = job["config"].get("variant", 0)
    if type(variant) is not int or variant not in (0, 1, 2, 3):
        raise AuditError("Unknown training initialization variant")
    target = final["manifest"]
    history = target["curriculum"]
    record = history.get("parameter_initialization")
    if initial is None:
        if record is not None or variant in (2, 3):
            raise AuditError("Parameter initialization lacks sealed source checkpoint")
        return None
    source = initial["manifest"]
    if variant == 0:
        if target["contracts"] != source["contracts"] or target["config"] != source["config"]:
            raise AuditError("Resume contracts/config mismatch")
        if record != source["curriculum"].get("parameter_initialization"):
            raise AuditError("Resume changed inherited parameter-initialization provenance")
        return None
    reference = initial["reference"]
    source_history = source["curriculum"]
    exposed = sorted(set(source_history.get("trained_geometry_ids", [])) | set(
        source_history.get("parameter_initialization", {}).get("source_exposed_geometry_ids", [])))
    if (not isinstance(record, dict) or record.get("status") != "PARAMETER_INITIALIZATION_NOT_RESUME"
            or record.get("qualified_resume") is not False
            or record.get("source") != reference
            or record.get("source_checkpoint") != str(account / reference["policy_job"] / reference["checkpoint"])
            or record.get("source_manifest_config") != source["config"]
            or record.get("source_curriculum_provenance") != source_history
            or record.get("source_exposed_geometry_ids") != exposed
            or history.get("jobs") != [job["id"]]
            or source_history.get("teacher_free") is not True or history.get("teacher_free") is not True
            or type(record.get("inherited_interactions")) is not int or record["inherited_interactions"] != 0
            or record.get("teacher_targets") is not False or record.get("trajectory_labels") is not False
            or record.get("actor_parameters_and_stats_exact") is not True
            or record.get("deterministic_actor_mean_preserved") is not True):
        raise AuditError("Parameter initialization provenance/source/teacher-free mismatch")
    for key, inventory in (("copied", ["hidden", "actor", "observation_stats"]),
            ("reset", ["critic", "log_std", "optimizer", "RNG", "all_training_and_BC_counters"])):
        if not isinstance(record.get(key), list) or sorted(record[key]) != sorted(inventory):
            raise AuditError("Parameter initialization " + key + " inventory mismatch")
    probe = record.get("deterministic_action_probe", {})
    if probe.get("exact_equal") is not True or probe.get("shape") != [8, 718] or probe.get("bounds") != [-1., 1.]:
        raise AuditError("Parameter initialization lacks recorded exact actor probe")
    digest_value(probe.get("observations_sha256"))
    for manifest in (source, target):
        if (manifest["config"].get("mode") != "scratch" or manifest["curriculum"].get("stage") != FAMILY
                or any(manifest.get(key, False) is not False for key in ("teacher_targets", "imitation"))):
            raise AuditError("Parameter initialization is not teacher-free scratch state")
    before, after = source["contracts"], target["contracts"]
    if variant == 1:
        if before != after:
            raise AuditError("Same-contract parameter initialization changed contracts")
    elif variant == 2:
        physical = dict(id=ABI, revision=1,
            actor_to_world="identity_hinge_rates_or_signed_world_primitive_no_foot_side_transform",
            command_frame="physical_world_no_supportward_requirement")
        old_controller = before.get("environment", {}).get("controller", {})
        new_controller = after.get("environment", {}).get("controller", {})
        added = ("canonical_input", "source_observation_version", "observation_reflection")
        reflection = new_controller.get("observation_reflection", {})
        if (job["config"].get("movement_frame") != "canonical_LF_v2"
                or before["action"].get("id") != ABI or after["action"].get("id") != CANONICAL_ABI
                or before["observation"].get("id") != "movement_preparation_observation_v1"
                or any(c["action"].get("interface") != "posture_rates" for c in (before, after))
                or any(old_controller.get(key) != value for key, value in physical.items())
                or any(key in old_controller for key in added) or any(key.startswith("canonical") for key in old_controller)
                or new_controller.get("actor_to_world") != "LF_identity_RF_negate_channel_0_signed_world_X_channels_1_2_unchanged_3_26_ignored"
                or new_controller.get("source_observation_version") != before["observation"]["id"]
                or reflection.get("source_observation_version") != before["observation"]["id"]
                or reflection.get("canonical_target") != "LF" or reflection.get("physical_state_unchanged") is not True
                or record.get("frame_from") != "physical_world" or record.get("frame_to") != "canonical_LF_v2"
                or probe.get("frame") != "LF_raw_full_718"):
            raise AuditError("Canonical parameter initialization frame/controller mismatch")
        comparable = deepcopy(after)
        comparable["observation"]["id"] = before["observation"]["id"]
        comparable["action"]["id"] = ABI
        controller = comparable["environment"]["controller"]
        controller.update(physical)
        for key in added:
            controller.pop(key, None)
        if comparable != before:
            raise AuditError("Canonical parameter initialization changed physical contracts")
    else:
        # Variant 3 is an explicit reward-only reset of the sealed canonical ABI.
        # Bind the full controller to the source manifest, never today's policy code.
        old_reward = before.get("environment", {}).get("reward_spec")
        new_reward = after.get("environment", {}).get("reward_spec")
        comparable = deepcopy(after)
        comparable.get("environment", {}).pop("reward_spec", None)
        source_physics = deepcopy(before)
        source_physics.get("environment", {}).pop("reward_spec", None)
        if (job["config"].get("movement_frame") != "canonical_LF_v2"
                or job["config"].get("movement_reward") != "progress_v2"
                or before["action"].get("id") != CANONICAL_ABI or after["action"].get("id") != CANONICAL_ABI
                or any(c["action"].get("interface") != "posture_rates" for c in (before, after))
                or not isinstance(old_reward, dict) or not isinstance(new_reward, dict)
                or old_reward.get("id") != "movement_preparation_task_reward_v1"
                or new_reward.get("id") != "movement_preparation_progress_reward_v2"
                or record.get("reward_from") != "v1" or record.get("reward_to") != "progress_v2"
                or record.get("reward_spec_from") != old_reward or record.get("reward_spec_to") != new_reward
                or probe.get("frame") != "canonical_LF_v2" or probe.get("feet") != ["LF", "RF"]
                or old_reward == new_reward or comparable != source_physics):
            raise AuditError("Reward parameter initialization requires exact canonical source and reward-only change")
    return record


def unsealed_training_observation(evidence, jobs, fields, job, initial):
    """Inspect a hard-failed producer without making it a checkpoint authority."""
    directory = evidence.account / job["id"]
    inventory = observation_inventory(directory)
    files, contents = {}, {}
    for name in inventory["files"]:
        path = Path(name)
        record, data = snapshot_file(path, retain=path.name == "manifest.json" or path == directory / "metrics.jsonl")
        if evidence.preservation.setdefault(name, record["sha256"]) != record["sha256"]:
            raise AuditError("Unsealed observation preservation hash mismatch: " + name)
        files[name] = record
        if data is not None:
            contents[name] = data

    metrics_path = str(directory / "metrics.jsonl")
    metrics, rows = None, []
    if metrics_path in contents:
        data = contents[metrics_path]
        prefix_bytes = data.rfind(b"\n") + 1
        prefix, tail = data[:prefix_bytes], data[prefix_bytes:]
        for line in io.BytesIO(prefix):
            if len(line) > 16 * 1024 * 1024:
                raise AuditError("Unsealed metric line exceeds byte bound")
            row = loads(line.decode("utf-8"))
            metric = row.get("metrics") if isinstance(row, dict) else None
            if (not isinstance(metric, dict) or type(row.get("cycle")) is not int or row["cycle"] != len(rows)):
                raise AuditError("Invalid unsealed training metric/cycle prefix")
            for key in METRIC_COUNTERS:
                if key in metric:
                    number(metric[key], "unsealed " + key, integer=True)
            if (all(key in metric for key in METRIC_COUNTERS[:3])
                    and metric["optimizer_attempted"] != metric["optimizer_accepted"] + metric["optimizer_rejected"]):
                raise AuditError("Unsealed training metric accepted/rejected mismatch")
            if metric.get("mode", "scratch") != "scratch" or metric.get("bc") is not None:
                raise AuditError("Unsealed metrics are not teacher-free scratch training")
            rows.append(metric)
        metrics = dict(path=metrics_path, sha256=files[metrics_path]["sha256"], bytes=len(data),
            line_count=len(rows) + bool(tail), complete_lines=len(rows), complete_cycles=len(rows),
            complete_valid_prefix_bytes=prefix_bytes, complete_valid_prefix_sha256=hashlib.sha256(prefix).hexdigest(),
            truncated_tail_bytes=len(tail), truncated_tail_sha256=hashlib.sha256(tail).hexdigest() if tail else None,
            tail_status="unterminated_unknown_not_counted" if tail else "no_unterminated_tail",
            finalized_work_unknown=True,
            counter_totals={key: sum(row[key] for row in rows) if rows and all(key in row for row in rows)
                else None for key in METRIC_COUNTERS})

    snapshots, previous = [], None
    for name in inventory["checkpoints"]:
        manifest_path, state_path = str(directory / name / "manifest.json"), str(directory / name / "state.npz")
        if manifest_path not in contents or state_path not in files:
            raise AuditError("Incomplete unsealed checkpoint manifest/state pair")
        manifest = loads(contents[manifest_path].decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("state_sha256") != files[state_path]["sha256"]:
            raise AuditError("Unsealed checkpoint manifest/state hash mismatch")
        counters = checkpoint_counters(manifest, Path(state_path), fields[job["id"]])
        if (manifest["curriculum"].get("stage") != FAMILY
                or job["id"] not in manifest["curriculum"].get("jobs", [])
                or any(manifest.get(key, False) is not False for key in ("teacher_targets", "imitation"))):
            raise AuditError("Unsealed checkpoint lacks teacher-free job provenance")
        initialization = parameter_initialization(evidence.account, job, initial, dict(manifest=manifest))
        delta, prefix_match = None, None
        if counters is not None:
            if counters["rollouts"] != int(name[len("checkpoint-"):]):
                raise AuditError("Unsealed checkpoint name/rollout mismatch")
            if previous is not None and any(counters[key] < previous[key] for key in LEARNER_TAIL):
                raise AuditError("Unsealed checkpoint counters are not monotonic")
            previous = counters
            if initial is not None and (initialization is not None or initial["counters"] is not None):
                base = initial["counters"] if initialization is None else dict.fromkeys(LEARNER_TAIL, 0)
                delta = {key: counters[key] - base[key] for key in LEARNER_TAIL}
                for key, value in delta.items():
                    number(value, "unsealed source counter delta " + key, integer=key != "simulated_seconds")
                cycles = delta["rollouts"]
                if metrics is not None and cycles <= len(rows):
                    prefix_match = {}
                    for metric, state_key in zip(METRIC_COUNTERS, ("step", "accepted", "rejected", "environment_transitions")):
                        prefix_match[metric] = (sum(row[metric] for row in rows[:cycles]) == delta[state_key]
                            if all(metric in row for row in rows[:cycles]) else None)
                        if prefix_match[metric] is False:
                            raise AuditError("Unsealed checkpoint/log source prefix mismatch")
        snapshots.append(dict(checkpoint=name, manifest_path=manifest_path, state_path=state_path,
            manifest_sha256=files[manifest_path]["sha256"], state_sha256=files[state_path]["sha256"],
            counters=counters, source_prefix_delta=delta, log_prefix_counter_matches=prefix_match,
            counter_baseline="verified_parameter_initialization_zero" if initialization else
                "sealed_source_delta" if initial else "unknown_no_sealed_source",
            counter_scope="archived_LearnerState_numeric_tail" if counters is not None else "unknown_archived_state_ABI",
            contracts=manifest["contracts"], config=manifest["config"], teacher_free=True))

    result_present = str(directory / "result.json") in files
    return dict(job=job["id"], job_state=job["state"], reason=job.get("details", {}).get("reason", job.get("watchdog_stop")),
        scope="lower_bound_currently_observed_NOT_finalized_work",
        authority="current_bytehash_not_producer_qualification_not_account_receipt_not_resumable",
        producer_qualified=False, qualified_resume=False, official_counters_unknown=True,
        missing_final_receipt=not result_present, final_receipt_trusted=False,
        final_receipt_status="untrusted_current_bytes_only" if result_present else "missing",
        source_job_state=jobs[initial["reference"]["policy_job"]]["state"] if initial else None,
        source_checkpoint=dict(reference=initial["reference"], counters=initial["counters"]) if initial else None,
        learner_fields=fields[job["id"]],
        source_archive_sha256=evidence.preservation[str(directory / "source.zip")],
        source_manifest_sha256=evidence.preservation[str(directory / "sourcezip.json")],
        inventory=inventory, files=files, snapshots=snapshots, metrics=metrics,
        uncertainty=["Current hashes and stable metadata preserve observed bytes, not producer qualification or a final receipt.",
            "Checkpoint deltas and complete log prefixes overlap; do not add them or include them in official totals.",
            "Work after the last retained checkpoint/complete log line, discarded proposals and any partial tail remain unknown.",
            "No checkpoint is loaded, inferred with, qualified for resume, or promoted to an account resource receipt."])


def measured_rows(trials, job, *, binding=None):
    if not isinstance(trials, dict):
        raise AuditError("Trials/arms must be metric packets")
    rows, seen = [], set()
    for arm, trial in trials.items():
        if not isinstance(trial, dict) or not isinstance(trial.get("metrics"), list):
            raise AuditError("Each arm must retain actual metrics rows")
        for index, row in enumerate(trial["metrics"]):
            if not isinstance(row, dict):
                raise AuditError("Invalid actual trial row")
            goal, foot = row.get("movement_goal_sha256"), row.get("target_foot")
            digest_value(goal)
            if foot not in ("LEFT_FOOT", "RIGHT_FOOT") or not isinstance(row.get("start_id"), str):
                raise AuditError("Missing actual trial foot/start")
            key = (arm, row.get("world"), row["start_id"], goal)
            if key in seen:
                raise AuditError("Duplicate actual trial")
            seen.add(key)
            for flag in ("physical_valid", "task_success", "completed_horizon"):
                if row.get(flag) is not None and type(row[flag]) is not bool:
                    raise AuditError("Invalid recorded flag: " + flag)
            if binding:
                req = binding.get("goal_requirements", {}).get(goal)
                signature = row.get("match_signature", {})
                if (not req or goal not in binding.get("movement_goal_sha256", [])
                        or row.get("task_goal") != req.get("objective")
                        or foot != {"LF": "LEFT_FOOT", "RF": "RIGHT_FOOT"}.get(req.get("target_foot"))
                        or signature.get("movement_goal_sha256") != goal
                        or signature.get("start_state_sha256") != row.get("start_state_sha256")
                        or signature.get("layout_geometry_id") != binding.get("geometry_id")
                        or signature.get("physical_constraints_sha256") != binding.get("physical_constraints_sha256")):
                    raise AuditError("Trial goal/source binding mismatch")
            physical = row.get("physical_valid")
            task = False if physical is False or row.get("task_success") is False else (
                True if physical is True and row.get("task_success") is True else None)
            rows.append(dict(row, job=job["id"], arm=arm, row_index=index,
                objective=row.get("task_goal"), observed_physical_valid=physical, observed_task_success=task,
                metric_scope="entire_recorded_episode_including_failed_motion_no_zero_fill"))
    return rows


def summarize_rows(rows):
    n = len(rows)
    out = dict(episodes=n, physical_successes=sum(r["observed_physical_valid"] is True for r in rows),
        task_successes=sum(r["observed_task_success"] is True for r in rows),
        physical_unknown=sum(r["observed_physical_valid"] is None for r in rows),
        task_unknown=sum(r["observed_task_success"] is None for r in rows),
        failed_rows=sum(r["observed_physical_valid"] is False or r["observed_task_success"] is False for r in rows),
        failures=dict(sorted(Counter(str(r.get("failure")) for r in rows).items())))
    out["task_success_rate"] = out["task_successes"] / n if n and not out["task_unknown"] else None
    quality = {}
    for scope in ("quality_totals", *PHASES):
        packets = [r.get("quality_totals", {}) if scope == "quality_totals" else r.get("phases", {}).get(scope, {}) for r in rows]
        quality[scope] = {}
        for key in sorted({k for p in packets for k in p if k != "source"}):
            values = [p[key] for p in packets if finite(p.get(key))]
            quality[scope][key] = dict(known_rows=len(values), unknown_rows=n-len(values),
                episode_mean=math.fsum(values)/len(values) if values else None)
    out["quality"] = quality
    return out


def grouped_rows(rows):
    keys = ("job", "arm", "objective", "target_foot", "start_id", "movement_goal_sha256")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    return [dict(zip(keys, key), **summarize_rows(own)) for key, own in sorted(groups.items(), key=lambda item: str(item[0]))]


def qualification_rows(q, bank, rows, job):
    binding = q.get("binding", {})
    starts = [s["id"] for s in bank.get("starts", [])]
    goals = binding.get("movement_goal_sha256", [])
    if not starts or not goals or len(set(starts)) != len(starts) or len(set(goals)) != len(goals):
        raise AuditError("Missing/duplicate qualification catalog/source coverage")
    if bank.get("goal_qualification") != q:
        raise AuditError("Validated bank/qualification binding mismatch")
    declared = {(r["start_id"], r["movement_goal_sha256"]): r for r in q.get("source_evidence", [])}
    if len(declared) != len(q.get("source_evidence", [])) or set(declared) != {(s, g) for s in starts for g in goals}:
        raise AuditError("Qualification declaration is not Cartesian catalog coverage")
    if any(r["start_id"] not in starts or r["movement_goal_sha256"] not in goals for r in rows):
        raise AuditError("Qualification trial outside source/goal catalog")
    result = []
    for start in starts:
        for goal in goals:
            own = [r for r in rows if r["start_id"] == start and r["movement_goal_sha256"] == goal]
            arms = {arm: [r for r in own if r["arm"] == arm] for arm in ("zero", "positive")}
            zero, positive = arms["zero"], arms["positive"]
            result.append(dict(job=job["id"], start_id=start, movement_goal_sha256=goal,
                declared_training_gate=q.get("training_gate"), declared_status=q.get("status"),
                declared_physical_qualified=q.get("physical_qualified"),
                requirement=binding.get("goal_requirements", {}).get(goal),
                zero=summarize_rows(zero), positive=summarize_rows(positive),
                zero_count=len(zero), positive_count=len(positive),
                positive_successes=sum(r["observed_task_success"] is True for r in positive),
                matched_observed=bool(zero and positive) and len(zero) == len(positive) and all(
                    z.get("match_signature") == p.get("match_signature") and z.get("world") == p.get("world")
                    for z, p in zip(zero, positive)), declared=declared[(start, goal)],
                scope="recorded_qualification_witnesses_not_new_training_authority"))
    return result


def declared_comparisons(evaluation, rows, job):
    output = []
    for declaration in evaluation.get("strategy_comparisons", []):
        arms = declaration.get("arms", [])
        if not isinstance(arms, list) or len(arms) != 2:
            raise AuditError("Invalid declared strategy comparison")
        pair = [[r for r in rows if r["arm"] == arm and r.get("world") == declaration.get("world")] for arm in arms]
        if any(len(own) != 1 for own in pair):
            raise AuditError("Declared comparison lacks unique actual rows")
        left, right = pair[0][0], pair[1][0]
        signature = left.get("match_signature", {})
        matched = set(signature) == set(SIGNATURE) and signature == right.get("match_signature")
        eligible = matched and all(r["observed_task_success"] is True and r["observed_physical_valid"] is True for r in (left, right))
        if declaration.get("eligible") is not eligible or declaration.get("match_signature") != signature or not matched:
            raise AuditError("Declared comparison eligibility/signature mismatch")
        if not eligible and declaration.get("metric_deltas_b_minus_a") is not None:
            raise AuditError("Ineligible comparison contains efficiency deltas")
        output.append(dict(job=job["id"], arms=arms, world=declaration.get("world"),
            matched_observed=matched, eligible_observed=eligible, declared=declaration,
            scope="sealed_declared_comparison_only_no_new_ranking_or_naturalness_claim"))
    return output


def analyze(account=RUNS, authorization=AUTH):
    """Return an evidence report without writing, dispatching, or changing authority."""
    account, authorization = checked(account, directory=True), checked(authorization)
    ledger = checked(account / "ledger.sqlite3")
    no_sidecars(ledger)
    preservation = {str(p): sha256(p) for p in (ledger, authorization)}
    rules = read_json(authorization)
    if (rules.get("authorization_id") != AUTH_ID or rules.get("quota_contract") != QUOTA_CONTRACT
            or type(rules.get("quota_version")) is not int or rules["quota_version"] != 2):
        raise AuditError("Require exact goal-conditioned authorization/quota version")
    pins = rules.get("old_account_sha256")
    if not isinstance(pins, dict) or not pins:
        raise AuditError("Missing historical preservation pins")
    verify_hashes(pins)
    # No PRAGMA, BEGIN, checkpoint, mutable connection, or supervisor constructor.
    db = sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in (
            sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ) else sqlite3.SQLITE_DENY)
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        raw = list(db.execute("SELECT id,payload FROM jobs ORDER BY rowid"))
    finally:
        db.close()
    if metadata.get("authorization_id") != AUTH_ID or metadata.get("authorization_sha256") != preservation[str(authorization)]:
        raise AuditError("Ledger authorization binding mismatch")
    lifecycle, presence = {}, {}
    for name in ("STOP.json", "CLOSED.json", "POLICY_SELECTED.json"):
        path = account / name
        presence[name] = path.exists() or path.is_symlink()
        if presence[name]:
            preservation[str(path)] = sha256(path)
            lifecycle[name] = read_json(path)
    stop = lifecycle.get("STOP.json")
    if metadata.get("halt") is not None and not stop:
        raise AuditError("Ledger halt missing preserved STOP")
    if stop and (stop.get("schema") != "stage1_stop_v1" or not isinstance(stop.get("reason"), str) or not stop["reason"]
            or metadata.get("halt") is not None and metadata["halt"] != stop["reason"]):
        raise AuditError("Ledger/STOP halt mismatch")
    closed = lifecycle.get("CLOSED.json")
    if metadata.get("closed") is not None and not closed:
        raise AuditError("Ledger closure missing preserved CLOSED record")
    if closed and (closed.get("schema") != "stage1_closed_v1" or not isinstance(closed.get("reason"), str)
            or not closed["reason"] or metadata.get("closed") is not None and metadata["closed"] != closed["reason"]):
        raise AuditError("Ledger/CLOSED closure mismatch")
    jobs, results, archives, fields, holes = {}, {}, [], {}, []
    evidence = Evidence(account, preservation)
    sealed_files = sealed_bytes = 0
    for identity, payload in raw:
        job = loads(payload)
        if (not isinstance(identity, str) or "/" in safe_name(identity) or identity in jobs
                or job.get("id") != identity or job.get("output") != str(account / identity)
                or job.get("state") not in STATES or job.get("authorization_sha256") != preservation[str(authorization)]):
            raise AuditError("Job identity/authority/state mismatch")
        checked(account / identity, directory=True)
        config, quota = job.get("config", {}), job.get("quota", {})
        if config.get("quota_contract") != QUOTA_CONTRACT or type(config.get("quota_version")) is not int or config["quota_version"] != 2:
            raise AuditError("Job frozen quota binding mismatch")
        if set(quota) != set(COUNTERS):
            raise AuditError("Require all six reservation counters")
        for key in COUNTERS:
            number(quota[key], "reserved " + key, integer=True)
        number(job.get("charged_runtime_s"), "charged runtime")
        number(job.get("runtime_cap_s"), "runtime cap")
        expected = hashlib.sha256(json.dumps(dict(config=config, sources=job.get("sources")), sort_keys=True).encode()).hexdigest()
        if job.get("fingerprint") != expected:
            raise AuditError("Job source/config fingerprint mismatch")
        files = job.get("details", {}).get("files", {})
        if not isinstance(files, dict):
            raise AuditError("Invalid artifact seal")
        for name, digest in sorted(files.items()):
            path = checked(account / identity / safe_name(name))
            if sha256(path) != digest_value(digest):
                raise AuditError("Sealed artifact hash mismatch: " + str(path))
            preservation[str(path)] = digest
            sealed_files += 1
            sealed_bytes += path.stat().st_size
        hard = bool(job.get("hard_limit") or job.get("details", {}).get("hard_limit"))
        if job["state"] == "succeeded" and (hard or "result.json" not in files):
            raise AuditError("Succeeded job lacks trusted sealed result")
        if job["state"] in FINAL and not hard and "result.json" not in files:
            holes.append(dict(job=identity, missing="sealed result.json"))
        archive, field_names = source_archive(evidence, job)
        archives.append(archive)
        fields[identity] = field_names
        results[identity] = evidence.json(job, "result.json") or {}
        jobs[identity] = job

    usage, job_rows = {}, []
    for identity, job in jobs.items():
        result, details = results[identity], job.get("details", {})
        actuals = [v for v in (details.get("actual_resources"), job.get("actual_resources"), result.get("actual_resources")) if v is not None]
        if actuals and any(v != actuals[0] for v in actuals):
            raise AuditError("Conflicting actual resource receipts")
        trusted = job["state"] in FINAL and not (details.get("hard_limit") or job.get("hard_limit")) and bool(details.get("files"))
        actual = actuals[0] if actuals and trusted else None
        if actual is not None:
            if not isinstance(actual, dict) or set(actual) != set(COUNTERS):
                raise AuditError("Require all six actual resource counters")
            for key in COUNTERS:
                number(actual[key], "actual " + key, integer=True)
                if actual[key] > job["quota"][key]:
                    raise AuditError("Actual counter exceeds reservation")
        usage[identity] = actual
        job_rows.append(dict(job, actual_resources_verified=actual,
            result_trusted=bool(result), failure=evidence.json(job, "failure.json")))

    training, curves, evaluations, episodes, qualifications, qualification_episodes = [], [], [], [], [], []
    comparisons, natives, exports, checkpoints, unsealed = [], [], [], [], []
    for identity, job in jobs.items():
        config, result = job["config"], results[identity]
        mode = config.get("mode")
        if mode == "gpu_train":
            path = evidence.path(job, "metrics.jsonl", required=False)
            own = []
            if path:
                with path.open(encoding="utf-8") as stream:
                    own = [loads(line) for line in stream if line.strip()]
            for index, row in enumerate(own):
                metric = row.get("metrics")
                if not isinstance(metric, dict):
                    raise AuditError("Require nested training metrics JSONL")
                for key in METRIC_COUNTERS:
                    if key in metric:
                        number(metric[key], key, integer=True)
                if all(key in metric for key in METRIC_COUNTERS[:3]) and metric["optimizer_attempted"] != metric["optimizer_accepted"] + metric["optimizer_rejected"]:
                    raise AuditError("Training metric accepted/rejected mismatch")
                curves.append(dict(row, job=identity, row_index=index))
            totals = {key: sum(row["metrics"][key] for row in own) if path and all(key in row["metrics"] for row in own) else None for key in METRIC_COUNTERS}
            final = checkpoint(evidence, jobs, fields, identity, result["final_checkpoint"]) if result.get("final_checkpoint") else None
            initial = None
            if config.get("checkpoint_job"):
                initial = checkpoint(evidence, jobs, fields, config["checkpoint_job"], config.get("checkpoint"))
            delta, initialization = None, None
            if final:
                checkpoints.append(dict(job=identity, **final))
                if result.get("contracts") != final["manifest"]["contracts"]:
                    raise AuditError("Training receipt/checkpoint contracts mismatch")
                initialization = parameter_initialization(account, job, initial, final)
                if final["counters"] is not None and (initial is None or initialization is not None or initial["counters"] is not None):
                    # Only authenticated resets start from zero; ordinary resumes
                    # subtract the sealed source even when it carries an old reset flag.
                    base = initial["counters"] if initial and initialization is None else None
                    delta = {key: final["counters"][key] - (base[key] if base else 0) for key in LEARNER_TAIL}
                    for key, value in delta.items():
                        number(value, "checkpoint counter delta " + key, integer=key != "simulated_seconds")
                    for metric, state_key in zip(METRIC_COUNTERS, ("step", "accepted", "rejected", "environment_transitions")):
                        if totals[metric] is not None and totals[metric] != delta[state_key]:
                            raise AuditError("Training rows/checkpoint counters mismatch")
                        totals[metric] = delta[state_key]
            retained_transitions = result.get("retained_checkpoint_RL_transitions")
            if retained_transitions is not None and totals["environment_transitions"] is not None and retained_transitions != totals["environment_transitions"]:
                raise AuditError("Retained transition receipt mismatch")
            attempted = result.get("PPO_optimizer_attempts")
            interactions = result.get("RL_transitions")
            for key, value in (("PPO_optimizer_attempts", attempted), ("RL_transitions", interactions), ("BC_attempts", result.get("BC_attempts"))):
                if value is not None:
                    number(value, key, integer=True)
            for receipt, metric in (("PPO_accepted", "optimizer_accepted"), ("PPO_rejected", "optimizer_rejected")):
                if receipt in result and totals[metric] is not None and result[receipt] != totals[metric]:
                    raise AuditError("Training receipt/actual accepted-rejected mismatch")
            if result.get("BC_attempts") not in (None, 0):
                raise AuditError("Forbidden recorded BC attempts")
            if attempted is not None and usage[identity] is not None and attempted != usage[identity]["optimizer_updates"]:
                raise AuditError("Training attempts/actual resource counter mismatch")
            if attempted is not None and totals["optimizer_attempted"] is not None and attempted < totals["optimizer_attempted"]:
                raise AuditError("Charged attempts smaller than retained attempts")
            if interactions is not None and totals["environment_transitions"] is not None and interactions < totals["environment_transitions"]:
                raise AuditError("Actual interactions smaller than retained transitions")
            if result.get("completed_updates") is not None and path and result["completed_updates"] != len(own):
                raise AuditError("Completed updates/training rows mismatch")
            training.append(dict(job=identity, status=result.get("status"), recorded_cycles=len(own) if path else None,
                completed_updates=result.get("completed_updates"), RL_transitions=interactions,
                PPO_optimizer_attempts=attempted, PPO_accepted=totals["optimizer_accepted"], PPO_rejected=totals["optimizer_rejected"],
                BC_attempts=result.get("BC_attempts"), retained_metrics=totals, checkpoint_delta=delta,
                unretained_optimizer_attempts=attempted-totals["optimizer_attempted"] if attempted is not None and totals["optimizer_attempted"] is not None else None,
                final_checkpoint=final["reference"] if final else None,
                resume=initial["reference"] if initial and initialization is None else None,
                parameter_initialization=initialization,
                counter_baseline="verified_parameter_initialization_zero" if initialization else "sealed_source_delta" if initial else "fresh_zero",
                accepted_rejected_scope="retained_numeric_checkpoint_delta_or_sealed_training_metrics_not_discarded_proposals"))
            if job["state"] == "failed" and (job.get("hard_limit") or job.get("details", {}).get("hard_limit")):
                unsealed.append(unsealed_training_observation(evidence, jobs, fields, job, initial))
        q = evidence.json(job, "qualification.json")
        if mode == "gpu_validate" and q and "trials" in q:
            rows = measured_rows(q["trials"], job, binding=q.get("binding"))
            bank = evidence.json(job, "validated-bank.json", required=True)
            qualifications.extend(qualification_rows(q, bank, rows, job))
            qualification_episodes.extend(rows)
        evaluation = evidence.json(job, "evaluation.json")
        if mode == "gpu_eval" and evaluation:
            reference = evaluation.get("frozen_checkpoint", {})
            frozen = checkpoint(evidence, jobs, fields, reference.get("policy_job"), reference.get("checkpoint"), reference)
            if evaluation.get("contracts") != frozen["manifest"]["contracts"] or evaluation.get("stats_adaptation") is not False or evaluation.get("optimizer_updates") != 0:
                raise AuditError("Frozen evaluation contract/adaptation mismatch")
            rows = measured_rows(evaluation.get("arms"), job, binding=evaluation.get("goal_binding"))
            episodes.extend(rows)
            comparisons.extend(declared_comparisons(evaluation, rows, job))
            evaluations.append(dict(job=identity, frozen_checkpoint=reference, goal_binding=evaluation.get("goal_binding"),
                statuses={arm: trial.get("status") for arm, trial in evaluation["arms"].items()},
                summary=summarize_rows(rows), legacy_comparators=evaluation.get("legacy_comparators"),
                physical_policy_qualification=evaluation.get("physical_policy_qualification")))
        if mode == "native_qual" and (q or result):
            native = q or result
            control = native.get("native_control", config.get("native_control"))
            if control not in ("zero", "positive", "gpu_command_replay", "closed_loop"):
                raise AuditError("Missing explicit Native control source")
            integrated = native.get("integrated_intervals")
            if integrated is not None:
                number(integrated, "integrated Native intervals", integer=True)
                if usage[identity] is not None and integrated != usage[identity]["native_intervals"]:
                    raise AuditError("Native intervals/actual resource counter mismatch")
            closed_loop = native.get("closed_loop_policy_inference") is True
            if closed_loop and (control != "closed_loop" or not native.get("inference_calls")):
                raise AuditError("Native replay/control mislabeled as closed-loop")
            measured, task, measured_task = (native.get(k) for k in ("measured_intervals", "task_intervals", "measured_task_intervals"))
            for key, value in (("measured_intervals", measured), ("task_intervals", task), ("measured_task_intervals", measured_task)):
                if value is not None:
                    number(value, key, integer=True)
            if integrated is not None and measured is not None and measured > integrated:
                raise AuditError("Native measurements exceed integrated intervals")
            if integrated is not None and task is not None and task > integrated:
                raise AuditError("Native task intervals exceed integrated intervals")
            natives.append(dict(job=identity, native_control=control, integrated_intervals=integrated,
                task_intervals=native.get("task_intervals"), measured_intervals=native.get("measured_intervals"),
                closed_loop_policy_inference=closed_loop, full_window_observed=native.get("completed_horizon") is True
                    and integrated == 6250 and measured == 6250 and task == 5000 and measured_task == 5000
                    and native.get("measurement_complete") is True,
                phases=native.get("phases"), quality_totals=native.get("quality_totals"),
                metric_scope="all_measured_task_intervals_including_failed_motion", raw_qualification=native))
        if config.get("operation") == "export" and result:
            actor = evidence.json(job, "portable-policy.json", required=True)
            actor_path = evidence.path(job, "portable-policy.npz")
            abi718(actor.get("contracts", {}))
            reference = actor.get("frozen_checkpoint", {})
            frozen = checkpoint(evidence, jobs, fields, reference.get("policy_job"), reference.get("checkpoint"), reference)
            if (actor.get("schema") != "movement_preparation_portable_actor_v1" or actor.get("controller_id") != ABI
                    or actor["contracts"]["action"]["id"] != ABI
                    or actor.get("portable_policy_sha256") != sha256(actor_path)
                    or actor.get("contracts") != frozen["manifest"]["contracts"]
                    or actor.get("config") != frozen["manifest"]["config"]
                    or actor.get("curriculum") != frozen["manifest"]["curriculum"]
                    or actor.get("normalization_abi") != "movement_preparation_observation_v1"
                    or actor.get("observation_frame") != "physical_noncanonical_V2_suffix"
                    or actor.get("active_actions") != actor["contracts"]["action"]["active_actions"]
                    or actor.get("deterministic") is not True or actor.get("actor_mean_bound") != 2.
                    or actor.get("teacher_targets") is not False or actor.get("imitation") is not False
                    or actor.get("arrays") != ACTOR_SHAPES
                    or actor.get("producer_result_sha256") != jobs[reference["policy_job"]]["details"]["files"]["result.json"]
                    or actor.get("BC_attempts") != 0 or actor.get("stats_adaptation") is not False):
                raise AuditError("Portable movement718 actor metadata/state pin mismatch")
            sources = actor.get("implementation_sources_sha256")
            if not isinstance(sources, dict) or not sources or any(job["sources"].get(k) != v for k, v in sources.items()):
                raise AuditError("Actor archived implementation source pin mismatch")
            scalars = numeric_npz(actor_path, {key: dict(shape=shape, dtype="float32") for key, shape in ACTOR_SHAPES.items()})
            if scalars.get("actor_mean_bound") != 2. or number(scalars.get("stats_count"), "actor stats count") < 0:
                raise AuditError("Invalid numeric actor normalization/bound")
            exports.append(dict(job=identity, frozen_checkpoint=reference, metadata=actor,
                portable_policy_sha256=sha256(actor_path), scope="sealed_metadata_binding_not_inference_or_conformance"))

    by_export = {item["job"]: item for item in exports}
    for item in natives:
        native, job = item["raw_qualification"], jobs[item["job"]]
        control = item["native_control"]
        if control == "closed_loop" and native.get("policy_proof"):
            proof = native["policy_proof"]
            exported = by_export.get(proof.get("export_job"))
            if (not exported or proof.get("observation_size") != 718
                    or proof.get("frozen_checkpoint") != exported["frozen_checkpoint"]
                    or proof.get("portable_files") != {name: jobs[exported["job"]]["details"]["files"][name]
                        for name in ("portable-policy.json", "portable-policy.npz")}):
                raise AuditError("Native actor/export/checkpoint pin mismatch")
        elif item["closed_loop_policy_inference"]:
            raise AuditError("Native closed-loop inference lacks sealed actor proof")
        if control == "gpu_command_replay" and native.get("replay_proof"):
            proof = native["replay_proof"]
            producer = jobs.get(proof.get("source_evaluation"))
            evaluation = evidence.json(producer, "evaluation.json", required=True) if producer else None
            if (not evaluation or producer["state"] != "succeeded" or producer["config"].get("mode") != "gpu_eval"
                    or proof.get("trace_sha256") != producer["details"]["files"].get("traces.npz")
                    or proof.get("frozen_checkpoint") != evaluation.get("frozen_checkpoint")):
                raise AuditError("Native replay source/trace/checkpoint pin mismatch")
        if control in ("closed_loop", "gpu_command_replay") and native.get("policy_proof" if control == "closed_loop" else "replay_proof"):
            reference = (native.get("policy_proof") or native.get("replay_proof"))["frozen_checkpoint"]
            if (job["config"].get("checkpoint_job") != reference["policy_job"]
                    or job["config"].get("checkpoint") != reference["checkpoint"]):
                raise AuditError("Native configured checkpoint differs from executed proof")

    charged = math.fsum(j["charged_runtime_s"] for j in jobs.values())
    opened = [j for j in jobs.values() if j["state"] not in FINAL]
    counter_totals = {}
    for key in COUNTERS:
        known = [identity for identity in jobs if usage[identity] is not None]
        unknown = [identity for identity in jobs if usage[identity] is None]
        counter_totals[key] = dict(actual_known=sum(usage[i][key] for i in known), known_jobs=len(known), unknown_jobs=unknown,
            unknown_reserved_cap=sum(jobs[i]["quota"][key] for i in unknown),
            reserved_total=sum(j["quota"][key] for j in jobs.values()),
            open_reserved_cap=sum(j["quota"][key] for j in opened))
    training_totals = {}
    for key in ("completed_updates", "RL_transitions", "PPO_optimizer_attempts", "PPO_accepted", "PPO_rejected", "BC_attempts"):
        known = [t[key] for t in training if t[key] is not None]
        unknown = [t["job"] for t in training if t[key] is None]
        training_totals[key] = dict(actual_known=sum(known), unknown_jobs=unknown,
            total=sum(known) if not unknown else None)
    report = dict(schema="goal_conditioned_stage2_evidence_analysis_v1", account=str(account),
        authorization_sha256=preservation[str(authorization)], ledger_sha256=preservation[str(ledger)],
        metadata=metadata, lifecycle=lifecycle, lifecycle_files_present=presence,
        historical_pins=pins, historical_pins_verified=len(pins), expected_historical_pin_count=2043,
        historical_pin_count_matches_2043=len(pins) == 2043, preservation_sha256=preservation,
        source_archive_verification=dict(archives_verified=len(archives), archives=archives,
            members_verified=sum(a["member_count"] for a in archives)),
        sealed_files_verified=sealed_files, sealed_bytes_verified=sealed_bytes, artifact_holes=holes,
        total_jobs=len(jobs), job_states=dict(Counter(j["state"] for j in jobs.values())), jobs=job_rows,
        accounting=dict(charged_runtime_s=charged, aggregate_runtime_cap_s=rules.get("aggregate_runtime_s"),
            nominal_unspent_s=rules["aggregate_runtime_s"]-charged if finite(rules.get("aggregate_runtime_s")) else None,
            open_jobs=[j["id"] for j in opened], open_reserved_runtime_s=math.fsum(j["runtime_cap_s"] for j in opened),
            uncertain_jobs=[j["id"] for j in jobs.values() if j["state"] == "uncertain"],
            counters=counter_totals, halt_reason=metadata.get("halt", (stop or {}).get("reason")),
            closed=bool(metadata.get("closed") or presence["CLOSED.json"]),
            scope="persisted_charges_and_known_actuals_not_refunds_or_permission_to_resume"),
        training=training, training_curves=curves, training_totals=training_totals, checkpoints=checkpoints,
        unsealed_training_observations=unsealed,
        unsealed_training_missing_final_receipt_count=sum(item["missing_final_receipt"] for item in unsealed),
        evaluations=evaluations, evaluation_episodes=episodes, evaluation_summary=grouped_rows(episodes),
        qualifications=qualifications, qualification_episodes=qualification_episodes,
        qualification_summary=grouped_rows(qualification_episodes), declared_strategy_comparisons=comparisons,
        native_qualifications=natives, portable_exports=exports,
        native_integrated_intervals=dict(actual_known=sum(n["integrated_intervals"] for n in natives if n["integrated_intervals"] is not None),
            unknown_jobs=[j["id"] for j in jobs.values() if j["config"].get("mode") == "native_qual"
                and not any(n["job"] == j["id"] and n["integrated_intervals"] is not None for n in natives)]),
        resource_limits={k: rules.get(k) for k in ("aggregate_cpu_tree_rss_bytes", "gpu_vram_bytes", "system_available_reserve_bytes",
            "max_gpu_temperature_c", "checkpoint_reserve_s")},
        readiness=dict(stage3_ready=False, training_continue_authorized=False, policy_selection_authorized=False,
            naturalness_win_demonstrated=False, native_conformance_demonstrated=False),
        limitations=["All saved failed rows remain in denominators; absent fields are unknown, never zero-filled.",
            "Positive/zero qualification is not PPO qualification. Training tail rows are not frozen evaluation episodes.",
            "Native command replay is not closed-loop inference; partial windows are not full-window evidence.",
            "Quality phases and declared matched eligible comparisons are measurements, not new scientific claims.",
            "Accepted/rejected counts describe retained state or saved metrics; unretained attempts remain separate.",
            "Historical pins are byte-checked, never opened as SQL. Source archives are never executed or compared to live code.",
            "No account STOP/closure, selection, execution authority, or budget is changed by analysis."])
    verify_preservation(report)
    return report


def learning_svg(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300">',
        '<rect width="900" height="300" fill="white"/>',
        '<text x="30" y="25">Saved training reward only; not qualification; missing values are gaps</text>']
    values = [r["metrics"]["mean_reward"] for r in rows if finite(r.get("metrics", {}).get("mean_reward"))]
    low, high = (min(values), max(values)) if values else (0., 1.)
    for job in sorted({r["job"] for r in rows}):
        own, points = [r for r in rows if r["job"] == job], []
        for i, row in enumerate([*own, {}]):
            value = row.get("metrics", {}).get("mean_reward")
            if finite(value):
                points.append(f"{30+840*i/max(1,len(own)-1):.3f},{260-210*(value-low)/max(1e-12,high-low):.3f}")
            elif points:
                svg.append(f'<polyline data-job="{escape(job, quote=True)}" points="{" ".join(points)}" fill="none" stroke="#245e87"/>')
                points = []
    return "\n".join([*svg, "</svg>", ""])


def write_analysis(report, output):
    """Explicit exclusive publication; only a fresh direct analysis-* directory."""
    account, output = checked(report["account"], directory=True), Path(output).absolute()
    if (output != output.resolve() or output.parent != account or not output.name.startswith("analysis-")
            or output.exists() or output.is_symlink() or output.name in {j["id"] for j in report["jobs"]}):
        raise AuditError("Require a new direct analysis-* output directory")
    verify_preservation(report)
    documents = {"report.json": json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
                 "learning-curve.svg": learning_svg(report["training_curves"])}
    for name, rows in (("training.csv", report["training"]), ("training-curves.csv", report["training_curves"]),
            ("evaluation.csv", report["evaluation_episodes"]), ("evaluation-summary.csv", report["evaluation_summary"]),
            ("qualification.csv", report["qualifications"]), ("qualification-episodes.csv", report["qualification_episodes"])):
        stream = io.StringIO(newline="")
        fields = list(dict.fromkeys(["job", *(k for row in rows for k in row)]))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, allow_nan=False) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
        documents[name] = stream.getvalue()
    output.mkdir()
    for name, document in documents.items():
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(document)
    verify_preservation(report)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", type=Path, default=RUNS)
    parser.add_argument("--authorization", type=Path, default=AUTH)
    parser.add_argument("--output", type=Path, help="Explicit new direct ACCOUNT/analysis-* directory")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.account, args.authorization)
        if args.output:
            write_analysis(report, args.output)
        print(json.dumps(dict(total_jobs=report["total_jobs"], ledger_sha256=report["ledger_sha256"],
            output=str(args.output) if args.output else None), sort_keys=True))
    except (AuditError, OSError, ValueError, TypeError, KeyError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, "Goal-conditioned Stage2 analysis failed: " + str(exc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
