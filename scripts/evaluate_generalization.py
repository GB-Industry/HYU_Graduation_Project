#!/usr/bin/env python3
"""Preregistered, evaluation-only held-out comparison; never trains or replays.

Use the historical absolute .venv/bin/python with PYTHONPATH=<active>/src:<active>
and PYTHONDONTWRITEBYTECODE=1. --plan freezes inputs without loading checkpoints
or constructing native environments. Native dispatch additionally requires
--authorize-native. Deterministic argmax readouts are offline diagnostics on the
actual stochastic trajectory, NOT additional deterministic native episodes.

Config: eight ordered {id, category, profile, task} case dictionaries accepted by
EvaluationCase.from_dict, seeds [9301,9302,9303,9304], workers=4, max_wall_s=14400,
max_rss_gib=8, episode_timeout_s=1800. Other preregistration metadata is retained.
Distances are m, physical/wall durations s, RSS bytes (GiB = 1024**3), entropy nats.
Quality metrics retain the quality producer's units, counts and denominators;
source settling and action intervals, fresh and applied forces stay separate.

Workers stream fsynced pre-action/result JSONL and publish an atomic episode JSON
BEFORE returning a small receipt. At most four jobs are dispatched. The parent
samples its entire live descendant RSS every second, including hung native calls.
Wall reservations are written before dispatch and refunded only after orderly
shutdown; an interrupted session spends its entire remaining reservation. Resume
never retries a dispatched job, adopts a native state, or drops a failed case.
Native dispatch stops 60 s early for cleanup, aggregation and publication. Final
wall evidence is sampled after publication, including previous sessions; slow
publication/timing-seal I/O invalidates success if it crosses the four-hour cap.
"""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import importlib
from importlib import metadata
import json
import math
import multiprocessing as mp
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ACTIVE_SOURCE_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path("/home/yuchan/Desktop/project/boulder_prototype-stage6")
RUNTIME_PYTHON = ARTIFACT_ROOT / ".venv/bin/python"
BASELINE_COMMIT = "10d438d97df51e22298f8a756e5e72749de3faf0"
POLICIES = ("bc", "ppo", "scratch", "random")
REFERENCES = ("route_A", "route_B")
SEEDS = (9301, 9302, 9303, 9304)
ROUTES = {
    "route_A": (("RIGHT_HAND", "reach_target"), ("LEFT_FOOT", "foot_target"),
                ("LEFT_HAND", "left_reach_target")),
    "route_B": (("LEFT_HAND", "left_reach_target"), ("RIGHT_FOOT", "right_foot_target"),
                ("RIGHT_HAND", "reach_target")),
}
BC_STATUS = "ACTOR_ONLY_BEHAVIOR_CLONED_NOT_PPO_TRAINED"
PPO_STATUS = "BC_INITIALIZED_PPO"
SHAPES = {"action_mask": (37,), "contacts": (4, 10), "control": (25,),
          "control_reference": (32,), "feet": (2, 5), "hands": (2, 6),
          "holds": (9, 12), "motor_limits": (25,), "observation_valid": (1,),
          "profile": (14,), "progress": (4,), "qpos": (32,), "qvel": (31,),
          "warmstart": (31,)}
BINARY_KEYS = {"action_mask", "contacts", "observation_valid"}
ARCHIVES = {
    "bc": ("profile-learning-bc/bc.zip", 0,
           "c70169bad2e7440f8f50d737120d1d23ecd5942de8d55a5a34dfdc71553c5e21"),
    "ppo": ("profile-learning-ppo/model_256.zip", 256,
            "6cceb572f7fa02a1ea8f9e53d2250ebc812bac88fae27ba8ed71af90eaf1a69b"),
    "scratch": ("stage6b-ppo-pilot/model_1024.zip", 1024,
                "dd6f82d1f7589e8e7cf03f34eb186ee09ba50d69149cc947c111539310f63ddc"),
}
PROVENANCE_SHA256 = {
    "outputs/profile-learning-bc/bc.json": "2e6839a21b3ddbdd61243dbb28fd660f999df9fb5d5dfcbb18cdc48b3a1e3bde",
    "outputs/profile-learning-ppo/checkpoint_256.json": "3c0971bb647f8bcb343c9874d5ccd8317ed35364e6a37698831a94a097531c6c",
    "outputs/stage6b-ppo-pilot/checkpoint_1024.json": "1c5f5278aadd45c6db9108e6f6c098e2e4b78f4029806530d853de769042b9dc",
}
METRICS = ("return", "pelvis_gain_m", "com_gain_m", "native_duration_s", "native_intervals",
           "source_native_intervals", "source_duration_s", "action_count", "rejections",
           "invalid_actions", "contact_invalid_decisions", "physical_failure", "large_fall")
_MODELS = {}
FINALIZATION_RESERVE_S = 60.


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid)


def atomic_write(path, value, *, exclusive=False, text=False):
    """Same fsync/link publication contract as the historical evidence writer."""
    path = checked_path(path)
    payload = value if text else json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def checked_path(path, root=None):
    path = Path(path).absolute()
    if path.resolve() != path or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"Symlink/noncanonical path forbidden: {path}")
    if root is not None and not path.is_relative_to(Path(root)):
        raise ValueError(f"Path escapes declared root: {path}")
    return path


def runtime_guard(active_source_root=ACTIVE_SOURCE_ROOT, artifact_root=ARTIFACT_ROOT):
    active, baseline = checked_path(active_source_root), checked_path(artifact_root)
    if active == baseline or not active.is_dir() or not baseline.is_dir():
        raise RuntimeError("Independent existing active-source and artifact roots required")
    if Path(sys.executable).absolute() != RUNTIME_PYTHON or Path(sys.prefix).absolute() != RUNTIME_PYTHON.parents[1]:
        raise RuntimeError(f"Use the read-only historical runtime: {RUNTIME_PYTHON}")
    declared = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if str(active / "src") not in declared or str(active) not in declared:
        raise RuntimeError("Explicit PYTHONPATH must contain active/src and active root")
    package = importlib.import_module("boulder_v1")
    expected = active / "src/boulder_v1/__init__.py"
    if checked_path(package.__file__) != expected:
        raise RuntimeError("boulder_v1 package file does not resolve to active/src")
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("boulder_v1.", "scripts.")) and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(active):
                raise RuntimeError(f"Imported module outside active source root: {name}")
    return {"python": str(RUNTIME_PYTHON), "package_file": str(expected), "device": "cpu",
            "python_version": sys.version, "dependencies": {name: metadata.version(name) for name in
            ("numpy", "mujoco", "gymnasium", "torch", "stable-baselines3", "sb3-contrib", "psutil",
             "matplotlib", "cloudpickle")}}


def validate_config(config):
    if not isinstance(config, dict) or not isinstance(config.get("cases"), list) or len(config["cases"]) != 8:
        raise ValueError("Declare all eight ordered candidate cases")
    ids = []
    for case in config["cases"]:
        if (not isinstance(case, dict) or set(case) != {"id", "category", "profile", "task"}
                or any(not isinstance(case[k], str) or not case[k].strip() for k in ("id", "category"))
                or not isinstance(case["profile"], dict) or not isinstance(case["task"], dict)):
            raise ValueError("Each case requires exactly id/category/profile/task dictionaries")
        ids.append(case["id"])
    if len(set(ids)) != 8:
        raise ValueError("Case IDs must be unique; never silently drop cases")
    seeds = config.get("seeds")
    if (not isinstance(seeds, list) or any(type(s) is not int or not 0 <= s + 100003 * 7 < 2**32 for s in seeds)
            or seeds != list(SEEDS)):
        raise ValueError("Use fixed action seeds 9301..9304 with unsigned shifted case seeds")
    for key, expected in (("workers", 4), ("max_wall_s", 14400), ("max_rss_gib", 8), ("episode_timeout_s", 1800)):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
            raise ValueError(f"Fixed safety limit required: {key}={expected}")
    value_sha(config)
    return config


def job_matrix(config, suite="all"):
    validate_config(config)
    if suite not in ("all", "witnesses", "policies"):
        raise ValueError("Unknown suite")
    jobs = []
    for index in range(8):
        if suite != "policies":
            jobs.extend((name, index, SEEDS[0]) for name in REFERENCES)
        if suite != "witnesses":
            jobs.extend((name, index, seed) for name in POLICIES for seed in config["seeds"])
    return jobs


def freeze_core(active, baseline, files):
    """Bind existing files to Git blob bytes, not the mutable worktree HEAD."""
    result = subprocess.run(["git", "ls-tree", "-r", BASELINE_COMMIT, "--", "src", "scripts", "tests",
                             "requirements.txt", "requirements-ppo.in", "requirements-ppo.lock", "pyproject.toml",
                             "configs/ppo_pilot.json"], cwd=baseline, check=True, capture_output=True, text=True)
    core = {}
    for line in result.stdout.splitlines():
        header, name = line.split("\t", 1)
        mode, kind, oid = header.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise RuntimeError("Unexpected baseline file type")
        for root in (baseline, active):
            path = checked_path(root / name, root)
            data = path.read_bytes()
            if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != oid:
                raise RuntimeError(f"Existing baseline/active file changed from {BASELINE_COMMIT}: {path}")
            files[str(path)] = hashlib.sha256(data).hexdigest()
        if name.startswith("src/"):
            core[name] = files[str(active / name)]
    actual = {str(p.relative_to(active)) for p in (active / "src").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")}
    if len(core) != 35 or set(core) != actual:
        raise RuntimeError("Expected exactly the original 35 package files")
    return core


def freeze_artifacts(baseline, active, files, core):
    """Resolve old absolute declarations verbatim; no ROOT mutation/path remapping."""
    def bind(path, expected=None):
        path = checked_path(path, baseline)
        digest = file_sha(path)
        if expected is not None and digest != expected:
            raise RuntimeError(f"Artifact provenance/hash mismatch: {path}")
        files[str(path)] = digest
        return digest

    def document(path):
        bind(path, PROVENANCE_SHA256.get(str(path.relative_to(baseline))))
        return read_json(path)

    def sources(mapping):
        if not mapping:
            raise RuntimeError("Missing producer source declarations")
        for name, digest in mapping.items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise RuntimeError("Unsafe relative producer path")
            bind(baseline / name, digest)
            path = checked_path(active / name, active)
            if file_sha(path) != digest:
                raise RuntimeError(f"Active existing producer changed: {name}")
            files[str(path)] = digest

    bc_run = baseline / "outputs/profile-learning-bc"
    bc, bc_config, bc_report = (document(bc_run / n) for n in ("bc.json", "manifest.json", "report.json"))
    if (any(d.get("status") != BC_STATUS for d in (bc, bc_config, bc_report))
            or bc_config.get("observation_schema") != 2 or bc.get("model") != "bc.zip"
            or bc.get("manifest_sha256") != files[str(bc_run / "manifest.json")]
            or bc.get("report_sha256") != files[str(bc_run / "report.json")]
            or any(type(bc.get(k)) is not int or bc[k] != 0 for k in
                   ("ppo_num_timesteps", "ppo_updates", "ppo_optimizer_states", "new_ppo_initial_num_timesteps_expected",
                    "new_ppo_initial_updates_expected"))
            or any(bc_report.get(k) != 0 for k in ("ppo_num_timesteps", "ppo_updates", "ppo_optimizer_states", "native_steps"))
            or (bc_report.get("rows"), bc_report.get("trajectories"), bc_report.get("cells")) != (42, 14, 9)
            or not bc.get("actor_sha256") or bc["actor_sha256"] != bc_report.get("hashes_after", {}).get("actor_sha256")
            or bc.get("critic_before_sha256") != bc.get("critic_after_sha256")
            or bc.get("critic_after_sha256") != bc_report.get("hashes_after", {}).get("critic_sha256")
            or bc["actor_sha256"] == bc_report.get("hashes_before", {}).get("actor_sha256")):
        raise RuntimeError("Invalid actor-only zero-PPO BC provenance")
    sources(bc_config["frozen"]["source_hashes"])
    dataset = bc_config["frozen"]["dataset"]
    data_path = checked_path(dataset["path"], baseline)
    bind(data_path, dataset["sha256"])
    sources(dataset["source_hashes"])
    if ({k: v for k, v in dataset["source_hashes"].items() if k.startswith("src/")} != core
            or bc.get("dataset_sha256") != dataset["sha256"] or bc_report.get("dataset_sha256") != dataset["sha256"]):
        raise RuntimeError("BC dataset/original core35 mismatch")
    for name, digest in dataset["evidence_hashes"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise RuntimeError("Unsafe dataset evidence path")
        path = data_path.parent / name
        bind(path, digest)
        if name not in ("manifest.json", "report.json"):
            episode = read_json(path)
            if episode.get("goal_reached") is not True or episode.get("data_valid") is not True or episode.get("error") is not None:
                raise RuntimeError("Invalid successful demonstration evidence")
    data_manifest, data_report = (document(data_path.parent / n) for n in ("manifest.json", "report.json"))
    if (any(data_report.get(k) is not True for k in ("complete", "data_valid", "source_hashes_stable",
            "evidence_hashes_stable", "independent_spawned_workers", "metadata_excluded_from_actor"))
            or data_report.get("errors") != [] or data_report.get("episodes") != 14
            or data_report.get("native_goal_count") != 14 or data_report.get("dataset_sha256") != dataset["sha256"]
            or data_report.get("source_hashes_end") != dataset["source_hashes"]
            or data_report.get("manifest_sha256") != files[str(data_path.parent / "manifest.json")]):
        raise RuntimeError("Incomplete BC dataset provenance")
    for name, digest in data_manifest["frozen"]["evidence_hashes"].items():
        bind(Path(name) if Path(name).is_absolute() else baseline / name, digest)
    initial = bc_config["frozen"]["initial"]
    initial_path = checked_path(initial["path"], baseline)
    bind(initial_path, initial["sha256"])
    bind(initial_path.with_suffix(".json"), initial["provenance_sha256"])
    bind(initial_path.parent / "manifest.json", initial["manifest_sha256"])
    if bc.get("initial_sha256") != initial["sha256"]:
        raise RuntimeError("BC original initialization mismatch")
    checkpoints, absent = {}, []
    for policy, (name, n, sha) in ARCHIVES.items():
        path = baseline / "outputs" / name
        bind(path, sha)
        run = path.parent
        if policy == "bc":
            if bc.get("model_sha256") != sha:
                raise RuntimeError("BC archive differs from immutable provenance")
            checkpoints[policy] = {"path": str(path), "sha256": sha, "decisions": n, "status": BC_STATUS,
                "actor_sha256": bc["actor_sha256"], "critic_sha256": bc["critic_after_sha256"],
                "dataset_sha256": dataset["sha256"], "initial_sha256": initial["sha256"]}
            continue
        config, ledger, state = (document(run / x) for x in ("manifest.json", "ledger.json", f"checkpoint_{n}.json"))
        validate_checkpoint_provenance(policy, n, sha, files[str(run / "manifest.json")],
                                       files[str(run / f"checkpoint_{n}.json")], state, ledger)
        frozen = config["frozen"]
        old_core = frozen["core_hashes" if policy == "ppo" else "source_hashes"]
        if {k: v for k, v in old_core.items() if k.startswith("src/")} != core:
            raise RuntimeError("Historical checkpoint core35 mismatch")
        sources(old_core)
        checkpoint = {"path": str(path), "sha256": sha, "decisions": n,
                      "updates": int(state["metrics"]["train/n_updates"]), "status": None}
        if policy == "ppo":
            report = document(run / "report.json")
            validate_finalized_ppo(config, ledger, report, dataset["sha256"], ARCHIVES["bc"][2])
            sources(frozen["integration_hashes"])
            for name, digest in frozen["file_hashes"].items():
                if not Path(name).is_absolute():
                    raise RuntimeError("Historical PPO file path must remain absolute")
                bind(name, digest)
            if frozen.get("python") != sys.version or any(metadata.version(k) != v for k, v in frozen["dependencies"].items()):
                raise RuntimeError("Historical PPO runtime/dependencies changed")
            checkpoint.update(status=PPO_STATUS, bc_model_sha256=ARCHIVES["bc"][2],
                              dataset_sha256=dataset["sha256"], initial_sha256=initial["sha256"])
            for name in ("safety_stop.json", "degradation_stop.json"):
                marker = run / name
                if marker.exists() or marker.is_symlink():
                    raise RuntimeError("Finalized PPO has a forbidden stop marker")
                absent.append(str(marker))
        checkpoints[policy] = checkpoint
    return checkpoints, absent


def validate_checkpoint_provenance(policy, n, sha, config_sha, state_sha, state, ledger):
    expected = 256 if policy == "ppo" else 1024
    reference = {"decisions": n, "state": f"checkpoint_{n}.json", "state_sha256": state_sha}
    if (n != expected or ledger.get("cap") != 1024 or ledger.get("latest_checkpoint") != reference
            or any(type(ledger.get(k)) is not int or ledger[k] != n for k in
                   ("decisions_consumed", "decisions_acknowledged", "decisions_completed"))
            or "pending" not in ledger or ledger["pending"] is not None or ledger.get("interrupted_batches") != []
            or state.get("updated") is not True or state.get("native_state_saved") is not False
            or state.get("exact_trajectory_resume") is not False or state.get("model") != f"model_{n}.zip"
            or state.get("model_sha256") != sha or state.get("manifest_sha256") != config_sha
            or any(type(state.get(k)) is not int or state[k] != n for k in
                   ("decisions", "decisions_completed", "model_num_timesteps"))):
        raise RuntimeError("Invalid authoritative immutable checkpoint ledger/flags/counts")
    metrics = state.get("metrics", {})
    if (metrics.get("decisions") != n or metrics.get("numeric_checks_passed") is not True
            or metrics.get("mask_decisions_checked") != 128 or type(metrics.get("optimizer_steps")) is not int
            or metrics["optimizer_steps"] <= 0 or metrics.get("train/n_updates") != (6 if n == 256 else 24)
            or policy == "ppo" and metrics.get("degradation_stop") is not False):
        raise RuntimeError("Checkpoint lacks finalized numeric/optimizer checks")


def validate_finalized_ppo(config, ledger, report, dataset_sha, bc_sha):
    if (config.get("kind") != "PROFILE_BC_INITIALIZED_MASKABLE_PPO" or config.get("observation_schema") != 2
            or config.get("planned_decisions") != 256 or config.get("authorized_max_decisions") != 1024
            or config.get("bc_warmstart", {}).get("sha256") != bc_sha
            or config.get("frozen", {}).get("dataset", {}).get("sha256") != dataset_sha
            or report.get("status") != "PLANNED_LIMIT_REACHED" or "error" not in report or report["error"] is not None
            or report.get("degradation_reason") is not None or report.get("safety_stop") is not None
            or report.get("ledger") != ledger or report.get("latest_checkpoint") != ledger["latest_checkpoint"]
            or report.get("planned_decisions") != 256 or report.get("authorized_max_decisions") != 1024
            or report.get("resume_permitted") is not False or report.get("retry") is not False
            or report.get("telemetry", {}).get("actual_completed_decisions") != 256
            or report.get("telemetry", {}).get("partial_jsonl_lines") != 0
            or report.get("bc_warmstart", {}).get("bc_model_sha256") != bc_sha
            or report.get("bc_warmstart", {}).get("dataset_sha256") != dataset_sha):
        raise RuntimeError("PPO requires the authoritative clean finalized 256-decision report")
    resources = report.get("resources", {})
    if (any(k not in resources or resources[k] is not None for k in ("failure", "persistence_error"))
            or any(type(resources.get(k)) not in (int, float) or not math.isfinite(resources[k]) or resources[k] < 0
                   for k in ("wall_s", "peak_rss_bytes", "cpu_user_s", "cpu_system_s"))
            or resources["peak_rss_bytes"] > 8 * 1024**3
            or resources["wall_s"] >= config["frozen"]["config"]["max_wall_hours"] * 3600):
        raise RuntimeError("Unsafe finalized PPO resource evidence")


def build_manifest(config_path, artifact_root, active_source_root, output):
    active, baseline = checked_path(active_source_root), checked_path(artifact_root)
    config_path = checked_path(config_path, active)
    config = validate_config(read_json(config_path))
    runtime = runtime_guard(active, baseline)
    files = {str(config_path): file_sha(config_path)}
    core = freeze_core(active, baseline, files)
    checkpoints, absent = freeze_artifacts(baseline, active, files, core)
    producers = ("scripts/evaluate_generalization.py", "tests/test_generalization_evaluation.py",
                 "scripts/evaluation_support.py", "tests/test_evaluation_support.py")
    for name in producers:
        path = checked_path(active / name, active)
        files[str(path)] = file_sha(path)
    # Only the quality producer is a new integration dependency. Do not freeze
    # other agents' new scripts or import any actor in this preregistration path.
    from scripts.evaluation_support import EvaluationCase
    for case in config["cases"]:
        EvaluationCase.from_dict(case | {"scope": "held_out"})
    manifest = {"kind": "FROZEN_HELDOUT_GENERALIZATION", "schema": 1, "baseline_commit": BASELINE_COMMIT,
        "active_source_root": str(active), "artifact_root": str(baseline), "output_root": str(output),
        "config_path": str(config_path), "case_config_sha256": files[str(config_path)], "config": config,
        "files_sha256": files, "package_core35": core, "checkpoints": checkpoints, "absent_paths": absent,
        "runtime": runtime, "stack_sha256": value_sha(runtime), "producer_sha256": {
            name: files[str(active / name)] for name in producers},
        "policies": list(POLICIES), "references": {name: [list(move) for move in route] for name, route in ROUTES.items()},
        "requested_episodes": 144,
        "max_decisions": 1584, "source_settling_s_per_episode": 2., "timestep_s": .002,
        "finalization_reserve_s": FINALIZATION_RESERVE_S,
        "prediction_deterministic": False, "deterministic_diagnostic": "argmax at recorded stochastic states only",
        "seed_scope": "action RNG only; seed + 100003 * case_index for all arms; deterministic native reset",
        "eval_only": True, "training_ready": False, "training_authorized": False,
        "native_state_adoption": False, "naturalness_claimed": False, "unique_optimal_route_claimed": False,
        "instrumentation": "quality source/actions streaming; original PilotEnv native/fatigue guards; CPU threads=1; "
            "one private warning cwd per episode; RSS sums live parent/descendants (shared pages counted per PID); "
            "1s polling; 5s graceful shutdown then terminate/kill and OS-level death verification; "
            "write-ahead wall reservation spends unclean-session remainder, never refunds uncertain work"}
    validate_freeze(manifest)
    return manifest


def validate_freeze(manifest, *, header=False):
    for name, sha in manifest["files_sha256"].items():
        if file_sha(checked_path(name)) != sha:
            raise RuntimeError(f"Frozen input changed: {name}")
    for name in manifest["absent_paths"]:
        if Path(name).exists() or Path(name).is_symlink():
            raise RuntimeError(f"Forbidden historical stop marker: {name}")
    if runtime_guard(manifest["active_source_root"], manifest["artifact_root"]) != manifest["runtime"]:
        raise RuntimeError("Frozen runtime stack changed")
    if header and read_json(checked_path(Path(manifest["output_root"]) / "manifest.json")) != manifest:
        raise RuntimeError("Exclusive manifest changed")


def actor_snapshot(observation, mask):
    import numpy as np
    if not isinstance(observation, dict) or set(observation) != set(SHAPES):
        raise RuntimeError("Actor requires exactly the original schema-2 fields; no oracle metadata")
    for key, shape in SHAPES.items():
        values = observation[key]
        if (not isinstance(values, np.ndarray) or values.shape != shape
                or values.dtype != np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
                or not np.isfinite(values).all() or key in BINARY_KEYS and not np.isin(values, (0, 1)).all()):
            raise RuntimeError(f"Invalid original actor field: {key}")
    mask = np.asarray(mask)
    if (mask.shape != (37,) or not np.isin(mask, (0, 1)).all() or not mask.any()
            or observation["observation_valid"][0] != 1 or not np.array_equal(observation["action_mask"], mask)):
        raise RuntimeError("Invalid/terminal observation or mismatched/all-zero structural mask")
    return {k: v.tolist() for k, v in observation.items()}, mask.astype(bool).tolist()


def probability_diagnostics(probabilities, mask):
    import numpy as np
    p, mask = np.asarray(probabilities), np.asarray(mask, dtype=bool)
    if (p.shape != (37,) or mask.shape != (37,) or not mask.any() or not np.isfinite(p).all()
            or (p < 0).any() or (p[~mask] != 0).any() or not math.isclose(float(p.sum()), 1., abs_tol=1e-6)):
        raise RuntimeError("Invalid finite masked probabilities")
    entropy = -sum(float(x) * math.log(float(x)) for x in p if x > 0)
    if not math.isfinite(entropy) or not 0 <= entropy <= math.log(int(mask.sum())) + 1e-6:
        raise RuntimeError("Invalid policy entropy")
    return {"masked_probabilities": p.tolist(), "entropy_nats": entropy,
            "deterministic_action_index": int(p.argmax()), "deterministic_scope": "offline argmax, not native trajectory"}


class EvaluationPolicy:
    """No case/env/reference objects are accepted by the learned actor interface."""

    def __init__(self, name, checkpoint=None):
        if name not in POLICIES:
            raise ValueError("Unknown policy")
        self.name, self.model, self.loaded_timesteps = name, None, None
        self.hashes, self.cache_hit = None, False
        if name == "random":
            return
        import torch
        from sb3_contrib import MaskablePPO
        from scripts.train_profile_bc import policy_hashes, validate_policy
        torch.set_num_threads(1)
        path = checked_path(checkpoint["path"])
        if file_sha(path) != checkpoint["sha256"]:
            raise RuntimeError("Archive changed before trusted deserialization")
        key = (str(path), checkpoint["sha256"])
        self.cache_hit = key in _MODELS
        if not self.cache_hit:
            _MODELS[key] = MaskablePPO.load(str(path), env=None, device="cpu")
        self.model = _MODELS[key]
        validate_policy(self.model)
        self.model.policy.set_training_mode(False)
        self.hashes = policy_hashes(self.model)
        validate_loaded_model(name, self.model, checkpoint, self.hashes)
        self.loaded_timesteps = self.model.num_timesteps

    def start_episode(self, seed):
        import numpy as np
        self.rng = np.random.default_rng(seed)
        if self.model is not None:
            import torch
            torch.manual_seed(seed)

    def probabilities(self, observation, mask):
        """Readout without RNG consumption, also usable by an independent audit."""
        import numpy as np
        actor_snapshot(observation, mask)
        if self.model is None:
            p = np.asarray(mask, dtype=float) / np.count_nonzero(mask)
        else:
            import torch
            with torch.no_grad():
                tensors, _ = self.model.policy.obs_to_tensor(observation)
                p = self.model.policy.get_distribution(tensors, action_masks=mask).distribution.probs.detach().cpu().numpy().reshape(-1)
        probability_diagnostics(p, mask)
        return p.tolist()

    def act(self, observation, mask):
        import numpy as np
        p = self.probabilities(observation, mask)
        if self.model is None:
            action = int(self.rng.choice(np.flatnonzero(mask)))
        else:
            # Only original observation + unchanged native mask reach predict.
            raw, _ = self.model.predict(observation, deterministic=False, action_masks=mask)
            raw = np.asarray(raw)
            if raw.size != 1 or not np.issubdtype(raw.dtype, np.integer):
                raise RuntimeError("Policy did not return one integer action")
            action = int(raw.item())
        diagnostics = probability_diagnostics(p, mask)
        if not 0 <= action < 37 or not mask[action]:
            raise RuntimeError("Policy violated structural mask")
        return action, diagnostics


def validate_loaded_model(name, model, checkpoint, hashes):
    n = {"bc": 0, "ppo": 256, "scratch": 1024}[name]
    updates, optimizer = getattr(model, "_n_updates", None), model.policy.optimizer.state
    if (type(model.num_timesteps) is not int or model.num_timesteps != n
            or type(checkpoint["decisions"]) is not int or checkpoint["decisions"] != n
            or type(updates) is not int or updates != (0 if name == "bc" else checkpoint["updates"])
            or bool(optimizer) is (name == "bc")):
        raise RuntimeError("Loaded archive timesteps/updates/optimizer disagree with frozen metadata")
    if name == "bc":
        metadata_ = getattr(model, "bc_metadata", {})
        if (getattr(model, "bc_status", None) != BC_STATUS or checkpoint.get("status") != BC_STATUS
                or hashes["actor_sha256"] != checkpoint["actor_sha256"]
                or hashes["critic_sha256"] != checkpoint["critic_sha256"]
                or metadata_.get("status") != BC_STATUS or metadata_.get("dataset_sha256") != checkpoint["dataset_sha256"]
                or metadata_.get("initial_sha256") != checkpoint["initial_sha256"]
                or metadata_.get("new_ppo_initial_num_timesteps_expected") != 0):
            raise RuntimeError("Loaded BC actor hash/status/zero-PPO dataset metadata mismatch")
    elif name == "ppo":
        expected = {"status": PPO_STATUS, "bc_model_sha256": checkpoint["bc_model_sha256"],
                    "dataset_sha256": checkpoint["dataset_sha256"], "initial_sha256": checkpoint["initial_sha256"],
                    "ppo_num_timesteps": 256}
        if (checkpoint.get("status") != PPO_STATUS or getattr(model, "bc_status", None) != PPO_STATUS
                or getattr(model, "bc_metadata", None) != expected):
            raise RuntimeError("Loaded PPO BC_INITIALIZED_PPO metadata mismatch")
    elif getattr(model, "bc_status", None) is not None or getattr(model, "bc_metadata", None) is not None:
        raise RuntimeError("Scratch archive incorrectly labeled BC")


def episode_key(job):
    policy, index, seed = job
    return f"{policy}-case{index:02d}-seed{seed}"


def episode_identity(manifest, job):
    policy, index, seed = job
    checkpoint = manifest["checkpoints"].get(policy, {})
    return {"manifest_sha256": value_sha(manifest), "policy": policy, "case_index": index,
            "case_id": manifest["config"]["cases"][index]["id"], "seed": seed,
            "action_seed": seed + 100003 * index, "checkpoint_sha256": checkpoint.get("sha256"),
            "checkpoint_decisions": checkpoint.get("decisions")}


def stream_event(path, event):
    with checked_path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def finish_episode(source, traces, info, stop_reason):
    """A local witness stop is not a fabricated native terminal observation."""
    if "pilot_episode" in info:
        return dict(info["pilot_episode"])
    if not traces:
        return None
    row = traces[-1]
    return {"evidence_valid": True, "goal_reached": bool(row["goal_reached"]), "action_count": len(traces),
        "action_labels": [t["action_label"] for t in traces], "return": sum(t["reward"] for t in traces),
        "pelvis_gain_m": row["pelvis_gain_m"], "com_gain_m": row["com_gain_m"],
        "native_duration_s": sum(t["action_duration_s"] for t in traces),
        "native_intervals": sum(t["native_intervals"] for t in traces),
        "source_native_intervals": source["source_native_steps"], "source_duration_s": 2.,
        "physical_failure": any(t["physical_failure"] for t in traces), "large_fall": any(t["large_fall"] for t in traces),
        "rejections": sum(t["preexecution_rejection"] and not t["invalid_action"] for t in traces),
        "invalid_actions": sum(t["invalid_action"] for t in traces),
        "contact_invalid_decisions": sum(t["contact_invalid"] for t in traces),
        "initial": source["initial"], "final": row["after"], "termination_reason": stop_reason,
        "native_terminal": bool(row["terminated"] or row["truncated"])}


def validate_quality(quality, action_intervals):
    if not isinstance(quality, dict) or quality.get("enabled") is not True or quality.get("available") is not True:
        raise RuntimeError("Native_Quality unavailable/invalid; never silently omit instrumentation")
    for phase, expected in (("source", 1000), ("actions", action_intervals)):
        bucket = quality.get(phase, {})
        if (bucket.get("native_intervals") != expected or bucket.get("fatigue_updates") != expected
                or not math.isclose(bucket.get("duration_s", -1), expected * .002, abs_tol=1e-8)):
            raise RuntimeError(f"Quality and independent PilotEnv native counts disagree: {phase}")


def source_admission_evidence(env, failure=None):
    """Read only explicit factory/native results, never infer rejection from errors."""
    declared = getattr(failure, "source_admission", None)
    if isinstance(declared, dict) and type(declared.get("admitted")) is bool:
        return {"kind": "factory_source_admission", "admitted": declared["admitted"],
                "reason": str(declared.get("reason", ""))}
    base = getattr(getattr(env, "env", None), "unwrapped", None)
    native = getattr(base, "initial_static", None)
    if isinstance(native, dict) and type(native.get("success")) is bool:
        return {"kind": "native_initial_static", "admitted": native["success"],
                "reason": str(native.get("reason", ""))}
    return None


def evaluate_episode(manifest, job):
    """Fresh env per job, fixed immutable case; no resume or state adoption here."""
    output = Path(manifest["output_root"])
    key, identity = episode_key(job), episode_identity(manifest, job)
    path = output / "episodes" / f"{key}.json"
    workspace = checked_path(output / "workers" / key, output)
    workspace.mkdir(exist_ok=False)
    os.chdir(workspace)
    started = time.monotonic()
    source = source_quality = episode_quality = initial = actor = env = None
    traces, info, error, stop, source_valid, dispatched = [], {}, None, None, None, 0
    admission, failure_kind, stage, reset_attempted = None, None, "preflight", False
    try:
        validate_freeze(manifest, header=True)
        from scripts.evaluation_support import DeclaredEvaluationEnv, EvaluationCase
        from scripts.ppo_pilot_support import evidence_value
        from boulder_v1.schema import Limb
        policy, index, seed = job
        if policy in POLICIES:
            actor = EvaluationPolicy(policy, manifest["checkpoints"].get(policy))
            actor.start_episode(identity["action_seed"])
        stage = "construction"
        env = DeclaredEvaluationEnv(EvaluationCase.from_dict(manifest["config"]["cases"][index] | {"scope": "held_out"}),
                                    output=str(workspace), meter=True)
        stage, reset_attempted = "source_reset", True
        observation, reset_info = env.reset(seed=seed)
        source = evidence_value(reset_info["pilot"])
        if (source.get("source_native_steps") != 1000 or source.get("initial", {}).get("contacts_valid") is not True
                or source["initial"].get("contact_measurement_valid") is not True):
            raise RuntimeError("Unverified source measurement or independent 2s settling count")
        source_valid = True
        admission = {"kind": "pilot_source", "admitted": True}
        stage = "source_quality"
        source_quality = evidence_value(reset_info["quality"])
        validate_quality(source_quality, 0)
        stage = "source_observation"
        initial, _ = actor_snapshot(observation, env.action_masks())
        stream_event(workspace / "decisions.jsonl", {"event": "source", "identity": identity,
                     "pilot": source, "quality": source_quality, "observation": initial})
        limit = 3 if policy in REFERENCES else 12
        for decision in range(limit):
            stage = "actions"
            mask = env.action_masks()
            before, saved_mask = actor_snapshot(observation, mask)
            diagnostics = None
            if policy in REFERENCES:
                limb, target = ROUTES[policy][decision]
                action = int(env.action_index(Limb(limb), target))
                if not 0 <= action < 37 or not mask[action]:
                    raise RuntimeError("Preregistered witness action violates structural mask")
            else:
                action, diagnostics = actor.act(observation, mask)
            stream_event(workspace / "decisions.jsonl", {"event": "dispatch", "decision": decision + 1,
                "observation": before, "mask": saved_mask, "action_index": action, "diagnostics": diagnostics})
            dispatched += 1
            observation, _, terminated, truncated, info = env.step(action)
            row = evidence_value(info["pilot"])
            if (row["action_index"] != action or row["terminated"] is not bool(terminated)
                    or row["truncated"] is not bool(truncated)
                    or (row["goal_reached"] or row["physical_failure"]) and not terminated):
                raise RuntimeError("Returned native action/terminal evidence disagrees with dispatch")
            row.update(observation=before, mask=saved_mask, observation_sha256=value_sha(before),
                       policy_diagnostics=diagnostics, quality=evidence_value(info["quality"]))
            traces.append(row)
            episode_quality = row["quality"]
            stream_event(workspace / "decisions.jsonl", {"event": "result", "pilot": row})
            stage = "action_quality"
            validate_quality(episode_quality, sum(t["native_intervals"] for t in traces))
            if terminated or truncated or row["goal_reached"] or row["physical_failure"]:
                stop = "native_terminal"
                break
            if policy in REFERENCES and row["preexecution_rejection"]:
                stop = "first_local_reference_rejection"
                break
        if stop is None:
            stop = "three_move_witness_non_goal" if policy in REFERENCES else "policy_action_cap"
            if policy in POLICIES:
                raise RuntimeError("Declared env did not terminate at unchanged 12-action horizon")
        stage = "postflight"
        validate_freeze(manifest, header=True)
    except BaseException as failure:
        error = f"{type(failure).__name__}: {failure}"
        if source_valid is not True:
            admission = source_admission_evidence(env, failure)
            source_valid = False if admission and admission["admitted"] is False else None
        failure_kind = ("source_admission_failure" if source_valid is False else "instrumentation_error"
                        if stage in ("source_quality", "action_quality")
                        or getattr(getattr(env, "meter", None), "_error", None) is not None else "infrastructure_error")
        stop = "source_unsupported" if source_valid is False else "failed_closed"
    finally:
        if env is not None:
            try:
                env.close()
            except BaseException as failure:
                error = f"{error or ''} close: {type(failure).__name__}: {failure}"
                failure_kind = failure_kind or "infrastructure_error"
    episode = finish_episode(source, traces, info, stop) if source else None
    partial_quality, partial_quality_error = None, None
    if error is not None and env is not None:
        try:
            partial_quality = evidence_value(env.quality)
        except Exception as failure:
            partial_quality_error = f"{type(failure).__name__}: {failure}"
            failure_kind = "instrumentation_error"
    observed_steps = getattr(env, "_native_steps", None)
    source_attempted = admission is not None or (reset_attempted and type(observed_steps) is int and observed_steps > 0)
    record = {"identity": identity, "complete": error is None, "error": error, "stop_reason": stop,
        "failure_kind": failure_kind, "failure_stage": stage if error else None,
        "source_attempted": source_attempted, "source_admission": admission,
        "source_valid": source_valid, "source": source, "source_quality": source_quality,
        "quality": episode_quality, "partial_quality": partial_quality, "partial_quality_error": partial_quality_error,
        "initial_observation": initial, "traces": traces, "episode": episode,
        "last_known": {"completed_decisions": len(traces), "source_native_intervals": (source or {}).get("source_native_steps"),
                       "action_native_intervals": sum(t["native_intervals"] for t in traces),
                       "dispatched_decisions": dispatched,
                       "observed_native_intervals_including_partial": getattr(env, "_native_steps", None),
                       "observed_fatigue_updates_including_partial": getattr(env, "_updates", None),
                       "uncertain_dispatched_action": dispatched > len(traces)},
        "checkpoint_loaded_timesteps": actor.loaded_timesteps if actor else None,
        "checkpoint_parameter_hashes": actor.hashes if actor else None, "checkpoint_cache_hit": actor.cache_hit if actor else None,
        "worker_pid": os.getpid(), "wall_time_s": time.monotonic() - started}
    record["payload_sha256"] = value_sha(record)
    atomic_write(path, record, exclusive=True)
    return {"key": key, "file_sha256": file_sha(path), "complete": record["complete"]}


def interrupted_record(manifest, job, error):
    """After actual worker death, retain the stream prefix, never replay it."""
    output, key = Path(manifest["output_root"]), episode_key(job)
    path = output / "episodes" / f"{key}.json"
    identity = episode_identity(manifest, job)
    if path.exists():
        return resume_episode(path, identity)
    source, quality, initial, traces, dispatched = None, None, None, [], 0
    stream = checked_path(output / "workers" / key / "decisions.jsonl", output)
    if stream.exists():
        with stream.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    break  # A killed write has no trustworthy complete final line.
                if event["event"] == "source":
                    source, quality, initial = event["pilot"], event["quality"], event["observation"]
                elif event["event"] == "dispatch":
                    dispatched += 1
                elif event["event"] == "result":
                    traces.append(event["pilot"])
    record = {"identity": identity, "complete": False, "error": error, "stop_reason": "parent_guard_abort",
        "failure_kind": "infrastructure_error", "failure_stage": "parent_guard",
        "source_attempted": True if source else None,
        "source_admission": {"kind": "pilot_source", "admitted": True} if source else None,
        "source_valid": True if source else None, "source": source, "source_quality": quality,
        "quality": traces[-1].get("quality") if traces else None, "initial_observation": initial,
        "traces": traces, "episode": None, "checkpoint_loaded_timesteps": None,
        "last_known": {"completed_decisions": len(traces), "dispatched_decisions": dispatched,
                       "source_native_intervals": (source or {}).get("source_native_steps"),
                       "action_native_intervals": sum(t["native_intervals"] for t in traces),
                       "uncertain_dispatched_action": dispatched > len(traces)}, "native_replayed": False}
    record["payload_sha256"] = value_sha(record)
    atomic_write(path, record, exclusive=True)
    return record


def resume_episode(path, identity, expected_sha=None):
    path = checked_path(path)
    if not path.exists():
        return None
    if expected_sha is not None and file_sha(path) != expected_sha:
        raise RuntimeError("Existing episode file checksum mismatch")
    record = read_json(path)
    if (record.get("identity") != identity or type(record.get("complete")) is not bool
            or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})):
        raise RuntimeError("Existing episode does not match immutable identity/payload checksum")
    if record["complete"]:
        traces, episode = record.get("traces", []), record.get("episode", {})
        if (record.get("error") is not None or not record.get("source_valid") or not traces or not episode
                or episode.get("evidence_valid") is not True or episode.get("action_count") != len(traces)
                or episode.get("action_labels") != [t["action_label"] for t in traces]
                or record.get("checkpoint_loaded_timesteps") != identity["checkpoint_decisions"]
                or identity["checkpoint_decisions"] is not None and type(record.get("checkpoint_loaded_timesteps")) is not int
                or record.get("source", {}).get("source_native_steps") != 1000
                or record.get("source_quality") is None or record.get("quality") is None
                or record.get("initial_observation") != traces[0].get("observation")):
            raise RuntimeError("Incomplete frozen episode evidence")
        validate_quality(record["source_quality"], 0)
        validate_quality(record["quality"], sum(t["native_intervals"] for t in traces))
        limit = 3 if identity["policy"] in REFERENCES else 12
        if len(traces) > limit or any(t["terminated"] or t["truncated"] for t in traces[:-1]):
            raise RuntimeError("Action cap or terminal ordering changed")
        if identity["policy"] in POLICIES and not (traces[-1]["terminated"] or traces[-1]["truncated"]):
            raise RuntimeError("Policy record lacks native terminal")
        if identity["policy"] in REFERENCES:
            labels = [f"{limb}:{target}" for limb, target in ROUTES[identity["policy"]]]
            if (episode["action_labels"] != labels[:len(traces)]
                    or any(t["preexecution_rejection"] or t["physical_failure"] or t["goal_reached"] for t in traces[:-1])
                    or not (traces[-1]["terminated"] or traces[-1]["truncated"] or traces[-1]["preexecution_rejection"] or len(traces) == 3)):
                raise RuntimeError("Witness retried/changed the preregistered route or stop rule")
        import numpy as np
        for row in traces:
            raw = row["observation"]
            if not isinstance(raw, dict) or set(raw) != set(SHAPES):
                raise RuntimeError("Frozen actor input contains non-schema/oracle fields")
            obs = {k: np.asarray(v, dtype=np.int8 if k in BINARY_KEYS else np.float32) for k, v in raw.items()}
            restored, mask = actor_snapshot(obs, row["mask"])
            action = row["action_index"]
            if (restored != raw or row.get("observation_sha256") != value_sha(raw)
                    or type(action) is not int or not 0 <= action < 37 or not mask[action]):
                raise RuntimeError("Invalid frozen pre-action observation/mask/action")
            if identity["policy"] in POLICIES:
                diagnostic = row["policy_diagnostics"]
                if diagnostic != probability_diagnostics(diagnostic["masked_probabilities"], mask):
                    raise RuntimeError("Frozen entropy/deterministic diagnostic mismatch")
    elif not record.get("error"):
        raise RuntimeError("Failed episode lacks a failure reason")
    return record


def check_limits(config, cumulative_wall_s, sample, active, now, *, reserve_s=0.):
    if sample["rss_bytes"] > config["max_rss_gib"] * 1024**3:
        raise RuntimeError("Live process-tree RSS exceeded 8 GiB")
    if cumulative_wall_s >= config["max_wall_s"]:
        raise RuntimeError("Cumulative four-hour wall budget exhausted")
    if cumulative_wall_s >= config["max_wall_s"] - reserve_s:
        raise RuntimeError(f"Cumulative four-hour wall budget reached finalization reserve ({reserve_s:g} s)")
    for job, dispatched in active:
        if now - dispatched >= config["episode_timeout_s"]:
            raise RuntimeError(f"Episode deadline exceeded: {episode_key(job)}")


def process_tree_rss():
    import psutil
    parent = psutil.Process()
    rss, pids = 0, []
    for process in {p.pid: p for p in [parent, *parent.children(recursive=True)]}.values():
        try:
            rss += process.memory_info().rss
            pids.append(process.pid)
        except psutil.NoSuchProcess:
            continue
    return {"rss_bytes": rss, "live_pids": sorted(pids)}


def shutdown_pool(pool, futures, *, abort, grace_s=5.):
    """Use old bounded cleanup, but verify OS process death before warning."""
    from scripts.evaluate_ppo_pilot import shutdown_pool as historical_shutdown
    import psutil
    owned = []
    for process in (pool._processes or {}).values():
        try:
            owned.append(psutil.Process(process.pid))
        except psutil.NoSuchProcess:
            continue
    errors = historical_shutdown(pool, futures, abort=abort, grace_s=grace_s)
    live = []
    for actual in owned:
        try:
            if actual.is_running() and actual.status() != psutil.STATUS_ZOMBIE:
                actual.kill()
                live.append(actual)
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(live, timeout=grace_s)
    if alive:
        return errors + [f"Owned worker still alive: {p.pid}" for p in alive]
    return [e for e in errors if not any(message in e for message in
            ("survived bounded", "worker exit inspection", "worker cleanup"))]


def write_execution(path, ledger):
    ledger.pop("payload_sha256", None)
    ledger["payload_sha256"] = value_sha(ledger)
    atomic_write(path, ledger)


def collect_episodes(manifest, jobs, ledger, *, started=None):
    output, config = Path(manifest["output_root"]), manifest["config"]
    ledger_path = output / "execution.json"
    started, previous = time.monotonic() if started is None else started, ledger["wall_spent_s"]
    # Spend the entire unclean-session allowance before any native dispatch.
    ledger["wall_reserved_s"] = max(0., config["max_wall_s"] - previous)
    write_execution(ledger_path, ledger)
    active, todo, errors, pool = {}, list(jobs), [], None
    try:
        sample, now = process_tree_rss(), time.monotonic()
        check_limits(config, previous + now - started, sample, (), now, reserve_s=FINALIZATION_RESERVE_S)
        pool = ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn"))
        while todo or active:
            validate_freeze(manifest, header=True)
            now, sample = time.monotonic(), process_tree_rss()
            ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], sample["rss_bytes"])
            check_limits(config, previous + now - started, sample, active.values(), now, reserve_s=FINALIZATION_RESERVE_S)
            while todo and len(active) < 4:
                job = todo.pop(0)
                key = episode_key(job)
                ledger["dispatched"][key] = {"job": list(job), "state": "dispatched"}
                write_execution(ledger_path, ledger)
                sample, now = process_tree_rss(), time.monotonic()
                check_limits(config, previous + now - started, sample, active.values(), now,
                             reserve_s=FINALIZATION_RESERVE_S)
                active[pool.submit(evaluate_episode, manifest, job)] = (job, time.monotonic())
            done, _ = wait(tuple(active), timeout=1., return_when=FIRST_COMPLETED)
            now, sample = time.monotonic(), process_tree_rss()
            ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], sample["rss_bytes"])
            check_limits(config, previous + now - started, sample, active.values(), now, reserve_s=FINALIZATION_RESERVE_S)
            for future in done:
                job, _ = active[future]
                receipt = future.result()
                path = output / "episodes" / f"{episode_key(job)}.json"
                resume_episode(path, episode_identity(manifest, job), receipt["file_sha256"])
                ledger["dispatched"][episode_key(job)].update(state="recorded", file_sha256=receipt["file_sha256"])
                write_execution(ledger_path, ledger)
                del active[future]
                sample, now = process_tree_rss(), time.monotonic()
                ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], sample["rss_bytes"])
                check_limits(config, previous + now - started, sample, active.values(), now,
                             reserve_s=FINALIZATION_RESERVE_S)
                if not receipt["complete"]:
                    raise RuntimeError(f"Episode failed closed; no retry: {episode_key(job)}")
    except BaseException as failure:
        errors.append(f"{type(failure).__name__}: {failure}")
    finally:
        cleanup = shutdown_pool(pool, tuple(active), abort=bool(errors), grace_s=5.) if pool is not None else []
        errors.extend(cleanup)
        dead = not any("still alive" in error for error in cleanup)
        if errors and dead:
            for key, entry in ledger["dispatched"].items():
                if entry["state"] == "dispatched":
                    try:
                        interrupted_record(manifest, tuple(entry["job"]), "; ".join(errors))
                        path = output / "episodes" / f"{key}.json"
                        entry.update(state="recorded", file_sha256=file_sha(path))
                    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as failure:
                        errors.append(f"Untrusted partial record retained, not overwritten: {key}: {failure}")
        ledger["wall_spent_s"] = previous + time.monotonic() - started
        ledger["wall_reserved_s"] = 0. if dead else max(0., config["max_wall_s"] - ledger["wall_spent_s"])
        ledger["errors"].extend(errors)
        write_execution(ledger_path, ledger)
    return errors


def statistics_summary(values):
    values = [float(v) for v in values if v is not None]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None, "values": values}


def wilson_interval(goals, n):
    if not 0 <= goals <= n:
        raise ValueError("Invalid goal counts")
    if not n:
        return None
    z, p = 1.959963984540054, goals / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return [max(0., center-half), min(1., center+half)]


def summarize(manifest, records, errors=(), *, stable=True):
    lookup = {}
    for record in records:
        identity = record["identity"]
        key = (identity["policy"], identity["case_index"], identity["seed"])
        if key in lookup or identity != episode_identity(manifest, key):
            raise RuntimeError("Duplicate or foreign evaluation record")
        lookup[key] = record
    candidates, cells, pairs = [], [], []
    for index, case in enumerate(manifest["config"]["cases"]):
        witnesses = [lookup.get((p, index, SEEDS[0])) for p in REFERENCES]
        goals = [r["identity"]["policy"] for r in witnesses if r and r["complete"]
                 and r["source_valid"] and (r.get("episode") or {}).get("evidence_valid") is True
                 and r["episode"].get("goal_reached") and not r["episode"].get("physical_failure")
                 and r["episode"].get("contact_invalid_decisions") == 0]
        case_records = [r for key, r in lookup.items() if key[1] == index]
        sources = [r for r in case_records if r["source_valid"] is True]
        rejected = [r["source_admission"] for r in case_records if isinstance(r.get("source_admission"), dict)
                    and r["source_admission"].get("kind") in ("native_initial_static", "factory_source_admission")
                    and r["source_admission"].get("admitted") is False]
        failures = Counter(r.get("failure_kind") or "infrastructure_error" for r in case_records if r.get("error"))
        aborted = any((r.get("episode") or {}).get("physical_failure") for r in witnesses if r)
        classification = ("native_goal_witness" if goals else "nativeguardabort" if aborted else
                          "source_unsupported" if rejected and not sources else
                          "instrumentation_error" if failures["instrumentation_error"] else
                          "infrastructure_error" if failures["infrastructure_error"] else
                          "unattempted" if not case_records else
                          "localreferenceunresolved" if sources and any(r and r["complete"] for r in witnesses) else "unmeasured")
        candidates.append({"id": case["id"], "category": case["category"], "classification": classification,
            "evidence_available": bool(case_records), "witnesses_complete": all(r and r["complete"] for r in witnesses),
            "source_valid": True if sources else False if rejected else None,
            "source_status": "admitted" if sources else "rejected" if rejected else "unattempted" if not case_records else "unmeasured",
            "source_admission_failures": rejected, "failure_kind_counts": dict(failures),
            "valid_witness_routes": goals, "witness_supported": bool(goals),
            "global_feasibility": "attained by native witness" if goals else "unknown; missing/error/rejected references do not prove infeasibility",
            "multiple_valid_routes_tied": len(goals) > 1})
        for policy in POLICIES:
            runs = [lookup.get((policy, index, seed)) for seed in manifest["config"]["seeds"]]
            available = [r for r in runs if r]
            valid = [r for r in available if r["complete"]]
            episodes = [r["episode"] for r in valid]
            n_goals = sum(bool(e["goal_reached"]) for e in episodes)
            cells.append({"case_id": case["id"], "policy": policy, "goals": n_goals, "n": len(valid), "planned_n": 4,
                "failed_records": len(available) - len(valid), "missing_records": 4 - len(available),
                "wilson95": wilson_interval(n_goals, len(valid)), "witness_supported": bool(goals),
                "failure_interpretation": "policy failure on witness-supported case" if goals else
                    "unwitnessed source-valid ambiguity; global feasibility unknown" if sources else
                    "explicit source admission rejection; global feasibility unknown" if rejected else
                    "source unattempted/unmeasured or infrastructure/instrumentation error; physical feasibility unknown",
                "metrics": {k: statistics_summary([e.get(k) for e in episodes]) for k in METRICS},
                "action_labels": [e.get("action_labels", []) for e in episodes],
                "native_endpoints_by_seed": [{"seed": r["identity"]["seed"],
                    "initial_pelvis_world_m": r["episode"].get("initial", {}).get("pelvis_world_m"),
                    "final_pelvis_world_m": r["episode"].get("final", {}).get("pelvis_world_m"),
                    "initial_climber_com_world_m": r["episode"].get("initial", {}).get("climber_com_world_m"),
                    "final_climber_com_world_m": r["episode"].get("final", {}).get("climber_com_world_m")}
                    for r in valid],
                "status_counts": dict(Counter(t["status"] for r in available for t in r.get("traces", []))),
                "quality_by_seed": [{"seed": r["identity"]["seed"], "source": r.get("source_quality"),
                                     "actions": r.get("quality")} for r in available],
                "physical_abort_details": [{"seed": r["identity"]["seed"], "status": t["status"],
                    "reason": t.get("reason"), "measured_fall": t.get("large_fall"),
                    "guard_failure": t.get("guard_failure"), "contact_invalid": t.get("contact_invalid")}
                    for r in available for t in r.get("traces", []) if t.get("physical_failure")]})
        for seed in manifest["config"]["seeds"]:
            bc, ppo = lookup.get(("bc", index, seed)), lookup.get(("ppo", index, seed))
            if bc and ppo and bc["complete"] and ppo["complete"]:
                pairs.append({"case_id": case["id"], "seed": seed, "witness_supported": bool(goals),
                    "same_initial_observation": bc.get("initial_observation") == ppo.get("initial_observation"),
                    "ppo_minus_bc": {k: float(ppo["episode"][k]) - float(bc["episode"][k]) for k in
                        ("goal_reached", "return", "pelvis_gain_m", "com_gain_m", "native_duration_s", "action_count")}})
    supported = {c["id"] for c in candidates if c["witness_supported"]}
    comparisons = {}
    for subset in ("all_candidates", "witness_supported", "unwitnessed"):
        selected = [p for p in pairs if subset == "all_candidates" or p["witness_supported"] == (subset == "witness_supported")]
        comparisons[subset] = {"n_pairs": len(selected), "metrics": {k: statistics_summary([p["ppo_minus_bc"][k] for p in selected])
            for k in ("goal_reached", "return", "pelvis_gain_m", "com_gain_m", "native_duration_s", "action_count")}}
    expected = set(job_matrix(manifest["config"]))
    complete = set(lookup) == expected and all(r["complete"] for r in records) and stable and not errors
    return {"complete": complete, "manifest_gates": {"all_144_records": set(lookup) == expected,
        "all_evidence_valid": len(records) == 144 and all(r["complete"] for r in records), "source_hashes_stable": stable,
        "no_runtime_errors": not errors}, "requested_episodes": 144, "record_count": len(records),
        "valid_episodes": sum(r["complete"] for r in records), "candidates": candidates, "per_case_policies": cells,
        "witness_supported_subset": sorted(supported), "paired_seeds": pairs, "paired_comparisons": comparisons,
        "errors": list(errors), "source_hashes_stable": stable, "eval_only": True, "training_ready": False,
        "uncertainty": "Four action-RNG samples per policy/case, not independent physics. Wilson95 and paired means/sample SD are descriptive. "
            "Same reset and action seed, not matched later states or causal adaptation. Missing/invalid runs remain explicit, not failures relabeled successes.",
        "quality_scope": "Native_Quality is instrumentation, not naturalness. Retain source/actions separately, explicit denominators, "
            "root/hinge smoothness, actuator work, stable-foot vs planned airborne, and fresh vs applied force epochs from quality producer.",
        "physical_scope": "Physical abort != measured endpoint fall (>0.15 m); contact validity and native guards reported separately. "
            "Unattempted/unmeasured and infrastructure/instrumentation errors leave physical feasibility unknown. "
            "source_unsupported requires an explicit native/factory source-admission rejection, not an exception alone.",
        "route_scope": "A/B each once per case, stop first rejection/abort/three moves. No retries/search/alternative parameters. "
            "Either goal supports policy-failure interpretation; both failing leaves global feasibility unknown. Multiple valid routes tie, no unique optimum.",
        "deterministic_scope": "Offline argmax/probability/entropy diagnostics only; primary native stochastic evaluation unchanged; independent audit consumes recorded original inputs.",
        "naturalness_claimed": False, "global_infeasibility_claimed": False}


def publish_report(output, report):
    atomic_write(output / "report.json", report)
    lines = ["# Held-Out Generalization", "", f"Records: {report['record_count']}/144; "
             f"valid episodes: {report['valid_episodes']}. Evaluation only, not training-ready.", "",
             "Authoritative completion gates and cumulative post-publication wall time: report.json.", "",
             "| Candidate | Classification | Valid Witness Routes | BC Goals/n | PPO Goals/n | Scratch Goals/n | Random Goals/n |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for candidate in report["candidates"]:
        cells = [c for c in report["per_case_policies"] if c["case_id"] == candidate["id"]]
        lines.append("| " + " | ".join([candidate["id"], candidate["classification"],
                     ", ".join(candidate["valid_witness_routes"]) or "none/unknown",
                     *[f"{c['goals']}/{c['n']}" for c in cells]]) + " |")
    lines += ["", report["uncertainty"], "", report["route_scope"], "", report["physical_scope"], "",
              report["quality_scope"], "", report["deterministic_scope"], "",
              "Metric means/sample SD, Wilson intervals, paired BC/PPO seeds, quality denominators, errors and manifest gates: report.json. "
              "Actual pelvis/COM endpoints, labels, masks and partial failures: checksum-bound episode JSON and streaming JSONL."]
    if report["errors"]:
        lines += ["", "## Errors", "", *[f"- {e}" for e in report["errors"]]]
    atomic_write(output / "finalreport.md", "\n".join(lines) + "\n", text=True)


def validate_paths(active, baseline, config, output):
    active, baseline = checked_path(active), checked_path(baseline)
    if not Path(baseline).is_absolute() or active == baseline or Path(__file__).resolve() != active / "scripts/evaluate_generalization.py":
        raise ValueError("Use this active producer independently from the absolute baseline artifact root")
    config, output = checked_path(config, active), checked_path(output, active / "outputs")
    if (output.parent != active / "outputs" or output.is_relative_to(baseline)
            or output.name.startswith(("stage6", "profile-learning"))):
        raise ValueError("Use a new dedicated direct child of active outputs, never historical outputs")
    return active, baseline, config, output


def main(argv=None):
    invocation_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/generalization_cases.json"))
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--active-source-root", type=Path, default=ACTIVE_SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/heldout-generalization"))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--suite", choices=("witnesses", "policies", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-native", action="store_true", help="Explicit authorization for first/further native dispatch")
    args = parser.parse_args(argv)
    if not args.artifact_root.is_absolute():
        parser.error("--artifact-root must be absolute; old paths are never silently remapped")
    active = args.active_source_root.absolute()
    config = args.config if args.config.is_absolute() else active / args.config
    output = args.output if args.output.is_absolute() else active / args.output
    try:
        active, baseline, config, output = validate_paths(active, args.artifact_root, config, output)
        if not args.plan and not args.authorize_native:
            raise RuntimeError("Native jobs STOP: explicit --authorize-native required after main authorization")
        if output.exists() and any(output.iterdir()) and not (output / "manifest.json").is_file():
            raise RuntimeError("Refuse existing non-evaluation output")
        manifest = build_manifest(config, baseline, active, output)
        output.mkdir(parents=True, exist_ok=True)
        header = output / "manifest.json"
        if header.exists():
            if read_json(header) != manifest:
                raise RuntimeError("Existing exclusive manifest differs; cannot change preregistration")
        else:
            atomic_write(header, manifest, exclusive=True)
        validate_freeze(manifest, header=True)
        if args.plan:
            print(json.dumps({"manifest_sha256": value_sha(manifest), "case_config_sha256": manifest["case_config_sha256"],
                "suite": args.suite, "suite_episodes": len(job_matrix(manifest["config"], args.suite)), "all_episodes": 144,
                "max_decisions": 1584, "source_settling_s": 288, "checkpoint_models_loaded": 0,
                "native_episodes_started": 0, "cost_estimate": manifest["config"].get("cost_estimate"),
                "max_wall_s": 14400, "finalization_reserve_s": FINALIZATION_RESERVE_S,
                "max_rss_gib": 8, "eval_only": True}, sort_keys=True))
            return 0
        for name in ("episodes", "workers"):
            checked_path(output / name).mkdir(exist_ok=True)
        ledger_path = output / "execution.json"
        if ledger_path.exists():
            if not args.resume:
                raise RuntimeError("Existing execution requires explicit --resume; never replay")
            ledger = read_json(checked_path(ledger_path))
            if (ledger.get("manifest_sha256") != value_sha(manifest)
                    or ledger.get("payload_sha256") != value_sha({k: v for k, v in ledger.items() if k != "payload_sha256"})):
                raise RuntimeError("Execution ledger belongs to a different freeze")
            for key in ("wall_spent_s", "wall_reserved_s"):
                if type(ledger.get(key)) not in (int, float) or not math.isfinite(ledger[key]) or ledger[key] < 0:
                    raise RuntimeError("Invalid cumulative wall accounting")
            ledger["wall_spent_s"] += ledger["wall_reserved_s"]
            ledger["wall_reserved_s"] = 0.
        else:
            ledger = {"manifest_sha256": value_sha(manifest), "wall_spent_s": 0., "wall_reserved_s": 0.,
                      "peak_rss_bytes": 0, "dispatched": {}, "errors": []}
        # A lock excludes simultaneous suites; a crash leaves an intentional stop
        # marker requiring human inspection, not automatic state adoption.
        lock = output / "execution.lock"
        with checked_path(lock).open("x") as stream:
            stream.write(str(os.getpid()))
        wall_base = ledger["wall_spent_s"]
        report, published, evidence_complete, exit_code = None, False, False, 1
        try:
            # Include preflight, resume validation, aggregation and report time in
            # the same budget; a crash during any of them leaves it fully spent.
            ledger["wall_reserved_s"] = max(0., 14400 - wall_base)
            write_execution(ledger_path, ledger)
            expected_names = {f"{episode_key(job)}.json" for job in job_matrix(manifest["config"])}
            if any(p.name not in expected_names for p in (output / "episodes").glob("*.json")):
                raise RuntimeError("Unexpected episode outside the fixed matrix; refuse cherry-picking")
            # Validate every already-dispatched artifact BEFORE dispatching any
            # new suite. A failed/partial job is spent and cannot be retried.
            for job in job_matrix(manifest["config"]):
                key = episode_key(job)
                entry = ledger["dispatched"].get(key)
                path = output / "episodes" / f"{key}.json"
                if entry is None:
                    if path.exists() or (output / "workers" / key).exists():
                        raise RuntimeError(f"Unregistered existing job; refuse state adoption: {key}")
                    continue
                if entry.get("job") != list(job):
                    raise RuntimeError("Dispatched job differs from the fixed matrix")
                existing = resume_episode(path, episode_identity(manifest, job), entry.get("file_sha256"))
                if existing is None or not existing["complete"]:
                    ledger["errors"].append(f"Existing failed/partial job is spent, never rerun: {key}")
            write_execution(ledger_path, ledger)
            jobs = [j for j in job_matrix(manifest["config"], args.suite) if episode_key(j) not in ledger["dispatched"]]
            if jobs and not ledger["errors"]:
                collect_episodes(manifest, jobs, ledger, started=invocation_started)
            ledger["wall_spent_s"] = wall_base
            ledger["wall_reserved_s"] = max(0., 14400 - wall_base)
            write_execution(ledger_path, ledger)
            records, errors, stable = [], list(ledger["errors"]), True
            for job in job_matrix(manifest["config"]):
                entry = ledger["dispatched"].get(episode_key(job))
                path = output / "episodes" / f"{episode_key(job)}.json"
                if entry is None:
                    if path.exists():
                        raise RuntimeError("Unregistered existing episode; refuse state adoption")
                    continue
                try:
                    record = resume_episode(path, episode_identity(manifest, job), entry.get("file_sha256"))
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as failure:
                    errors.append(f"Untrusted episode retained, not rerun: {episode_key(job)}: {failure}")
                    continue
                if record is None:
                    errors.append(f"Dispatched episode missing/partial, never retried: {episode_key(job)}")
                else:
                    records.append(record)
                    if not record["complete"]:
                        errors.append(f"{episode_key(job)}: {record['error']}")
            try:
                validate_freeze(manifest, header=True)
            except (OSError, ValueError, RuntimeError) as failure:
                stable = False
                errors.append(str(failure))
            try:
                check_limits(manifest["config"], wall_base + time.monotonic() - invocation_started,
                             process_tree_rss(), (), time.monotonic())
            except RuntimeError as failure:
                errors.append(str(failure))
            report = summarize(manifest, records, errors, stable=stable)
            resources = dict(ledger, wall_spent_s=wall_base + time.monotonic() - invocation_started, wall_reserved_s=0.)
            resources.pop("payload_sha256", None)
            report.update(manifest_sha256=value_sha(manifest), resources=resources,
                          episode_files_sha256={p.name: file_sha(p) for p in (output / "episodes").glob("*.json")})
            selected = {tuple(j) for j in job_matrix(manifest["config"], args.suite)}
            available = {(r["identity"]["policy"], r["identity"]["case_index"], r["identity"]["seed"])
                         for r in records if r["complete"]}
            report["requested_complete"] = selected <= available and stable and not errors
            evidence_complete, report["complete"] = report["complete"], False
            report["manifest_gates"]["publication_verified"] = False
            publish_report(output, report)
            published = True
        finally:
            ledger["wall_spent_s"] = wall_base + time.monotonic() - invocation_started
            cleanup_safe = not any("still alive" in error for error in ledger["errors"])
            ledger["wall_reserved_s"] = 0. if cleanup_safe else max(0., 14400 - ledger["wall_spent_s"])
            write_execution(ledger_path, ledger)
            if published:
                # Never certify the pre-publication estimate. The first seal
                # measures all aggregation/hash/report I/O. If sealing itself
                # crosses the deadline, latch incomplete in a corrective seal.
                for _ in range(2):
                    wall = wall_base + time.monotonic() - invocation_started
                    within = wall < manifest["config"]["max_wall_s"]
                    if not within:
                        message = "Cumulative four-hour wall budget exhausted during finalization/publication"
                        if message not in report["errors"]:
                            report["errors"].append(message)
                        if message not in ledger["errors"]:
                            ledger["errors"].append(message)
                        report["requested_complete"] = False
                    report["complete"] = evidence_complete and within and not report["errors"]
                    report["manifest_gates"].update(wall_within_limit=within, publication_verified=True,
                                                     no_runtime_errors=not report["errors"])
                    ledger["wall_spent_s"] = wall
                    report["resources"] = {k: v for k, v in ledger.items() if k != "payload_sha256"}
                    report["wall_sample_scope"] = ("Observed cumulative wall after report publication, including prior sessions; "
                                                   "timing-seal persistence is also checked before returning success")
                    write_execution(ledger_path, ledger)
                    atomic_write(output / "report.json", report)
                    if wall_base + time.monotonic() - invocation_started < manifest["config"]["max_wall_s"] or not within:
                        break
                exit_code = 0 if report["requested_complete"] and not report["errors"] else 1
            if cleanup_safe:
                lock.unlink()
        return exit_code
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, subprocess.CalledProcessError) as failure:
        print(f"Generalization evaluation refused: {type(failure).__name__}: {failure}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
