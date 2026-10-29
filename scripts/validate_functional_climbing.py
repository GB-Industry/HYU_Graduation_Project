#!/usr/bin/env python3
"""Frozen campaign orchestration, not a controller or native authorization.

--plan uses only the standard library and prints JSON unless --output is given.
--preflight runs isolated no-step helpers; --audit forbids native imports. --run
requires BOTH an explicit approval receipt and --authorize-native. Approval format:
functional_climbing_approval_v1, campaign_id, manifest_sha256 (manifest FILE hash),
limits (exactly the manifest limits), native_authorized=true,
training_authorized=false, and nonempty user_authorization_text.

Helper receipts are JSON values. Preflight requires complete=true and literal
native_dispatch_ready=true to release work, plus request_sha256,
model_xml_sha256 and model_binary_sha256. Episode records require separate literal
complete, physical_success and qualification_passed booleans. A complete negative
is evidence, not a worker error. Other helper fields, including null phase status,
are retained without inventing physical verdicts.

Root setup calls preflight_job(..., baseline_only=True) for every original job.
Normal preflight receives audited raw released_dependencies keyed by qualification
role and an explicit controller_source_sha256. Render is a separate no-step worker
inside the original publication window (at most 250 s): render_campaign(directory,
budget=...) must honor budget.render_selection/render_output_dir/render_max_angles
and return complete, selection, videos (job ID -> one/two relative MP4 paths) and
artifacts_sha256. Every MP4 has a same-stem decoded JSON report bound to its saved
source. Standalone preflight after campaign start reuses its original clock;
standalone audit is explicitly diagnostic and cannot produce a campaign seal.

--refreeze --refinement-config prepares an exclusive committed generation, without
helper imports, integration or ledger changes. It requires an inactive sealed
campaign and root approval explicitly containing controller_revisions_authorized=true
and max_refinement_attempts (at most four). Only provisioned fresh IDs can become
refinements. Physical families/core, original clock, limits and spent IDs remain
fixed. --repair-bootstrap requires a separately hashed independent bootstrap audit;
only the pinned pre-model ImportFence failure can enter administrative recovery.
It preserves the failed ledger and spent ID, never native state or a retry.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
from importlib import machinery, metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT.with_name("boulder_prototype-stage6") / ".venv/bin/python"
FORMAT = "functional_climbing_campaign_v1"
# Ceilings are validation bounds for FUTURE proposals, never an extension of a
# frozen approval/ledger. Closed campaign hashes below remain non-executable.
LIMIT_CEILINGS = dict(max_attempts=12, max_wall_s=21600, workers=2,
    max_process_tree_rss_bytes=4294967296, episode_timeout_s=5400,
    publication_reserve_s=900, preflight_timeout_s=3600)
LIMBS = {"LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT"}
PATH_FIELDS = {"lift_s", "reach_s", "separation_s", "bridge_s", "separation_m",
    "clearance_m", "outward_m", "airborne_pitch_rad", "clearance_margin_m",
    "tracking_mode", "support_coverage", "root_translation_limit_m", "root_rotation_limit_rad"}
COORDINATED_PATH_FIELDS = dict(governor_response_s=.1, governor_lag_m=.002, governor_lag_rad=.01,
    governor_speed_m_s=.05, governor_speed_rad_s=.25, governor_acceleration_m_s2=.1,
    governor_acceleration_rad_s2=.5, tracking_position_limit_m=.002, tracking_rotation_limit_rad=.01,
    landing_position_limit_m=.00025, landing_rotation_limit_rad=.001)
SOURCE_STARTUP_FIELDS = dict(mode="preloaded", max_iterations=4, transition_s=.2, motor_reserve_fraction=.1)
REFERENCE_CONTINUATION_FIELDS = dict(alignment_s=1., capture_s=1., numeric_uncertainty_m=1e-6)
DYNAMICS_FIELDS = dict(body_response_s=.25, task_response_s=.12, momentum_response_s=.2,
    stopping_horizon_s=.25, motor_reserve_fraction=.02, linearization_step_Nm=.05,
    trust_fraction=.35, refinements=3, qp_iterations=80)
PROFILE_FIELDS = {"torso_length", "shoulder_width", "hip_width", "upper_arm_length",
    "forearm_length", "thigh_length", "shin_length", "mass_scale", "rom_scale",
    "strength_scale", "power_scale", "grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"}
JOB_FIELDS = {"id", "fixture", "timestep", "profile", "task", "foot_reference_mode",
    "allocation_mode", "preparation_mode", "preparation_s", "foot_path", "moves", "goal_contacts",
    "min_pelvis_rise_m", "requires_success", "record"}
DEPS = ("pyproject.toml", "requirements.txt", "requirements-ppo.in", "requirements-ppo.lock")
RENDER_TIMEOUT_S = 250
CONTROLLER_FILES = {"src/boulder_v1/" + name + ".py" for name in (
    "climbing_skills", "foot_planning", "foot_transfer", "foot_reference_candidates", "contact_ik",
    "motion_support", "support_allocation", "transfers", "transfer_feasibility", "whole_body_motion",
    "whole_body_reference", "reference_candidates", "ascending_sequence")}
CLOSED_CAMPAIGN_MANIFESTS = frozenset({
    "19069720f26375cfa008a922b9471454cb6a056d039bce931b8354ed1609254a",
    "37f74b1f4acedd029470fe108e742294396af2e900cfcee69906a6e3f1a208af",
    "b9fca2f52ae6dbf804888ddda7f815eff36337eb4eae5ecb8eec0dd571041199",
    "dfefea530264c29b358cc1f39e820477c06a10a6bb0ec7a05a55515d3876f5d6"})
BOOTSTRAP_FAILURE = dict(
    manifest_sha256="19069720f26375cfa008a922b9471454cb6a056d039bce931b8354ed1609254a",
    ledger_sha256="c01f24cd492b101c91d824039e491e20ad2daeef78bf12571974d36a20c7ce57",
    log_sha256="f718036d55bbb10338faa9ed996cf26e6391da8402c16ba04c73433b15a2c7b9",
    producer_git="2960a54c24c4e5c3c093fe58da01c7c0fc0549f3", job_id="LF-bench-2ms",
    sources_sha256={"scripts/validate_functional_climbing.py": "79c8eec38b5e9758eb5fea7698a0e24b87acaf127d6a59f64ec226228f2817a9",
        "scripts/run_reliability_tests.py": "0d211a9470f0ce9ec90f79d72644db2f17143d7bbb0767ee14220d9e6f89c87b",
        "scripts/functional_climbing_support.py": "d25309553fd4363d20ecfd383782c2370bcef6c28e3557e24ca03250a54ee67a"})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, *, minimum=0., positive=False):
    try:
        return (type(value) in (int, float) and math.isfinite(value)
                and (value > minimum if positive else value >= minimum))
    except OverflowError:
        return False


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is not None


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def canonical(path):
    path = Path(path).absolute()
    require(path == path.resolve() and not any(p.is_symlink() for p in (path, *path.parents)),
            f"Noncanonical/symlink path: {path}")
    return path


def checked_output(path):
    path = canonical(path)
    require(path.is_relative_to(ROOT / "outputs") and path != ROOT / "outputs",
            "Output must be beneath active outputs, never historical evidence")
    return path


def file_sha(path, budget=None):
    sha = hashlib.sha256()
    with canonical(path).open("rb") as stream:
        while True:
            if budget:
                budget.check("hash", publication=budget.publishing)
            block = stream.read(1024 * 1024)
            if not block:
                break
            sha.update(block)
    return sha.hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Nonfinite JSON: {value}")

    value = json.loads(canonical(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                       parse_constant=invalid)
    value_sha(value)  # Reject overflowed JSON reals too.
    return value


def read_receipt(path):
    value = read_json(path)
    require(isinstance(value, dict) and value.get("payload_sha256") == value_sha(
        {k: v for k, v in value.items() if k != "payload_sha256"}), "Receipt checksum mismatch")
    return value


def write_json(path, value, *, exclusive=True, budget=None):
    path = checked_output(path)
    if budget:
        budget.check("before receipt", publication=budget.publishing)
    payload = {k: v for k, v in value.items() if k != "payload_sha256"}
    payload["payload_sha256"] = value_sha(payload)
    text = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".campaign-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if budget:
            budget.check("receipt fsync", publication=budget.publishing)
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if budget:
            budget.check("published receipt", publication=budget.publishing)
    finally:
        Path(temporary).unlink(missing_ok=True)


def validate_config(config, *, generation=False):
    fields = {"format_version", "campaign_id", "native_authorized", "training_authorized",
              "limits", "jobs", "provisioned_refinement_slots"}
    require(isinstance(config, dict) and set(config) == fields, "Require exact campaign schema fields")
    require(config["format_version"] == FORMAT and identifier(config["campaign_id"]), "Invalid campaign identity")
    require(config["native_authorized"] is False and config["training_authorized"] is False,
            "Config is a proposal, never native/training approval")
    limits = config["limits"]
    require(isinstance(limits, dict) and set(limits) == set(LIMIT_CEILINGS), "Declare every resource limit")
    for key, ceiling in LIMIT_CEILINGS.items():
        require(number(limits[key], positive=True) and limits[key] <= ceiling, f"Invalid/excessive limit: {key}")
        if key in ("max_attempts", "workers", "max_process_tree_rss_bytes"):
            require(type(limits[key]) is int, f"Integer limit required: {key}")
    require(limits["publication_reserve_s"] < limits["max_wall_s"], "Publication reserve exhausts campaign")
    require(limits["episode_timeout_s"] <= limits["max_wall_s"] - limits["publication_reserve_s"],
            "Episode reservation exceeds campaign execution allowance")
    jobs, slots = config["jobs"], config["provisioned_refinement_slots"]
    require(isinstance(jobs, list) and jobs and isinstance(slots, list), "Require concrete jobs and separate slot IDs")
    ids = []
    for job in jobs:
        require(isinstance(job, dict) and set(job) - {"qualification_role", "qualification_scope", "source_startup", "reference_continuation", "dynamics"} == JOB_FIELDS
                and (generation or "qualification_role" not in job) and identifier(job["id"]), "Malformed concrete job")
        require("qualification_role" not in job or identifier(job["qualification_role"]), "Invalid qualification role")
        require(job.get("qualification_scope", "functional") in ("functional", "prerequisite"), "Invalid qualification scope")
        if "source_startup" in job:
            startup = job["source_startup"]
            require(isinstance(startup, dict) and set(startup) == set(SOURCE_STARTUP_FIELDS)
                    and startup["mode"] == "preloaded" and type(startup["max_iterations"]) is int
                    and startup["max_iterations"] == 4
                    and all(number(startup[k], positive=True) and startup[k] == SOURCE_STARTUP_FIELDS[k]
                            for k in ("transition_s", "motor_reserve_fraction")), "Invalid source_startup spec")
        ids.append(job["id"])
        require(job["fixture"] in ("bench_lf", "bench_rf", "short", "outboard_two_level")
                and type(job["timestep"]) in (float, int) and job["timestep"] in (.001, .002), "Invalid fixture/timestep")
        require(number(job["preparation_s"], positive=True), "Preparation duration must be finite and positive")
        preparation_ticks = job["preparation_s"] / job["timestep"]
        require(math.isfinite(preparation_ticks) and preparation_ticks >= 1
                and abs(preparation_ticks - round(preparation_ticks)) <= 1e-8,
                "Preparation duration requires positive integral native intervals")
        require(job["foot_reference_mode"] == "bounded" and job["allocation_mode"] == "constrained"
                and job["preparation_mode"] == ("none" if job["fixture"].startswith("bench_") else "bounded")
                and job["record"] is True, "Require frozen bounded/constrained preparation and recording")
        profile = job["profile"]
        require(isinstance(profile, dict) and {"name", "grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"} <= set(profile)
                and set(profile) <= PROFILE_FIELDS | {"name"} and isinstance(profile["name"], str)
                and profile["name"].strip(), "Invalid explicit profile")
        for name, value in profile.items():
            if name != "name":
                require(number(value, positive=name not in ("grip_fatigue_rate", "grip_recovery_rate")), "Invalid profile value")
        task = job["task"]
        require(isinstance(task, dict) and set(task) == {"left_quality", "right_quality"}
                and all(number(v, positive=True) and v <= 1 for v in task.values()), "Invalid task qualities")
        path = job["foot_path"]
        require(isinstance(path, dict) and PATH_FIELDS <= set(path)
                and set(path) <= PATH_FIELDS | COORDINATED_PATH_FIELDS.keys()
                and (path["tracking_mode"] in ("coordinated", "contact") or set(path) == PATH_FIELDS),
                "Require exact FootPathSpec and tracking fields; governor fields require coordinated mode")
        require(path["tracking_mode"] in ("measured_root", "coordinated", "contact") and path["support_coverage"] == "all"
                and type(path["root_translation_limit_m"]) in (int, float) and path["root_translation_limit_m"] == .02
                and type(path["root_rotation_limit_rad"]) in (int, float) and path["root_rotation_limit_rad"] == .05,
                "Do not weaken measured-root/full-support/root-drift gates")
        for name in PATH_FIELDS - {"tracking_mode", "support_coverage", "airborne_pitch_rad"}:
            require(number(path[name], positive=name.endswith("_s") or name == "separation_m"), "Invalid foot path value")
        if path["tracking_mode"] in ("coordinated", "contact"):
            coordinated = {k: path.get(k, default) for k, default in COORDINATED_PATH_FIELDS.items()}
            require(all(number(v, positive=k == "governor_response_s") for k, v in coordinated.items()),
                    "Invalid coordinated foot path value")
            require(coordinated["landing_position_limit_m"] <= min(.0005, coordinated["tracking_position_limit_m"])
                    and coordinated["landing_rotation_limit_rad"] <= min(.001, coordinated["tracking_rotation_limit_rad"]),
                     "Coordinated landing/stance bounds exceed fixed limits or tracking bounds")
            if path["tracking_mode"] == "contact":
                require(coordinated["landing_position_limit_m"] <= .00025
                        and coordinated["tracking_position_limit_m"] <= .002
                        and coordinated["tracking_rotation_limit_rad"] <= .01
                        and path["clearance_margin_m"] >= .001,
                        "Contact projection cannot weaken original task or clearance bounds")
        require(type(path["airborne_pitch_rad"]) in (int, float) and number(abs(path["airborne_pitch_rad"]))
                and abs(path["airborne_pitch_rad"]) <= math.pi / 6, "Invalid airborne pitch")
        dt = job["timestep"]
        ticks = {n: path[n] / dt for n in ("lift_s", "reach_s", "separation_s", "bridge_s")}
        require(all(math.isfinite(v) and v >= 1 and abs(v - round(v)) <= 1e-8 for v in ticks.values())
                and ticks["lift_s"] - ticks["separation_s"] >= 2 and round(ticks["reach_s"]) % 4 == 0
                and ticks["bridge_s"] >= 2 and sum(ticks[n] for n in ("bridge_s", "lift_s", "reach_s")) <= 20000
                and path["separation_m"] >= path["clearance_margin_m"], "Invalid native path clock/sample budget")
        if "reference_continuation" in job:
            continuation = job["reference_continuation"]
            require(isinstance(continuation, dict) and set(continuation) == set(REFERENCE_CONTINUATION_FIELDS)
                    and all(number(v, positive=True) for v in continuation.values())
                    and max(continuation["alignment_s"], continuation["capture_s"]) <= 60
                    and continuation["numeric_uncertainty_m"] < .001
                    and path["tracking_mode"] in ("coordinated", "contact"), "Invalid reference_continuation spec")
            continuation_ticks = [continuation[n] / dt for n in ("alignment_s", "capture_s")]
            require(all(math.isfinite(v) and abs(v - round(v)) <= 1e-8 and 2 <= round(v) < 20000
                         for v in continuation_ticks), "Invalid reference_continuation native clock/sample budget")
        require(path["tracking_mode"] != "contact" or "reference_continuation" in job,
                 "Contact control requires explicit alignment/capture deadlines")
        if "dynamics" in job:
            dynamics = job["dynamics"]
            require(isinstance(dynamics, dict) and set(DYNAMICS_FIELDS) <= set(dynamics)
                    and set(dynamics) <= set(DYNAMICS_FIELDS) | {"force_schedule_hard", "support_bias_fraction", "support_stabilization"}
                    and path["tracking_mode"] == "contact" and "reference_continuation" in job,
                    "Dynamics requires explicit complete controller spec and contact world-task history")
            require(all(number(dynamics[k], positive=True) for k in DYNAMICS_FIELDS
                        if k not in ("motor_reserve_fraction", "refinements", "qp_iterations"))
                    and number(dynamics["motor_reserve_fraction"]) and dynamics["motor_reserve_fraction"] < .5
                    and dynamics["trust_fraction"] <= 1.
                    and type(dynamics["refinements"]) is int and 1 <= dynamics["refinements"] <= 4
                    and type(dynamics["qp_iterations"]) is int and 1 <= dynamics["qp_iterations"] <= 200,
                    "Invalid bounded dynamics controller parameters")
            require(type(dynamics.get("force_schedule_hard", True)) is bool
                    and type(dynamics.get("support_stabilization", False)) is bool
                    and number(dynamics.get("support_bias_fraction", 0.)) and dynamics.get("support_bias_fraction", 0.) <= 1.,
                    "Invalid force-tracking/body-transfer policy")
        moves, goals = job["moves"], job["goal_contacts"]
        require(isinstance(moves, list) and 1 <= len(moves) <= 8 and all(isinstance(m, list) and len(m) == 2
            and isinstance(m[0], str) and m[0] in LIMBS and isinstance(m[1], str) and m[1].strip() for m in moves), "Declare explicit moves")
        require(isinstance(goals, dict) and set(goals) == LIMBS
                and all(isinstance(h, str) and h.strip() for h in goals.values()), "Declare all four actual goal contacts")
        require(all(goals[limb] == target for limb, target in dict(moves).items()), "Goals disagree with final declared moves")
        require(job["min_pelvis_rise_m"] is None or number(job["min_pelvis_rise_m"]), "Invalid minimum rise")
    require(all(identifier(s) for s in slots) and len(set(ids + slots)) == len(ids + slots)
            and len(ids + slots) <= limits["max_attempts"], "Duplicate IDs or excessive concrete/provisioned slots")
    resolved = set()
    for job in jobs:
        deps = job["requires_success"]
        require(isinstance(deps, list) and all(isinstance(k, str) and k in ids and k != job["id"] for k in deps)
                and len(deps) == len(set(deps)), "Dependencies require distinct concrete job IDs, never provisioned slots")
    while len(resolved) < len(jobs):
        ready = {j["id"] for j in jobs if j["id"] not in resolved and set(j["requires_success"]) <= resolved}
        require(ready, "Dependency cycle")
        resolved.update(ready)
    value_sha(config)
    return config


def runtime_identity():
    require(Path(sys.executable).absolute() == RUNTIME and Path(sys.prefix).absolute() == RUNTIME.parents[1],
            f"Use read-only Stage6 runtime: {RUNTIME}")
    require(os.environ.get("PYTHONPATH", "").split(os.pathsep) == [str(ROOT / "src"), str(ROOT)],
            "Require exact active/src and active-root PYTHONPATH")
    spec = machinery.PathFinder.find_spec("boulder_v1", sys.path)
    require(spec is not None and Path(spec.origin).resolve() == ROOT / "src/boulder_v1/__init__.py", "Foreign application resolution")
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if origin and (name == "boulder_v1" or name.startswith(("boulder_v1.", "scripts."))):
            require(Path(origin).resolve().is_relative_to(ROOT), f"Foreign source module: {name}")
    return dict(python=str(RUNTIME), version=sys.version, pythonpath=os.environ["PYTHONPATH"],
        packages={p: metadata.version(p) for p in ("numpy", "mujoco", "gymnasium", "psutil")})


def source_hashes(budget=None):
    paths = []
    for folder in ("src", "scripts", "tests", "configs"):
        for path in sorted((ROOT / folder).rglob("*")):
            canonical(path)
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo"):
                paths.append(path)
    paths.extend(ROOT / name for name in DEPS)
    return {str(p.relative_to(ROOT)): file_sha(p, budget) for p in sorted(paths)}


def git_commit():
    return subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                          check=True, capture_output=True, text=True).stdout.strip()


def build_manifest(config_path, output=None, *, generation=False):
    config_path = canonical(config_path)
    require(config_path.is_relative_to(ROOT / "configs"), "Config must be an active configs file")
    config = validate_config(read_json(config_path), generation=generation)
    files = source_hashes()
    inventory = sorted(p for p in files if p.startswith("src/"))
    require(inventory and "src/boulder_v1/__init__.py" in inventory, "Missing complete physical source inventory")
    return dict(format_version="functional_climbing_plan_v1", campaign_id=config["campaign_id"],
        active_root=str(ROOT), output_root=str(checked_output(output)) if output is not None else None,
        config_path=str(config_path), config=config, config_sha256=file_sha(config_path),
        files_sha256=files, src_inventory=inventory, src_count=len(inventory), git_commit=git_commit(),
        runtime=runtime_identity(), physics_resume=False, automatic_retry=False, training_authorized=False,
        native_authorized=False, controller_revisions_supported=True, generation_index=0,
        controller_source_sha256=controller_sha(files),
        preflight_bindings="Per-job model/request hashes are bound by exclusive preflight receipts before dispatch")


def controller_sha(files):
    return value_sha({p: sha for p, sha in files.items() if p.startswith("src/")})


def manifest_path(directory, manifest=None):
    if manifest is not None:
        index = manifest["generation_index"]
        return directory / "generations" / f"{index:04d}" / "manifest.json" if index else directory / "manifest.json"
    paths = sorted((directory / "generations").glob("[0-9][0-9][0-9][0-9]/manifest.json"))
    return paths[-1] if paths else directory / "manifest.json"


def verify_generation_scope(root, parent, child, spent):
    """Structural scope only. Physical identity is independently gated at preflight."""
    require(child["campaign_id"] == root["campaign_id"] and child["runtime"] == root["runtime"]
            and child["active_root"] == root["active_root"] and child["output_root"] == root["output_root"]
            and value_sha(child["config"]["limits"]) == value_sha(root["config"]["limits"]), "Generation changed campaign/runtime/limits")
    old = {j["id"]: j for j in parent["config"]["jobs"]}
    original = {j["id"]: j for j in root["config"]["jobs"]}
    new = {j["id"]: j for j in child["config"]["jobs"]}
    require(set(old) <= set(new), "Generation cannot remove prior jobs or failure records")
    added = set(new) - set(old)
    require(added <= set(parent["config"]["provisioned_refinement_slots"]) and not added & set(spent), "Refinement ID is not a fresh provisioned slot")
    require(set(child["config"]["provisioned_refinement_slots"]) == set(parent["config"]["provisioned_refinement_slots"]) - added,
            "Provisioned slots cannot be replenished")
    for key, job in new.items():
        if key in old:
            require(value_sha(job) == value_sha(old[key]) if key in spent else
                    {k: v for k, v in job.items() if k != "foot_path"} == {k: v for k, v in old[key].items() if k != "foot_path"},
                    "Spent jobs cannot change; fresh inherited jobs may change only foot_path")
        role = job.get("qualification_role", key)
        require(role in original and (key in original or job.get("qualification_role") == role), "Refinement needs an original primary qualification_role")
        require({k: v for k, v in job.items() if k not in ("id", "foot_path", "qualification_role")} ==
                {k: v for k, v in original[role].items() if k not in ("id", "foot_path")}, "Refinement changed root physical task/goal/selection family")
        require(job["foot_path"]["clearance_margin_m"] >= original[role]["foot_path"]["clearance_margin_m"], "Refinement weakened clearance margin")
    root_files, files = root["files_sha256"], child["files_sha256"]
    require({p for p in files if p.startswith("src/")} == set(root["src_inventory"]), "Generation changed physical source inventory")
    require(all(files.get(p) == sha for p, sha in root_files.items()
                if p in DEPS or p.startswith("src/") and p not in CONTROLLER_FILES), "Protected physical core/dependency changed")


def generation_chain(directory, budget=None):
    root_path = directory / "manifest.json"
    root = read_receipt(root_path)
    require(root.get("active_root") == str(ROOT) and root.get("output_root") == str(directory)
            and type(root.get("generation_index")) is int and root["generation_index"] == 0,
            "Root campaign cannot be cloned or relocated")
    validate_config(root["config"])
    chain = [(root_path, root)]
    for index, path in enumerate(sorted((directory / "generations").glob("[0-9][0-9][0-9][0-9]/manifest.json")), 1):
        child = read_receipt(path)
        require(not (path.parent / "refreeze-failed.json").exists(), "Generation refreeze failed; no dispatch")
        seal = read_receipt(path.parent / "refreeze-seal.json")
        require(seal.get("manifest_sha256") == file_sha(path, budget)
                and seal.get("parent_ledger_sha256") == child["parent_ledger_sha256"]
                and seal.get("root_approval_sha256") == child["root_approval_sha256"], "Refreeze publication seal changed")
        require(path == manifest_path(directory, {"generation_index": index}) and type(child["generation_index"]) is int and child["generation_index"] == index,
                "Missing/out-of-order generation")
        require(child["parent_manifest_sha256"] == file_sha(chain[-1][0], budget)
                and child["root_manifest_sha256"] == file_sha(root_path, budget), "Generation ancestry hash mismatch")
        ledger_path = canonical(child["parent_ledger_path"])
        require(ledger_path.parent == path.parent and file_sha(ledger_path, budget) == child["parent_ledger_sha256"], "Parent ledger snapshot changed")
        parent_ledger = read_receipt(ledger_path)
        verify_generation_scope(root, chain[-1][1], child, parent_ledger["attempts"])
        for name, sha in child["preserved_receipts_sha256"].items():
            artifact = canonical(name)
            require(artifact.is_relative_to(directory) and artifact != directory / "execution.json"
                    and file_sha(artifact, budget) == sha, "Immutable ancestral receipt changed")
        require(child["root_approval_sha256"] == parent_ledger["approval_sha256"], "Generation root approval mismatch")
        chain.append((path, child))
    return chain


def verify_manifest(directory, budget=None, *, check_git=True):
    directory = checked_output(directory)
    manifest = generation_chain(directory, budget)[-1][1]
    require(manifest.get("format_version") == "functional_climbing_plan_v1" and manifest.get("active_root") == str(ROOT)
            and manifest.get("output_root") == str(directory), "Foreign/stale plan")
    validate_config(manifest["config"], generation=bool(manifest["generation_index"]))
    require(read_json(manifest["config_path"]) == manifest["config"]
            and file_sha(manifest["config_path"], budget) == manifest["config_sha256"], "Frozen config changed")
    files = source_hashes(budget)
    require(files == manifest["files_sha256"] and manifest["src_inventory"] == sorted(p for p in files if p.startswith("src/"))
            and manifest["src_count"] == len(manifest["src_inventory"]), "Complete frozen source inventory changed")
    require(runtime_identity() == manifest["runtime"], "Frozen runtime changed")
    if check_git:
        require(git_commit() == manifest["git_commit"], "Frozen commit changed")
    require(all(manifest.get(k) is False for k in ("physics_resume", "automatic_retry", "training_authorized", "native_authorized"))
            and manifest.get("controller_revisions_supported") is True
            and manifest.get("controller_source_sha256") == controller_sha(files), "Plan authority/lifecycle flags changed")
    require(not manifest["generation_index"] or manifest.get("producer_git") == manifest["git_commit"]
            and digest(manifest.get("root_approval_sha256")), "Generation producer/approval binding changed")
    if budget:
        budget.check("verified manifest", publication=budget.publishing)
    return manifest


def validate_authorization(approval, manifest, manifest_sha):
    require(manifest.get("root_manifest_sha256", manifest_sha) not in CLOSED_CAMPAIGN_MANIFESTS,
            "campaign closed by user")
    fields = {"format_version", "campaign_id", "manifest_sha256", "limits", "native_authorized",
              "training_authorized", "user_authorization_text"}
    revision_fields = {"controller_revisions_authorized", "max_refinement_attempts"}
    require(isinstance(approval, dict) and set(approval) in (fields, fields | revision_fields), "Require explicit user approval JSON, not flags/config")
    require(approval["format_version"] == "functional_climbing_approval_v1"
            and approval["campaign_id"] == manifest["campaign_id"] and approval["manifest_sha256"] == manifest.get("root_manifest_sha256", manifest_sha)
            and digest(manifest_sha) and value_sha(approval["limits"]) == value_sha(manifest["config"]["limits"]), "Approval not bound to exact campaign/manifest/limits")
    require(approval["native_authorized"] is True and approval["training_authorized"] is False
            and isinstance(approval["user_authorization_text"], str) and approval["user_authorization_text"].strip(),
            "Explicit user native authorization text required; training remains forbidden")
    if revision_fields <= set(approval):
        require(type(approval["controller_revisions_authorized"]) is bool and type(approval["max_refinement_attempts"]) is int
                and 0 <= approval["max_refinement_attempts"] <= 4, "Invalid explicit refinement allowance")
    if manifest["generation_index"]:
        require(approval.get("controller_revisions_authorized") is True and approval.get("max_refinement_attempts", 0) > 0,
                "Root approval does not authorize controller revisions")
        require(sum("qualification_role" in j for j in manifest["config"]["jobs"]) <= approval["max_refinement_attempts"], "Refinement allowance exhausted")
    return approval


def committed_producer():
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout
    require(not status.strip(), "Refreeze requires a committed clean working tree")
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *source_hashes()], cwd=ROOT,
                   check=True, capture_output=True, text=True)
    return git_commit()


def physical_binding(job, receipt):
    """Bind physical construction, not path parameters or a claimed native result."""
    inputs = receipt.get("fixture_inputs", {})
    required = {"scene", "profile", "task", "seed_qpos", "dt_s", "model_xml_sha256", "model_binary_sha256", "mjcf_xml"}
    require(required <= set(inputs) and isinstance(inputs["scene"], dict) and isinstance(inputs["profile"], dict)
            and isinstance(inputs["seed_qpos"], list) and inputs["seed_qpos"]
            and all(number(abs(v)) for v in inputs["seed_qpos"] if type(v) in (int, float))
            and all(type(v) in (int, float) for v in inputs["seed_qpos"])
            and inputs["dt_s"] == job["timestep"] and inputs["task"] == job["task"], "Missing physical scene/profile/task/source binding")
    require(isinstance(inputs["mjcf_xml"], str) and hashlib.sha256(inputs["mjcf_xml"].encode()).hexdigest() == inputs["model_xml_sha256"]
            and all(digest(inputs[k]) and inputs[k] == receipt.get(k) for k in ("model_xml_sha256", "model_binary_sha256")),
            "Physical model/XML binding differs")
    return {k: inputs[k] for k in required - {"mjcf_xml"}} | {"goal_contacts": job["goal_contacts"],
        "moves": job["moves"], "min_pelvis_rise_m": job["min_pelvis_rise_m"], "task": job["task"],
        "fixture": job["fixture"], "preparation_mode": job["preparation_mode"], "preparation_s": job["preparation_s"],
        "foot_reference_mode": job["foot_reference_mode"], "allocation_mode": job["allocation_mode"],
        **({"source_startup": job["source_startup"]} if "source_startup" in job else {}),
        **({"reference_continuation": job["reference_continuation"]} if "reference_continuation" in job else {})}


def root_binding(directory, root, role, budget=None):
    path = directory / "physical-bindings" / f"{role}.json"
    binding = read_receipt(path)
    require(binding["root_manifest_sha256"] == file_sha(directory / "manifest.json", budget)
            and binding["controller_source_sha256"] == root["controller_source_sha256"], "Root physical binding has foreign producer")
    preflight_path = canonical(binding["preflight_path"])
    require(preflight_path.is_relative_to(directory) and file_sha(preflight_path, budget) == binding["preflight_sha256"], "Root preflight binding changed")
    request = read_receipt(preflight_path.parent / "worker-request.json")
    original = next(j for j in root["config"]["jobs"] if j["id"] == role)
    require(request["manifest_sha256"] == binding["root_manifest_sha256"] and request["job"] == original,
            "Root binding is not same-producer exact job evidence")
    require(request["controller_source_sha256"] == root["controller_source_sha256"], "Root binding has foreign controller source")
    require(binding["physical"] == physical_binding(original, load_worker_result(preflight_path.parent / "worker-request.json", budget)),
            "Root physical family differs from published receipt")
    return binding["physical"]


def bind_preflight(directory, manifest, job, request_path, receipt, budget=None):
    require(receipt.get("controller_source_sha256") == manifest["controller_source_sha256"], "Preflight source contract differs from current producer")
    if not manifest["generation_index"]:
        if "fixture_inputs" not in receipt:
            return  # No permission for a future refinement without a published binding.
        physical = physical_binding(job, receipt)
        path = directory / "physical-bindings" / f"{job['id']}.json"
        if path.exists():
            require(read_receipt(path)["physical"] == physical, "Root fixture changed between preflights")
        else:
            path.parent.mkdir(exist_ok=True)
            write_json(path, dict(root_manifest_sha256=file_sha(directory / "manifest.json", budget),
                controller_source_sha256=manifest["controller_source_sha256"], physical=physical,
                preflight_path=str(request_path.parent / "worker-result.json"),
                preflight_sha256=file_sha(request_path.parent / "worker-result.json", budget)), budget=budget)
    else:
        root = read_receipt(directory / "manifest.json")
        require(physical_binding(job, receipt) == root_binding(directory, root, job.get("qualification_role", job["id"]), budget),
                "New preflight changed root model/seed/profile/scene/gains/goal family")


def bootstrap_failure_proof(directory, root, ledger, audit_path, audit_sha, failed_ledger_path=None):
    """One pinned pre-model import failure, never general native crash recovery."""
    frozen = BOOTSTRAP_FAILURE
    require(file_sha(directory / "manifest.json") == frozen["manifest_sha256"]
            and root["git_commit"] == frozen["producer_git"]
            and all(root["files_sha256"].get(p) == sha for p, sha in frozen["sources_sha256"].items())
            and file_sha(failed_ledger_path or directory / "execution.json") == frozen["ledger_sha256"], "Not the frozen bootstrap failure/source")
    key = frozen["job_id"]
    require(ledger["state"] == "failed_closed" and set(ledger["attempts"]) == {key}
            and ledger["errors"] == [f"ValueError: Episode worker failed: {key}; never retry"], "Unknown native failure")
    entry = ledger["attempts"][key]
    folder = canonical(entry["directory"])
    require(folder == directory / "jobs" / key and entry["state"] == "unconfirmed"
            and entry["wall_charged_s"] == ledger["limits"]["episode_timeout_s"]
            and entry["wall_reserved_s"] == 0
            and {p.name for p in folder.iterdir()} == {"worker-request.json", "worker-request.log", "dispatch.json", "attempt.json"},
            "Bootstrap repair requires no model, functional record or result")
    log = folder / "worker-request.log"
    require(file_sha(log) == frozen["log_sha256"], "Not the exact pre-initialization ImportFence trace")
    request, dispatch, attempt = [read_receipt(folder / n) for n in ("worker-request.json", "dispatch.json", "attempt.json")]
    require(request["kind"] == "episode" and request["job"] == entry["job"]
            and dispatch["worker_request_sha256"] == file_sha(folder / "worker-request.json")
            and all(r["manifest_sha256"] == frozen["manifest_sha256"] and r["job_sha256"] == entry["job_sha256"]
                    for r in (request, dispatch, attempt)), "Bootstrap request/dispatch/attempt changed")
    audit_path = canonical(audit_path)
    require(audit_path.is_relative_to(directory) and digest(audit_sha) and file_sha(audit_path) == audit_sha,
            "Independent bootstrap audit artifact/hash required inside campaign")
    bindings = {str(p): file_sha(p) for p in (directory / "manifest.json",
        directory / "campaign-start.json", canonical(ledger["approval_path"]), log,
        folder / "worker-request.json", folder / "dispatch.json", folder / "attempt.json", canonical(entry["preflight_path"]))}
    bindings[str(directory / "execution.json")] = frozen["ledger_sha256"]
    proof = read_receipt(audit_path)
    require(proof.get("format_version") == "functional_climbing_bootstrap_audit_v1"
            and proof.get("classification") == "audited_bootstrap_class"
            and proof.get("bindings_sha256") == bindings and proof.get("entry_sha256") == value_sha(entry)
            and proof.get("source_sha256") == frozen["sources_sha256"]
            and proof.get("producer_git") == frozen["producer_git"]
            and type(proof.get("integration_steps")) is int and proof["integration_steps"] == 0
            and proof.get("model_initialized") is False and proof.get("session_initialized") is False,
            "Independent bootstrap audit does not prove the pinned zero-integration boundary")
    observed = ledger["last_monotonic_s"] - entry["reserved_at_monotonic_s"]
    require(number(observed), "Invalid original failure-close clock")
    return dict(classification="audited_bootstrap_class", job_id=key, entry_sha256=value_sha(entry),
        old_state=ledger["state"], old_errors=ledger["errors"], old_ledger_sha256=frozen["ledger_sha256"],
        raw_log_path=str(log), raw_log_sha256=frozen["log_sha256"], audit_path=str(audit_path), audit_sha256=audit_sha,
        observed_dispatch_to_failure_close_s=observed, raw_wall_charged_s=entry["wall_charged_s"],
        nonrefundable_wall_debit_s=max(0., entry["wall_charged_s"] - observed), integration_steps=0,
        evidence_classification="UNCONFIRMED_SPENT", physical_verdict=None, qualified_witness=False)


def require_campaign_inactive():
    # No PID receipt existed in the original runner. Fail closed on inaccessible proc metadata.
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        if path.parent.name == str(os.getpid()):
            continue
        try:
            argv = path.read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        require(not (any(b"validate_functional_climbing.py" in a for a in argv)
                     and any(a in (b"--run", b"--worker") for a in argv)), "Campaign parent/worker still exists")
        require(not (argv and b"ffmpeg" in argv[0] and any(str(ROOT / "outputs").encode() in a for a in argv)),
                "Campaign encoder still exists")


def admitted_spent(ledger, key, entry):
    return entry["state"] == "complete" or any(r["job_id"] == key and r["entry_sha256"] == value_sha(entry)
        and r["classification"] == "audited_bootstrap_class" for r in ledger.get("administrative_recoveries", []))


def verify_bootstrap_recoveries(directory, ledger, chain):
    recoveries = [m["bootstrap_recovery"] for _, m in chain if "bootstrap_recovery" in m]
    require(ledger.get("administrative_recoveries", []) == recoveries, "Recovery history/debit removed or changed")
    for recovery in recoveries:
        snapshot = canonical(recovery["old_ledger_path"])
        old = read_receipt(snapshot)
        verified = bootstrap_failure_proof(directory, chain[0][1], old, recovery["audit_path"], recovery["audit_sha256"], snapshot)
        require(recovery == {**verified, "old_ledger_path": str(snapshot)}
                and all(ledger["attempts"].get(k) == e for k, e in old["attempts"].items())
                and all(ledger[k] == old[k] for k in ("started_monotonic_s", "deadline_monotonic_s", "start_receipt_sha256")),
                "Recovery changed failure, spent charge or original clock")
    return recoveries


def refreeze_campaign(directory, refinement_config, approval_path=None, *, clock=time.monotonic,
                      rss_sampler=None, boot=None, repair_bootstrap=False, bootstrap_audit=None, bootstrap_audit_sha256=None):
    """No native work. Only explicit audited bootstrap repair appends a recovery ledger."""
    directory = checked_output(directory)
    require(file_sha(directory / "manifest.json") not in CLOSED_CAMPAIGN_MANIFESTS, "campaign closed by user")
    rss_sampler = proc_tree_rss if rss_sampler is None else rss_sampler
    boot = boot_id if boot is None else boot
    lock = directory / "execution.lock"
    if repair_bootstrap:
        require_campaign_inactive()
    with lock.open("x"):
        pass
    home, home_created, release_lock = None, False, True
    try:
        chain = generation_chain(directory)
        root, parent = chain[0][1], chain[-1][1]
        root_sha = file_sha(chain[0][0])
        ledger = read_receipt(directory / "execution.json")
        approval_path = canonical(approval_path or ledger["approval_path"])
        approval = validate_authorization(read_json(approval_path), root, root_sha)
        require(approval.get("controller_revisions_authorized") is True and approval.get("max_refinement_attempts", 0) > 0,
                "Root approval does not authorize controller revisions")
        validate_ledger(ledger, parent, root_sha, file_sha(approval_path), boot(), clock())
        verify_start(directory, ledger)
        recovery = None
        if repair_bootstrap:
            require(len(chain) == 1 and not ledger.get("administrative_recoveries"), "Bootstrap repair is one-time root-only")
            recovery = bootstrap_failure_proof(directory, root, ledger, bootstrap_audit, bootstrap_audit_sha256)
        else:
            require(ledger["state"] == "sealed" and not ledger["errors"]
                    and all(admitted_spent(ledger, k, e) for k, e in ledger["attempts"].items()),
                    "Refreeze requires an inactive sealed campaign, no supervised/unconfirmed workers")
            verify_seal(directory, ledger)
        budget = CampaignBudget({**ledger}, root["config"]["limits"], clock=clock, rss_sampler=rss_sampler)
        if recovery:
            budget.ledger["administrative_recoveries"] = [recovery]
        budget.check("refreeze start")
        commit = committed_producer()
        require(not recovery or commit != root["git_commit"], "Repair producer must be a new clean commit")
        child = build_manifest(refinement_config, directory, generation=True)
        require(child["git_commit"] == commit, "Producer changed while refreezing")
        verify_generation_scope(root, parent, child, ledger["attempts"])
        if recovery:
            require(all(child["files_sha256"].get(p) == root["files_sha256"][p] for p in root["src_inventory"]),
                    "Bootstrap recovery must preserve ALL physical sources")
            for original in root["config"]["jobs"]:
                root_binding(directory, root, original["id"], budget)
        require(sum("qualification_role" in j for j in child["config"]["jobs"]) <= approval["max_refinement_attempts"], "Refinement allowance exhausted")
        for job in child["config"]["jobs"]:
            # Every future dispatched job must have a root-producer physical baseline.
            if job["id"] not in ledger["attempts"]:
                root_binding(directory, root, job.get("qualification_role", job["id"]), budget)
        index = len(chain)
        home = directory / "generations" / f"{index:04d}"
        home.mkdir(parents=True, exist_ok=False)
        home_created = True
        parent_snapshot = home / "parent-execution.json"
        write_json(parent_snapshot, ledger, budget=budget)
        require(file_sha(parent_snapshot, budget) == file_sha(directory / "execution.json", budget), "Parent ledger snapshot differs")
        preserved = {str(p): file_sha(p, budget) for p in sorted(directory.rglob("*"))
            if p.is_file() and p not in (lock, directory / "execution.json") and not p.is_relative_to(home)}
        child.update(generation_index=index, parent_manifest_sha256=file_sha(chain[-1][0], budget),
            root_manifest_sha256=root_sha, root_approval_sha256=file_sha(approval_path, budget),
            producer_git=commit, parent_ledger_path=str(parent_snapshot), parent_ledger_sha256=file_sha(parent_snapshot, budget),
            preserved_receipts_sha256=preserved,
            refreeze_peak_process_tree_rss_bytes=budget.ledger.get("peak_process_tree_rss_bytes", 0))
        if recovery:
            recovery.update(old_ledger_path=str(parent_snapshot))
            child.update(bootstrap_recovery=recovery, start_receipt_sha256=ledger["start_receipt_sha256"],
                started_monotonic_s=ledger["started_monotonic_s"], deadline_monotonic_s=ledger["deadline_monotonic_s"])
        require(source_hashes(budget) == child["files_sha256"] and committed_producer() == commit, "Producer changed before generation publication")
        write_json(home / "manifest.json", child, budget=budget)
        budget.check("refreeze published")
        write_json(home / "refreeze-seal.json", dict(manifest_sha256=file_sha(home / "manifest.json", budget),
            parent_ledger_sha256=child["parent_ledger_sha256"], root_approval_sha256=child["root_approval_sha256"]), budget=budget)
        budget.check("refreeze sealed")
        if recovery:
            continuation = {**ledger, "state": "recovered", "errors": [], "administrative_recoveries": [recovery]}
            write_ledger(directory, continuation, child, budget)
            write_json(home / "recovery-seal.json", dict(kind="bootstrap_recovery_not_physical_seal",
                recovery_sha256=value_sha(recovery), manifest_sha256=file_sha(home / "manifest.json", budget),
                old_ledger_sha256=recovery["old_ledger_sha256"], raw_log_sha256=recovery["raw_log_sha256"],
                ledger_sha256=file_sha(directory / "execution.json", budget)), budget=budget)
        return read_receipt(home / "manifest.json")
    except BaseException as error:
        if home_created:
            try:
                write_json(home / "refreeze-failed.json", dict(complete=False, error=f"{type(error).__name__}: {error}"))
            except BaseException as publication_error:
                release_lock = False
                error.add_note(f"Failure receipt unavailable; retain campaign lock: {publication_error}")
        raise
    finally:
        if release_lock:
            lock.unlink()


def role_witnesses(records, ledger, source):
    roles = {}
    for key, record in records.items():
        entry = ledger["attempts"][key]
        if entry.get("state") == "complete" and qualified(record) and entry["controller_source_sha256"] == source:
            roles.setdefault(entry["job"].get("qualification_role", key), key)
    return roles


def role_ready(job, records, ledger, manifest):
    return set(job["requires_success"]) <= role_witnesses(records, ledger, manifest["controller_source_sha256"]).keys()


def generation_audit(directory, manifest, helper):
    """Audit immutable native evidence, without asking old producers to be current."""
    ledger = read_receipt(directory / "execution.json")
    chain = generation_chain(directory)
    verify_bootstrap_recoveries(directory, ledger, chain)
    producers = {file_sha(p): m for p, m in chain}
    rows, roles = [], {}
    for key, entry in ledger["attempts"].items():
        row = dict(id=key, state=entry["state"], complete=False, success=False)
        rows.append(row)
        if entry["state"] != "complete":
            if admitted_spent(ledger, key, entry):
                row.update(classification="UNCONFIRMED_SPENT", audited_bootstrap_class=True,
                           integrity_checked=True, physical_verdict=None, qualified_witness=False)
            continue
        producer = producers[entry["generation_manifest_sha256"]]
        folder = canonical(entry["directory"])
        require(folder == manifest_path(directory, producer).parent / "jobs" / key, "Foreign ancestral episode directory")
        request_path = folder / "worker-request.json"
        request = read_receipt(request_path)
        dispatch, attempt = read_receipt(folder / "dispatch.json"), read_receipt(folder / "attempt.json")
        require(file_sha(folder / "worker-result.json") == entry["result_sha256"]
                and request["controller_source_sha256"] == entry["controller_source_sha256"] == producer["controller_source_sha256"]
                and request["manifest_sha256"] == entry["generation_manifest_sha256"]
                and dispatch["worker_request_sha256"] == file_sha(request_path)
                and dispatch["controller_source_sha256"] == entry["controller_source_sha256"]
                and dispatch["dependency_witnesses"] == entry["dependency_witnesses"]
                and all(r["job_sha256"] == entry["job_sha256"] and r["manifest_sha256"] == request["manifest_sha256"]
                        for r in (dispatch, attempt)), "Ancestral dispatch/producer binding changed")
        preflight_path = canonical(entry["preflight_path"])
        require(file_sha(preflight_path) == entry["preflight_sha256"], "Ancestral preflight changed")
        pref = load_worker_result(preflight_path.parent / "worker-request.json")
        record = episode_complete(load_worker_result(request_path), job=entry["job"], preflight=pref)
        require(read_receipt(folder / "functional-evidence.json") == record, "Literal episode evidence differs from envelope")
        expected = {"model.xml", "record.json", "trajectory.npz", *[f"move-{i:02d}.json" for i in range(len(record.get("moves", [])))]}
        require(set(record.get("artifacts_sha256", {})) == expected, "Missing ancestral artifacts")
        for name, sha in record["artifacts_sha256"].items():
            require(canonical(folder / name).parent == folder and file_sha(folder / name) == sha, "Ancestral artifact changed")
        for index, move in enumerate(record.get("moves", [])):
            require(read_receipt(folder / f"move-{index:02d}.json")["raw"] == move, "Ancestral raw move changed")
        helper._audit_trajectory(folder, record)
        verdict = helper.qualify_episode(record)
        require(verdict["complete"] is True and verdict["success"] is record["qualification_passed"], "Independent ancestral qualification differs")
        for role, witness_id in entry["dependency_witnesses"].items():
            witness = ledger["attempts"][witness_id]
            before = load_worker_result(canonical(witness["directory"]) / "worker-request.json")
            require(witness["controller_source_sha256"] == entry["controller_source_sha256"]
                    and witness["job"].get("qualification_role", witness_id) == role and qualified(before)
                    and witness["reserved_at_monotonic_s"] + witness["wall_charged_s"] <= entry["reserved_at_monotonic_s"],
                    "Ancestral dependency was not qualified in this controller epoch before dispatch")
        row.update(complete=True, success=verdict["success"], qualification=verdict)
        if qualified(record) and entry["controller_source_sha256"] == manifest["controller_source_sha256"]:
            role = entry["job"].get("qualification_role", key)
            root = read_receipt(directory / "manifest.json")
            pref = load_worker_result(canonical(entry["preflight_path"]).parent / "worker-request.json")
            require(file_sha(entry["preflight_path"]) == entry["preflight_sha256"]
                    and physical_binding(entry["job"], pref) == root_binding(directory, root, role), "Role physical family changed")
            roles.setdefault(role, key)
    complete = all(r["complete"] or r.get("integrity_checked") is True for r in rows)
    return dict(complete=complete, ok=complete, records=rows, qualified_roles=roles,
                physical_evidence_complete=all(r["complete"] for r in rows),
                controller_source_sha256=manifest["controller_source_sha256"], native_steps=0, physics_resume=False)


def released_dependencies(job, directory, manifest, ledger, helper):
    """Return unmodified raw records only after independent artifact/goal auditing."""
    if not job["requires_success"] or not ledger.get("attempts"):
        return {}
    proof = generation_audit(directory, manifest, helper)
    released = {}
    for role in job["requires_success"]:
        key = proof["qualified_roles"].get(role)
        if key is not None:
            entry = ledger["attempts"][key]
            path = canonical(entry["directory"]) / "worker-result.json"
            require(file_sha(path) == entry["result_sha256"] and entry["controller_source_sha256"] == manifest["controller_source_sha256"],
                    "Released dependency file/source changed")
            released[role] = load_worker_result(path.parent / "worker-request.json")
            require(released[role].get("controller_source_sha256") == manifest["controller_source_sha256"], "Released raw source contract differs")
    return released


def discover_render_tools(*, budget=None):
    """Discover executable identities without importing the encoder or renderer."""
    package = metadata.distribution("imageio-ffmpeg")
    candidates = [Path(package.locate_file(p)) for p in package.files or ()
        if "binaries" in p.parts and p.name.startswith("ffmpeg-") and not p.name.endswith((".py", ".md"))]
    require(len(candidates) == 1, "Freeze exactly one installed imageio FFmpeg executable")
    if os.environ.get("IMAGEIO_FFMPEG_EXE"):
        chosen = canonical(os.environ["IMAGEIO_FFMPEG_EXE"])
        require(chosen in (canonical(candidates[0]), Path("/usr/bin/ffmpeg")), "Untrusted encoder environment override")
        candidates = [chosen]
    tools = {"ffmpeg": candidates[0], "ffprobe": Path("/usr/bin/ffprobe")}
    return {name: dict(path=str(canonical(path)), sha256=file_sha(path, budget)) for name, path in tools.items()}


def render_selection(records, ledger, manifest):
    successes, failures = [], []
    for job in manifest["config"]["jobs"]:
        key = job["id"]
        record, entry = records.get(key, {}), ledger["attempts"].get(key, {})
        if record.get("complete") is not True or entry.get("controller_source_sha256") != manifest["controller_source_sha256"]:
            continue
        limbs = {limb for limb, _ in job["moves"]}
        connected = len(job["moves"]) > 1 and any(l.endswith("HAND") for l in limbs) and any(l.endswith("FOOT") for l in limbs)
        if connected and qualified(record):
            successes.append((-len(job["moves"]), key))
        elif not qualified(record) and type(record.get("native_steps")) is int and record["native_steps"] > 0:
            failures.append((-len(record.get("moves", [])), -record["native_steps"], key))
    return dict(qualified_connected=min(successes)[-1] if successes else None, failure=min(failures)[-1] if failures else None)


def verify_render_result(result, selection, directory, output_dir, records, budget=None):
    require(result.get("complete") is True and result.get("selection") == selection, "Render incomplete or selection changed")
    videos, artifacts = result.get("videos"), result.get("artifacts_sha256")
    selected = {key for key in selection.values() if key is not None}
    require(isinstance(videos, dict) and set(videos) == selected and isinstance(artifacts, dict), "Render needs exact selected jobs/artifact map")
    for relative, sha in artifacts.items():
        path = Path(relative)
        require(not path.is_absolute() and ".." not in path.parts and digest(sha), "Invalid render artifact identity")
        path = canonical(directory / path)
        require(path.is_relative_to(output_dir) and file_sha(path, budget) == sha, "Render artifact escaped output or checksum differs")
    indexed = set(artifacts)
    if "seal_path" in result or "seal_sha256" in result:
        seal = canonical(result["seal_path"])
        require(seal == output_dir / "render-seal.json" and file_sha(seal, budget) == result["seal_sha256"]
                and read_receipt(seal) == {k: v for k, v in result.items() if k not in ("seal_path", "seal_sha256")},
                "Render metadata seal differs from returned artifact report")
        indexed.add(str(seal.relative_to(directory)))
    actual = set()
    for path in output_dir.rglob("*"):
        canonical(path)
        if path.is_file():
            actual.add(str(path.relative_to(directory)))
    require(actual == indexed, "Unlisted/missing render artifacts")
    listed = set()
    for key, paths in videos.items():
        require(isinstance(paths, list) and 1 <= len(paths) <= 2 and len(set(paths)) == len(paths), "Render requires one/two views per selected job")
        for relative in paths:
            require(relative in artifacts and Path(relative).suffix == ".mp4", "Missing selected MP4")
            report_path = str(Path(relative).with_suffix(".json"))
            require(report_path in artifacts, "Missing decoded render report")
            report = read_json(directory / report_path)
            source = records[key]["artifacts_sha256"]
            require(type(report.get("physics_steps_executed")) is int and report["physics_steps_executed"] == 0
                    and report.get("dynamics_replayed") is False and report.get("forces_recomputed") is False
                    and report.get("video_alignment", {}).get("verified") is True
                    and all(report.get("input_identity", {}).get(field) == source[name] for field, name in (
                        ("record_sha256", "record.json"), ("model_xml_sha256", "model.xml"), ("trajectory_sha256", "trajectory.npz"))),
                    "Rendered source/timing/no-physics contract differs")
            listed.add(relative)
    require({p for p in artifacts if Path(p).suffix.lower() == ".mp4"} == listed and (selected or not artifacts), "Undeclared render videos/artifacts")
    return result


def validate_render_command(command, tools, output_dir):
    """Only local stdin/rawvideo encoding and read-only probing, never a shell."""
    require(isinstance(command, (list, tuple)) and command and all(isinstance(v, str) for v in command), "Render subprocess needs argv")
    name = next((name for name, tool in tools.items() if command[0] == tool["path"]), None)
    require(name in ("ffmpeg", "ffprobe") and file_sha(command[0]) == tools[name]["sha256"], "Untrusted render executable")
    if name == "ffmpeg" and list(command[1:]) in (["-version"], ["-hide_banner", "-encoders"]):
        return
    require(len(command) > 2, "Missing render subprocess arguments")
    output = canonical(command[-1])
    require(output.is_relative_to(output_dir) and output.suffix == ".mp4", "Render subprocess path escaped output")
    arity = ({"-y": 0, "-f": 1, "-vcodec": 1, "-s": 1, "-pix_fmt": 1, "-r": 1, "-i": 1,
              "-an": 0, "-v": 1, "-crf": 1, "-qscale:v": 1, "-threads": 1, "-loglevel": 1, "-preset": 1}
             if name == "ffmpeg" else {"-v": 1, "-count_frames": 0, "-select_streams": 1, "-show_entries": 1, "-of": 1})
    values, index = {}, 1
    while index < len(command) - 1:
        flag = command[index]
        require(flag in arity and index + arity[flag] < len(command) - 1, "Unsupported render subprocess option")
        if arity[flag]:
            values.setdefault(flag, []).append(command[index + 1])
        index += 1 + arity[flag]
    if name == "ffmpeg":
        require(values.get("-i") == ["-"] and values.get("-f") == ["rawvideo"]
                and values.get("-vcodec") == ["rawvideo", "libx264"]
                and all(v in ("1", "2") for v in values.get("-threads", [])), "Only bounded stdin rawvideo encoding is permitted")
    else:
        require(values.get("-of") == ["json"] and values.get("-v") == ["error"]
                and values.get("-select_streams") == ["v:0"], "Only read-only video metadata probing is permitted")


def guard_render_processes(state, tools, output_dir):
    original = subprocess.Popen
    def validate(command):
        try:
            validate_render_command(command, tools, output_dir)
        except (ValueError, OSError) as error:
            state.deny(f"render subprocess: {error}")
    def audit(event, args):
        if event == "subprocess.Popen":
            validate(args[1])
    sys.addaudithook(audit)
    def popen(command, *args, **kwargs):
        validate(command)
        if (kwargs.get("shell") or kwargs.get("preexec_fn") not in (None, os.setpgrp)
                or kwargs.get("executable") not in (None, command[0]) or kwargs.get("process_group") is not None
                or kwargs.get("env") is not None or kwargs.get("pass_fds") or kwargs.get("creationflags", 0)):
            state.deny("render subprocess process/shell override")
        # Keep encoders in the supervised render worker's process group.
        # imageio's normal os.setpgrp preexec would otherwise escape that group.
        kwargs.update(close_fds=True, start_new_session=False, preexec_fn=None)
        return original(command, *args, **kwargs)
    subprocess.Popen = popen


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()


def proc_tree_rss():
    """Stdlib-only Linux sampling for inactive plan/refreeze operations."""
    pending, seen, total = [os.getpid()], set(), 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            total += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            pending.extend(map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))
        except FileNotFoundError:
            if pid == os.getpid():
                raise
    return total


def tree_rss():
    import psutil
    owner = psutil.Process()
    total = 0
    for process in (owner, *owner.children(recursive=True)):
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def self_rss():
    return int(Path(f"/proc/{os.getpid()}/statm").read_text(encoding="ascii").split()[1]) * os.sysconf("SC_PAGE_SIZE")


def effective_deadline(ledger):
    debits = [r["nonrefundable_wall_debit_s"] for r in ledger.get("administrative_recoveries", [])]
    require(all(number(v) for v in debits), "Invalid recovery debit")
    return ledger["deadline_monotonic_s"] - sum(debits)


class BudgetExceeded(RuntimeError):
    pass


class CampaignBudget:
    """One immutable deadline; reservations are admission accounting, not new clocks."""
    def __init__(self, ledger, limits, *, clock=time.monotonic, rss_sampler=tree_rss):
        self.ledger, self.limits, self.clock, self.rss_sampler = ledger, limits, clock, rss_sampler
        self.publishing, self.violation = False, None
        self.publication_deadline = effective_deadline(ledger)
        self.phase_deadline = effective_deadline(ledger)
        self.active_deadlines = {key: e["reserved_at_monotonic_s"] + limits["episode_timeout_s"]
            for key, e in ledger.get("attempts", {}).items() if e["state"] == "dispatched"}

    def check(self, stage="runtime", *, publication=None):
        publication = self.publishing if publication is None else publication
        now = self.clock()
        try:
            rss = self.rss_sampler()
            if type(rss) is not int or rss < 0:
                raise ValueError("Invalid process-tree RSS")
            self.ledger["peak_process_tree_rss_bytes"] = max(self.ledger.get("peak_process_tree_rss_bytes", 0), rss)
        except Exception as error:
            self.violation = self.violation or f"RSS_SAMPLER_FAILED: {type(error).__name__}: {error}"
        end = (min(self.publication_deadline, effective_deadline(self.ledger)) if publication else
               effective_deadline(self.ledger) - self.limits["publication_reserve_s"])
        end = min(end, self.phase_deadline)
        if not number(now) or now < self.ledger["started_monotonic_s"]:
            self.violation = self.violation or "Invalid/regressed monotonic clock"
        if now >= end:
            self.violation = self.violation or "CUMULATIVE_WALL_LIMIT"
        if self.ledger.get("peak_process_tree_rss_bytes", 0) > self.limits["max_process_tree_rss_bytes"]:
            self.violation = self.violation or "PROCESS_TREE_RSS_LIMIT"
        if not publication and (any(now >= end for end in self.active_deadlines.values()) or any(
                e["state"] == "dispatched" and now - e["reserved_at_monotonic_s"] >= self.limits["episode_timeout_s"]
                for e in self.ledger.get("attempts", {}).values())):
            self.violation = self.violation or "EPISODE_WALL_LIMIT"
        if self.violation:
            raise BudgetExceeded(f"{self.violation} at {stage}")

    def can_reserve(self):
        self.check("reservation")
        pending = sum(e["wall_reserved_s"] for e in self.ledger.get("attempts", {}).values() if e["state"] == "dispatched")
        remaining = effective_deadline(self.ledger) - self.clock() - self.limits["publication_reserve_s"] - pending
        return (len(self.ledger.get("attempts", {})) < self.limits["max_attempts"]
                and remaining >= self.limits["episode_timeout_s"])


class WorkerCampaignBudget(CampaignBudget):
    rss_observation_scope = "worker_self;parent_authoritative_campaign_tree"

    def __init__(self, ledger, limits):
        super().__init__(ledger, limits, rss_sampler=self_rss)
        self.ledger["rss_observation_scope"] = self.rss_observation_scope


def launch_worker(kind, request_path):
    """Only production launcher. Tests inject a Python fake instead of calling this."""
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MUJOCO_GL": "egl"}
    command = [str(RUNTIME), "-B", str(Path(__file__).resolve()), "--worker", kind, "--request", str(request_path)]
    with request_path.with_suffix(".log").open("x", encoding="utf-8") as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def stop_worker(process):
    # Each production child owns a process group. Clean descendants even on exit 0.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def worker_request(directory, kind, manifest_sha, *, job=None, approval_path=None, approval_sha=None, budget=None,
                   diagnostic=False, render_selection=None, render_tools=None):
    directory = checked_output(directory)
    directory.mkdir(parents=True, exist_ok=False)
    request = dict(kind=kind, manifest_sha256=manifest_sha, job=job, job_sha256=value_sha(job) if job else None,
        approval_path=str(approval_path) if approval_path else None, approval_sha256=approval_sha,
        result_path=str(directory / "worker-result.json"), baseline_only=kind == "baseline", diagnostic=diagnostic,
        render_selection=render_selection, render_tools=render_tools)
    if budget is not None:
        end = budget.publication_deadline if budget.publishing else effective_deadline(budget.ledger) - budget.limits["publication_reserve_s"]
        cap = RENDER_TIMEOUT_S if kind == "render" else budget.limits["episode_timeout_s"] if kind == "episode" else budget.limits["preflight_timeout_s"]
        request["phase_deadline_monotonic_s"] = min(end, budget.clock() + cap)
    roots = [p for p in directory.parents if (p / "manifest.json").is_file()]
    root = roots[-1]
    current = read_receipt(manifest_path(root))
    request.update(campaign_root=str(root), controller_source_sha256=current["controller_source_sha256"])
    path = directory / "worker-request.json"
    write_json(path, request, budget=budget)
    return path


def worker_result(request_path, result, *, budget=None):
    request = read_receipt(request_path)
    write_json(request["result_path"], dict(request_sha256=file_sha(request_path, budget),
        manifest_sha256=request["manifest_sha256"], job_sha256=request["job_sha256"], kind=request["kind"],
        controller_source_sha256=request["controller_source_sha256"], diagnostic=request["diagnostic"], result=result,
        rss_observation_scope=getattr(budget, "rss_observation_scope", None)), budget=budget)


def load_worker_result(request_path, budget=None):
    request, result = read_receipt(request_path), read_receipt(request_path.parent / "worker-result.json")
    require(result["request_sha256"] == file_sha(request_path, budget)
            and all(result[k] == request[k] for k in ("manifest_sha256", "job_sha256", "kind", "controller_source_sha256", "diagnostic")), "Worker receipt identity mismatch")
    require(isinstance(result.get("result"), dict), "Missing helper JSON record")
    return result["result"]


def wait_worker(kind, request_path, *, budget, launcher, cleanup, sleep, timeout, on_poll=None):
    process = None
    failure = None
    started = budget.clock()

    def check(stage):
        if on_poll:
            on_poll()
        budget.check(stage, publication=budget.publishing)
        if budget.clock() - started >= timeout:
            raise BudgetExceeded(f"{kind.upper()}_TIMEOUT at {stage}")

    try:
        check("before spawn")
        process = launcher(kind, request_path)
        check("after spawn")
        while process.poll() is None:
            check(kind)
            sleep(.02)
        process.wait()
        check("worker exit")
        require(process.returncode == 0, f"{kind} worker failed; never retry")
        result = load_worker_result(request_path, budget)
        check("loaded worker result")
        return result
    except BaseException as error:
        failure = error
        raise
    finally:
        if process is not None:
            try:
                cleanup(process)
            except Exception as error:
                if failure is None:
                    raise
                failure.add_note(f"Worker cleanup also failed: {type(error).__name__}: {error}")


def preflight_ready(receipt, job=None):
    require(receipt.get("complete") is True, "Incomplete static helper receipt")
    ready = receipt.get("native_dispatch_ready")
    require(type(ready) is bool, "Static helper must declare literal native_dispatch_ready")
    if ready:
        require(all(digest(receipt.get(k)) for k in ("request_sha256", "model_xml_sha256", "model_binary_sha256")),
                "Dispatch needs exact model/request hashes from helper preflight")
        require(job is None or receipt["request_sha256"] == value_sha(job), "Preflight request differs from exact job")
    for key in ("native_steps", "native_episodes"):
        require(key not in receipt or type(receipt[key]) is int and receipt[key] == 0, "Static helper reported native execution")
    return ready


def baseline_complete(receipt, job):
    require(preflight_ready(receipt, job) is False and receipt.get("baseline_only") is True
            and receipt.get("request_sha256") == value_sha(job)
            and type(receipt.get("native_steps")) is int and receipt["native_steps"] == 0
            and type(receipt.get("native_episodes")) is int and receipt["native_episodes"] == 0
            and type(receipt.get("source_geometry", {}).get("feasible")) is bool,
            "Root baseline must be complete source-only zero-step evidence, never native release")
    physical_binding(job, receipt)
    return receipt


def episode_complete(record, *, job=None, preflight=None):
    require(record.get("complete") is True, "Incomplete native evidence; dispatch remains spent")
    require(all(type(record.get(k)) is bool for k in ("physical_success", "qualification_passed")), "Missing literal physical/qualification verdicts")
    require(not record["qualification_passed"] or record["physical_success"], "Qualification cannot promote physical failure")
    require(job is None or record.get("job") == job, "Native record job differs from frozen request")
    if preflight is not None:
        require(digest(preflight.get("controller_source_sha256"))
                and record.get("controller_source_sha256") == preflight["controller_source_sha256"], "Native controller source differs from admitted preflight")
        require(all(record.get("fixture_inputs", {}).get(k) == preflight[k]
                     for k in ("model_xml_sha256", "model_binary_sha256")), "Native model differs from admitted preflight")
        declared = job if job is not None else record["job"]
        inputs = record.get("fixture_inputs", {})
        observed = dict(fixture_inputs=inputs, **{k: inputs.get(k) for k in ("model_xml_sha256", "model_binary_sha256")})
        require(physical_binding(declared, observed) == physical_binding(declared, preflight),
                "Native fixture differs from admitted preflight: seed/scene/profile/task/timestep")
    return record


def qualified(record):
    return (record.get("complete") is True and record.get("physical_success") is True
            and record.get("qualification_passed") is True)


def validate_ledger(ledger, manifest, manifest_sha, approval_sha, current_boot, now):
    limits = manifest["config"]["limits"]
    require(ledger.get("manifest_sha256") == manifest_sha and ledger.get("approval_sha256") == approval_sha
            and ledger.get("campaign_id") == manifest["campaign_id"] and value_sha(ledger.get("limits")) == value_sha(limits),
            "Ledger belongs to another approved campaign; no new clock/revision")
    require(ledger.get("boot_id") == current_boot and isinstance(current_boot, str) and current_boot.strip(), "Boot changed; no continuation")
    start, end = ledger.get("started_monotonic_s"), ledger.get("deadline_monotonic_s")
    require(number(start) and number(end) and end == start + limits["max_wall_s"]
            and number(ledger.get("last_monotonic_s")) and start <= ledger["last_monotonic_s"] <= now,
            "Invalid/regressed shared campaign clock")
    require(ledger.get("publication_reserved_s") == limits["publication_reserve_s"], "Publication reservation changed")
    jobs = {j["id"]: j for j in manifest["config"]["jobs"]}
    directory = Path(manifest["output_root"])
    chain = generation_chain(directory)
    producers = {file_sha(p): m for p, m in chain}
    attempts = ledger.get("attempts")
    require(isinstance(attempts, dict) and set(attempts) <= set(jobs) and len(attempts) <= limits["max_attempts"], "Foreign/excessive attempts")
    for _, ancestor in chain[1:]:
        for key, old in read_receipt(ancestor["parent_ledger_path"])["attempts"].items():
            require(key in attempts and value_sha(attempts[key]) == value_sha(old), "Immutable ancestral spent attempt removed/changed")
    recoveries = verify_bootstrap_recoveries(directory, ledger, chain)
    for key, entry in attempts.items():
        require(entry.get("job_sha256") == value_sha(jobs[key]) and entry.get("state") in ("complete", "dispatched", "unconfirmed")
                and number(entry.get("reserved_at_monotonic_s")) and start <= entry["reserved_at_monotonic_s"] <= now
                and number(entry.get("wall_reserved_s")) and entry["wall_reserved_s"] <= limits["episode_timeout_s"], "Invalid spent dispatch")
        require(entry["state"] != "complete" or entry["wall_reserved_s"] == 0, "Completed reservation not reconciled")
        producer = producers.get(entry.get("generation_manifest_sha256"), {})
        require(entry.get("job") == jobs[key] and entry["job"] in producer.get("config", {}).get("jobs", [])
                and entry.get("controller_source_sha256") == producer.get("controller_source_sha256"), "Attempt producer/role binding changed")
        require(canonical(entry["directory"]) == manifest_path(directory, producer).parent / "jobs" / key,
                "Attempt directory differs from producer generation")
        require(isinstance(entry.get("dependency_witnesses"), dict)
                and set(entry["dependency_witnesses"]) == set(entry["job"]["requires_success"]), "Missing explicit dependency witnesses")
    require(ledger.get("state") in ("running", "sealed", "failed_closed", "recovered")
            and (ledger.get("state") != "recovered" or recoveries), "Invalid campaign lifecycle")


def verify_start(directory, ledger):
    path = directory / "campaign-start.json"
    start = read_receipt(path)
    require(ledger.get("start_receipt_sha256") == file_sha(path) and all(ledger.get(k) == start.get(k) for k in (
        "campaign_id", "manifest_sha256", "approval_sha256", "limits", "boot_id", "started_utc",
        "started_monotonic_s", "deadline_monotonic_s", "publication_reserved_s")), "Original campaign start/deadline changed")


def existing_campaign_ledger(directory, manifest, *, clock=time.monotonic, boot=boot_id):
    paths = [directory / name for name in ("campaign-start.json", "execution.json")]
    if not any(p.exists() for p in paths):
        return None
    require(all(p.exists() for p in paths), "Incomplete campaign start/ledger; never create a replacement clock")
    ledger = read_receipt(paths[1])
    approval = canonical(ledger["approval_path"])
    require(file_sha(approval) == ledger["approval_sha256"], "Original campaign approval changed")
    validate_authorization(read_json(approval), manifest, file_sha(manifest_path(directory, manifest)))
    validate_ledger(ledger, manifest, file_sha(directory / "manifest.json"), ledger["approval_sha256"], boot(), clock())
    verify_start(directory, ledger)
    return ledger


def verify_seal(directory, ledger, budget=None):
    if ledger["state"] == "recovered":
        manifest = read_receipt(manifest_path(directory))
        recovery = manifest.get("bootstrap_recovery")
        require(recovery is not None and ledger.get("administrative_recoveries") == [recovery], "Missing recovery history")
        seal = read_receipt(manifest_path(directory).parent / "recovery-seal.json")
        require(seal == dict(kind="bootstrap_recovery_not_physical_seal", recovery_sha256=value_sha(recovery),
            old_ledger_sha256=recovery["old_ledger_sha256"], raw_log_sha256=recovery["raw_log_sha256"],
            manifest_sha256=file_sha(manifest_path(directory), budget), ledger_sha256=file_sha(directory / "execution.json", budget),
            payload_sha256=seal["payload_sha256"]), "Recovery seal changed")
        return
    invocation = ledger["invocations"]
    seal = read_receipt(directory / "seals" / f"{invocation:04d}.json")
    require(seal.get("manifest_sha256") == ledger["manifest_sha256"]
            and seal.get("approval_sha256") == ledger["approval_sha256"]
            and seal.get("ledger_sha256") == file_sha(directory / "execution.json", budget)
            and seal.get("report_sha256") == file_sha(directory / "reports" / f"{invocation:04d}.json", budget)
            and seal.get("audit_sha256") == file_sha(directory / "audits" / f"{invocation:04d}" / "worker-result.json", budget)
            and seal.get("render_sha256") == file_sha(directory / "renders" / f"{invocation:04d}" / "worker-result.json", budget),
            "Campaign publication seal is missing/stale/corrupt")
    render_path = directory / "renders" / f"{invocation:04d}"
    request = read_receipt(render_path / "worker-request.json")
    require(request["diagnostic"] is False and read_receipt(directory / "audits" / f"{invocation:04d}" / "worker-request.json")["diagnostic"] is False,
            "Diagnostic worker cannot issue a campaign publication seal")
    records = {key: load_worker_result(canonical(entry["directory"]) / "worker-request.json", budget)
        for key, entry in ledger["attempts"].items() if entry["state"] == "complete"}
    verify_render_result(load_worker_result(render_path / "worker-request.json", budget), request["render_selection"],
                         directory, render_path / "artifacts", records, budget)


def write_ledger(directory, ledger, manifest, budget=None):
    write_json(directory / "execution.json", ledger, exclusive=False, budget=budget)
    if manifest["generation_index"]:
        home = manifest_path(directory, manifest).parent
        view = {**ledger, "manifest_sha256": file_sha(home / "manifest.json", budget),
                "root_manifest_sha256": ledger["manifest_sha256"], "snapshot_only": True,
                "root_ledger_sha256": file_sha(directory / "execution.json", budget)}
        snapshots = home / "ledger-snapshots"
        snapshots.mkdir(exist_ok=True)
        write_json(snapshots / f"{time.time_ns()}.json", view, budget=budget)
        write_json(home / "execution.json", view, exclusive=False, budget=budget)


def run_campaign(directory, approval_path, *, authorize_native=False, selected=None,
                 clock=time.monotonic, rss_sampler=tree_rss, launcher=launch_worker,
                 cleanup=stop_worker, sleep=time.sleep, boot=boot_id, render_tool_provider=discover_render_tools):
    """Fresh attempts only, under root approval and the original campaign clock."""
    require(authorize_native is True, "--run requires --authorize-native AND explicit approval JSON")
    directory = checked_output(directory)
    require(file_sha(directory / "manifest.json") not in CLOSED_CAMPAIGN_MANIFESTS, "campaign closed by user")
    approval_path = canonical(approval_path)
    manifest = verify_manifest(directory)
    manifest_sha, approval_sha = file_sha(manifest_path(directory, manifest)), file_sha(approval_path)
    root_sha = file_sha(directory / "manifest.json")
    validate_authorization(read_json(approval_path), manifest, manifest_sha)
    require(not manifest["generation_index"] or manifest["root_approval_sha256"] == approval_sha, "Generation has foreign root approval")
    # The native campaign starts AFTER approval, before subsequent setup/preflight.
    now, current_boot = clock(), boot()
    require(number(now) and isinstance(current_boot, str) and current_boot.strip(), "Invalid campaign clock/boot")
    config, limits = manifest["config"], manifest["config"]["limits"]
    jobs = {j["id"]: j for j in config["jobs"]}
    selected = list(jobs) if selected is None else selected
    require(isinstance(selected, list) and selected and all(isinstance(k, str) and k in jobs for k in selected)
            and len(selected) == len(set(selected)), "Select only distinct concrete jobs; provisioned slots cannot dispatch")
    ledger_path, lock = directory / "execution.json", directory / "execution.lock"
    with lock.open("x"):
        pass
    active, records, blocked, errors = {}, {}, {}, []
    ledger = None
    budget = None
    try:
        require(file_sha(manifest_path(directory)) == manifest_sha, "Generation changed before campaign lock")
        if ledger_path.exists():
            ledger = read_receipt(ledger_path)
            validate_ledger(ledger, manifest, root_sha, approval_sha, current_boot, now)
            verify_start(directory, ledger)
            require(ledger["state"] in ("sealed", "recovered") and all(admitted_spent(ledger, k, e) for k, e in ledger["attempts"].items()),
                    "Unconfirmed/failed campaign is spent and cannot continue")
            require(ledger.get("errors") == [], "Failed campaign cannot continue")
            verify_seal(directory, ledger)
        else:
            ledger = dict(format_version="functional_climbing_execution_v1", campaign_id=manifest["campaign_id"],
                manifest_sha256=root_sha, approval_sha256=approval_sha, approval_path=str(approval_path), limits=limits, boot_id=current_boot,
                started_utc=datetime.now(timezone.utc).isoformat(), started_monotonic_s=now,
                deadline_monotonic_s=now + limits["max_wall_s"], last_monotonic_s=now,
                publication_reserved_s=limits["publication_reserve_s"], peak_process_tree_rss_bytes=0,
                state="running", invocations=0, attempts={}, errors=[])
        budget = CampaignBudget(ledger, limits, clock=clock, rss_sampler=rss_sampler)
        budget.check("approved setup")
        if not ledger_path.exists():
            write_json(directory / "campaign-start.json", {k: ledger[k] for k in (
                "campaign_id", "manifest_sha256", "approval_sha256", "limits", "boot_id", "started_utc",
                "started_monotonic_s", "deadline_monotonic_s", "publication_reserved_s")}, budget=budget)
            ledger["start_receipt_sha256"] = file_sha(directory / "campaign-start.json", budget)
        ledger["invocations"] += 1
        invocation = ledger["invocations"]
        for key, entry in ledger["attempts"].items():
            if entry["state"] != "complete":
                require(admitted_spent(ledger, key, entry), "Unaudited unconfirmed attempt")
                blocked[key] = "UNCONFIRMED_SPENT"
                continue
            path = canonical(entry["directory"]) / "worker-result.json"
            require(entry["result_sha256"] == file_sha(path, budget), "Completed result hash changed")
            preflight_path = canonical(entry["preflight_path"])
            require(preflight_path.is_relative_to(directory / "preflight")
                    and file_sha(preflight_path, budget) == entry["preflight_sha256"], "Completed preflight hash changed")
            preflight = load_worker_result(preflight_path.parent / "worker-request.json", budget)
            require(preflight_ready(preflight, jobs[key]), "Completed preflight not ready")
            records[key] = episode_complete(load_worker_result(path.parent / "worker-request.json", budget), job=jobs[key], preflight=preflight)
        for key in jobs:
            require(key in ledger["attempts"] or not (manifest_path(directory, manifest).parent / "jobs" / key).exists(), "Unledgered attempt directory; never overwrite")
        ledger.update(state="running", last_monotonic_s=clock(), generation_manifest_sha256=manifest_sha)
        write_ledger(directory, ledger, manifest, budget)
        if not manifest["generation_index"]:
            for original in config["jobs"]:
                binding_path = directory / "physical-bindings" / f"{original['id']}.json"
                if binding_path.exists():
                    root_binding(directory, manifest, original["id"], budget)
                    continue
                verify_manifest(directory, budget)
                request = worker_request(directory / "baselines" / f"{invocation:04d}-{original['id']}", "baseline", manifest_sha,
                    job=original, approval_path=approval_path, approval_sha=approval_sha, budget=budget)
                baseline = wait_worker("baseline", request, budget=budget, launcher=launcher, cleanup=cleanup,
                    sleep=sleep, timeout=limits["preflight_timeout_s"])
                baseline_complete(baseline, original)
                bind_preflight(directory, manifest, original, request, baseline, budget)
                verify_manifest(directory, budget)
        todo = [jobs[k] for k in selected if k not in ledger["attempts"]]

        def collect_finished():
            for key, (process, request_path) in list(active.items()):
                if process.poll() is None:
                    continue
                process.wait()
                require(process.returncode == 0, f"Episode worker failed: {key}; never retry")
                entry = ledger["attempts"][key]
                preflight_path = canonical(entry["preflight_path"])
                require(file_sha(preflight_path, budget) == entry["preflight_sha256"], "Dispatched preflight changed")
                preflight = load_worker_result(preflight_path.parent / "worker-request.json", budget)
                record = episode_complete(load_worker_result(request_path, budget), job=jobs[key], preflight=preflight)
                verify_manifest(directory, budget)
                path = request_path.parent / "worker-result.json"
                entry = ledger["attempts"][key]
                entry.update(state="complete", result_sha256=file_sha(path, budget), wall_reserved_s=0.,
                             wall_charged_s=clock() - entry["reserved_at_monotonic_s"])
                records[key] = record
                write_ledger(directory, ledger, manifest, budget)
                cleanup(process)
                budget.check("completed episode cleanup")
                budget.active_deadlines.pop(key, None)
                del active[key]

        while todo or active:
            collect_finished()
            budget.check("scheduler")
            require(file_sha(approval_path, budget) == approval_sha, "Approval changed during campaign")
            ready = next((j for j in todo if role_ready(j, records, ledger, manifest)), None)
            if ready is not None and len(active) < limits["workers"]:
                if not budget.can_reserve():
                    if not active:
                        blocked.update({j["id"]: "BLOCKED_BUDGET" for j in todo})
                        break
                else:
                    verify_manifest(directory, budget)
                    key = ready["id"]
                    request_path = worker_request(directory / "preflight" / f"{invocation:04d}-{key}", "preflight", manifest_sha,
                        job=ready, approval_path=approval_path, approval_sha=approval_sha, budget=budget)
                    preflight = wait_worker("preflight", request_path, budget=budget, launcher=launcher, cleanup=cleanup,
                        sleep=sleep, timeout=limits["preflight_timeout_s"], on_poll=collect_finished)
                    bind_preflight(directory, manifest, ready, request_path, preflight, budget)
                    if not preflight_ready(preflight, ready):
                        blocked[key] = "BLOCKED_PREFLIGHT"
                        todo.remove(ready)
                        continue
                    verify_manifest(directory, budget)
                    require(file_sha(approval_path, budget) == approval_sha, "Approval changed during preflight")
                    if not budget.can_reserve():
                        blocked[key] = "BLOCKED_BUDGET"
                        todo.remove(ready)
                        continue
                    # Persist spent attempt BEFORE mkdir, receipt publication or process launch.
                    witnesses = role_witnesses(records, ledger, manifest["controller_source_sha256"])
                    ledger["attempts"][key] = dict(state="dispatched", job_sha256=value_sha(ready),
                        job=ready, controller_source_sha256=manifest["controller_source_sha256"],
                        dependency_witnesses={role: witnesses[role] for role in ready["requires_success"]},
                        generation_manifest_sha256=manifest_sha,
                        directory=str(manifest_path(directory, manifest).parent / "jobs" / key),
                        reserved_at_monotonic_s=clock(), wall_reserved_s=limits["episode_timeout_s"],
                        preflight_path=str(request_path.parent / "worker-result.json"),
                        preflight_sha256=file_sha(request_path.parent / "worker-result.json", budget))
                    budget.active_deadlines[key] = ledger["attempts"][key]["reserved_at_monotonic_s"] + limits["episode_timeout_s"]
                    write_ledger(directory, ledger, manifest, budget)
                    attempt_request = worker_request(Path(ledger["attempts"][key]["directory"]), "episode", manifest_sha,
                        job=ready, approval_path=approval_path, approval_sha=approval_sha, budget=budget)
                    write_json(attempt_request.parent / "dispatch.json", dict(job_sha256=value_sha(ready),
                        manifest_sha256=manifest_sha, approval_sha256=approval_sha,
                        controller_source_sha256=manifest["controller_source_sha256"],
                        dependency_witnesses=ledger["attempts"][key]["dependency_witnesses"],
                        preflight_sha256=ledger["attempts"][key]["preflight_sha256"],
                        worker_request_sha256=file_sha(attempt_request, budget)), budget=budget)
                    budget.check("before episode spawn")
                    require(file_sha(approval_path, budget) == approval_sha, "Approval changed before native launch")
                    process = launcher("episode", attempt_request)
                    active[key] = (process, attempt_request)
                    budget.check("after episode spawn")
                    todo.remove(ready)
                    continue
            if active:
                sleep(.02)
            else:
                blocked.update({j["id"]: "BLOCKED_DEPENDENCY" for j in todo})
                break
        verify_manifest(directory, budget)
    except BaseException as error:
        errors.append(f"{type(error).__name__}: {error}")
    finally:
        for process, _ in active.values():
            try:
                cleanup(process)
            except Exception as error:
                errors.append(f"Worker cleanup failed: {type(error).__name__}: {error}")
        try:
            if budget is not None:
                # Resource violations are sticky. Failed campaigns get best-effort
                # diagnostic receipts, never a success seal or further helper work.
                for entry in ledger["attempts"].values():
                    if entry["state"] == "dispatched":
                        entry.update(state="unconfirmed", wall_charged_s=entry["wall_reserved_s"], wall_reserved_s=0.)
                ledger.update(state="failed_closed" if errors else "running", last_monotonic_s=clock(), errors=errors)
                budget.publishing = True
                budget.publication_deadline = min(effective_deadline(ledger), clock() + limits["publication_reserve_s"])
                ledger["publication_deadline_monotonic_s"] = budget.publication_deadline
                audit = rendered = None
                publication_failed = False
                chosen = render_selection(records, ledger, manifest)
                if not errors:
                    try:
                        budget.check("publication reserve", publication=True)
                        tools = render_tool_provider(budget=budget)
                        render_request = worker_request(directory / "renders" / f"{ledger['invocations']:04d}", "render", manifest_sha,
                            approval_path=approval_path, approval_sha=approval_sha, budget=budget,
                            render_selection=chosen, render_tools=tools)
                        write_ledger(directory, ledger, manifest, budget)
                        rendered = wait_worker("render", render_request, budget=budget, launcher=launcher, cleanup=cleanup,
                            sleep=sleep, timeout=RENDER_TIMEOUT_S)
                        verify_render_result(rendered, chosen, directory, render_request.parent / "artifacts", records, budget)
                        verify_manifest(directory, budget)
                        audit_request = worker_request(directory / "audits" / f"{ledger['invocations']:04d}", "audit", manifest_sha,
                            approval_path=approval_path, approval_sha=approval_sha, budget=budget)
                        write_ledger(directory, ledger, manifest, budget)
                        audit = wait_worker("audit", audit_request, budget=budget, launcher=launcher, cleanup=cleanup,
                            sleep=sleep, timeout=limits["publication_reserve_s"])
                        require(audit.get("complete") is True and audit.get("ok") is True, "Independent offline audit failed")
                        verify_manifest(directory, budget)
                        budget.check("before final seal", publication=True)
                    except BaseException as error:
                        publication_failed = True
                        errors.append(f"Evidence publication failed: {type(error).__name__}: {error}")
                ledger.update(state="failed_closed" if errors else "sealed", last_monotonic_s=clock(), errors=errors,
                              wall_elapsed_s=clock() - ledger["started_monotonic_s"])
                report = dict(format_version="functional_climbing_report_v1", campaign_id=manifest["campaign_id"],
                    manifest_sha256=manifest_sha, evidence_complete=not errors,
                    all_jobs_collected=len(records) == len(jobs), errors=errors, audit=audit, render=rendered,
                    functional_demo_qualified=bool(not errors and chosen["qualified_connected"] is not None
                        and jobs[chosen["qualified_connected"]].get("qualification_scope", "functional") != "prerequisite"),
                    functional_demo_scope=("prerequisite chain only; NOT a climbing demonstration"
                        if chosen["qualified_connected"] is not None and jobs[chosen["qualified_connected"]].get("qualification_scope") == "prerequisite"
                        else "representative current-controller connected task; not six/eight unless that task qualified"),
                    publication_failure_class="EVIDENCE_PUBLICATION_FAILURE" if publication_failed else None,
                     unconfirmed_spent=[k for k, e in ledger["attempts"].items() if e["state"] == "unconfirmed"],
                     records=[dict(id=k, state=blocked.get(k, ledger["attempts"].get(k, {}).get("state", "UNATTEMPTED")),
                                  result=records.get(k)) for k in jobs],
                    provisioned_refinement_slots=config["provisioned_refinement_slots"],
                    training_authorized=False, physics_resume=False, ledger=ledger)
                reports = directory / "reports"
                reports.mkdir(exist_ok=True)
                # Diagnostic failure receipts are explicitly unsealed. An exhausted
                # budget must not prevent preserving the original failure reason.
                final_budget = None if errors else budget
                try:
                    write_ledger(directory, ledger, manifest, final_budget)
                    report["ledger"] = read_receipt(ledger_path)
                    write_json(reports / f"{ledger['invocations']:04d}.json", report, budget=final_budget)
                    if not errors:
                        seals = directory / "seals"
                        seals.mkdir(exist_ok=True)
                        write_json(seals / f"{ledger['invocations']:04d}.json", dict(
                            manifest_sha256=root_sha, generation_manifest_sha256=manifest_sha, approval_sha256=approval_sha,
                            ledger_sha256=file_sha(ledger_path, budget),
                            report_sha256=file_sha(reports / f"{ledger['invocations']:04d}.json", budget),
                            audit_sha256=file_sha(audit_request.parent / "worker-result.json", budget),
                            render_sha256=file_sha(render_request.parent / "worker-result.json", budget),
                            seal_prepared_monotonic_s=clock()), budget=budget)
                        verify_seal(directory, ledger, budget)
                        budget.check("sealed publication", publication=True)
                except BaseException as error:
                    errors.append(f"Publication failed: {type(error).__name__}: {error}")
                    ledger.update(state="failed_closed", errors=errors, last_monotonic_s=clock())
                    write_ledger(directory, ledger, manifest)
                    write_json(reports / f"{ledger['invocations']:04d}-publication-failure.json",
                        dict(complete=False, functional_demo_qualified=False,
                             publication_failure_class="EVIDENCE_PUBLICATION_FAILURE", errors=errors, ledger=ledger))
        finally:
            lock.unlink()
    return not errors


def install_worker_fences(kind, *, render_tools=None, render_output_dir=None, episode_authorized=False):
    # Install BEFORE importing the helper or any application module.
    from scripts import run_reliability_tests as fences
    if kind == "episode":
        require(episode_authorized is True, "Native bootstrap requires verified episode dispatch")
        for name in ("mujoco", "mujoco._functions", "mujoco.rollout", "mujoco._rollout"):
            importlib.import_module(name)
    if kind in ("preflight", "baseline", "render"):
        state = fences.install_guards()
    else:
        state = fences.GuardState()
        sys.meta_path.insert(0, fences.ImportFence(state, no_mujoco=kind == "audit"))
    fences.install_io_fence(state)
    if kind == "render":
        guard_render_processes(state, render_tools, render_output_dir)
    else:
        fences.guard_child_processes(state)
    return state


def run_worker(kind, request_path):
    request_path = checked_output(request_path)
    require(request_path.name == "worker-request.json", "Unregistered worker request path")
    request = read_receipt(request_path)
    require(request["kind"] == kind and request["result_path"] == str(request_path.parent / "worker-result.json"), "Worker request kind/output mismatch")
    directory = checked_output(request["campaign_root"])
    require(request_path.is_relative_to(directory), "Worker escaped campaign")
    manifest = verify_manifest(directory)
    manifest_sha = file_sha(manifest_path(directory, manifest))
    root_sha = file_sha(directory / "manifest.json")
    require(request["manifest_sha256"] == manifest_sha and request["controller_source_sha256"] == manifest["controller_source_sha256"], "Worker manifest binding mismatch")
    if request["approval_path"] is not None:
        require(file_sha(request["approval_path"]) == request["approval_sha256"], "Worker approval changed")
        validate_authorization(read_json(request["approval_path"]), manifest, manifest_sha)
        require(not manifest["generation_index"] or manifest["root_approval_sha256"] == request["approval_sha256"], "Worker has foreign generation approval")
    job = request["job"]
    if kind in ("preflight", "baseline", "episode"):
        require(job in manifest["config"]["jobs"] and request["job_sha256"] == value_sha(job), "Worker job not frozen")
    require(not request["diagnostic"] or kind == "audit" and request["approval_path"] is None, "Invalid diagnostic worker authority")
    limits = manifest["config"]["limits"]
    ledger_path = directory / "execution.json"
    ledger = read_receipt(ledger_path) if request["approval_path"] is not None else None
    if ledger is not None:
        validate_ledger(ledger, manifest, root_sha, request["approval_sha256"], boot_id(), time.monotonic())
        verify_start(directory, ledger)
        require(ledger["state"] == "running", "Worker requires active approved campaign")
    elif kind in ("preflight", "baseline"):
        ledger = existing_campaign_ledger(directory, manifest, clock=time.monotonic, boot=boot_id)
    started = ledger is not None
    if ledger is None:
        require(kind != "episode", "Native worker has no explicit approved ledger")
        require(kind != "render", "Render worker requires the approved campaign budget")
        now = time.monotonic()
        ledger = dict(started_monotonic_s=now, deadline_monotonic_s=now + limits["preflight_timeout_s"] + limits["publication_reserve_s"], attempts={})
    # The parent observes all workers. A child's immutable ledger snapshot must
    # not time out an unrelated worker that the parent has already confirmed.
    owned_attempts = ({job["id"]: ledger["attempts"][job["id"]]} if kind == "episode" and job["id"] in ledger["attempts"] else
                      ledger["attempts"] if started and request["approval_path"] is None and kind == "preflight" else {})
    budget = WorkerCampaignBudget({**ledger, "attempts": owned_attempts}, limits)
    budget.publishing = kind in ("render", "audit") and not request["diagnostic"]
    if budget.publishing:
        require(number(ledger.get("publication_deadline_monotonic_s"))
                and ledger["publication_deadline_monotonic_s"] <= effective_deadline(ledger),
                "Publication worker requires the original bounded publication window")
        budget.publication_deadline = ledger["publication_deadline_monotonic_s"]
    if "phase_deadline_monotonic_s" in request:
        require(number(request["phase_deadline_monotonic_s"]) and request["phase_deadline_monotonic_s"] <= effective_deadline(ledger),
                "Worker phase cannot extend original deadline")
        budget.phase_deadline = request["phase_deadline_monotonic_s"]
    budget.check("worker setup", publication=budget.publishing)
    if kind == "episode":
        require(request["approval_path"] is not None and request_path.parent == manifest_path(directory, manifest).parent / "jobs" / job["id"], "Unapproved/unowned native output")
        entry = ledger["attempts"].get(job["id"], {})
        dispatch = read_receipt(request_path.parent / "dispatch.json")
        require(entry.get("state") == "dispatched" and entry.get("job_sha256") == value_sha(job)
                and dispatch.get("worker_request_sha256") == file_sha(request_path)
                and dispatch.get("manifest_sha256") == manifest_sha
                and dispatch.get("approval_sha256") == request["approval_sha256"]
                and dispatch.get("controller_source_sha256") == manifest["controller_source_sha256"]
                and dispatch.get("dependency_witnesses") == entry.get("dependency_witnesses")
                and dispatch.get("preflight_sha256") == entry.get("preflight_sha256")
                and file_sha(entry["preflight_path"]) == entry["preflight_sha256"], "Native worker lacks spent write-ahead dispatch")
        preflight_path = canonical(entry["preflight_path"])
        require(preflight_path.is_relative_to(directory / "preflight"), "Worker preflight escaped campaign")
        preflight_request = preflight_path.parent / "worker-request.json"
        prior_request = read_receipt(preflight_request)
        require(prior_request["job_sha256"] == value_sha(job) and prior_request["manifest_sha256"] == manifest_sha,
                "Worker preflight belongs to another job/manifest")
        preflight = load_worker_result(preflight_request)
        require(preflight_ready(preflight, job), "Worker preflight not ready")
        if manifest["generation_index"]:
            require(physical_binding(job, preflight) == root_binding(directory, read_receipt(directory / "manifest.json"), job.get("qualification_role", job["id"])), "Worker root physical family mismatch")
            view = read_receipt(request_path.parent.parent.parent / "execution.json")
            require(view.get("snapshot_only") is True and view["manifest_sha256"] == manifest_sha
                    and view["root_manifest_sha256"] == root_sha and view["attempts"].get(job["id"]) == entry
                    and all(view[k] == ledger[k] for k in ("limits", "boot_id", "started_monotonic_s", "deadline_monotonic_s")),
                    "Stale/non-authoritative helper ledger view")
        previous = {}
        for key, prior in ledger["attempts"].items():
            if prior["state"] == "complete":
                prior_path = canonical(prior["directory"]) / "worker-result.json"
                require(prior["result_sha256"] == file_sha(prior_path), "Worker dependency result hash changed")
                previous[key] = load_worker_result(prior_path.parent / "worker-request.json")
        require(role_ready(job, previous, ledger, manifest), "Worker dependency lacks same-controller qualified role")
        for role, witness_id in entry["dependency_witnesses"].items():
            witness = ledger["attempts"].get(witness_id, {})
            require(qualified(previous.get(witness_id, {}))
                    and witness.get("controller_source_sha256") == manifest["controller_source_sha256"]
                    and witness["job"].get("qualification_role", witness_id) == role
                    and witness["reserved_at_monotonic_s"] + witness["wall_charged_s"] <= entry["reserved_at_monotonic_s"],
                    "Worker dependency witness is foreign, unqualified or later than dispatch")
        write_json(request_path.parent / "attempt.json", dict(job_sha256=value_sha(job), manifest_sha256=manifest_sha), budget=budget)
    if kind == "render":
        require(request["render_tools"] == discover_render_tools(budget=budget), "Render executable identities changed")
        budget.render_output_dir = canonical(request_path.parent / "artifacts")
        budget.render_output_dir.mkdir(exist_ok=False)
        budget.render_selection = request["render_selection"]
        budget.render_max_angles = 2
        os.environ["IMAGEIO_FFMPEG_EXE"] = request["render_tools"]["ffmpeg"]["path"]
        state = install_worker_fences(kind, render_tools=request["render_tools"], render_output_dir=budget.render_output_dir)
    else:
        state = install_worker_fences(kind, episode_authorized=True) if kind == "episode" else install_worker_fences(kind)
    helper = importlib.import_module("scripts.functional_climbing_support")
    require(canonical(helper.__file__) == ROOT / "scripts/functional_climbing_support.py", "Foreign helper module")
    budget.check("before helper", publication=budget.publishing)
    if kind in ("preflight", "baseline"):
        budget.released_dependencies = {} if kind == "baseline" else released_dependencies(job, directory, manifest, ledger, helper)
        result = helper.preflight_job(job, output=None, budget=budget, baseline_only=kind == "baseline",
                                      released_dependencies=budget.released_dependencies,
                                      controller_source_sha256=manifest["controller_source_sha256"])
        require(result.get("controller_source_sha256") == manifest["controller_source_sha256"], "Helper preflight source contract differs")
        baseline_complete(result, job) if kind == "baseline" else preflight_ready(result, job)
    elif kind == "episode":
        if manifest["generation_index"]:
            from unittest.mock import patch
            def role_audit(_):
                proof = generation_audit(directory, manifest, helper)
                # Control-plane witnesses, not rewrites of failed primary records.
                return {**proof, "raw_records": proof["records"], "records": [dict(id=role, success=True,
                    witness_id=key, kind="qualified_role") for role, key in proof["qualified_roles"].items()]}
            with patch.object(helper, "audit_campaign", role_audit):
                result = helper.run_episode(job, request_path.parent, manifest, budget=budget)
        else:
            result = helper.run_episode(job, request_path.parent, manifest, budget=budget)
        result = episode_complete(result, job=job, preflight=preflight)
    elif kind == "render":
        proof = generation_audit(directory, manifest, helper)
        require(proof["complete"] is True and proof["ok"] is True, "Render source evidence is not independently audited")
        records = {key: load_worker_result(canonical(e["directory"]) / "worker-request.json", budget)
                   for key, e in ledger["attempts"].items() if e["state"] == "complete"}
        require(render_selection(records, ledger, manifest) == request["render_selection"], "Render selection does not match qualified source evidence")
        if any(budget.render_selection.values()):
            result = helper.render_campaign(directory, budget=budget)
        else:
            result = dict(complete=True, selection=budget.render_selection, videos={}, artifacts_sha256={},
                          skipped=True, reason="NO_REPRESENTATIVE_NATIVE_DEMONSTRATION", native_steps=0)
        verify_render_result(result, budget.render_selection, directory, budget.render_output_dir, records, budget)
        require(generation_audit(directory, manifest, helper)["ok"] is True, "Source evidence changed during rendering")
    else:
        result = generation_audit(directory, manifest, helper) if manifest["generation_index"] else helper.audit_campaign(directory)
    require(not state.violations, "Sticky helper guard violation")
    budget.check("after helper", publication=budget.publishing)
    # Git was checked before fencing and is rechecked by the parent. No worker
    # subprocess bypass is granted merely to run git after the child fence.
    verify_manifest(directory, budget, check_git=False)
    worker_result(request_path, result, budget=budget)
    return 0


def static_campaign(directory, *, audit=False, clock=time.monotonic, rss_sampler=tree_rss,
                    launcher=launch_worker, cleanup=stop_worker, sleep=time.sleep, boot=boot_id):
    manifest = verify_manifest(directory)
    limits = manifest["config"]["limits"]
    ledger = None if audit else existing_campaign_ledger(directory, manifest, clock=clock, boot=boot)
    scope = "offline_integrity_diagnostic_not_campaign_seal" if audit else "original_campaign_preflight" if ledger else "preapproval_static_preflight"
    if ledger is None:
        now = clock()
        ledger = dict(started_monotonic_s=now, deadline_monotonic_s=now + limits["preflight_timeout_s"] + limits["publication_reserve_s"], attempts={})
    budget = CampaignBudget({**ledger}, limits, clock=clock, rss_sampler=rss_sampler)
    budget.check("static scope admission")
    mode = "audit" if audit else "preflight"
    lock = directory / "execution.lock"
    with lock.open("x"):
        pass
    try:
        output = checked_output(directory / f"{mode}-{time.time_ns()}")
        output.mkdir(exist_ok=False)
        results = []
        for index, job in enumerate([None] if audit else manifest["config"]["jobs"]):
            request = worker_request(output / str(index), mode, file_sha(manifest_path(directory, manifest), budget), job=job, budget=budget, diagnostic=audit)
            result = wait_worker(mode, request, budget=budget, launcher=launcher, cleanup=cleanup, sleep=sleep,
                                 timeout=limits["preflight_timeout_s"])
            results.append(dict(job_id=job["id"] if job else None, result=result))
            if not audit:
                bind_preflight(directory, manifest, job, request, result, budget)
        verify_manifest(directory, budget)
        write_json(output / "report.json", dict(mode=mode, scope=scope, campaign_seal=False,
            deadline_monotonic_s=ledger["deadline_monotonic_s"], native_authorized=False, native_dispatches=0, results=results), budget=budget)
        return results
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("plan", "preflight", "run", "audit", "refreeze"):
        modes.add_argument("--" + mode, action="store_true")
    modes.add_argument("--worker", choices=("preflight", "baseline", "episode", "render", "audit"), help=argparse.SUPPRESS)
    parser.add_argument("--request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--authorize-native", action="store_true")
    parser.add_argument("--jobs", nargs="+")
    parser.add_argument("--refinement-config", type=Path)
    parser.add_argument("--repair-bootstrap", action="store_true")
    parser.add_argument("--bootstrap-audit", type=Path)
    parser.add_argument("--bootstrap-audit-sha256")
    args = parser.parse_args(argv)
    try:
        if args.worker:
            require(args.request is not None and not any((args.config, args.output, args.approval, args.authorize_native, args.jobs, args.refinement_config,
                args.repair_bootstrap, args.bootstrap_audit, args.bootstrap_audit_sha256)), "Invalid internal worker arguments")
            return run_worker(args.worker, args.request)
        require(args.run or args.refreeze or not args.approval, "Only --run/--refreeze accept an approval path")
        require(args.run or not any((args.authorize_native, args.jobs)), "Only --run accepts native authorization/job selection")
        require(args.refreeze or args.refinement_config is None, "--refinement-config requires --refreeze")
        require(not args.repair_bootstrap or args.refreeze and args.bootstrap_audit is not None and args.bootstrap_audit_sha256 is not None,
                "--repair-bootstrap requires --refreeze and independent audit path/hash")
        require(args.repair_bootstrap or not any((args.bootstrap_audit, args.bootstrap_audit_sha256)), "Audit proof requires --repair-bootstrap")
        if args.plan:
            manifest = build_manifest(args.config or ROOT / "configs/functional_climbing_qualification.json", args.output)
            if args.output:
                output = checked_output(args.output)
                output.mkdir(parents=True, exist_ok=False)
                write_json(output / "manifest.json", manifest)
            else:
                print(json.dumps(manifest, sort_keys=True, allow_nan=False))
            return 0
        require(args.output is not None, "Require a frozen --output campaign directory")
        output = checked_output(args.output)
        if args.refreeze:
            require(args.refinement_config is not None and args.config is None, "Refreeze requires --refinement-config, not --config")
            result = refreeze_campaign(output, args.refinement_config, args.approval, repair_bootstrap=args.repair_bootstrap,
                bootstrap_audit=args.bootstrap_audit, bootstrap_audit_sha256=args.bootstrap_audit_sha256)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0
        if args.config is not None:
            require(str(canonical(args.config)) == read_receipt(manifest_path(output))["config_path"], "Config differs from frozen campaign")
        if args.run:
            require(args.authorize_native and args.approval is not None, "--run requires BOTH --authorize-native AND --approval")
            return 0 if run_campaign(output, args.approval, authorize_native=True, selected=args.jobs) else 1
        results = static_campaign(output, audit=args.audit)
        if args.audit:
            return 0 if results[0]["result"].get("complete") is True and results[0]["result"].get("ok") is True else 1
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"validate_functional_climbing: {type(error).__name__}: {error}\n")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
