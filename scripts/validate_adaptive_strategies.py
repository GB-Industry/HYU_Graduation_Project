#!/usr/bin/env python3
"""Preregistered reference-only adaptive-strategy discovery and validation.

No policy is loaded here. Run plan, discover, validate, then freeze with the
historical absolute interpreter and explicit active-root PYTHONPATH. Native
dispatch requires --authorize-native. V2 carries the failed v1 attempt's verified
wall cost into the same four-hour budget; v1 outcomes are never reused.

Public runner: run_jobs(job_specs, output, worker_fn, manifest, phase, ...).
worker_fn(job_spec, private_job_directory, manifest) returns a JSON dictionary.
Job specs have a unique safe string id; their entire JSON value is immutable.
Worker results must include a boolean complete field.
The returned dictionary contains records (job/result envelopes), errors,
complete, and ledger. A dispatched but unconfirmed job is never retried.
"""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import hashlib
import itertools
import math
import multiprocessing as mp
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from scripts import evaluate_generalization as old

ACTIVE_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = old.ARTIFACT_ROOT
BASELINE_COMMIT = "caa289a556364a895ddb2c7d04b9581f95f4fd16"
RESTART_PRODUCER_COMMIT = "2a8deb7"
REFERENCE_PRODUCER = "adaptive_strategy_v2"
RESTART_REASON = ("Metadata-only restart: v1 compact info omitted fatigue_enabled, fatigue, and readiness; "
    "v2 records actual native owner values. No physical cases, recipes, conditions, thresholds, limits, or "
    "policy-based selection changed. All v1 evidence remains invalid and is not reused.")
PRIOR_RESULT_ERROR = "ValueError: Malformed reference evidence: 'fatigue_enabled'"
PRIOR_STOP_ERROR = "RuntimeError: Worker failed closed; no retry: discover-00-C-nominal-2ms: " + PRIOR_RESULT_ERROR
INTEGRITY_ROOT = Path("/home/yuchan/Desktop/project/boulder_prototype-policy-integrity")
LIMITS = {"workers": 4, "max_native_total_s": 14400, "episode_timeout_s": 1800,
          "max_rss_gib": 8, "finalization_reserve_s": 60}
CONDITIONS = (("nominal-2ms", 1., 1., 1., .002),
              ("nominal-1ms", 1., 1., 1., .001),
              ("N-minus-2ms", .99, 1.01, .99, .002),
              ("N-plus-2ms", 1.01, .99, 1.01, .002),
              ("N-minus-1ms", .99, 1.01, .99, .001),
              ("N-plus-1ms", 1.01, .99, 1.01, .001))
file_sha = old.file_sha
value_sha = old.value_sha
read_json = old.read_json
atomic_write = old.atomic_write
checked_path = old.checked_path


def verify_restart(manifest):
    """Verify the metadata-only v1 stop, never adopt its states or outcome labels.

    Returns derived immutable prior-attempt provenance, or None for a synthetic
    study without a restart. Cost always comes from the checksum-verified old
    execution ledger, never from a new config field or a caller-supplied number.
    """
    config = manifest["config"]
    declared = config.get("restart_of")
    if declared is None:
        if config.get("name") == "adaptive-strategy-validation-v1" or manifest.get("restart") is not None:
            raise ValueError("Stopped v1 study is invalid; use the explicit metadata-only v2 restart")
        return None
    if (set(declared) != {"manifest", "execution", "producer_commit", "reason"}
            or declared["producer_commit"] != RESTART_PRODUCER_COMMIT or declared["reason"] != RESTART_REASON):
        raise ValueError("Restart must declare only the original metadata-only stop and producer commit")
    active = checked_path(manifest["active_source_root"])
    prior_manifest_path = checked_path(declared["manifest"], active / "outputs")
    prior_output = prior_manifest_path.parent
    prior_execution_path = checked_path(declared["execution"], prior_output)
    if (prior_manifest_path.name != "manifest.json" or prior_execution_path != prior_output / "execution.json"
            or Path(manifest["output_root"]) != prior_output.with_name(prior_output.name + "-v2")):
        raise ValueError("Restart requires a new independent output, never the stopped v1 directory")
    previous = read_json(prior_manifest_path)
    execution = read_json(prior_execution_path)
    if (previous["active_source_root"] != str(active) or previous["output_root"] != str(prior_output)
            or previous["baseline_commit"] != BASELINE_COMMIT
            or previous["artifact_root"] != manifest["artifact_root"]
            or execution.get("manifest_sha256") != value_sha(previous)
            or execution.get("payload_sha256") != value_sha({k: v for k, v in execution.items() if k != "payload_sha256"})):
        raise ValueError("Prior attempt manifest/execution identity or payload checksum mismatch")
    previous_config_path = checked_path(previous["config_path"], active)
    if (previous["config"] != read_json(previous_config_path)
            or file_sha(previous_config_path) != previous["config_sha256"]
            or previous["files_sha256"].get(str(previous_config_path)) != previous["config_sha256"]
            or {k: v for k, v in config.items() if k not in ("name", "restart_of")}
                != {k: v for k, v in previous["config"].items() if k != "name"}):
        raise ValueError("Restart changed the original effective case config, physics, seed, or limits")
    for key in ("recipe_definitions", "recipe_order", "conditions", "quality_thresholds", "limits",
                "selection_rules", "selection_limit", "contrast_recipes_per_nominee", "validation_rule",
                "source_settling", "seed", "fatigue_enabled", "stop_on_rejection", "max_requests", "package_core35"):
        if previous[key] != manifest[key]:
            raise ValueError(f"Restart changed preregistered physics/selection contract: {key}")
    jobs = job_specs(manifest, "discover")
    if (len(jobs) != 48 or previous["discovery_jobs"] != jobs
            or execution["phases"] != {"discover": {"jobs": jobs, "jobs_sha256": value_sha(jobs)}}
            or set(execution["dispatched"]) != {j["id"] for j in jobs[:4]}
            or execution["errors"] != [PRIOR_STOP_ERROR] or execution["max_native_total_s"] != 14400
            or execution["wall_reserved_s"] != 0.):
        raise ValueError("Prior stop must be exactly four dispatches and the metadata-only error, without a pending reservation")
    spent = execution["wall_spent_s"]
    if (type(spent) not in (int, float) or not math.isfinite(spent) or not 0 < spent < 14400
            or type(execution["observed_wall_s_before_seal"]) not in (int, float)
            or not math.isclose(spent, execution["observed_wall_s_before_seal"] + previous["final_ledger_io_allowance_s"],
                                rel_tol=0., abs_tol=1e-8)):
        raise ValueError("Prior monotonic wall accounting is invalid; no refund is permitted")
    if type(execution["peak_rss_bytes"]) is not int or not 0 <= execution["peak_rss_bytes"] <= 8 * 1024**3:
        raise ValueError("Prior process-tree resource evidence is invalid")
    for job in jobs[:4]:
        entry = execution["dispatched"][job["id"]]
        if entry["job"] != job or entry["phase"] != "discover":
            raise ValueError("Prior dispatch job bytes changed")
        if job["recipe"] == "C":
            path = checked_path(prior_output / "records" / f"{job['id']}.json", prior_output)
            record = read_json(path)
            if (entry["state"] != "recorded" or entry["file_sha256"] != file_sha(path)
                    or record.get("manifest_sha256") != value_sha(previous) or record.get("job") != job
                    or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})
                    or record.get("result") != {"complete": False, "error": PRIOR_RESULT_ERROR}):
                raise ValueError("Prior recorded evidence is not the original invalid metadata receipt")
        elif entry["state"] != "unconfirmed" or entry["error"] != PRIOR_STOP_ERROR:
            raise ValueError("Prior unconfirmed dispatches must remain invalid and non-replayable")
    for name in ("selection.json", "benchmark.json", "execution.lock"):
        if (prior_output / name).exists() or (prior_output / name).is_symlink():
            raise ValueError("Prior stop has an unexpected selection, benchmark, or active session")
    commit = subprocess.run(["git", "rev-parse", f"{RESTART_PRODUCER_COMMIT}^{{commit}}"], cwd=active,
                            check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=active, check=True, capture_output=True)
    for name in ("scripts/strategy_support.py", "scripts/validate_adaptive_strategies.py", "scripts/evaluation_support.py"):
        original = subprocess.run(["git", "show", f"{commit}:{name}"], cwd=active, check=True, capture_output=True).stdout
        if previous["files_sha256"].get(str(active / name)) != hashlib.sha256(original).hexdigest():
            raise ValueError("Prior producer hashes do not match the declared original commit")
    files = {str(previous_config_path): file_sha(previous_config_path)}
    for path in sorted(prior_output.rglob("*")):
        checked_path(path, prior_output)
        if path.is_file():
            files[str(path)] = file_sha(path)
    frozen = {"manifest_path": str(prior_manifest_path), "manifest_sha256": files[str(prior_manifest_path)],
        "execution_path": str(prior_execution_path), "execution_sha256": files[str(prior_execution_path)],
        "producer_commit": commit, "reason": RESTART_REASON, "prior_wall_spent_s": spent,
        "prior_wall_reserved_s": 0., "prior_peak_rss_bytes": execution["peak_rss_bytes"],
        "prior_dispatched_attempts": 4, "prior_recorded_invalid_receipts": 1,
        "files_sha256": files, "evidence_status": "INVALID_METADATA_ONLY_NOT_REUSED"}
    if manifest.get("restart") is not None and manifest["restart"] != frozen:
        raise ValueError("Frozen prior-attempt files or carried cost changed; no refund/restart modification")
    if manifest.get("restart") is not None and any(manifest["files_sha256"].get(path) != sha for path, sha in files.items()):
        raise ValueError("Prior-attempt files are not bound into immutable manifest provenance")
    return frozen


def build_manifest(config_path, artifact_root=ARTIFACT_ROOT, output=None):
    """Freeze original core35, actual producers and old artifacts, not all tests."""
    active, baseline = checked_path(ACTIVE_ROOT), checked_path(artifact_root)
    config_path = checked_path(config_path, active)
    output = checked_path(output or active / "outputs/adaptive-strategy-study-v2", active / "outputs")
    if (baseline != ARTIFACT_ROOT or active in (ARTIFACT_ROOT, INTEGRITY_ROOT)
            or output.parent != active / "outputs" or output.name.startswith(("stage6", "profile-learning"))):
        raise ValueError("Use the independent active root and original absolute read-only Stage6 artifacts")
    config = read_json(config_path)
    cases = config.get("cases", [])
    if len(cases) != 12:
        raise ValueError("Declare exactly twelve ordered nominal cases in six mirror profile pairs")
    for key, expected in LIMITS.items():
        if key in config and (type(config[key]) not in (int, float) or config[key] != expected):
            raise ValueError(f"Fixed safety limit required: {key}={expected}")
    if "max_wall_s" in config and config["max_wall_s"] != 14400:
        raise ValueError("The cumulative discovery/validation hard cap is four hours")
    from scripts.evaluation_support import EvaluationCase
    from scripts.strategy_support import ROUTES
    from boulder_v1.schema import ClimberProfile
    from dataclasses import asdict
    routes = {name: [list(move) for move in moves] for name, moves in ROUTES.items()}
    names = list(routes)
    if names != list("ABCD"):
        raise ValueError("Support ROUTES must declare canonical A/B/C/D order")
    if any(routes[names[i]] != [list(m) for m in old.ROUTES[f"route_{'AB'[i]}"]] for i in range(2)):
        raise ValueError("Original A/B recipes must remain unchanged")
    for name in names:
        if len(routes[name]) != 3:
            raise ValueError("Every fixed recipe has exactly three moves")
    for name in names[2:]:
        if {move[0] for move in routes[name][:2]} != {"LEFT_HAND", "RIGHT_HAND"}:
            raise ValueError("C/D must move both hands first")
    ids, families, numeric = [], {}, []
    for case in cases:
        if (set(case) != {"id", "category", "profile", "task", "family_id", "side"}
                or any(not isinstance(case[k], str) or not case[k].strip()
                       for k in ("id", "category", "family_id", "side"))):
            raise ValueError("Cases require id/category/profile/task/family_id/side only")
        physical = {k: deepcopy(case[k]) for k in ("id", "category", "profile", "task")} | {"scope": "held_out"}
        parsed = EvaluationCase.from_dict(physical)
        ids.append(case["id"])
        families.setdefault(case["family_id"], []).append(case)
        p = parsed.profile
        numeric.append([p.grip_capacity, p.grip_fatigue_rate, p.grip_recovery_rate,
                        parsed.task.left_quality, parsed.task.right_quality])
    if len(set(ids)) != 12 or len(families) != 6:
        raise ValueError("Unique case IDs and six mirror families required")
    for pair in families.values():
        if len(pair) != 2 or pair[0]["side"] == pair[1]["side"]:
            raise ValueError("Each family requires two distinct mirror sides")
        first, second = pair
        p = [asdict(ClimberProfile(**c["profile"])) for c in pair]
        if ({k: v for k, v in p[0].items() if k != "name"}
                != {k: v for k, v in p[1].items() if k != "name"}
                or first["task"]["left_quality"] != second["task"]["right_quality"]
                or first["task"]["right_quality"] != second["task"]["left_quality"]):
            raise ValueError("Mirror pairs must keep profile physics and exchange task L/R only")
    runtime = old.runtime_guard(active, baseline)
    files, core = {str(config_path): file_sha(config_path)}, {}
    tree = subprocess.run(["git", "ls-tree", "-r", BASELINE_COMMIT, "--", "src"],
                          cwd=active, check=True, capture_output=True, text=True)
    for line in tree.stdout.splitlines():
        header, name = line.split("\t", 1)
        mode, kind, oid = header.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise RuntimeError("Unexpected original package file type")
        for root in (active, baseline):
            path = checked_path(root / name, root)
            data = path.read_bytes()
            if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != oid:
                raise RuntimeError(f"Original core changed: {path}")
            files[str(path)] = hashlib.sha256(data).hexdigest()
        core[name] = files[str(active / name)]
    actual = {str(p.relative_to(active)) for p in (active / "src").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")}
    if len(core) != 35 or set(core) != actual:
        raise RuntimeError("Expected only the original 35 package files in active/src")
    checkpoints, absent = old.freeze_artifacts(baseline, active, files, core)
    producers = ("scripts/validate_adaptive_strategies.py", "tests/test_adaptive_discovery.py",
                 "scripts/strategy_support.py", "tests/test_strategy_support.py",
                 "scripts/evaluation_support.py", "tests/test_evaluation_support.py",
                 "scripts/evaluate_generalization.py", "scripts/evaluate_ppo_pilot.py",
                 "scripts/evaluate_profile_learning.py", "scripts/probe_profile_policy.py",
                 "scripts/ppo_pilot_support.py")
    for name in producers:
        path = checked_path(active / name, active)
        files[str(path)] = file_sha(path)
    bank_path = baseline / "outputs/profile-learning-demos/manifest.json"
    bank = read_json(bank_path)["frozen"]["cases"]
    old_numeric = [[c["profile"]["grip_capacity"], c["profile"]["grip_fatigue_rate"],
                    c["profile"]["grip_recovery_rate"], c["task"]["left_quality"],
                    c["task"]["right_quality"]] for c in bank]
    if len(old_numeric) != 9 or any(row in old_numeric for row in numeric):
        raise ValueError("Nominal physical G/f/r/Q tuples must differ from every old nine-bank cell")
    manifest = {"kind": "ADAPTIVE_STRATEGY_PREREGISTRATION", "schema": 1,
        "baseline_commit": BASELINE_COMMIT, "active_source_root": str(active),
        "artifact_root": str(baseline), "read_only_artifact_roots": [str(baseline), str(INTEGRITY_ROOT)],
        "output_root": str(output), "config_path": str(config_path), "config": config,
        "config_sha256": file_sha(config_path), "files_sha256": files, "package_core35": core,
        "checkpoints": checkpoints, "absent_paths": absent, "runtime": runtime,
        "recipe_definitions": routes, "recipe_order": names, "limits": LIMITS,
        "conditions": [dict(zip(("id", "G", "f", "r", "timestep"), c)) for c in CONDITIONS],
        "quality_thresholds": {"min_attached_grip_margin_advantage_N": 10., "max_work_ratio": 1.05,
            "margin_scope": "actions only, minimum over attached hands and applied/endpoint epochs",
            "work_scope": "actions only, sum of absolute joint work in joules"},
        "selection_rules": ["First fixed-L/R-task different-profile pair with nonempty disjoint four-recipe goal sets; add mirrors up to four cases",
            "Otherwise first two mirror families with any unique-goal nominal; sole goal versus first canonical failing recipe",
            "Otherwise first two mirror families with goal/readiness on both recipes and first ordered threshold-qualified quality pair",
            "Otherwise first mirror family as INCONCLUSIVE diagnostic controls, not reliable held-out ground truth"],
        "selection_limit": 4, "contrast_recipes_per_nominee": 2,
        "validation_rule": "Same selected ordering must survive all six conditions, including discovery; no replacement after validation",
        "source_settling": {"duration_s": 2., "steps_at_2ms": 1000, "steps_at_1ms": 2000},
        "final_ledger_io_allowance_s": 1.,
        "seed": config.get("seed", 9301), "fatigue_enabled": True, "stop_on_rejection": True,
        "max_requests": 3, "cost_caps": {"discovery_episodes": 48, "validation_episodes": 40,
            "total_reference_episodes": 88, "max_requests": 264, "source_settling_s": 176},
        "cost_estimate": config.get("cost_estimate"),
        "novelty": {"axes": ["G", "f", "r", "Q_left", "Q_right"], "old_bank": old_numeric,
            "nominal_values": numeric, "exact_old_cells_excluded": True,
            "exact_42_demo_observations": "Must be checked on recorded observations later, before policy readouts; no actor queries in selection"},
        "policy_queries": 0, "model_deserialization": False, "training_authorized": False,
        "global_infeasibility_claimed": False, "naturalness_claimed": False,
        "reference_producer": REFERENCE_PRODUCER, "reference_schema_version": 2}
    if type(manifest["seed"]) is not int or not 0 <= manifest["seed"] + 100003 * 11 < 2**32:
        raise ValueError("A fixed unsigned action seed is required")
    manifest["discovery_jobs"] = job_specs(manifest, "discover")
    manifest["restart"] = verify_restart(manifest)
    if manifest["restart"] is not None:
        files.update(manifest["restart"]["files_sha256"])
        manifest["cost_caps"].update(prior_dispatched_attempts=4, total_attempts_including_prior=92)
        manifest["absent_paths"] += [str(Path(config["restart_of"]["manifest"]).parent / name)
                                    for name in ("selection.json", "benchmark.json", "execution.lock")]
    value_sha(manifest)
    old.validate_freeze(manifest)
    return manifest


def job_specs(manifest, phase, selection=None):
    """Jobs carry full predetermined physical cases; metadata stays outside them."""
    if phase not in ("discover", "validate"):
        raise ValueError("Reference jobs are discovery or validation only")
    selected = {c["case_id"]: c for c in (selection or {}).get("nominees", [])}
    selection_sha = value_sha(selection) if selection is not None else None
    jobs = []
    for index, declared in enumerate(manifest["config"]["cases"]):
        if phase == "validate" and declared["id"] not in selected:
            continue
        recipes = manifest["recipe_order"] if phase == "discover" else selected[declared["id"]]["contrast_routes"]
        for recipe in recipes:
            for condition, G, f, r, timestep in CONDITIONS[:1] if phase == "discover" else CONDITIONS[1:]:
                case = {k: deepcopy(declared[k]) for k in ("id", "category", "profile", "task")} | {"scope": "held_out"}
                if condition.startswith("N-"):
                    for key, factor, default in (("grip_capacity", G, 850.), ("grip_fatigue_rate", f, .01),
                                                 ("grip_recovery_rate", r, .05)):
                        case["profile"][key] = case["profile"].get(key, default) * factor
                if phase == "validate":
                    case["profile"]["name"] = f"{declared['id']}:{condition}"
                jobs.append({"id": f"{phase}-{index:02d}-{recipe}-{condition}", "case_index": index,
                    "case_id": declared["id"], "case": case, "case_sha256": value_sha(case),
                    "declared_case": deepcopy(declared), "recipe": recipe, "condition": condition,
                    "timestep": timestep, "seed": manifest["seed"] + 100003 * index,
                    "selection_sha256": selection_sha})
    if len(jobs) > (48 if phase == "discover" else 40):
        raise ValueError("Reference episode cap exceeded")
    return jobs


def validate_reference_result(result, expected_job):
    """Return original evidence or raise ValueError; never query a native source.

    Sparse job declarations are normalized through EvaluationCase. These are
    transport/ownership/chronology checks on existing measurements, not new
    force thresholds or a claim that a negative endpoint is physically healthy.
    """
    import numpy as np
    from scripts.evaluation_support import EvaluationCase, _METRICS
    from scripts.ppo_pilot_support import evidence_value
    from scripts.probe_profile_policy import ACTION_LABELS, HOLD_IDS, LIMBS, observation_sha
    from scripts.strategy_support import ROUTES
    from boulder_v1.rl_fixture import GOAL_RISE_M, UPPER_HAND_TARGETS, UPPER_STEP_TARGETS

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def number(value, expected=None):
        require(type(value) in (int, float) and math.isfinite(value), "Nonfinite/non-numeric measurement")
        if expected is not None:
            require(math.isclose(value, expected, rel_tol=0., abs_tol=1e-8), "Native duration/clock mismatch")
        return value

    def count(value, expected=None):
        require(type(value) is int and value >= 0 and (expected is None or value == expected), "Native count mismatch")
        return value

    def metric_values(metric):
        samples = count(metric["samples"])
        values = [metric[k] for k in ("sum", "mean", "rms", "min", "max", "max_abs")]
        require(all(v is None for v in values) if samples == 0 else all(v is not None for v in values),
                "Quality sample/missingness mismatch")
        if samples:
            arrays = [np.asarray(v) for v in values]
            require(all(a.dtype.kind in "biuf" and np.isfinite(a).all() and a.shape == arrays[0].shape for a in arrays),
                    "Nonfinite/non-numeric native quality metric")
        return samples

    def state(value, steps, *, healthy=False):
        require(value["contact_measurement_valid"] is True and value["contact_force_epoch"] == "fresh_endpoint_solve",
                "Unmeasured native contacts")
        require(type(value["contacts_valid"]) is bool, "Missing native contact validity")
        for key in ("pelvis_world_m", "climber_com_world_m"):
            require(len(value[key]) == 3, "Invalid measured endpoint vector")
            for coordinate in value[key]:
                number(coordinate)
        number(value["native_time_s"], steps * dt)
        require(set(value["hands"]) == set(value["fatigue"]) == {"LEFT_HAND", "RIGHT_HAND"}
                and set(value["feet"]) == {"LEFT_FOOT", "RIGHT_FOOT"}, "Missing measured limbs")
        for limb, fatigue in value["fatigue"].items():
            count(fatigue["step_count"], steps)
            number(fatigue["time"], value["native_time_s"])
            number(fatigue["dt"], dt)
            number(fatigue["interval_start_time"], value["native_time_s"] - dt)
            require(type(fatigue["attached"]) is bool and fatigue["force_epoch"] in
                    ("applied_preintegration_solve", "detached_recovery"), "Unverified fatigue callback epoch")
            hand = value["hands"][limb]
            require(hand["measurement_valid"] is True and type(hand["active"]) is bool
                    and type(hand["valid"]) is bool, "Unmeasured hand")
            if healthy:
                require(hand["active"] is True and hand["valid"] is True
                        and hand["region_id"] == value["contacts"][limb], "Unhealthy admitted hand contact")
        for limb, foot in value["feet"].items():
            require(foot["measurement_valid"] is True and type(foot["supporting"]) is bool
                    and type(foot["slipping"]) is bool, "Unmeasured foot")
            if healthy:
                require(foot["supporting"] is True and foot["slipping"] is False
                        and value["contacts"][limb] in foot["support_regions"], "Unhealthy admitted foot contact")
        require(value["contacts_valid"] is bool(all(h["active"] and h["valid"] for h in value["hands"].values())
                and all(f["supporting"] and not f["slipping"] for f in value["feet"].values())),
                "Native contact validity contradicts measured limbs")
        if healthy:
            require(value["contacts_valid"] is True and set(value["contacts"]) == set(LIMBS), "Unhealthy admitted source/goal")

    def observation(raw, mask, before):
        require(isinstance(raw, dict) and set(raw) == set(old.SHAPES), "Foreign actor observation fields")
        arrays = {}
        for key, shape in old.SHAPES.items():
            array = np.asarray(raw[key])
            require(array.shape == shape and array.dtype.kind in "biuf" and np.isfinite(array).all(),
                    f"Invalid raw observation: {key}")
            arrays[key] = array.astype(np.int8 if key in old.BINARY_KEYS else np.float32)
        saved, saved_mask = old.actor_snapshot(arrays, mask)
        require(saved == raw and sum(saved_mask) == 11, "Non-native observation encoding or structural mask")
        profile = case.profile
        expected_profile = np.asarray([profile.torso_length, profile.shoulder_width, profile.hip_width,
            profile.upper_arm_length, profile.forearm_length, profile.thigh_length, profile.shin_length,
            profile.mass_scale, profile.rom_scale, profile.strength_scale, profile.power_scale,
            profile.grip_capacity / 1000., profile.grip_fatigue_rate / .1, profile.grip_recovery_rate / .1], dtype=np.float32)
        require(np.array_equal(arrays["profile"], expected_profile), "Actor profile differs from declared physics")
        for hold, quality in (("left_hand", case.task.left_quality), ("left_reach_target", case.task.left_quality),
                              ("right_hand", case.task.right_quality), ("reach_target", case.task.right_quality)):
            require(arrays["holds"][HOLD_IDS.index(hold), 7] == np.float32(quality), "Actor task quality mismatch")
        occupied = set(before["contacts"].values())
        structural = [bool(arrays["holds"][i % 9, 9 if i // 9 < 2 else 10])
                      and HOLD_IDS[i % 9] not in occupied for i in range(36)] + [True]
        require(saved_mask == structural, "Raw mask differs from original structural affordance/occupancy rule")
        for i, limb in enumerate(LIMBS):
            contact = before["contacts"].get(limb)
            expected = [int(j == (HOLD_IDS.index(contact) if contact in HOLD_IDS else 9)) for j in range(10)]
            require(raw["contacts"][i] == expected, "Observation/contact state mismatch")
        return arrays

    def quality_bucket(bucket, steps):
        count(bucket["native_intervals"], steps)
        count(bucket["fatigue_updates"], steps)
        number(bucket["duration_s"], steps * dt)
        number(bucket["fatigue_duration_s"], steps * dt)
        for key in ("native_intervals", "fatigue_updates"):
            count(bucket["counts"][key], steps)
        count(bucket["counts"]["observed_unavailable_intervals"], 0)
        require(count(bucket["counts"]["control_queries"]) >= steps, "Missing live control coverage")
        require(set(bucket["metrics"]) == set(_METRICS), "Missing native quality metrics")
        for key, metric in bucket["metrics"].items():
            samples = metric_values(metric)
            require(samples <= steps, "Excess quality samples")
            values = [metric[k] for k in ("sum", "mean", "rms", "min", "max", "max_abs")]
            require(all(v is None for v in values) if samples == 0 else all(v is not None for v in values),
                    "Quality sample/missingness mismatch")
            if key in ("native_warning_count", "external_force_max_abs", "root_actuator_force_max_abs"):
                require(samples == steps and (metric["max_abs"] is None if steps == 0 else metric["max_abs"] == 0),
                        "Native warning or undeclared force evidence")
            if key.startswith("work_"):
                require(samples == steps and (metric["sum"] is None if steps == 0 else
                        isinstance(metric["sum"], list) and len(metric["sum"]) == 25), "Missing native joint work")
        for epoch in ("applied", "endpoint"):
            contacts = bucket["contacts"][epoch]
            n = count(contacts["sampled_intervals"])
            count(contacts["native_intervals"], steps)
            require(n <= steps and contacts["available"] is (n > 0), "Contact quality coverage mismatch")
            require(contacts["coverage_fraction"] is None if steps == 0 else
                    contacts["coverage_fraction"] == n / steps, "Contact quality denominator mismatch")
            for name in ("required_stance_valid", "raw_both_feet_support", "feet_measurement_valid", "attached_hands_valid"):
                denominator = count(contacts[name + "_samples"])
                numerator = count(contacts[name + "_intervals"])
                require(numerator <= denominator <= n and (contacts[name + "_fraction"] is None if denominator == 0
                        else contacts[name + "_fraction"] == numerator / denominator), "Contact fraction/count mismatch")
            require(set(bucket["hands"][epoch]) == {"LEFT_HAND", "RIGHT_HAND"}, "Missing attached-hand quality")
            for hand in bucket["hands"][epoch].values():
                for metric in hand.values():
                    n_hand = metric_values(metric)
                    require(n_hand <= steps and (all(metric[k] is None for k in ("sum", "mean", "rms", "min", "max", "max_abs"))
                            if n_hand == 0 else all(metric[k] is not None for k in ("sum", "mean", "rms", "min", "max", "max_abs"))),
                            "Attached-hand sample/missingness mismatch")
        completion = bucket["completion_readiness"]
        require(completion is None or completion["reference_matches_final"] is not False, "Broken final reference ownership")

    try:
        require(isinstance(result, dict) and result.get("payload_sha256") == value_sha(
            {k: v for k, v in result.items() if k != "payload_sha256"}), "Reference result payload checksum mismatch")
        case = EvaluationCase.from_dict(expected_job["case"])
        normalized = evidence_value(case)
        require(expected_job["case_sha256"] == value_sha(expected_job["case"])
                and expected_job["case_id"] == case.id and result["case"] == normalized, "Foreign declared physical case")
        dt = expected_job["timestep"]
        require(type(dt) in (int, float) and dt in (.001, .002) and type(result["timestep_s"]) in (int, float)
                and result["timestep_s"] == dt, "Foreign reference timestep")
        require(type(result["seed"]) is int and result["seed"] == expected_job["seed"], "Foreign reference seed")
        require(type(result["schema_version"]) is int and result["schema_version"] == 2 and result["producer"] == REFERENCE_PRODUCER
                and result["complete"] is True and result.get("error") is None and result["source_valid"] is True
                and result["max_requests"] == 3 and result["stop_on_rejection"] is True
                and result["transform"] is None and result["native_replayed"] is False, "Unverified reference producer/flags")
        source, quality, episode, traces = (result[k] for k in ("source", "quality", "episode", "traces"))
        require(isinstance(traces, list) and 1 <= len(traces) <= 3, "Invalid fixed recipe request count")
        source_steps = round(2. / dt)
        count(source["source_native_steps"], source_steps)
        require(source["seed"] == result["seed"] and source["scope_case"] == case.id, "Foreign source identity")
        model_sha = source["compiled_model_sha256"]
        require(isinstance(model_sha, str) and re.fullmatch(r"[0-9a-f]{64}", model_sha), "Missing compiled model hash")
        state(source["initial"], source_steps, healthy=True)
        require(quality["enabled"] is True and quality["available"] is True
                and quality["unavailable_reason"] is None and quality["timestep_s"] == dt, "Unavailable native quality")
        quality_bucket(quality["source"], source_steps)
        route = [f"{limb}:{target}" for limb, target in ROUTES[expected_job["recipe"]]]
        initial = result["initial_observation"]
        require(result["initial_observation_sha256"] == value_sha(initial) and initial == traces[0]["observation"],
                "Initial raw observation checksum/continuity mismatch")
        previous, total = source["initial"], source_steps
        for index, row in enumerate(traces):
            require(row["decision"] == index + 1 and row["seed"] == result["seed"] and row["scope_case"] == case.id
                    and row["action_label"] == row["action"] == route[index]
                    and type(row["action_index"]) is int and row["action_index"] == ACTION_LABELS.index(route[index]),
                    "Reference recipe request/identity mismatch")
            require(row["before"] == previous and row["compiled_model_sha256"] == model_sha
                    and row["state_fatigue_reference_checks_passed"] is True, "Broken native state/model/callback handoff")
            state(row["before"], total)
            raw, actor, mask = row["observation"], row["actor_observation"], row["mask"]
            arrays = observation(raw, mask, row["before"])
            require(raw == actor and row["observation_sha256"] == row["actor_observation_sha256"] == value_sha(raw)
                    and row["raw_observation_bytes_sha256"] == observation_sha(arrays), "Witness actor/raw observation mismatch")
            allowed = [i for i, enabled in enumerate(mask) if enabled]
            require(len(allowed) == row["mask_count"] == 11 and row["allowed_action_indices"] == allowed
                    and row["allowed_action_labels"] == [ACTION_LABELS[i] for i in allowed]
                    and row["action_structurally_admitted"] is True and row["action_index"] in allowed,
                    "Reference action not admitted by raw mask")
            steps = count(row["native_intervals"])
            count(row["actor_steps"], steps)
            number(row["action_duration_s"], steps * dt)
            total += steps
            state(row["after"], total)
            info = row["info"]
            for key in ("goal_reached", "physical_failure", "transfer_success", "terminated", "truncated",
                        "preexecution_rejection", "invalid_action", "contact_invalid", "large_fall"):
                require(type(row[key]) is bool, f"Missing native boolean: {key}")
            for key in ("status", "goal_reached", "physical_failure", "transfer_success", "termination_reason"):
                require(row[key] == info[key], "Native result/info contradiction")
            require(info["fatigue_enabled"] is True and info["observation_valid"] is True
                    and info["observation_schema_version"] == 2 and info["actions_taken"] == index + 1
                    and info["fatigue"] == row["after"]["fatigue"], "Unverified native callbacks/info")
            number(info["native_time_s"], total * dt)
            number(info["action_duration_s"], steps * dt)
            number(row["episode_physical_time_s"], (total - source_steps) * dt)
            require(row["contact_invalid"] is (not row["after"]["contacts_valid"])
                    and row["invalid_action"] is False, "Native contact/action classification mismatch")
            reject = steps == 0 and not row["physical_failure"] and not row["transfer_success"] and row["status"] != "SUCCESS"
            require(row["preexecution_rejection"] is reject, "False rejection/physical-abort classification")
            if reject:
                require(row["after"] == row["before"], "Atomic rejection changed measured state/fatigue")
            if row["transfer_success"]:
                require(steps > 0 and row["status"] == "SUCCESS" and not row["physical_failure"]
                        and not row["contact_invalid"], "Transfer success contradicts native outcome")
            ready = info["readiness"]
            require(type(ready["ready"]) is bool, "Missing native readiness")
            if row["transfer_success"]:
                require(ready["ready"] is True and number(ready["duration"]) >= .5 - 1e-8,
                        "Successful transfer lacks sustained native readiness")
            native_goal = bool(row["transfer_success"] and not row["physical_failure"] and ready["ready"]
                and row["after"]["contacts_valid"]
                and row["after"]["pelvis_world_m"][2] >= source["initial"]["pelvis_world_m"][2] + GOAL_RISE_M
                and all(row["after"]["contacts"].get(limb.value) in holds for limb, holds in UPPER_HAND_TARGETS.items())
                and any(row["after"]["contacts"].get(limb) in UPPER_STEP_TARGETS for limb in ("LEFT_FOOT", "RIGHT_FOOT")))
            require(row["goal_reached"] is native_goal and row["terminated"] is bool(native_goal or row["physical_failure"]),
                    "False native goal/terminal flag")
            require(not (row["terminated"] and row["truncated"]), "Conflicting native terminal flags")
            if index < len(traces) - 1:
                require(not row["terminated"] and not row["truncated"] and row["status"] == "SUCCESS", "Action after a native/local stop")
            number(row["reward"], sum(row["reward_terms"].values()))
            require(row["reward_terms"] == info["reward_terms"], "Reward evidence mismatch")
            previous = row["after"]
        last = traces[-1]
        require(result["stop_reason"] == ("native_terminal" if last["terminated"] or last["truncated"] else
                "first_non_success" if last["status"] != "SUCCESS" else "max_requests"), "Changed fixed-recipe stop rule")
        require(len(traces) == 3 or last["terminated"] or last["truncated"] or last["status"] != "SUCCESS", "Premature recipe exhaustion")
        quality_bucket(quality["actions"], total - source_steps)
        completion = quality["actions"]["completion_readiness"]
        if last["transfer_success"]:
            require(completion["reference_matches_final"] is True and completion["ready"] is True
                    and number(completion["duration_s"]) >= .5 - 1e-8, "Unverified successful final reference/readiness")
        for phase in ("source", "actions") if episode.get("goal_reached") else ("source",):
            # Applied queries are optional observer coverage, not native guard
            # ownership. The original controller checks and fresh feet remain mandatory.
            contact = quality[phase]["contacts"]["endpoint"]
            require(contact["available"] is True and contact["feet_measurement_valid_samples"] > 0,
                    "Missing fresh source/goal native foot quality coverage")
        require(episode["evidence_valid"] is True and episode["initial"] == source["initial"] and episode["final"] == previous
                and episode["action_count"] == len(traces) and episode["action_labels"] == route[:len(traces)]
                and episode["goal_reached"] is last["goal_reached"]
                and episode["physical_failure"] is any(r["physical_failure"] for r in traces)
                and episode["terminated"] is last["terminated"] and episode["truncated"] is last["truncated"]
                and episode["native_terminal"] is bool(last["terminated"] or last["truncated"])
                and episode["termination_reason"] == last["termination_reason"], "Contradictory episode/native evidence")
        for key, expected in (("source_native_intervals", source_steps), ("native_intervals", total - source_steps),
                ("fatigue_updates", total), ("rejections", sum(r["preexecution_rejection"] for r in traces)),
                ("invalid_actions", 0), ("contact_invalid_decisions", sum(r["contact_invalid"] for r in traces))):
            count(episode[key], expected)
        number(episode["source_duration_s"], 2.)
        number(episode["native_duration_s"], (total - source_steps) * dt)
        number(episode["return"], sum(r["reward"] for r in traces))
        if episode["native_terminal"]:
            require(episode["compiled_model_sha256"] == model_sha, "Final compiled model changed")
        if last["goal_reached"]:
            state(previous, total, healthy=True)
            completion = quality["actions"]["completion_readiness"]
            require(len(traces) == 3 and all(r["transfer_success"] and not r["preexecution_rejection"]
                    and not r["physical_failure"] for r in traces) and last["terminated"] is True
                    and last["truncated"] is False and last["info"]["native_terminated"] is True
                    and last["info"]["scope_budget_terminal"] is False and episode["termination_reason"] == "GOAL"
                    and completion["ready"] is True and number(completion["duration_s"]) >= .5 - 1e-8
                    and completion["reference_matches_final"] is True
                    and last["info"]["readiness"]["ready"] is True
                    and number(last["info"]["readiness"]["duration"]) >= .5 - 1e-8,
                    "Goal lacks three actual transfers/native terminal/sustained owned readiness")
        return result
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, RuntimeError) as failure:
        raise ValueError(f"Malformed reference evidence: {failure}") from failure


def _validate_reference_record(record, expected_job, manifest):
    if (record.get("job") != expected_job or record.get("manifest_sha256") != value_sha(manifest)
            or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})):
        raise ValueError("Reference envelope job/manifest/payload checksum mismatch")
    validate_reference_result(record["result"], expected_job)
    return record


def reference_summary(record, expected_job=None, *, manifest=None):
    """Malformed evidence is unknown, never a goal or a valid counterfactual."""
    result = (record or {}).get("result", record or {})
    try:
        if "result" in (record or {}):
            if manifest is None:
                raise ValueError("Expected manifest required for reference envelope")
            expected_job = expected_job or record["job"]
            _validate_reference_record(record, expected_job, manifest)
        else:
            validate_reference_result(result, expected_job)
        valid, validation_error = True, None
    except (ValueError, KeyError, TypeError, AttributeError) as failure:
        valid, validation_error = False, str(failure)
    if not valid:
        return {"source_valid": None, "evidence_valid": False, "goal": False, "readiness": False,
            "validation_error": validation_error, "min_attached_grip_margin_N": None, "work_absolute_J": None,
            "classification": "unmeasured_or_infrastructure_error",
            "physical_feasibility": "unknown outside this controller/recipe family"}
    episode = result.get("episode") if isinstance(result.get("episode"), dict) else {}
    quality = result.get("quality") if isinstance(result.get("quality"), dict) else {}
    traces = result.get("traces") or []
    goal = (valid and len(traces) == 3 and episode.get("goal_reached") is True
            and episode.get("physical_failure") is False
            and not any(t.get("preexecution_rejection") or t.get("invalid_action")
                        or t.get("contact_invalid") or t.get("physical_failure")
                        or t.get("transfer_success") is not True for t in traces))
    actions = quality.get("actions") or {}
    readiness = (actions.get("completion_readiness") or {}).get("ready") is True
    margins, work = [], None
    for epoch in ("applied", "endpoint"):
        for hand in actions.get("hands", {}).get(epoch, {}).values():
            value = hand.get("margin_N", {}).get("min")
            if type(value) in (int, float) and math.isfinite(value):
                margins.append(value)
    sums = actions.get("metrics", {}).get("work_absolute_J", {}).get("sum")
    if isinstance(sums, list) and sums and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in sums):
        work = sum(sums)
    classification = ("goal" if goal else "unmeasured_or_infrastructure_error" if not valid else
                      "integrated_guard_abort" if episode.get("physical_failure") else
                      "preexecution_rejection" if any(t.get("preexecution_rejection") for t in traces) else
                      "local_recipe_non_goal")
    return {"source_valid": result.get("source_valid"), "evidence_valid": valid, "goal": bool(goal),
        "readiness": readiness if valid else False, "validation_error": validation_error,
        "min_attached_grip_margin_N": min(margins) if valid and margins else None,
        "work_absolute_J": work if valid else None, "classification": classification,
        "physical_feasibility": "attained locally" if goal else "unknown outside this controller/recipe family"}


def select_nominees(manifest, records):
    """Deterministic nominal-only audit; never accepts validation or model outputs."""
    cases, order = manifest["config"]["cases"], manifest["recipe_order"]
    expected = {j["id"]: j for j in job_specs(manifest, "discover")}
    lookup = {}
    for record in records:
        job = record["job"]
        if job["id"] not in expected or job != expected[job["id"]] or job["id"] in lookup:
            raise ValueError("Duplicate, foreign, nonnominal or changed discovery record")
        _validate_reference_record(record, expected[job["id"]], manifest)
        lookup[job["id"]] = record
    if set(lookup) != set(expected) or len(lookup) != 48:
        raise ValueError("Require all 48 authoritative nominal records; missing evidence is not a negative")
    records = [lookup[key] for key in expected]
    summaries, families = {}, {}
    for index, case in enumerate(cases):
        summaries[case["id"]] = {r: reference_summary(lookup[f"discover-{index:02d}-{r}-nominal-2ms"], manifest=manifest) for r in order}
        families.setdefault(case["family_id"], []).append(case)
    goals = {cid: [r for r in order if row[r]["goal"]] for cid, row in summaries.items()}

    def quality_pair(cid):
        for preferred, other in itertools.permutations(order, 2):
            p, q = summaries[cid][preferred], summaries[cid][other]
            if (p["goal"] and q["goal"] and p["readiness"] and q["readiness"]
                    and all(v is not None for v in (p["min_attached_grip_margin_N"], q["min_attached_grip_margin_N"],
                                                    p["work_absolute_J"], q["work_absolute_J"]))
                    and p["min_attached_grip_margin_N"] >= q["min_attached_grip_margin_N"] + 10.
                    and p["work_absolute_J"] <= q["work_absolute_J"] * 1.05):
                return [preferred, other]
        return None

    crossovers = []
    for a, b in itertools.combinations(cases, 2):
        if (a["task"] == b["task"] and a["family_id"] != b["family_id"]
                and goals[a["id"]] and goals[b["id"]] and set(goals[a["id"]]).isdisjoint(goals[b["id"]])):
            pa, pb = [manifest["novelty"]["nominal_values"][cases.index(c)][:3] for c in (a, b)]
            if pa != pb:
                crossovers.append([a["id"], b["id"]])
    mirror = dict(zip(order, (order[1], order[0], order[3], order[2])))
    nominees, rule = [], "diagnostic_fallback"

    def add(case, mode, pair, reason, crossover=None):
        if case["id"] not in {n["case_id"] for n in nominees} and len(nominees) < 4:
            nominees.append({"case_id": case["id"], "family_id": case["family_id"], "side": case["side"],
                "mode": mode, "preferred_route": pair[0], "disfavored_route": pair[1],
                "contrast_routes": list(pair), "reason": reason, "crossover_case_ids": crossover})

    if crossovers:
        rule = "profile_crossover"
        anchor = crossovers[0]
        pair = [goals[cid][0] for cid in anchor]
        for i, cid in enumerate(anchor):
            case = next(c for c in cases if c["id"] == cid)
            add(case, rule, pair if i == 0 else pair[::-1], "First same fixed-L/R-task disjoint goal-set profile pair", anchor)
        for i, cid in enumerate(anchor):
            case = next(c for c in cases if c["id"] == cid)
            other = next(c for c in families[case["family_id"]] if c["id"] != cid)
            add(other, rule, [mirror[r] for r in (pair if i == 0 else pair[::-1])], "Mirror control of crossover nominee", anchor)
    else:
        for mode in ("single_recipe", "quality_dominance"):
            eligible = [pair for pair in families.values() if any(
                len(goals[c["id"]]) == 1 if mode == "single_recipe" else quality_pair(c["id"]) is not None for c in pair)]
            if not eligible:
                continue
            rule = mode
            for pair in eligible[:2]:
                anchor = next(c for c in pair if len(goals[c["id"]]) == 1) if mode == "single_recipe" else next(
                    c for c in pair if quality_pair(c["id"]) is not None)
                contrast = ([goals[anchor["id"]][0], next(r for r in order if r not in goals[anchor["id"]])]
                            if mode == "single_recipe" else quality_pair(anchor["id"]))
                for case in pair:
                    own = ([goals[case["id"]][0], next(r for r in order if r not in goals[case["id"]])]
                           if mode == "single_recipe" and len(goals[case["id"]]) == 1 else
                           quality_pair(case["id"]) if mode == "quality_dominance" else None)
                    add(case, mode, own or [mirror[r] for r in contrast], "First eligible mirror families in config order")
            break
    if not nominees:
        for case in next(iter(families.values())):
            add(case, rule, order[:2], "No nominal selection rule qualified; diagnostic control only, no held-out ground-truth claim")
    return {"schema": 1, "manifest_sha256": value_sha(manifest), "rule": rule, "nominees": nominees,
        "nominal_records": deepcopy(records), "nominal_summaries": summaries,
        "crossover_candidates": crossovers, "candidates": [{"case": deepcopy(c), "goal_routes": goals[c["id"]],
            "quality_pair": quality_pair(c["id"]), "selected": c["id"] in {n["case_id"] for n in nominees}}
            for c in cases], "replacement_after_validation": False, "policy_queries": 0}


def verified_study_records(output, manifest, phase):
    """Read-only authoritative receipt loader for driver and policy consumers.

    Returns canonical ordered job/result envelopes for discover (exactly 48) or
    validate (all five new conditions for the persisted nominees, 20 or 40).
    Raises ValueError/RuntimeError on any missing, changed or malformed evidence.
    Validation reconstructs nomination from discovery and compares selection.json
    exactly. It never trusts an embedded selection/result as its authority.
    """
    output = checked_path(output)
    if output != Path(manifest["output_root"]) or phase not in ("discover", "validate"):
        raise ValueError("Expected declared study output and discover/validate phase")
    old.validate_freeze(manifest, header=True)
    restart = verify_restart(manifest)
    carry = restart["prior_wall_spent_s"] if restart is not None else 0.
    if restart is not None and manifest.get("restart") != restart:
        raise ValueError("Restart provenance must be frozen before receipt consumption")
    ledger = read_json(checked_path(output / "execution.json", output))
    if (ledger.get("manifest_sha256") != value_sha(manifest)
            or ledger.get("payload_sha256") != value_sha({k: v for k, v in ledger.items() if k != "payload_sha256"})
            or ledger.get("max_native_total_s") != 14400 or ledger.get("errors") != []):
        raise ValueError("Authoritative execution ledger checksum/freeze/errors mismatch")
    for key in ("wall_spent_s", "wall_reserved_s", "peak_rss_bytes"):
        if type(ledger.get(key)) not in (int, float) or not math.isfinite(ledger[key]) or ledger[key] < 0:
            raise ValueError("Invalid authoritative resource accounting")
    if (ledger.get("prior_wall_spent_s", 0.) != carry
            or ledger.get("restart_sha256") != (value_sha(restart) if restart is not None else None)
            or ledger["wall_spent_s"] < carry):
        raise ValueError("Authoritative cumulative ledger refunded or changed the verified prior-attempt cost")
    lock = checked_path(output / "execution.lock", output)
    own_lock = lock.exists() and lock.read_text(encoding="ascii") == str(os.getpid())
    if (lock.exists() and not own_lock or ledger["wall_reserved_s"] and not own_lock
            or ledger["wall_spent_s"] >= 14400 or ledger["peak_rss_bytes"] > 8 * 1024**3):
        raise ValueError("Study session unconfirmed, active elsewhere, or outside resource caps")
    selection = None
    if phase == "validate":
        discovery = verified_study_records(output, manifest, "discover")
        selection = read_json(checked_path(output / "selection.json", output))
        if selection != select_nominees(manifest, discovery):
            raise ValueError("Persisted selection changed from authoritative discovery receipts")
    jobs = job_specs(manifest, phase, selection)
    if ledger.get("phases", {}).get(phase) != {"jobs_sha256": value_sha(jobs), "jobs": jobs}:
        raise ValueError("Authoritative phase job set changed or incomplete")
    entries = {key: entry for key, entry in ledger["dispatched"].items() if entry.get("phase") == phase}
    if set(entries) != {j["id"] for j in jobs}:
        raise ValueError("Require the exact complete phase receipt set")
    records = []
    for job in jobs:
        entry = entries[job["id"]]
        path = checked_path(output / "records" / f"{job['id']}.json", output)
        if entry.get("state") != "recorded" or entry.get("job") != job or not path.is_file():
            raise ValueError("Missing/unconfirmed authoritative reference receipt")
        if entry.get("file_sha256") != file_sha(path):
            raise ValueError("Authoritative receipt file checksum mismatch")
        records.append(_validate_reference_record(read_json(path), job, manifest))
        if entry["file_sha256"] != file_sha(path):
            raise ValueError("Authoritative receipt changed during verification")
    return records


def freeze_benchmark(manifest, selection, validation_records):
    """Retain every nominee, including failed validations, for honest policy data."""
    output = checked_path(manifest["output_root"])
    discovery_records = verified_study_records(output, manifest, "discover")
    if selection != select_nominees(manifest, discovery_records) or read_json(output / "selection.json") != selection:
        raise ValueError("Nomination audit changed after discovery")
    authoritative = verified_study_records(output, manifest, "validate")
    if validation_records != authoritative:
        raise ValueError("Freeze requires the actual complete persisted validation receipts")
    expected = {j["id"]: j for j in job_specs(manifest, "validate", selection)}
    lookup = {}
    for record in validation_records:
        job = record["job"]
        if job["id"] not in expected or job != expected[job["id"]] or job["id"] in lookup:
            raise ValueError("Duplicate, foreign or changed validation record")
        _validate_reference_record(record, expected[job["id"]], manifest)
        lookup[job["id"]] = record
    entries = []
    for nominee in selection["nominees"]:
        cid, p, q = nominee["case_id"], nominee["preferred_route"], nominee["disfavored_route"]
        declared = next(c for c in manifest["config"]["cases"] if c["id"] == cid)
        conditions = [{"id": "nominal-2ms", "references": selection["nominal_summaries"][cid]}]
        for condition, *_ in CONDITIONS[1:]:
            rows = {job["recipe"]: reference_summary(lookup[key], expected_job=job, manifest=manifest) for key, job in expected.items()
                    if job["case_id"] == cid and job["condition"] == condition}
            conditions.append({"id": condition, "references": rows})
        checks = []
        for condition in conditions:
            first, other = condition["references"][p], condition["references"][q]
            if nominee["mode"] == "quality_dominance":
                passed = (first["goal"] and other["goal"] and first["readiness"] and other["readiness"]
                    and all(v is not None for v in (first["min_attached_grip_margin_N"], other["min_attached_grip_margin_N"],
                                                   first["work_absolute_J"], other["work_absolute_J"]))
                    and first["min_attached_grip_margin_N"] >= other["min_attached_grip_margin_N"] + 10.
                    and first["work_absolute_J"] <= other["work_absolute_J"] * 1.05)
            else:
                passed = first["goal"] and other["evidence_valid"] and not other["goal"]
            checks.append(bool(passed))
            condition["selected_ordering_survived"] = bool(passed)
        nominal_unique = len([r for r in manifest["recipe_order"] if selection["nominal_summaries"][cid][r]["goal"]]) == 1
        robust = (all(checks) and nominee["mode"] != "diagnostic_fallback"
                  and (nominee["mode"] != "single_recipe" or nominal_unique))
        status = {"single_recipe": "ROBUST_SINGLE_RECIPE", "profile_crossover": "ROBUST_PROFILE_CROSSOVER",
                  "quality_dominance": "ROBUST_QUALITY_DOMINANCE"}.get(nominee["mode"], "INCONCLUSIVE") if robust else "INCONCLUSIVE"
        entries.append({"case": {k: deepcopy(declared[k]) for k in ("id", "category", "profile", "task")} | {"scope": "held_out"},
            "case_id": cid, "family_id": declared["family_id"], "side": declared["side"],
            "reference_summary": selection["nominal_summaries"][cid], "preferred_routes": [p] if robust else [],
            "disfavored_routes": [q] if robust else [], "selected_contrast_routes": [p, q],
            "validation_status": status, "robust": robust, "reliable_subset": robust, "conditions": conditions,
            "reason": "Selected ordering survived all six preregistered conditions" if robust else
                nominee["reason"] if nominee["mode"] == "diagnostic_fallback" else
                "Selected nominal claim did not survive all six conditions; no replacement",
            "mode": nominee["mode"], "crossover_case_ids": nominee["crossover_case_ids"]})
    # A crossover is a relation between the fixed-task profiles, not independent
    # per-case wins and not the environmental reversal supplied by mirror pairs.
    if selection["rule"] == "profile_crossover":
        anchors = selection["nominees"][0]["crossover_case_ids"]
        if not all(next(c for c in entries if c["case_id"] == cid)["robust"] for cid in anchors):
            for entry in entries:
                entry.update(robust=False, reliable_subset=False, validation_status="INCONCLUSIVE",
                             preferred_routes=[], disfavored_routes=[], reason="Fixed-task profile crossover failed validation; no replacement")
        eligible = set()
        for first, second in itertools.combinations(entries, 2):
            first_goals = {r for r, s in first["reference_summary"].items() if s["goal"]}
            second_goals = {r for r, s in second["reference_summary"].items() if s["goal"]}
            if (first["robust"] and second["robust"] and first["case"]["task"] == second["case"]["task"]
                    and first["family_id"] != second["family_id"]
                    and first_goals and second_goals and first_goals.isdisjoint(second_goals)):
                eligible.update((first["case_id"], second["case_id"]))
        for entry in entries:
            if entry["robust"] and entry["case_id"] not in eligible:
                entry.update(robust=False, reliable_subset=False, validation_status="INCONCLUSIVE",
                             preferred_routes=[], disfavored_routes=[], reason="Mirror control lacks a validated fixed-task disjoint-goal profile pair")
    reliable = [c["case_id"] for c in entries if c["robust"]]
    ledger = read_json(output / "execution.json")
    phases = {}
    for phase, records in (("discover", discovery_records), ("validate", authoritative)):
        phases[phase] = {"execution_path": str(output / "execution.json"),
            "jobs_sha256": ledger["phases"][phase]["jobs_sha256"], "records": [
                {"job_id": r["job"]["id"], "path": str(output / "records" / f"{r['job']['id']}.json"),
                 "file_sha256": ledger["dispatched"][r["job"]["id"]]["file_sha256"],
                 "payload_sha256": r["payload_sha256"], "result_payload_sha256": r["result"]["payload_sha256"]} for r in records]}
    return {"schema": 1, "frozen": True, "manifest_sha256": value_sha(manifest),
        "config_sha256": manifest["config_sha256"], "selection_sha256": value_sha(selection),
        "case_ids": [c["case_id"] for c in entries], "cases": entries, "selection": deepcopy(selection),
        "recipe_definitions": manifest["recipe_definitions"], "reliable_subset": reliable,
        "validation_records": deepcopy(validation_records), "evaluate_policies_on": "ALL nominees, including INCONCLUSIVE",
        "phases": phases,
        "reference_producer": REFERENCE_PRODUCER, "restart": deepcopy(manifest.get("restart")),
        "explanation": "Validated local recipe contrasts only" if reliable else "No reliable benchmark ground truth; nominees retained as inconclusive diagnostics",
        "policy_queries_before_freeze": 0, "global_infeasibility_claimed": False, "training_authorized": False}


def execute_job(job, workspace, manifest):
    """Reference-only native entry point, invoked only by authorized spawn jobs."""
    old.validate_freeze(manifest, header=True)
    if value_sha(job["case"]) != job["case_sha256"]:
        raise RuntimeError("Job physical case bytes changed")
    from scripts import strategy_support as support
    os.chdir(workspace)
    route = manifest["recipe_definitions"][job["recipe"]]

    def chooser(observation, mask, env, decision):
        from boulder_v1.schema import Limb
        limb, target = route[decision]
        action = int(env.action_index(Limb(limb), target))
        if not 0 <= action < 37 or not mask[action]:
            raise RuntimeError("Fixed reference action violates original structural mask")
        return action

    result = support.execute_episode(job["case"], chooser, output=workspace / "native.json", timestep=job["timestep"],
        seed=job["seed"], stop_on_rejection=True, max_requests=3)
    validate_reference_result(result, job)
    old.validate_freeze(manifest, header=True)
    return result


def run_jobs(job_specs, output, worker_fn, manifest, phase, *, authorize_native=False,
             max_native_total_s=14400, executor_factory=ProcessPoolExecutor, wait_fn=wait,
             clock=time.monotonic, rss_fn=old.process_tree_rss, shutdown_fn=old.shutdown_pool,
             verify_fn=old.validate_freeze, finalize_fn=None, started=None):
    """Bounded four-future spawn collector; one write-ahead budget across phases.

    Dependency arguments allow fast fake-future tests without global monkeypatches.
    max_native_total_s can tighten, never relax, the original four-hour hard cap.
    finalize_fn(records) may publish phase artifacts inside the same wall budget.
    Each clean call charges a conservative one-second final ledger I/O allowance;
    a seal taking longer fails closed and spends the remaining reservation.
    """
    started, output = clock() if started is None else started, checked_path(output)
    if output != Path(manifest["output_root"]) or any(output.is_relative_to(root) for root in
            (ARTIFACT_ROOT, INTEGRITY_ROOT, ARTIFACT_ROOT.with_name("boulder_prototype"))):
        raise ValueError("Runner writes only the declared independent output, never historical roots")
    if type(max_native_total_s) not in (int, float) or not 0 < max_native_total_s <= 14400:
        raise ValueError("max_native_total_s cannot exceed the original four-hour cap")
    restart = verify_restart(manifest)
    if restart is not None and manifest.get("restart") != restart:
        raise ValueError("Restart provenance must be frozen before any dispatch")
    carry = restart["prior_wall_spent_s"] if restart is not None else 0.
    restart_sha = value_sha(restart) if restart is not None else None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", phase):
        raise ValueError("Unsafe phase")
    specs = deepcopy(list(job_specs))
    ids = [j.get("id") for j in specs]
    if any(not isinstance(i, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", i) or i in (".", "..") for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Unique safe JSON job IDs required")
    value_sha(specs)
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("jobs", "records"):
        checked_path(output / directory, output).mkdir(exist_ok=True)
    ledger_path, lock = output / "execution.json", output / "execution.lock"
    with checked_path(lock).open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    pool, active, errors, records, previous = None, {}, [], {}, 0.
    ledger, reserved = None, False

    def guard(*, reserve=True):
        now, sample = clock(), rss_fn()
        ledger["peak_rss_bytes"] = max(ledger["peak_rss_bytes"], sample["rss_bytes"])
        elapsed = previous + now - started
        if sample["rss_bytes"] > 8 * 1024**3:
            raise RuntimeError("Live process-tree RSS exceeded 8 GiB")
        if elapsed >= max_native_total_s:
            raise RuntimeError("Cumulative four-hour wall budget exhausted")
        if reserve and elapsed >= max_native_total_s - 60:
            raise RuntimeError("Cumulative wall budget reached finalization reserve (60 s)")
        for job, dispatched in active.values():
            if now - dispatched >= 1800:
                raise RuntimeError(f"Episode deadline exceeded: {job['id']}")

    def persist(*, reserve=True):
        ledger.pop("payload_sha256", None)
        ledger["payload_sha256"] = value_sha(ledger)
        atomic_write(ledger_path, ledger)
        guard(reserve=reserve)

    try:
        if ledger_path.exists():
            loaded = read_json(ledger_path)
            if (loaded.get("manifest_sha256") != value_sha(manifest)
                    or loaded.get("payload_sha256") != value_sha({k: v for k, v in loaded.items() if k != "payload_sha256"})
                    or loaded.get("max_native_total_s") != max_native_total_s):
                raise ValueError("Execution ledger checksum/freeze/budget mismatch")
            for key in ("wall_spent_s", "wall_reserved_s"):
                if type(loaded.get(key)) not in (int, float) or not math.isfinite(loaded[key]) or loaded[key] < 0:
                    raise ValueError("Invalid cumulative wall accounting")
            if (loaded.get("prior_wall_spent_s", 0.) != carry or loaded.get("restart_sha256") != restart_sha
                    or loaded["wall_spent_s"] < carry):
                raise ValueError("Cumulative ledger refunded or changed the verified prior-attempt cost")
            ledger = loaded
            previous = ledger["wall_spent_s"] + ledger["wall_reserved_s"]
        else:
            previous = carry
            ledger = {"manifest_sha256": value_sha(manifest), "max_native_total_s": max_native_total_s,
                "wall_spent_s": carry, "wall_reserved_s": 0.,
                "peak_rss_bytes": restart["prior_peak_rss_bytes"] if restart is not None else 0,
                "prior_wall_spent_s": carry, "restart_sha256": restart_sha,
                "phases": {}, "dispatched": {}, "errors": []}
        phase_identity = {"jobs_sha256": value_sha(specs), "jobs": specs}
        if phase in ledger["phases"] and ledger["phases"][phase] != phase_identity:
            raise ValueError("Phase jobs changed after preregistration")
        ledger["phases"][phase] = phase_identity
        ledger["wall_spent_s"], ledger["wall_reserved_s"] = previous, max(0., max_native_total_s - previous)
        reserved = True
        persist(reserve=False)
        verify_fn(manifest, header=True)
        todo = []
        for job in specs:
            key = job["id"]
            entry = ledger["dispatched"].get(key)
            if entry is None:
                if (output / "records" / f"{key}.json").exists() or (output / "jobs" / key).exists():
                    raise ValueError("Unledgered existing job evidence; never overwrite or replay")
                todo.append(job)
                continue
            if entry["job"] != job or entry["phase"] != phase:
                raise ValueError("Dispatched job bytes/phase changed")
            if entry["state"] == "recorded":
                path = checked_path(output / "records" / f"{key}.json", output)
                if file_sha(path) != entry["file_sha256"]:
                    raise ValueError("Finished record checksum mismatch")
                record = read_json(path)
                if (record.get("job") != job or record.get("manifest_sha256") != value_sha(manifest)
                        or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})):
                    raise ValueError("Finished record identity/payload checksum mismatch")
                if "recipe" in job and "case_sha256" in job:
                    _validate_reference_record(record, job, manifest)
                records[key] = record
            else:
                entry.update(state="unconfirmed", error="Dispatched work was not confirmed; retained without retry")
        if any(r["result"].get("complete") is not True for r in records.values()) or any(
                e["state"] == "unconfirmed" for e in ledger["dispatched"].values() if e["phase"] == phase):
            raise RuntimeError("Prior failed/unconfirmed dispatch retained; no replay or further native work")
        if todo and not authorize_native:
            raise RuntimeError("Native jobs STOP: explicit authorization required")
        if todo:
            guard()
            pool = executor_factory(max_workers=4, mp_context=mp.get_context("spawn"))
        while todo or active:
            verify_fn(manifest, header=True)
            guard()
            while todo and len(active) < 4:
                job = todo.pop(0)
                ledger["dispatched"][job["id"]] = {"job": job, "phase": phase, "state": "dispatched"}
                persist()
                workspace = checked_path(output / "jobs" / job["id"], output)
                workspace.mkdir(exist_ok=False)
                verify_fn(manifest, header=True)
                guard()
                active[pool.submit(worker_fn, job, workspace, manifest)] = (job, clock())
            done, _ = wait_fn(tuple(active), timeout=1., return_when=FIRST_COMPLETED)
            guard()
            for future in done:
                guard()
                job, _ = active[future]
                try:
                    result = future.result()
                    if not isinstance(result, dict) or type(result.get("complete")) is not bool:
                        raise ValueError("Worker must return a JSON dictionary with boolean complete")
                    value_sha(result)
                    if result["complete"] and "recipe" in job and "case_sha256" in job:
                        validate_reference_result(result, job)
                except Exception as failure:
                    result = {"complete": False, "error": f"{type(failure).__name__}: {failure}"}
                record = {"job": job, "result": result, "manifest_sha256": value_sha(manifest)}
                record["payload_sha256"] = value_sha(record)
                path = output / "records" / f"{job['id']}.json"
                atomic_write(path, record, exclusive=True)
                guard()
                records[job["id"]] = record
                ledger["dispatched"][job["id"]].update(state="recorded", file_sha256=file_sha(path))
                persist()
                del active[future]
                guard()
                if result.get("complete") is False:
                    raise RuntimeError(f"Worker failed closed; no retry: {job['id']}: {result.get('error')}")
        if finalize_fn is not None:
            guard(reserve=False)
            finalize_fn([records.get(j["id"], {"job": j, "result": {"complete": False, "error": "unconfirmed or unattempted"}}) for j in specs])
            guard(reserve=False)
    except BaseException as failure:
        errors.append(f"{type(failure).__name__}: {failure}")
    finally:
        try:
            cleanup = shutdown_fn(pool, tuple(active), abort=bool(errors), grace_s=5.) if pool is not None else []
        except BaseException as failure:
            cleanup = [f"Owned worker still alive or cleanup unverified: {type(failure).__name__}: {failure}"]
        errors.extend(cleanup)
        if reserved:
            for entry in ledger["dispatched"].values():
                if entry["state"] == "dispatched":
                    entry.update(state="unconfirmed", error="; ".join(errors) or "Unconfirmed dispatch; never retry")
            observed = previous + clock() - started
            ledger["observed_wall_s_before_seal"] = observed
            ledger["wall_spent_s"] = observed + 1.
            ledger["wall_reserved_s"] = max(0., max_native_total_s - ledger["wall_spent_s"]) if any("still alive" in e for e in cleanup) else 0.
            ledger["errors"].extend(errors)
            try:
                persist(reserve=False)
                if previous + clock() - started > ledger["wall_spent_s"]:
                    raise RuntimeError("Final ledger I/O exceeded its bounded one-second allowance")
            except BaseException as failure:
                message = f"Finalization/publication: {type(failure).__name__}: {failure}"
                errors.append(message)
                ledger["errors"].append(message)
                ledger["wall_spent_s"] = previous + clock() - started
                ledger["wall_reserved_s"] = max(0., max_native_total_s - ledger["wall_spent_s"])
                ledger.pop("payload_sha256", None)
                ledger["payload_sha256"] = value_sha(ledger)
                atomic_write(ledger_path, ledger)
                try:
                    guard(reserve=False)
                except RuntimeError:
                    pass  # The failed timing seal is already retained above.
        lock.unlink()
    ordered = [records.get(j["id"], {"job": j, "result": {"complete": False,
        "error": (ledger or {}).get("dispatched", {}).get(j["id"], {}).get("error", "unattempted")}}) for j in specs]
    return {"records": ordered, "errors": errors, "ledger": ledger,
            "complete": not errors and all(r["result"].get("complete") is True for r in ordered)}


def main(argv=None):
    invocation_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/adaptive_strategy_cases_v2.json"))
    parser.add_argument("--artifact-root", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/adaptive-strategy-study-v2"))
    parser.add_argument("--phase", choices=("plan", "discover", "validate", "freeze"), default="plan")
    parser.add_argument("--authorize-native", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.phase in ("discover", "validate") and not args.authorize_native:
            raise RuntimeError("Native jobs STOP: explicit --authorize-native required")
        config = args.config if args.config.is_absolute() else ACTIVE_ROOT / args.config
        output = args.output if args.output.is_absolute() else ACTIVE_ROOT / args.output
        manifest = build_manifest(config, args.artifact_root, output)
        if output.exists() and any(output.iterdir()) and not (output / "manifest.json").exists():
            raise ValueError("Refuse existing non-study output")
        output.mkdir(parents=True, exist_ok=True)
        snapshot = checked_path(output / "case_config.json", output)
        if snapshot.exists():
            if file_sha(snapshot) != manifest["config_sha256"]:
                raise ValueError("Immutable case config snapshot changed")
        else:
            atomic_write(snapshot, config.read_text(encoding="utf-8"), text=True, exclusive=True)
        header = output / "manifest.json"
        if header.exists():
            if read_json(header) != manifest:
                raise ValueError("Immutable preregistration changed")
        else:
            atomic_write(header, manifest, exclusive=True)
        old.validate_freeze(manifest, header=True)
        if args.phase == "plan":
            import json
            print(json.dumps({"manifest_sha256": value_sha(manifest), "config_sha256": manifest["config_sha256"],
                "cost_caps": manifest["cost_caps"], "checkpoint_models_loaded": 0,
                "native_episodes_started": 0, "limits": LIMITS, "reference_producer": REFERENCE_PRODUCER,
                "prior_wall_spent_s": (manifest.get("restart") or {}).get("prior_wall_spent_s", 0.)}, sort_keys=True))
            return 0

        def publish(path, document):
            if path.exists():
                if read_json(path) != document:
                    raise ValueError(f"Immutable phase artifact changed: {path}")
            else:
                atomic_write(path, document, exclusive=True)

        discovery = run_jobs(job_specs(manifest, "discover"), output, execute_job, manifest, "discover",
            started=invocation_started,
            authorize_native=args.authorize_native if args.phase == "discover" else False,
            finalize_fn=(lambda records: publish(output / "selection.json", select_nominees(manifest,
                verified_study_records(output, manifest, "discover"))))
                if args.phase == "discover" else None)
        if not discovery["complete"]:
            raise RuntimeError("Discovery incomplete; preserve evidence, no replacement or policy queries: " + "; ".join(discovery["errors"]))
        if args.phase == "discover":
            return 0
        validation_started = time.monotonic()
        selection = read_json(output / "selection.json")
        if selection != select_nominees(manifest, verified_study_records(output, manifest, "discover")):
            raise ValueError("Selection was not frozen from these discovery records")
        benchmark_path = output / "benchmark.json"
        benchmark_existed = benchmark_path.exists()
        validation = run_jobs(job_specs(manifest, "validate", selection), output, execute_job, manifest, "validate",
            started=validation_started,
            authorize_native=args.authorize_native if args.phase == "validate" else False,
            finalize_fn=(lambda records: publish(benchmark_path, freeze_benchmark(manifest, selection, records)))
                if args.phase == "freeze" else None)
        if not validation["complete"]:
            if args.phase == "freeze" and not benchmark_existed and benchmark_path.exists():
                benchmark = read_json(benchmark_path)
                atomic_write(benchmark_path, benchmark | {"frozen": False,
                    "publication_error": "Budget/resource guard failed during final publication; no policy queries"})
            raise RuntimeError("Validation incomplete; no policy queries: " + "; ".join(validation["errors"]))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as failure:
        print(f"{type(failure).__name__}: {failure}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
