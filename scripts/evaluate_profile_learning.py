#!/usr/bin/env python3
"""Controlled, resumable six-arm Scope A evaluation. Importing never runs jobs.

Only main() authorizes fresh native episodes. Defaults: 6 x 9 x 4 = 216,
four spawned workers, deterministic named physical resets, stochastic actors.
--policies bc can run before the new PPO checkpoint exists; later invocations
reuse exactly frozen complete episodes in the SAME output directory. No training,
native replay, future checkpoint creation, or matched-state adaptation claim.
"""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib import metadata
import math
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np

from scripts import evaluate_ppo_pilot as old
from scripts.ppo_pilot_support import CASES, PilotEnv, evidence_value, source_hashes, write_json

file_sha, value_sha, read_json = old.file_sha, old.value_sha, old.read_json
process_tree_rss, shutdown_pool = old.process_tree_rss, old.shutdown_pool
POLICIES = ("reference", "expert", "random", "scratch", "bc", "bc_ppo")
CHECKPOINT_POLICIES = ("scratch", "bc", "bc_ppo")
SEEDS = (8201, 8202, 8203, 8204)
PLANNED_NEW_DECISIONS = 256
MONITOR_LIMITS = {**old.MONITOR_LIMITS, "max_wall_time_s": 8 * 3600.}
ROUTE_A = old.REFERENCE_ROUTE_A
ROUTE_B = (("LEFT_HAND", "left_reach_target"), ("RIGHT_FOOT", "right_foot_target"),
           ("RIGHT_HAND", "reach_target"))
BC_STATUS = "ACTOR_ONLY_BEHAVIOR_CLONED_NOT_PPO_TRAINED"
PPO_STATUS = "BC_INITIALIZED_PPO"
SHAPES = {"action_mask": (37,), "contacts": (4, 10), "control": (25,),
          "control_reference": (32,), "feet": (2, 5), "hands": (2, 6),
          "holds": (9, 12), "motor_limits": (25,), "observation_valid": (1,),
          "profile": (14,), "progress": (4,), "qpos": (32,), "qvel": (31,),
          "warmstart": (31,)}
BINARY_KEYS = {"action_mask", "contacts", "observation_valid"}
SEED_SCOPE = ("Action RNG only, action_seed = seed + 100003 * case_index for EVERY policy. "
              "Named reset physics is deterministic; repeated reference/expert seeds are not independent physics.")
BENCHMARK_SCOPE = ("Reference A and expert are external attainability benchmarks, NOT learned policies. "
                   "Expert chooses B only for grip_capacity=425 and left_grip_easy, otherwise A. "
                   "Strong/symmetric ties use canonical A by teacher convention, not unique optimality.")


def freeze_files(paths):
    result = {}
    for path in paths:
        path = Path(path).absolute()
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"Missing or symlink frozen input: {path}")
        result[str(path)] = file_sha(path)
    return result


def check_files(files):
    for name, expected in files.items():
        path = Path(name)
        if path.is_symlink() or file_sha(path) != expected:
            raise RuntimeError(f"Frozen input changed: {path}")


def check_absent(paths):
    for name in paths:
        path = Path(name)
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"Forbidden run stop marker exists: {path}")


def check_dependencies(versions):
    for name, expected in versions.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError as failure:
            raise RuntimeError(f"Frozen training dependency missing: {name}") from failure
        if actual != expected:
            raise RuntimeError(f"Frozen training dependency changed: {name}")


def producer_files(document):
    """Verify producer declarations without importing the Torch-based trainer."""
    result = {}
    for mapping in (document.get("source_hashes", {}), document.get("frozen", {}).get("source_hashes", {})):
        for name, expected in mapping.items():
            path = ROOT / name
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise RuntimeError("Unsafe producer source path")
            result.update(freeze_files([path]))
            if result[str(path.absolute())] != expected:
                raise RuntimeError(f"Producer/core source changed: {name}")
    return result


def checkpoint_binding(run, n, configuration_sha256):
    state_path = run / f"checkpoint_{n}.json"
    files = freeze_files([state_path, run / f"model_{n}.zip"])
    state = read_json(state_path)
    if (state.get("updated") is not True or type(state.get("decisions")) is not int
            or state["decisions"] != n or type(state.get("model_num_timesteps")) is not int
            or state["model_num_timesteps"] != n or state.get("manifest_sha256") != configuration_sha256
            or state.get("native_state_saved") is not False or state.get("model") != f"model_{n}.zip"
            or state.get("model_sha256") != files[str((run / f"model_{n}.zip").absolute())]):
        raise RuntimeError("Invalid immutable updated checkpoint provenance/count")
    check_files(files)
    return {"path": str(run / state["model"]), "sha256": state["model_sha256"],
            "provenance_path": str(state_path), "provenance_sha256": files[str(state_path)],
            "decisions": n, "updated": True}, files


def build_common_manifest(seeds=SEEDS, workers=4):
    """Fixed all-arm plan, existing BC/data/scratch only. Never touches future PPO."""
    bc_run, scratch_run = ROOT / "outputs/profile-learning-bc", ROOT / "outputs/stage6b-ppo-pilot"
    files = freeze_files([bc_run / name for name in ("bc.zip", "bc.json", "manifest.json", "report.json")])
    files.update(freeze_files([scratch_run / "manifest.json", ROOT / "scripts/evaluate_ppo_pilot.py",
                              Path(__file__), ROOT / "tests/test_profile_evaluation.py"]))
    provenance, bc, report = (read_json(bc_run / name) for name in ("bc.json", "manifest.json", "report.json"))
    scratch_config = read_json(scratch_run / "manifest.json")
    files.update(producer_files(scratch_config))
    files.update(producer_files(bc))
    hashes = source_hashes()
    if scratch_config.get("frozen", {}).get("source_hashes") != hashes:
        raise RuntimeError("Historical pilot source set/hash changed")
    files.update({str(ROOT / name): digest for name, digest in hashes.items()})
    zero_fields = ("ppo_num_timesteps", "ppo_updates", "ppo_optimizer_states",
                   "new_ppo_initial_num_timesteps_expected", "new_ppo_initial_updates_expected")
    if (provenance.get("status") != BC_STATUS or bc.get("status") != BC_STATUS
            or report.get("status") != BC_STATUS or provenance.get("model") != "bc.zip"
            or provenance.get("model_sha256") != files[str(bc_run / "bc.zip")]
            or provenance.get("manifest_sha256") != files[str(bc_run / "manifest.json")]
            or provenance.get("report_sha256") != files[str(bc_run / "report.json")]
            or any(type(provenance.get(k)) is not int or provenance[k] != 0 for k in zero_fields)
            or any(type(report.get(k)) is not int or report[k] != 0
                   for k in ("ppo_num_timesteps", "ppo_updates", "ppo_optimizer_states", "native_steps"))
            or report.get("rows") != 42 or report.get("trajectories") != 14 or report.get("cells") != 9
            or provenance.get("critic_before_sha256") != provenance.get("critic_after_sha256")
            or not provenance.get("critic_after_sha256")
            or provenance.get("actor_sha256") != report.get("hashes_after", {}).get("actor_sha256")
            or provenance.get("critic_after_sha256") != report.get("hashes_after", {}).get("critic_sha256")
            or report.get("hashes_before", {}).get("critic_sha256") != provenance["critic_after_sha256"]
            or provenance["actor_sha256"] == report.get("hashes_before", {}).get("actor_sha256")):
        raise RuntimeError("BC must be actor-changed, critic-unchanged, zero-PPO, 42-row/14-route evidence")
    dataset = bc["frozen"]["dataset"]
    data_path = Path(dataset["path"])
    files.update(freeze_files([data_path]))
    if (files[str(data_path)] != dataset["sha256"] or provenance.get("dataset_sha256") != dataset["sha256"]
            or report.get("dataset_sha256") != dataset["sha256"]):
        raise RuntimeError("BC dataset hash mismatch")
    for name, expected in dataset["evidence_hashes"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise RuntimeError("Unsafe dataset evidence path")
        path = data_path.parent / name
        files.update(freeze_files([path]))
        if files[str(path)] != expected:
            raise RuntimeError("Frozen dataset evidence changed")
        if name not in ("manifest.json", "report.json"):
            episode = read_json(path)
            if episode.get("goal_reached") is not True or episode.get("data_valid") is not True or episode.get("error") is not None:
                raise RuntimeError("Invalid successful demonstration trajectory")
    data_manifest, data_report = (read_json(data_path.parent / name) for name in ("manifest.json", "report.json"))
    files.update(producer_files(data_manifest))
    gates = ("complete", "data_valid", "source_hashes_stable", "evidence_hashes_stable",
             "independent_spawned_workers", "metadata_excluded_from_actor")
    if (any(data_report.get(k) is not True for k in gates) or data_report.get("errors") != []
            or data_report.get("episodes") != 14 or data_report.get("native_goal_count") != 14
            or data_report.get("dataset_sha256") != dataset["sha256"]
            or data_report.get("manifest_sha256") != file_sha(data_path.parent / "manifest.json")
            or data_report.get("source_hashes_end") != dataset["source_hashes"]
            or data_report.get("episode_hashes") != {k: v for k, v in dataset["evidence_hashes"].items()
                                                      if k not in ("manifest.json", "report.json")}):
        raise RuntimeError("Incomplete successful demonstration evidence")
    for name, expected in data_manifest["frozen"]["evidence_hashes"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if not path.resolve().is_relative_to(ROOT):
            raise RuntimeError("Unsafe upstream evidence path")
        files.update(freeze_files([path]))
        if files[str(path.absolute())] != expected:
            raise RuntimeError("Dataset upstream evidence changed")
    initial = bc["frozen"]["initial"]
    initial_path = Path(initial["path"])
    files.update(freeze_files([initial_path, initial_path.with_suffix(".json")]))
    if (files[str(initial_path)] != initial["sha256"] or provenance.get("initial_sha256") != initial["sha256"]
            or initial["manifest_sha256"] != files[str(scratch_run / "manifest.json")]
            or initial["provenance_sha256"] != files[str(initial_path.with_suffix(".json"))]):
        raise RuntimeError("BC old-initial provenance changed")
    scratch, scratch_files = checkpoint_binding(scratch_run, 1024, files[str(scratch_run / "manifest.json")])
    files.update(scratch_files)
    bc_checkpoint = {"path": str(bc_run / "bc.zip"), "sha256": provenance["model_sha256"],
                     "provenance_path": str(bc_run / "bc.json"),
                     "provenance_sha256": files[str(bc_run / "bc.json")], "decisions": 0, "updated": False,
                     "status": BC_STATUS, "actor_sha256": provenance["actor_sha256"],
                     "critic_sha256": provenance["critic_after_sha256"], "dataset_sha256": dataset["sha256"],
                     "initial_sha256": initial["sha256"], "different_from_random_initialization": True}
    manifest = {"kind": "FROZEN_PROFILE_LEARNING_COMMON", "schema": 1, "policies": list(POLICIES),
                "cases": [c.name for c in CASES], "seeds": list(seeds), "workers": workers,
                "requested_episodes": len(POLICIES) * len(CASES) * len(seeds),
                "planned_new_ppo_decisions": PLANNED_NEW_DECISIONS, "new_ppo_cap": 1024,
                "files_sha256": files, "source_hashes": hashes, "versions": old.dependency_versions(),
                "known_checkpoints": {"bc": bc_checkpoint, "scratch": scratch},
                "dataset": {"sha256": dataset["sha256"], "rows": 42, "successful_routes": 14},
                "monitor_limits": dict(MONITOR_LIMITS), "prediction_deterministic": False,
                "reference_route": evidence_value(ROUTE_A), "expert_route_b": evidence_value(ROUTE_B),
                "benchmark_scope": BENCHMARK_SCOPE, "seed_scope": SEED_SCOPE,
                "actor_fields": list(SHAPES), "metadata_excluded_from_actor": True}
    validate_freeze(manifest)
    return manifest


def build_policy_manifest(common, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    checkpoint = common["known_checkpoints"].get(policy)
    files, ledger_snapshot, finalized_run = {}, None, None
    absent_paths, training_dependencies = [], {}
    if policy == "bc_ppo":
        run = ROOT / "outputs/profile-learning-ppo"
        ledger_path, config_path, report_path = (run / name for name in ("ledger.json", "manifest.json", "report.json"))
        absent_paths = [str(run / "safety_stop.json")]
        check_absent(absent_paths)
        before = freeze_files([ledger_path, config_path, report_path])
        ledger, config, report = (read_json(p) for p in (ledger_path, config_path, report_path))
        reference = ledger.get("latest_checkpoint")
        if not isinstance(reference, dict):
            raise RuntimeError("No authoritative updated BC-PPO checkpoint available")
        n, consumed = reference.get("decisions"), ledger.get("decisions_consumed")
        if (ledger.get("cap") != 1024 or type(consumed) is not int or not 0 < consumed <= 256
                or type(n) is not int or n not in (128, 256) or n != consumed
                or any(type(ledger.get(k)) is not int or ledger[k] != n
                       for k in ("decisions_acknowledged", "decisions_completed"))
                or "pending" not in ledger or ledger["pending"] is not None or ledger.get("interrupted_batches") != []
                or reference.get("state") != f"checkpoint_{n}.json"):
            raise RuntimeError("Invalid BC-PPO finalized ledger/planned 256 budget or uncertain decisions")
        expected_status = "PLANNED_LIMIT_REACHED" if n == 256 else "STOP_DEGRADATION"
        if (report.get("status") != expected_status or "error" not in report or report["error"] is not None
                or report.get("safety_stop") is not None or report.get("ledger") != ledger
                or report.get("latest_checkpoint") != reference
                or report.get("planned_decisions") != 256 or report.get("authorized_max_decisions") != 1024
                or type(report.get("telemetry", {}).get("actual_completed_decisions")) is not int
                or report["telemetry"]["actual_completed_decisions"] != n
                or report["telemetry"].get("partial_jsonl_lines") != 0
                or report.get("resume_permitted") is not False or report.get("retry") is not False):
            raise RuntimeError("BC-PPO requires a clean finalized report matching the exact ledger/checkpoint")
        marker_path = run / "degradation_stop.json"
        if n == 128:
            marker_files = freeze_files([marker_path])
            marker = read_json(marker_path)
            reason = report.get("degradation_reason")
            if (not isinstance(reason, str) or not reason.strip() or marker.get("status") != expected_status
                    or marker.get("reason") != reason or marker.get("numerical_corruption") is not False
                    or marker.get("retry") is not False):
                raise RuntimeError("BC-PPO early stop requires a matching intentional non-corruption degradation marker")
            before.update(marker_files)
        else:
            if report.get("degradation_reason") is not None:
                raise RuntimeError("Final BC-PPO checkpoint must not report degradation")
            absent_paths.append(str(marker_path))
        checkpoint, files = checkpoint_binding(run, n, before[str(config_path)])
        if reference.get("state_sha256") != checkpoint["provenance_sha256"]:
            raise RuntimeError("Authoritative checkpoint state hash mismatch")
        state = read_json(checkpoint["provenance_path"])
        metrics = state.get("metrics", {})
        if (type(state.get("decisions_completed")) is not int or state["decisions_completed"] != n
                or metrics.get("decisions") != n or metrics.get("numeric_checks_passed") is not True
                or metrics.get("mask_decisions_checked") != 128
                or type(metrics.get("optimizer_steps")) is not int or metrics["optimizer_steps"] <= 0
                or metrics.get("degradation_stop") is not (n == 128)):
            raise RuntimeError("BC-PPO checkpoint lacks matching completed decisions/verified update/degradation checks")
        ledger_snapshot = {"path": str(ledger_path), "sha256": before[str(ledger_path)], "content": ledger}
        # Finalized runs cannot continue: freeze report, ledger and stop reason
        # together with the archive, rather than treating a running 128 as early stop.
        files.update(before)
        finalized_run = {"status": expected_status, "report_path": str(report_path),
                         "report_sha256": before[str(report_path)], "degradation_reason": report.get("degradation_reason"),
                         "degradation_marker_path": str(marker_path) if n == 128 else None,
                         "degradation_marker_sha256": before[str(marker_path)] if n == 128 else None}
        frozen = config.get("frozen", {})
        if (config.get("kind") != "PROFILE_BC_INITIALIZED_MASKABLE_PPO"
                or config.get("planned_decisions") != 256 or config.get("authorized_max_decisions") != 1024
                or config.get("bc_warmstart", {}).get("sha256") != common["known_checkpoints"]["bc"]["sha256"]
                or frozen.get("dataset", {}).get("sha256") != common["dataset"]["sha256"]
                or frozen.get("core_hashes") != common["source_hashes"]):
            raise RuntimeError("BC-PPO manifest must bind planned 256, frozen BC archive, dataset and core SHA")
        files.update(producer_files({"source_hashes": frozen["integration_hashes"]}))
        check_files(frozen["file_hashes"])
        files.update(frozen["file_hashes"])
        training_dependencies = frozen["dependencies"]
        required_dependencies = {*old.dependency_versions()["dependencies"], "matplotlib", "cloudpickle"}
        if set(training_dependencies) != required_dependencies or frozen.get("python") != sys.version:
            raise RuntimeError("Missing training dependencies or changed Python version")
        check_dependencies(training_dependencies)
        resources = report.get("resources", {})
        if (not isinstance(resources, dict)
                or any(k not in resources or resources[k] is not None for k in ("failure", "persistence_error"))
                or any(isinstance(resources.get(k), bool) or not isinstance(resources.get(k), (int, float))
                       or not math.isfinite(resources[k]) or resources[k] < 0
                       for k in ("wall_s", "peak_rss_bytes", "cpu_user_s", "cpu_system_s"))
                or resources["wall_s"] >= frozen["config"]["max_wall_hours"] * 3600
                or resources["peak_rss_bytes"] > frozen["config"]["max_rss_gib"] * 1024**3):
            raise RuntimeError("BC-PPO final report has unsafe/untrusted wall/RSS resource evidence")
        bc = common["known_checkpoints"]["bc"]
        if (report.get("bc_warmstart", {}).get("bc_model_sha256") != bc["sha256"]
                or report["bc_warmstart"].get("dataset_sha256") != bc["dataset_sha256"]):
            raise RuntimeError("Final report BC warmstart differs from the frozen BC/dataset")
        checkpoint.update(status=PPO_STATUS, bc_model_sha256=bc["sha256"],
                          dataset_sha256=bc["dataset_sha256"], initial_sha256=bc["initial_sha256"])
        check_files(before)
        check_absent(absent_paths)
    elif checkpoint is not None:
        files = freeze_files([checkpoint["path"], checkpoint["provenance_path"]])
    result = {"kind": "FROZEN_PROFILE_LEARNING_POLICY", "common_manifest_sha256": value_sha(common),
              "policy": policy, "checkpoint": checkpoint, "files_sha256": files,
              "ledger_selection_snapshot": ledger_snapshot,
              "finalized_run": finalized_run, "absent_paths": absent_paths,
              "training_dependencies": training_dependencies,
              "planned_new_ppo_decisions": 256 if policy == "bc_ppo" else None,
              "actual_new_ppo_decisions": checkpoint["decisions"] if policy == "bc_ppo" else None,
              "partial_early_stop": checkpoint["decisions"] < 256 if policy == "bc_ppo" else False,
              "interpretation": BENCHMARK_SCOPE if policy in ("reference", "expert") else
                  "Uniform over unchanged structural mask" if policy == "random" else
                  BC_STATUS if policy == "bc" else "Historical scratch PPO at 1024; unequal training budget" if policy == "scratch"
                  else "BC-initialized PPO; actual new decisions, not total BC fitting steps"}
    validate_freeze(common, [result])
    return result


def validate_freeze(common, arms=()):
    check_files(common["files_sha256"])
    if source_hashes() != common["source_hashes"] or old.dependency_versions() != common["versions"]:
        raise RuntimeError("Frozen source set or dependency/device configuration changed")
    for arm in arms:
        if arm.get("common_manifest_sha256") != value_sha(common) or arm.get("policy") not in POLICIES:
            raise RuntimeError("Policy manifest belongs to a different common freeze")
        check_files(arm["files_sha256"])
        check_absent(arm.get("absent_paths", []))
        check_dependencies(arm.get("training_dependencies", {}))


def freeze_manifest(path, proposed):
    path = Path(path)
    if path.is_symlink():
        raise RuntimeError("Symlink manifest forbidden")
    if path.exists():
        if read_json(path) != proposed:
            raise RuntimeError(f"Existing manifest differs from frozen inputs: {path}")
    else:
        write_json(path, proposed, exclusive=True)


def validate_headers(common, arms, output):
    for path, expected in [(Path(output) / "manifest.json", common),
                           *[(Path(output) / "policies" / f"{a['policy']}.json", a) for a in arms]]:
        if path.is_symlink() or read_json(path) != expected:
            raise RuntimeError(f"Frozen manifest header changed: {path}")


def actor_snapshot(observation, mask):
    if set(observation) != set(SHAPES):
        raise RuntimeError("Actor requires exactly the original fourteen observation fields")
    for key, shape in SHAPES.items():
        values = np.asarray(observation[key])
        if (values.shape != shape or values.dtype != np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
                or not np.isfinite(values).all() or key in BINARY_KEYS and not np.isin(values, (0, 1)).all()):
            raise RuntimeError(f"Invalid original actor field: {key}")
    mask = np.asarray(mask)
    if (mask.shape != (37,) or not np.isin(mask, (0, 1)).all() or not mask.any()
            or observation["observation_valid"][0] != 1 or not np.array_equal(observation["action_mask"], mask)):
        raise RuntimeError("Invalid/terminal observation or mismatched structural mask")
    return evidence_value(observation), evidence_value(mask.astype(bool))


def expert_route(case_index):
    case = CASES[case_index]
    return ROUTE_B if case.profile.grip_capacity == 425. and case.task_name == "left_grip_easy" else ROUTE_A


class ProfileActionPolicy(old.ActionPolicy):
    """Route selection is external; learned arms reuse the old stochastic actor."""

    def __init__(self, policy, checkpoint=None, *, route=None, model=None):
        if policy not in POLICIES:
            raise ValueError("Unknown policy")
        self.policy_name, self.route = policy, route
        checkpoint = checkpoint or {}
        super().__init__("trained" if policy in CHECKPOINT_POLICIES else "reference" if policy == "expert" else policy,
                         checkpoint.get("path"), model=model, expected_timesteps=checkpoint.get("decisions"))
        if policy in ("bc", "bc_ppo") and self.model is not None:
            from scripts.train_profile_bc import policy_hashes, validate_policy
            validate_policy(self.model)
            if policy == "bc":
                hashes = policy_hashes(self.model)
                if (getattr(self.model, "bc_status", None) != BC_STATUS or self.model._n_updates != 0
                        or self.model.policy.optimizer.state or hashes["actor_sha256"] != checkpoint["actor_sha256"]
                        or hashes["critic_sha256"] != checkpoint["critic_sha256"]
                        or getattr(self.model, "bc_metadata", {}).get("dataset_sha256") != checkpoint["dataset_sha256"]
                        or self.model.bc_metadata.get("initial_sha256") != checkpoint["initial_sha256"]):
                    raise RuntimeError("Loaded BC archive is not the verified zero-PPO actor-only fit")
            else:
                expected_metadata = {"status": PPO_STATUS, "bc_model_sha256": checkpoint.get("bc_model_sha256"),
                                     "dataset_sha256": checkpoint.get("dataset_sha256"),
                                     "initial_sha256": checkpoint.get("initial_sha256"),
                                     "ppo_num_timesteps": checkpoint.get("decisions")}
                if (checkpoint.get("status") != PPO_STATUS or self.loaded_timesteps not in (128, 256)
                        or getattr(self.model, "bc_status", None) != PPO_STATUS
                        or type(getattr(self.model, "_n_updates", None)) is not int or self.model._n_updates <= 0
                        or not self.model.policy.optimizer.state
                        or any(not expected_metadata[k] for k in ("bc_model_sha256", "dataset_sha256", "initial_sha256"))
                        or getattr(self.model, "bc_metadata", None) != expected_metadata
                        or type(self.model.bc_metadata.get("ppo_num_timesteps")) is not int):
                    raise RuntimeError("Loaded BC-PPO archive is not a verified BC_INITIALIZED_PPO updated checkpoint")

    def act(self, observation, mask, *, env=None, decision=0):
        actor_snapshot(observation, mask)
        if self.policy_name in ("reference", "expert"):
            from boulder_v1.schema import Limb
            route = ROUTE_A if self.policy_name == "reference" else self.route
            if route not in (ROUTE_A, ROUTE_B):
                raise RuntimeError("Expert requires an externally preregistered route")
            action = int(env.wait_action) if decision >= len(route) else int(env.action_index(Limb(route[decision][0]), route[decision][1]))
            if not mask[action]:
                raise RuntimeError("Preregistered benchmark action violates structural mask")
            return action
        # No cell, teacher action, future result or native environment goes to PPO.
        return super().act(observation, mask)

    def probabilities(self, observation, mask):
        actor_snapshot(observation, mask)
        if self.policy_name in ("reference", "expert"):
            return None
        if self.policy_name == "random":
            return (np.asarray(mask, dtype=float) / np.count_nonzero(mask)).tolist()
        return super().probabilities(observation, mask)


def post_execution_metadata(env, row):
    """Read only already-produced selected-primitive evidence, AFTER the action."""
    base = env.env.unwrapped
    move = base.last_transfer
    keys = ("primitive", "moving_limb", "source", "target", "status", "reason", "phases", "events", "terminal_observation")
    result = {key: evidence_value(move.get(key)) if move is not None else None for key in keys}
    terminal = result["terminal_observation"]
    result.update(phase_available=terminal is not None and terminal.get("phase") is not None,
                  terminal_phase=terminal.get("phase") if terminal is not None else None,
                  unavailable_reason=None if move is not None else "No selected primitive executed (WAIT or preexecution rejection)",
                  scope="Post-execution output metadata ONLY; never actor input or a future-action query",
                  native_guard_subset=row.get("guard_failure"),
                  native_guard_subset_available=row.get("guard_failure") is not None)
    if not result["phase_available"]:
        result["phase_unavailable_reason"] = "Selected primitive terminal phase was not collected"
    return result


def episode_identity(common, arm, case_index, seed):
    checkpoint = arm["checkpoint"] or {}
    return {"common_manifest_sha256": value_sha(common), "policy_manifest_sha256": value_sha(arm),
            "policy": arm["policy"], "case_index": case_index, "scope_case": common["cases"][case_index],
            "seed": seed, "action_seed": seed + 100003 * case_index,
            "checkpoint_sha256": checkpoint.get("sha256"), "checkpoint_decisions": checkpoint.get("decisions")}


def episode_path(output, policy, case_index, seed):
    return Path(output) / "episodes" / (old.episode_key(policy, case_index, seed) + ".json")


def resume_episode(path, identity):
    path = Path(path)
    if path.is_symlink():
        raise RuntimeError("Symlink episode forbidden")
    if not path.exists():
        return None
    record = read_json(path)
    traces, episode = record.get("traces", []), record.get("episode", {})
    if (record.get("identity") != identity or record.get("complete") is not True
            or record.get("checkpoint_loaded_timesteps") != identity["checkpoint_decisions"]
            or identity["checkpoint_decisions"] is not None and type(record.get("checkpoint_loaded_timesteps")) is not int
            or episode.get("evidence_valid") is not True or not traces or len(traces) != episode.get("action_count")
            or not (traces[-1].get("terminated") or traces[-1].get("truncated"))
            or any(t.get("terminated") or t.get("truncated") for t in traces[:-1])
            or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})
            or record.get("initial_observation_sha256") != value_sha(record.get("initial_observation"))
            or record.get("initial_observation") != traces[0].get("observation")
            or episode.get("action_labels") != [t.get("action_label") for t in traces]):
        raise RuntimeError(f"Existing episode does not match frozen complete evidence: {path}")
    for trace in traces:
        raw = trace.get("observation", {})
        obs = {k: np.asarray(v, dtype=np.int8 if k in BINARY_KEYS else np.float32) for k, v in raw.items()}
        restored, _ = actor_snapshot(obs, trace.get("mask"))
        action = trace.get("action_index")
        if (type(action) is not int or not 0 <= action < 37 or not trace["mask"][action]
                or trace.get("observation_sha256") != value_sha(raw)
                or restored != raw or "post_execution" not in trace):
            raise RuntimeError(f"Invalid frozen pre-action evidence: {path}")
        probabilities = trace.get("masked_probabilities")
        if probabilities is not None:
            p, mask = np.asarray(probabilities), np.asarray(trace["mask"], dtype=bool)
            if (p.shape != (37,) or not np.isfinite(p).all() or (p < 0).any()
                    or (p[~mask] != 0).any() or not math.isclose(float(p.sum()), 1., abs_tol=1e-6)):
                raise RuntimeError(f"Invalid frozen masked probabilities: {path}")
    return record


def evaluate_episode(common, arm, case_index, seed, output):
    identity = episode_identity(common, arm, case_index, seed)
    path = episode_path(output, arm["policy"], case_index, seed)
    validate_freeze(common, [arm])
    validate_headers(common, [arm], output)
    existing = resume_episode(path, identity)
    if existing is not None:
        return existing
    worker = Path(output) / "workers" / f"worker-{os.getpid()}"
    worker.mkdir(parents=True, exist_ok=True)
    os.chdir(worker)
    started = time.perf_counter()
    actor = ProfileActionPolicy(arm["policy"], arm["checkpoint"], route=expert_route(case_index) if arm["policy"] == "expert" else None)
    actor.start_episode(identity["action_seed"])
    env = PilotEnv(rank=0, output=str(worker), training=False, case_index=case_index, seed=seed)
    traces = []
    try:
        observation, source = env.reset(seed=seed)
        initial = evidence_value(observation)
        while True:
            mask = env.action_masks()
            # Snapshot the ACTUAL returned pre-action Dict before policy sampling.
            before, before_mask = actor_snapshot(observation, mask)
            probabilities = actor.probabilities(observation, mask)
            action = actor.act(observation, mask, env=env if arm["policy"] in ("reference", "expert") else None, decision=len(traces))
            observation, _, terminated, truncated, info = env.step(action)
            row = dict(info["pilot"])
            row.update(observation=before, mask=before_mask, observation_sha256=value_sha(before),
                       masked_probabilities=probabilities, post_execution=post_execution_metadata(env, row))
            traces.append(row)
            if terminated or truncated:
                break
        validate_freeze(common, [arm])
        validate_headers(common, [arm], output)
        record = {"identity": identity, "complete": True, "episode": info["pilot_episode"],
                  "source": source["pilot"], "initial_observation": initial,
                  "initial_observation_sha256": value_sha(initial),
                  "initial_masked_probabilities": traces[0]["masked_probabilities"], "traces": traces,
                  "checkpoint_loaded_timesteps": actor.loaded_timesteps,
                  "checkpoint_parameter_sha256": actor.parameter_sha256,
                  "checkpoint_load_wall_time_s": actor.load_wall_time_s, "checkpoint_cache_hit": actor.cache_hit,
                  "wall_time_s": time.perf_counter() - started, "worker_pid": os.getpid(),
                  "device": "cpu", "torch_threads": 1 if arm["checkpoint"] else None,
                  "seed_scope": SEED_SCOPE, "prediction_deterministic": False}
        record["payload_sha256"] = value_sha(record)
        write_json(path, record, exclusive=True)
        return record
    finally:
        env.close()


def collect_episodes(common, arms, pending, output, records):
    """Bound dispatch, not merely executor size; monitor even hung native calls."""
    output, limits = Path(output), common["monitor_limits"]
    started, previous_wall = time.monotonic(), 0.
    resources = {"peak_rss_bytes": 0, "limits": limits,
                 "rss_scope": "sum RSS once per live parent/descendant PID; shared pages counted per process"}
    active, todo, errors, pool = {}, list(pending), [], None
    progress = output / "progress.json"
    stage = "monitor"

    def monitor():
        validate_freeze(common, arms.values())
        validate_headers(common, arms.values(), output)
        sample = process_tree_rss()
        resources["last_sample"] = sample
        resources["peak_rss_bytes"] = max(resources["peak_rss_bytes"], sample["rss_bytes"])
        now = time.monotonic()
        if sample["rss_bytes"] > limits["max_rss_bytes"]:
            raise RuntimeError("Evaluation process-tree RSS exceeded 8 GiB")
        if previous_wall + now - started >= limits["max_wall_time_s"]:
            raise RuntimeError("Evaluation exceeded cumulative eight-hour wall deadline")
        for job, dispatched in active.values():
            if now - dispatched >= limits["episode_timeout_s"]:
                raise RuntimeError(f"Episode deadline exceeded: {old.episode_key(*job)} (1800 seconds)")

    def publish():
        resources["cumulative_wall_time_s"] = previous_wall + time.monotonic() - started
        write_json(progress, {"common_manifest_sha256": value_sha(common), "completed": len(records),
                             "errors": errors, "resources": resources, "incomplete": True})

    try:
        if progress.exists():
            previous = read_json(progress)
            if previous.get("common_manifest_sha256") != value_sha(common):
                raise RuntimeError("Progress belongs to a different common freeze")
            previous_wall = previous["resources"]["cumulative_wall_time_s"]
            if (isinstance(previous_wall, bool) or not isinstance(previous_wall, (int, float))
                    or not math.isfinite(previous_wall) or previous_wall < 0):
                raise RuntimeError("Invalid cumulative evaluation wall budget")
            resources["peak_rss_bytes"] = previous["resources"]["peak_rss_bytes"]
        monitor()
        pool = ProcessPoolExecutor(max_workers=common["workers"], mp_context=mp.get_context("spawn"))
        while todo or active:
            monitor()
            while todo and len(active) < common["workers"]:
                job = todo.pop(0)
                dispatched = time.monotonic()
                future = pool.submit(evaluate_episode, common, arms[job[0]], *job[1:], str(output))
                active[future] = (job, dispatched)
            done, _ = wait(tuple(active), timeout=limits["poll_interval_s"], return_when=FIRST_COMPLETED)
            monitor()
            for future in done:
                stage = old.episode_key(*active[future][0])
                records.append(future.result())
                del active[future]
            stage = "progress"
            publish()
    except BaseException as failure:
        errors.append({"episode": stage, "error": f"{type(failure).__name__}: {failure}"})
    finally:
        if pool is not None:
            errors.extend({"episode": "cleanup", "error": e} for e in
                          shutdown_pool(pool, tuple(active), abort=bool(errors), grace_s=limits["shutdown_grace_s"]))
        try:
            publish()
        except Exception as failure:
            errors.append({"episode": "progress_cleanup", "error": f"{type(failure).__name__}: {failure}"})
    return errors, resources


def summarize(records, common, arms):
    keys = [(r["identity"]["policy"], r["identity"]["case_index"], r["identity"]["seed"]) for r in records]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate evaluation episodes")
    lookup = dict(zip(keys, records))
    cells, pairs, deltas = [], [], []
    metrics = ("pelvis_gain_m", "com_gain_m", "native_duration_s", "native_intervals", "source_native_intervals",
               "action_count", "rejections", "invalid_actions", "contact_invalid_decisions", "physical_failure",
               "large_fall", "support_admission_failures", "reward")
    for index, case in enumerate(common["cases"]):
        for policy in POLICIES:
            runs = [lookup[(policy, index, s)] for s in common["seeds"] if (policy, index, s) in lookup]
            episodes = [r["episode"] for r in runs]
            traces = [t for r in runs for t in r["traces"]]
            n, goals = len(runs), sum(e["goal_reached"] for e in episodes)
            def mean(key):
                values = [e[key] for e in episodes if e.get(key) is not None]
                return sum(values) / len(values) if values else None
            def counts(values):
                return dict(Counter(values))
            def frequencies(values):
                return {k: v / len(values) for k, v in counts(values).items()} if values else {}
            first = [e["first_action"] for e in episodes]
            labels = [t["action_label"] for t in traces]
            full = [tuple(e["action_labels"]) for e in episodes]
            full_counts = Counter(full)
            cells.append({"case_index": index, "scope_case": case, "policy": policy, "goals": goals, "n": n,
                          "goal_fraction": goals / n if n else None, "wilson95": old.wilson_interval(goals, n),
                          "means": {k: mean(k) for k in metrics},
                          "first_action_counts": counts(first), "first_action_frequencies": frequencies(first),
                          "all_decision_counts": counts(labels), "all_decision_frequencies": frequencies(labels),
                          "full_action_traces": [list(t) for t in full],
                          "full_trace_distribution": [{"actions": list(t), "count": count, "frequency": count / n}
                                                      for t, count in full_counts.items()],
                          "physical_outcome_counts": counts([e["outcome"] for e in episodes]),
                          "decision_status_counts": counts([t["status"] for t in traces]),
                          "physical_abort_status_reasons": [{"status": t["status"], "reason": t["reason"],
                                                            "outcome": t["outcome"], "measured_large_fall": t["large_fall"]}
                                                           for t in traces if t["physical_failure"]],
                          "safe_contact_decisions": sum(not t["contact_invalid"] for t in traces),
                          "contact_invalid_decisions": sum(t["contact_invalid"] for t in traces),
                          "native_contact_failure_classes": dict(sum((Counter(e["native_contact_failure_classes"]) for e in episodes), Counter())),
                          "control_failure_classes": dict(sum((Counter(e["control_failure_classes"]) for e in episodes), Counter())),
                          "native_guard_subset_decisions": sum(t.get("guard_failure") is not None for t in traces),
                          "terminal_phase_counts": counts([t.get("post_execution", {}).get("terminal_phase") for t in traces
                                                           if t.get("post_execution", {}).get("phase_available")]),
                          "terminal_phase_unavailable_decisions": sum(not t.get("post_execution", {}).get("phase_available", False) for t in traces)})
        per_case = []
        for seed in common["seeds"]:
            bc, ppo = lookup.get(("bc", index, seed)), lookup.get(("bc_ppo", index, seed))
            if bc is None or ppo is None:
                continue
            a, b = ppo["episode"], bc["episode"]
            difference = {key: float(a[key]) - float(b[key]) for key in ("goal_reached", "reward", "pelvis_gain_m", "com_gain_m", "native_duration_s", "action_count")}
            pairs.append({"scope_case": case, "seed": seed, "bc_ppo_minus_bc": difference,
                          "same_initial_observation": ppo["initial_observation_sha256"] == bc["initial_observation_sha256"],
                          "first_action_match": a["first_action"] == b["first_action"],
                          "identical_action_trace": a["action_labels"] == b["action_labels"],
                          "scope": "Same deterministic reset and action RNG seed, NOT matched later states or causal attribution"})
            per_case.append(difference)
        statistics = {}
        for key in per_case[0] if per_case else ():
            values = np.array([d[key] for d in per_case])
            n = len(values)
            sd = float(values.std(ddof=1)) if n > 1 else None
            # No asymptotic confidence claim with four action-RNG replicates.
            statistics[key] = {"mean": float(values.mean()), "sample_sd": sd,
                               "standard_error": sd / math.sqrt(n) if sd is not None else None,
                               "range": [float(values.min()), float(values.max())], "values": values.tolist()}
        deltas.append({"scope_case": case, "n_pairs": len(per_case), "bc_ppo_minus_bc": statistics})
    complete_arms = [p for p in POLICIES if all((p, i, s) in lookup for i in range(len(common["cases"])) for s in common["seeds"])]
    return {"complete": len(records) == common["requested_episodes"] and len(complete_arms) == 6,
            "sample_count": len(records), "requested_episodes": common["requested_episodes"],
            "complete_policies": complete_arms, "per_cell": cells, "paired_bc_ppo_minus_bc": pairs,
            "paired_uncertainty": deltas, "policy_manifests": arms,
            "benchmark_scope": BENCHMARK_SCOPE, "seed_scope": SEED_SCOPE,
            "uncertainty": f"{len(common['seeds'])} action-RNG samples/cell/arm. Wilson 95% goal intervals are descriptive and wide; paired differences retain all samples, SD, SE and range. No independent-physics, convergence, generalization or causal claim.",
            "judgements": {"attainability": "External expert/reference native goal evidence only; not learned adaptation.",
                           "policy_performance": "Per-cell native outcomes and paired BC-PPO minus BC are descriptive on the training bank.",
                           "policy_adaptation": "NOT ESTABLISHED by these trajectories. Use the separate offline matched-state probe report; no probes or teacher correctness labels are injected here."},
            "physical_classification": "Unchanged PilotEnv exact classes. Physical abort, support admission, measured >0.15m endpoint fall, contact-invalid and native guard subset are separate; no abort is relabeled a fall. Uncollected phase = null/unavailable.",
            "convergence_claimed": False, "causal_adaptation_claimed": False}


def report_markdown(report):
    def number(value):
        return "unavailable" if value is None else f"{value:.3f}"
    lines = ["# Profile Learning Evaluation", "", f"Complete all arms: {report['complete']}. Episodes: {report['sample_count']}/{report['requested_episodes']}.",
             f"Requested arms complete: {report['requested_complete']}.", "", report["benchmark_scope"], "", report["seed_scope"], "", report["uncertainty"], ""]
    for policy, arm in report["policy_manifests"].items():
        checkpoint = arm["checkpoint"]
        lines.append(f"- {policy}: {checkpoint['decisions'] if checkpoint else 'no'} PPO decisions; {arm['interpretation']}.")
        if policy == "bc_ppo":
            lines.append(f"- BC-PPO planned {arm['planned_new_ppo_decisions']}, actual {arm['actual_new_ppo_decisions']}; partial early stop: {arm['partial_early_stop']}.")
    lines += ["", "| Cell | Policy | Goals/n | Wilson 95% | Pelvis m | COM m | Native s | Intervals | Actions | Rejections | Invalid | Contact-invalid | Physical abort | Measured fall |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell in report["per_cell"]:
        interval, means = cell["wilson95"], cell["means"]
        values = [cell["scope_case"], cell["policy"], f"{cell['goals']}/{cell['n']}",
                  f"[{number(interval[0])}, {number(interval[1])}]" if interval else "unavailable"]
        values += [number(means[k]) for k in ("pelvis_gain_m", "com_gain_m", "native_duration_s", "native_intervals", "action_count", "rejections", "invalid_actions", "contact_invalid_decisions", "physical_failure", "large_fall")]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "## Judgements", "", *[f"- {k}: {v}" for k, v in report["judgements"].items()], "", report["physical_classification"], "",
              "Per-cell first/full-trace distributions, exact failure classes, paired BC-PPO minus BC samples/uncertainty, checkpoint provenance and episode-file hashes are in report.json. Every decision file retains the actual pre-action observation/mask/probabilities and output-only selected-primitive diagnostics."]
    if report["errors"]:
        lines += ["", "## Errors", "", *[f"- {e['episode']}: {e['error']}" for e in report["errors"]]]
    return "\n".join(lines) + "\n"


def publish_reports(output, report):
    output = Path(output)
    # Publish JSON first, so a failed JSON write cannot advertise Markdown success.
    write_json(output / "report.json", report)
    fd, temporary = tempfile.mkstemp(prefix=".report.", dir=output)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(report_markdown(report))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output / "report.md")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/profile-learning-evaluation")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args(argv)
    if (len(args.seeds) < 4 or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= s < 2**32 - 100003 * (len(CASES) - 1) or s in (314159, 2027) for s in args.seeds)
            or len(args.policies) != len(set(args.policies))):
        parser.error("Use >=4 distinct unsigned action seeds, separate from training, and distinct policies")
    output = args.output.absolute()
    outputs = ROOT / "outputs"
    protected = ("stage6", "profile-learning-bc", "profile-learning-demos", "profile-learning-ppo", "profile-learning-probes")
    if (output.is_symlink() or output.parent != outputs or not outputs.is_dir()
            or output.resolve() != output or output.name.startswith(protected)):
        parser.error("Use a dedicated direct child of outputs; never an old pilot/training/probe directory")
    try:
        # Refuse unknown old outputs before publishing anything at all.
        if output.exists() and any(output.iterdir()) and not (output / "manifest.json").is_file():
            raise RuntimeError("Existing non-evaluation output is not writable")
        common = build_common_manifest(args.seeds, args.workers)
        arms = {}
        for policy in POLICIES:
            path = output / "policies" / f"{policy}.json"
            if path.exists():
                arm = read_json(path)
                if arm.get("policy") != policy:
                    raise RuntimeError("Policy manifest filename/header mismatch")
                validate_freeze(common, [arm])
                arms[policy] = arm
            elif policy in args.policies:
                arms[policy] = build_policy_manifest(common, policy)
        # All requested artifacts must exist before any native work or new output.
        output.mkdir(exist_ok=True)
        for name in ("policies", "episodes", "workers"):
            path = output / name
            if path.is_symlink():
                raise RuntimeError("Symlink evaluation subdirectory forbidden")
            path.mkdir(exist_ok=True)
        freeze_manifest(output / "manifest.json", common)
        for policy, arm in arms.items():
            freeze_manifest(output / "policies" / f"{policy}.json", arm)
        records, pending = [], []
        expected_paths = set()
        for policy, arm in arms.items():
            for index in range(len(CASES)):
                for seed in args.seeds:
                    path = episode_path(output, policy, index, seed)
                    expected_paths.add(path.name)
                    existing = resume_episode(path, episode_identity(common, arm, index, seed))
                    if existing is not None:
                        records.append(existing)
                    elif policy in args.policies:
                        pending.append((policy, index, seed))
        if any(p.name not in expected_paths for p in (output / "episodes").glob("*.json")):
            raise RuntimeError("Unexpected episode files outside the frozen arm/seed/cell plan")
        errors, resources = collect_episodes(common, arms, pending, output, records) if pending else ([], None)
        stable = True
        try:
            validate_freeze(common, arms.values())
            validate_headers(common, arms.values(), output)
        except (OSError, ValueError, RuntimeError) as failure:
            stable = False
            errors.append({"episode": "freeze", "error": str(failure)})
        # Re-read ALL published files, including recovered jobs after interruption.
        records = []
        episode_files = {}
        for policy, arm in arms.items():
            for index in range(len(CASES)):
                for seed in args.seeds:
                    path = episode_path(output, policy, index, seed)
                    record = resume_episode(path, episode_identity(common, arm, index, seed))
                    if record is not None:
                        records.append(record)
                        episode_files[str(path.relative_to(output))] = file_sha(path)
        report = summarize(records, common, arms)
        requested_complete = set(args.policies) <= set(report["complete_policies"]) and not errors
        report.update(common_manifest_sha256=value_sha(common), requested_policies=args.policies,
                      requested_complete=requested_complete, errors=errors, resources=resources,
                      frozen_inputs_stable=stable, episode_files_sha256=episode_files,
                      complete=report["complete"] and stable and not errors)
        publish_reports(output, report)
        return 0 if requested_complete else 1
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as failure:
        # Never replace an earlier report on a mismatched freeze/preflight failure.
        print(f"Profile evaluation refused: {type(failure).__name__}: {failure}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
