#!/usr/bin/env python3
"""Offline receipt audit, not a resume, timing recertification, or native runner.

Use the historical CPU interpreter with active/src and active on PYTHONPATH.
Only a new exclusive output directory is written. Import does not load numerical
libraries, actors, native environments, or renderers.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PRODUCER_COMMIT = "6e03a90bbe2cb4238cf26f653482189b6bb34316"
HISTORICAL_FILES = ("scripts/evaluate_adaptive_policies.py", "tests/test_adaptive_policy_evaluation.py")
HELPERS = ("validate_benchmark", "scientific_tiers", "job_matrix", "identity", "load_demos",
           "demo_overlap", "recipe_signature", "validate_native_record", "resume_episode", "summarize")
PUBLICATION_ERROR = ("Finalization/publication failed closed: RuntimeError: "
                     "Final ledger/report I/O exceeded its bounded one-second allowance")
SNAPSHOT_SHA256 = "9f366734af9f1f499795a76a2082e0c6de4270b0b9ac517c30b94fbf928169da"
LIMITATIONS = [
    "Original runtime certification remains UNCONFIRMED_FINAL_PUBLICATION; this audit cannot restore missing timing evidence.",
    "Four action-RNG seeds share deterministic physical resets; they are not independent randomized physical trials.",
    "Ablations affect high-level actor sensors only; native low-level controllers still use actual profiles and capacities.",
    "Quality stays visible; dynamic state, references and warmstart retain possible indirect capability cues.",
    "Profile-only substitution is an identity wherever the actual triplet already equals 425 N / .05 / .05.",
    "Exact nonidentity against 42 BC observations does not exclude route templates or overlap with unretained PPO experience.",
    "Fixed morphology/geometry environment discrimination does not establish necessary or useful profile conditioning.",
    "Motion metrics are proxies, not validated naturalness or metabolic energy; failed recipes are not global infeasibility proofs.",
    "Strong nominal quality pairs outside the selected benchmark remain exploratory, not primary robust policy labels.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_path(path, root=None):
    path = Path(path).absolute()
    require(path.resolve() == path and not any(p.is_symlink() for p in (path, *path.parents)),
            f"Noncanonical/symlink path: {path}")
    require(root is None or path.is_relative_to(root), f"Path escapes declared root: {path}")
    return path


def file_sha(path):
    digest = hashlib.sha256()
    with checked_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON: {value}")

    def real(value):
        number = float(value)
        return number if math.isfinite(number) else invalid(value)

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(checked_path(path).read_text(), parse_constant=invalid, parse_float=real, object_pairs_hook=pairs)


def payload_check(value):
    require(value.get("payload_sha256") == value_sha({k: v for k, v in value.items() if k != "payload_sha256"}),
            "Payload checksum mismatch")


def tree_snapshot(root):
    root = checked_path(root)
    require(root.is_dir(), f"Missing input tree: {root}")
    result = {}
    for path in sorted(root.rglob("*")):
        checked_path(path, root)
        if path.is_file():
            result[str(path.relative_to(root))] = file_sha(path)
    require("execution.lock" not in result, f"Input run is active: {root}")
    return result


def resolve_producer(root, revision):
    require(re.fullmatch(r"[0-9a-f]{7,40}", revision) and PRODUCER_COMMIT.startswith(revision),
            "Only the pinned producer commit (not an arbitrary Git ref) is permitted")
    resolved = subprocess.run(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=root,
                              check=True, capture_output=True, text=True).stdout.strip()
    require(resolved == PRODUCER_COMMIT, "Wrong producer commit")
    return resolved


def git_blob(root, commit, name):
    require(commit == PRODUCER_COMMIT, "Unpinned Git blob request")
    return subprocess.run(["git", "show", f"{commit}:{name}"], cwd=root,
                          check=True, capture_output=True).stdout


def verify_frozen_files(files, root, commit):
    """No stale-source exception exists for support, core, data, or artifacts."""
    require(commit == PRODUCER_COMMIT, "Unpinned producer commit")
    actual, historical = {}, []
    allowed = {str(root / name): name for name in HISTORICAL_FILES}
    for name, expected in files.items():
        require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid frozen file SHA")
        current = actual[name] = file_sha(name)
        if name in allowed:
            blob = git_blob(root, commit, allowed[name])
            require(hashlib.sha256(blob).hexdigest() == expected, f"Pinned producer blob/hash mismatch: {name}")
        if current != expected:
            require(name in allowed, f"Frozen input changed: {name}")
            historical.append({"path": name, "producer_commit": commit, "frozen_sha256": expected,
                               "git_blob_sha256": expected, "active_sha256": current})
    return actual, historical


def verify_reference_files(study, receipts):
    for receipt in receipts:
        path = checked_path(study / "jobs" / receipt["job"]["id"] / "native.json", study)
        expected = hashlib.sha256((json.dumps(receipt["result"], sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        require(file_sha(path) == expected and read_json(path) == receipt["result"], "Native file/receipt serialization mismatch")


def verify_helper_sources(active, original):
    def definitions(source):
        nodes = ast.parse(source).body
        result = {n.name: n for n in nodes if isinstance(n, ast.FunctionDef)}
        require(len(result) == sum(isinstance(n, ast.FunctionDef) for n in nodes), "Duplicate producer function")
        return result, nodes

    current, nodes = definitions(active)
    pinned, old_nodes = definitions(original)
    dump = lambda node: ast.dump(node, include_attributes=False)
    for name in HELPERS:
        require(name in current and dump(current[name]) == dump(pinned[name]), f"Validation helper changed: {name}")
    # Bodies alone are insufficient if their module-level dependencies changed.
    names = {"ROOT", "ARMS", "SEEDS", "file_sha", "value_sha", "read_json", "checked_path", "old", "math", "Path", "asdict"}
    for name in names:
        def bindings(items):
            return [dump(n) for n in items if isinstance(n, (ast.Assign, ast.Import, ast.ImportFrom))
                    and any(isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and x.id == name
                            or isinstance(x, ast.alias) and (x.asname or x.name) == name for x in ast.walk(n))]
        require(bindings(nodes) == bindings(old_nodes), f"Validation helper binding changed: {name}")
    return {name: hashlib.sha256(dump(current[name]).encode()).hexdigest() for name in HELPERS}


def validate_policy_record(record, manifest, policy, demos):
    """Check recorded native chronology and actor inputs without reconstructing S."""
    import numpy as np
    from scripts import strategy_support as support
    from scripts.evaluation_support import EvaluationCase
    from scripts.ppo_pilot_support import evidence_value
    from scripts.probe_profile_policy import ACTION_LABELS, HOLD_IDS, LIMBS, observation_sha
    from boulder_v1.rl_fixture import GOAL_RISE_M, UPPER_HAND_TARGETS, UPPER_STEP_TARGETS

    payload_check(record)
    ident = record["identity"]
    case = manifest["benchmark"]["cases"][ident["case_index"]]
    counter = record["checkpoint_loaded_timesteps"]
    require(counter is None if ident["arm"] == "quality_only" else
            type(counter) is int and counter == ident["checkpoint_decisions"], "Invalid loaded checkpoint counter")
    require(record["case"] == evidence_value(EvaluationCase.from_dict(case["case"])), "Episode physical case mismatch")
    require(record["schema_version"] == 2 and record["producer"] == "adaptive_strategy_v2"
            and record["complete"] is True and record.get("error") is None and record["source_valid"] is True
            and record["native_replayed"] is False and record["timestep_s"] == .002
            and record["seed"] == ident["action_seed"] and record["max_requests"] == 12
            and record["stop_on_rejection"] is False and record["label"] == ident["arm"], "Episode producer/physics flags mismatch")
    require(record["initial_observation_sha256"] == value_sha(record["initial_observation"])
            and record["initial_observation"] == record["traces"][0]["observation"], "Initial observation mismatch")
    require(record["source_quality"] == {k: v for k, v in record["quality"].items() if k != "actions"},
            "Source quality copy mismatch")
    episode, previous, total = record["episode"], record["source"]["initial"], 1000
    model_sha = record["source"]["compiled_model_sha256"]
    require(record["source"]["seed"] == ident["action_seed"]
            and record["source"]["scope_case"] == ident["case_id"]
            and type(record["source"]["source_native_steps"]) is int
            and record["source"]["source_native_steps"] == 1000, "Source identity/count mismatch")

    def state(value, steps):
        require(value["contact_measurement_valid"] is True
                and value["contact_force_epoch"] == "fresh_endpoint_solve"
                and math.isclose(value["native_time_s"], steps * .002, abs_tol=1e-8), "Native state clock/epoch mismatch")
        healthy = all(h["active"] and h["valid"] and h["measurement_valid"] for h in value["hands"].values()) and all(
            f["measurement_valid"] and f["supporting"] and not f["slipping"] for f in value["feet"].values())
        require(value["contacts_valid"] is healthy, "Native contact classification mismatch")
        for fatigue in value["fatigue"].values():
            require(type(fatigue["step_count"]) is int and fatigue["step_count"] == steps
                    and fatigue["dt"] == .002 and math.isclose(fatigue["time"], steps * .002, abs_tol=1e-8),
                    "Native fatigue chronology mismatch")

    state(previous, total)
    require(previous["contacts_valid"] is True, "Unhealthy admitted source")
    raw_hashes, changed, novel = [], 0, 0
    for index, (row, event) in enumerate(zip(record["traces"], record["policy_decisions"])):
        require(all(type(row[k]) is bool for k in ("transfer_success", "physical_failure", "goal_reached",
                "preexecution_rejection", "invalid_action", "contact_invalid", "large_fall", "terminated", "truncated")),
                "Nonboolean native outcome flags")
        require(row["before"] == previous and row["decision"] == index + 1 and event["decision"] == index
                and row["compiled_model_sha256"] == model_sha and row["seed"] == ident["action_seed"]
                and row["scope_case"] == ident["case_id"] and row["state_fatigue_reference_checks_passed"] is True,
                "Native state/model/decision handoff mismatch")
        raw = {k: np.asarray(v, dtype=np.int8 if k in policy.old.BINARY_KEYS else np.float32)
               for k, v in event["raw_observation"].items()}
        saved, mask = policy.old.actor_snapshot(raw, event["mask"])
        require(saved == event["raw_observation"] and sum(mask) == 11
                and row["observation_sha256"] == value_sha(saved)
                and row["raw_observation_bytes_sha256"] == observation_sha(raw), "Raw typed observation/hash mismatch")
        profile = evidence_value(EvaluationCase.from_dict(case["case"]).profile)
        profile_values = [profile[k] for k in ("torso_length", "shoulder_width", "hip_width", "upper_arm_length",
            "forearm_length", "thigh_length", "shin_length", "mass_scale", "rom_scale", "strength_scale", "power_scale")]
        profile_values += [profile["grip_capacity"] / 1000., profile["grip_fatigue_rate"] / .1, profile["grip_recovery_rate"] / .1]
        require(np.array_equal(raw["profile"], np.asarray(profile_values, dtype=np.float32)), "Raw profile differs from physics")
        for hand, target, quality in (("left_hand", "left_reach_target", case["case"]["task"]["left_quality"]),
                                      ("right_hand", "reach_target", case["case"]["task"]["right_quality"])):
            require(all(raw["holds"][HOLD_IDS.index(h), 7] == np.float32(quality) for h in (hand, target)), "Raw quality mismatch")
        occupied = set(previous["contacts"].values())
        structural = [bool(raw["holds"][i % 9, 9 if i // 9 < 2 else 10])
                      and HOLD_IDS[i % 9] not in occupied for i in range(36)] + [True]
        require(mask == structural, "Nonstructural/oracle mask")
        for i, limb in enumerate(LIMBS):
            hold = previous["contacts"].get(limb)
            require(saved["contacts"][i] == [int(j == (HOLD_IDS.index(hold) if hold in HOLD_IDS else 9)) for j in range(10)],
                    "Raw contacts differ from native state")
            if i < 2:
                hand, fatigue = previous["hands"][limb], previous["fatigue"][limb]
                capacity = hand["capacity"] if hand["capacity"] is not None else profile["grip_capacity"] * fatigue["stamina"]
                expected_hand = np.asarray([fatigue["stamina"], hand["load"] / profile["grip_capacity"],
                    capacity / profile["grip_capacity"], hand["load"] / max(capacity, 1e-12),
                    float(hand["active"]), float(hand["valid"])], dtype=np.float32)
                require(np.array_equal(raw["hands"][i], expected_hand), "Raw hand sensors differ from native state")
        variant = ident["arm"].split("_", 1)[1] if ident["arm"] != "quality_only" else "true"
        actor = raw if variant == "true" else getattr(support, variant)(raw)
        require(evidence_value(actor) == event["actor_observation"]
                and row["actor_observation_sha256"] == value_sha(event["actor_observation"]), "Actor intervention changed forbidden fields")
        changed += event["raw_observation"] != event["actor_observation"]
        require(not policy.demo_overlap(raw, demos), "Exact demonstration overlap")
        is_novel = not any(np.array_equal(raw["profile"][11:14], p[11:14]) for p in demos["profile"])
        require(event["profile_triplet_novel"] is is_novel, "Novelty annotation mismatch")
        novel += is_novel
        raw_hashes.append(observation_sha(raw))
        action = row["action_index"]
        require(row["action_label"] == row["action"] == ACTION_LABELS[action]
                and row["allowed_action_indices"] == [i for i, allowed in enumerate(mask) if allowed]
                and row["allowed_action_labels"] == [ACTION_LABELS[i] for i, allowed in enumerate(mask) if allowed]
                and row["mask_count"] == 11 and row["action_structurally_admitted"] is True, "Action label/mask mismatch")
        masses = {k: event["masked_probabilities"][ACTION_LABELS.index(f"{moves[0][0]}:{moves[0][1]}")]
                  for k, moves in manifest["benchmark"]["recipe_definitions"].items()} if index == 0 else None
        require(event["source_recipe_first_action_mass"] == masses
                and event["source_A_B_sum"] == (masses["A"] + masses["B"] if masses else None), "Renormalized/false initial masses")
        steps = row["native_intervals"]
        require(type(steps) is int and steps >= 0 and row["actor_steps"] == steps
                and math.isclose(row["action_duration_s"], steps * .002, abs_tol=1e-8), "Native interval/duration mismatch")
        total += steps
        state(row["after"], total)
        info = row["info"]
        require(info["fatigue_enabled"] is True and info["fatigue"] == row["after"]["fatigue"]
                and row["contact_invalid"] is (not row["after"]["contacts_valid"]), "Native callback/contact mismatch")
        for key in ("status", "goal_reached", "physical_failure", "transfer_success", "termination_reason"):
            require(row[key] == info[key], f"Native info contradiction: {key}")
        rejection = steps == 0 and not row["physical_failure"] and not row["transfer_success"] and row["status"] != "SUCCESS"
        require(row["preexecution_rejection"] is rejection and (not rejection or row["before"] == row["after"]), "Nonatomic rejection")
        require(row["large_fall"] is bool(episode["initial"]["pelvis_world_m"][2] - row["after"]["pelvis_world_m"][2] > .15
                                         and not rejection), "Measured fall classification mismatch")
        if row["transfer_success"]:
            require(steps > 0 and row["status"] == "SUCCESS" and not row["physical_failure"] and not row["contact_invalid"]
                    and info["readiness"]["ready"] is True and info["readiness"]["duration"] >= .5 - 1e-8,
                    "Successful transfer lacks native sustained readiness")
        goal = bool(row["transfer_success"] and not row["physical_failure"] and info["readiness"]["ready"]
            and row["after"]["contacts_valid"] and row["after"]["pelvis_world_m"][2] >= episode["initial"]["pelvis_world_m"][2] + GOAL_RISE_M
            and all(row["after"]["contacts"].get(l.value) in holds for l, holds in UPPER_HAND_TARGETS.items())
            and any(row["after"]["contacts"].get(l) in UPPER_STEP_TARGETS for l in ("LEFT_FOOT", "RIGHT_FOOT")))
        require(row["goal_reached"] is goal and row["terminated"] is bool(goal or row["physical_failure"]), "False native goal/terminal")
        require(math.isclose(row["reward"], sum(row["reward_terms"].values()), abs_tol=1e-10), "Reward terms mismatch")
        previous = row["after"]
    require(episode["initial"] == record["source"]["initial"] and episode["final"] == previous
            and episode["compiled_model_sha256"] == model_sha and episode["fatigue_updates"] == total,
            "Episode native endpoints/counts mismatch")
    for key, value in (("native_intervals", total - 1000), ("source_native_intervals", 1000),
        ("rejections", sum(t["preexecution_rejection"] and not t["invalid_action"] for t in record["traces"])),
        ("invalid_actions", sum(t["invalid_action"] for t in record["traces"])),
        ("contact_invalid_decisions", sum(t["contact_invalid"] for t in record["traces"]))):
        require(type(episode[key]) is int and episode[key] == value, f"Episode count mismatch: {key}")
    for key, value in (("native_duration_s", (total - 1000) * .002), ("source_duration_s", 2.),
        ("return", sum(t["reward"] for t in record["traces"])),
        ("com_gain_m", previous["climber_com_world_m"][2] - episode["initial"]["climber_com_world_m"][2]),
        ("pelvis_gain_m", previous["pelvis_world_m"][2] - episode["initial"]["pelvis_world_m"][2])):
        require(math.isclose(episode[key], value, rel_tol=0., abs_tol=1e-8), f"Episode metric mismatch: {key}")
    require(episode["goal_reached"] is record["traces"][-1]["goal_reached"]
            and episode["physical_failure"] is any(t["physical_failure"] for t in record["traces"])
            and episode["large_fall"] is any(t["large_fall"] for t in record["traces"]), "Episode outcome mismatch")
    require(episode["native_terminal"] is True and episode["terminated"] is record["traces"][-1]["terminated"]
            and episode["truncated"] is record["traces"][-1]["truncated"]
            and episode["termination_reason"] == record["traces"][-1]["termination_reason"], "Episode terminal mismatch")
    if episode["goal_reached"]:
        ready = record["quality"]["actions"]["completion_readiness"]
        require(len(record["traces"]) == 3 and all(t["transfer_success"] for t in record["traces"])
                and ready["ready"] is True and ready["reference_matches_final"] is True
                and ready["duration_s"] >= .5 - 1e-8 and episode["termination_reason"] == "GOAL", "Unverified three-transfer native goal")
    signature = policy.recipe_signature(record["traces"], manifest["benchmark"]["recipe_definitions"])
    preferred = signature["chosen_recipe"] in case["preferred_routes"] if case["robust"] and case["preferred_routes"] and signature["chosen_recipe"] else None
    require(record["recipe_signature"] == signature and record["preferred_recipe"] is preferred, "Ground-truth preference/signature mismatch")
    return {"raw_hashes": raw_hashes, "nonidentity_actor_inputs": changed, "novel_triplets": novel}


def verify_policy_run(run, manifest, policy, demos):
    ledger = read_json(run / "execution.json")
    payload_check(ledger)
    require(ledger["manifest_sha256"] == value_sha(manifest) and ledger["wall_reserved_s"] == 0,
            "Policy ledger identity/reservation mismatch")
    require(type(ledger["peak_rss_bytes"]) is int and 0 <= ledger["peak_rss_bytes"] <= 8 * 1024**3
            and all(type(ledger[k]) in (int, float) and math.isfinite(ledger[k]) and ledger[k] >= 0 for k in
                    ("wall_spent_s", "wall_reserved_s", "observed_wall_s_before_seal")), "Invalid policy resource accounting")
    jobs = policy.job_matrix(manifest["benchmark"])
    require(manifest["jobs"] == [list(j) for j in jobs] and len(jobs) == 100 and manifest["seeds"] == list(policy.SEEDS), "Changed policy grid")
    keys = {policy.old.episode_key(j): j for j in jobs}
    require(set(ledger["dispatched"]) == set(keys)
            and {p.name for p in (run / "episodes").iterdir()} == {f"{k}.json" for k in keys}, "Missing/extra policy receipts")
    records, novelty, parameters = [], [], {}
    manifest_sha = value_sha(manifest)
    for key, entry in ledger["dispatched"].items():
        require(entry["state"] == "recorded" and entry["job"] == list(keys[key]), "Unconfirmed/foreign policy receipt")
        path = run / "episodes" / f"{key}.json"
        strict = read_json(path)
        arm, index, seed = keys[key]
        checkpoint = manifest["checkpoints"].get(arm.split("_", 1)[0], {})
        identity = {"manifest_sha256": manifest_sha, "arm": arm, "case_index": index,
            "case_id": manifest["benchmark"]["case_ids"][index], "seed": seed, "action_seed": seed + 100003 * index,
            "checkpoint_sha256": checkpoint.get("sha256"), "checkpoint_decisions": checkpoint.get("decisions")}
        record = policy.resume_episode(path, identity, entry["file_sha256"])
        require(strict == record and record["complete"] is True, "Incomplete policy episode")
        novelty.append(validate_policy_record(record, manifest, policy, demos))
        arm = record["identity"]["arm"]
        if arm != "quality_only":
            model = arm.split("_", 1)[0]
            hashes = record["checkpoint_parameter_hashes"]
            require(all(re.fullmatch(r"[0-9a-f]{64}", hashes[k]) for k in ("actor_sha256", "critic_sha256", "policy_sha256")), "Invalid parameter hashes")
            parameters.setdefault(model, hashes)
            require(parameters[model] == hashes, "Parameter hashes changed across frozen inference")
            if model == "bc":
                require(all(hashes[k] == manifest["checkpoints"][model][k] for k in ("actor_sha256", "critic_sha256")), "BC parameter provenance mismatch")
        records.append(record)
    require(parameters["bc"]["actor_sha256"] != parameters["ppo"]["actor_sha256"], "BC/PPO actors incorrectly identical")
    original = read_json(run / "report.json")
    rebuilt = policy.summarize(manifest, records, ledger["errors"])
    require(set(original) == set(rebuilt) | {"manifest_sha256", "episode_files_sha256", "resources"}
            and all(original[k] == v for k, v in rebuilt.items())
            and original["manifest_sha256"] == value_sha(manifest)
            and original["resources"] == {k: v for k, v in ledger.items() if k != "payload_sha256"}
            and original["episode_files_sha256"] == {k: e["file_sha256"] for k, e in ledger["dispatched"].items()},
            "Original report does not reproduce from receipts")
    return records, novelty, ledger, original, rebuilt


def research_summary(manifest, records, novelty, rebuilt):
    import numpy as np
    arms = {}
    for cell in rebuilt["per_case_policies"]:
        arm = arms.setdefault(cell["arm"], {"episodes": 0, "goals": 0, "preferred_count": 0, "labeled_denominator": 0})
        for target, source in (("episodes", "n"), ("goals", "goals"), ("preferred_count", "preferred_recipe_count"),
                               ("labeled_denominator", "preferred_recipe_labeled_denominator")):
            arm[target] += cell[source]
    lookup = {(r["identity"]["arm"], r["identity"]["case_index"], r["identity"]["seed"]): r for r in records}
    for name, arm in arms.items():
        values = [r["episode"]["return"] for r in records if r["identity"]["arm"] == name]
        arm["mean_return"] = sum(values) / len(values) if values else None
    pairs = []
    for model in ("bc", "ppo"):
        for index in range(len(manifest["benchmark"]["cases"])):
            for seed in manifest["seeds"]:
                true = lookup[(model + "_true", index, seed)]
                for variant in ("profile_only_nominal", "capability_bundle_nominal"):
                    other = lookup[(model + "_" + variant, index, seed)]
                    matched = len(true["policy_decisions"]) == len(other["policy_decisions"])
                    l1 = []
                    for a, b in zip(true["policy_decisions"], other["policy_decisions"]):
                        matched &= a["raw_observation"] == b["raw_observation"] and a["mask"] == b["mask"]
                        l1.append(float(np.abs(np.asarray(a["masked_probabilities"]) - b["masked_probabilities"]).sum()))
                    physical = len(true["traces"]) == len(other["traces"]) and all(
                        a[k] == b[k] for a, b in zip(true["traces"], other["traces"]) for k in
                        ("action_index", "before", "after", "native_intervals", "post_execution", "info"))
                    pairs.append({"model": model, "case_id": true["identity"]["case_id"], "seed": seed, "variant": variant,
                        "raw_inputs_and_masks_exact": bool(matched), "physical_records_exact": physical,
                        "quality_exact": true["quality"] == other["quality"], "probability_l1_by_decision": l1,
                        "deltas": {k: float(other["episode"][k]) - float(true["episode"][k]) for k in
                                   ("goal_reached", "return", "com_gain_m", "pelvis_gain_m", "native_duration_s")}})
    robust = [r for r in manifest["benchmark"]["cases"] if r["robust"]]
    fixed = {k: {"goals": sum(c["reference_summary"][k]["goal"] for c in robust), "cases": len(robust)} for k in "AB"}
    identity_cases = [case["case_id"] for i, case in enumerate(manifest["benchmark"]["cases"])
        if all(not r["identity"]["arm"].endswith("profile_only_nominal")
               or all(d["raw_observation"] == d["actor_observation"] for d in r["policy_decisions"])
               for r in records if r["identity"]["case_index"] == i)]
    return {"arms": arms, "case_validation": [{k: c[k] for k in
            ("case_id", "robust", "validation_status", "preferred_routes")} for c in manifest["benchmark"]["cases"]],
        "profile_only_identity_cases": identity_cases,
        "learned_true_episodes": sum(r["identity"]["arm"].endswith("_true") for r in records),
        "learned_ablated_episodes": sum(r["identity"]["arm"] != "quality_only" and not r["identity"]["arm"].endswith("_true") for r in records),
        "quality_only_episodes": sum(r["identity"]["arm"] == "quality_only" for r in records),
        "per_case": [{k: v for k, v in c.items() if k not in
            ("quality_by_seed", "failure_phase_snapshots", "source_failures")} for c in rebuilt["per_case_policies"]],
        "paired_comparisons": pairs, "paired_episode_count": len(pairs),
        "paired_all_outcome_deltas_zero": all(all(v == 0 for v in p["deltas"].values()) for p in pairs),
        "paired_all_saved_inputs_and_physics_exact": all(p["raw_inputs_and_masks_exact"] and p["physical_records_exact"] and p["quality_exact"] for p in pairs),
        "quality_rule_matches_true_recipes": all(c["quality_only_matches"] is True for c in rebuilt["paired_comparisons"]),
        "fixed_A_B_robust_controls": fixed, "scientific_tiers": manifest["scientific_tiers"],
        "incremental_profile_benefit": rebuilt["incremental_profile_benefit"],
        "novelty": {"training_rows": 42, "raw_decisions": sum(len(n["raw_hashes"]) for n in novelty),
                    "unique_raw_inputs": len({h for n in novelty for h in n["raw_hashes"]}), "training_overlap_count": 0,
                    "comparison": "All fourteen original fields, int8 binary / float32 other, exact equality"},
        "native_source_intervals": sum(r["quality"]["source"]["native_intervals"] for r in records),
        "native_action_intervals": sum(r["quality"]["actions"]["native_intervals"] for r in records),
        "nonidentity_actor_inputs_by_arm": {arm: sum(n["nonidentity_actor_inputs"] for r, n in zip(records, novelty)
                                                   if r["identity"]["arm"] == arm) for arm in arms}}


def audit(study, policy_run, producer_commit, *, root=ROOT):
    started = time.monotonic()
    root = checked_path(root)
    study, policy_run = (checked_path(p, root / "outputs") for p in (study, policy_run))
    require(study.parent == policy_run.parent == root / "outputs" and study != policy_run, "Require separate direct active output children")
    commit = resolve_producer(root, producer_commit)
    manifest, reference = read_json(policy_run / "manifest.json"), read_json(study / "manifest.json")
    for document, output in ((manifest, policy_run), (reference, study)):
        require(document["active_source_root"] == str(root) and document["output_root"] == str(output), "Active/output root drift")
    require(manifest["artifact_root"] == reference["artifact_root"] and Path(manifest["artifact_root"]) != root,
            "Artifact root drift")
    base = checked_path(manifest["artifact_root"])
    before = {str(p): tree_snapshot(p) for p in (study, policy_run)}
    if reference.get("restart"):
        prior = checked_path(Path(reference["restart"]["manifest_path"]).parent, root / "outputs")
        before[str(prior)] = tree_snapshot(prior)
    baseline = {str(p.relative_to(base)): file_sha(p) for d in sorted((base / "outputs").glob("profile-learning-*"))
                for p in sorted(d.rglob("*")) if p.is_file()}
    require(len(baseline) == 312 and value_sha(baseline) == SNAPSHOT_SHA256, "Historical 312-file snapshot changed")
    files = dict(manifest["files_sha256"])
    require(len(files) == 523 and all(str(root / name) in files for name in HISTORICAL_FILES)
            and all(files.get(k) == v for k, v in reference["files_sha256"].items()), "Study/policy frozen inventory disagreement")
    actual, historical = verify_frozen_files(files, root, commit)
    producer_path = root / HISTORICAL_FILES[0]
    helper_hashes = verify_helper_sources(producer_path.read_bytes(), git_blob(root, commit, HISTORICAL_FILES[0]))

    from scripts import evaluate_adaptive_policies as policy
    from scripts import validate_adaptive_strategies as validation
    common = policy.old
    require(policy.ROOT == validation.ACTIVE_ROOT == root and Path(policy.__file__).resolve() == producer_path
            and common.__file__ == str(root / "scripts/evaluate_generalization.py"), "Imported helper root drift")
    for name in HELPERS:
        function = getattr(policy, name)
        require(function.__globals__ is vars(policy) and Path(inspect.getsourcefile(function)).resolve() == producer_path,
                f"Foreign helper binding: {name}")
        saved = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        require(hashlib.sha256(ast.dump(saved, include_attributes=False).encode()).hexdigest() == helper_hashes[name],
                f"Loaded helper source mismatch: {name}")
    require(policy.ARMS == tuple(f"{p}_{v}" for p in ("bc", "ppo") for v in
            ("true", "profile_only_nominal", "capability_bundle_nominal")) + ("quality_only",)
            and policy.SEEDS == (9401, 9402, 9403, 9404)
            and all(getattr(policy, k) is getattr(common, k) for k in ("file_sha", "value_sha", "read_json", "checked_path")), "Helper global binding drift")
    require(common.runtime_guard(root, base) == manifest["runtime"] == reference["runtime"], "Frozen runtime mismatch")
    require(manifest["eval_only"] is True and manifest["training_authorized"] is False
            and manifest["prediction_deterministic"] is False and manifest["timestep_s"] == .002
            and manifest["source_settling_s"] == 2. and manifest["max_requests"] == 12
            and manifest["config"] == {"workers": 4, "max_wall_s": 10800, "max_rss_gib": 8, "episode_timeout_s": 1800},
            "Policy contract changed")
    for name in manifest["absent_paths"]:
        require(not checked_path(name).exists(), f"Forbidden historical marker: {name}")
    bound = {}
    core = common.freeze_core(root, base, bound)
    checkpoints, absent = common.freeze_artifacts(base, root, bound, core)
    require(core == manifest["package_core35"] == reference["package_core35"]
            and manifest["checkpoints"] == {k: checkpoints[k] for k in ("bc", "ppo")}
            and all(files.get(k) == v for k, v in bound.items()) and set(absent) <= set(manifest["absent_paths"]),
            "Checkpoint/dataset/core provenance drift")
    nominal = validation.verified_study_records(study, reference, "discover")
    selected = read_json(study / "selection.json")
    validated = validation.verified_study_records(study, reference, "validate")
    benchmark = read_json(study / "benchmark.json")
    require(len(nominal) == 48 and len(validated) == 40 and selected == validation.select_nominees(reference, nominal)
            and benchmark == validation.freeze_benchmark(reference, selected, validated), "Reference ground truth changed")
    verify_reference_files(study, nominal + validated)
    require(manifest["benchmark_path"] == str(study / "benchmark.json") and manifest["benchmark"] == benchmark
            and manifest["benchmark_sha256"] == file_sha(study / "benchmark.json")
            and manifest["config_sha256"] == benchmark["config_sha256"]
            and manifest["scientific_tiers"] == policy.scientific_tiers(benchmark)
            and benchmark["policy_queries_before_freeze"] == selected["policy_queries"] == 0, "Benchmark freeze-before-policy binding mismatch")
    policy.validate_benchmark(benchmark)
    records, novelty, ledger, original, rebuilt = verify_policy_run(policy_run, manifest, policy, policy.load_demos(base))
    require(ledger["errors"] in ([], [PUBLICATION_ERROR]), "Non-publication operational errors cannot be recovered")
    if ledger["errors"]:
        require(original["complete"] is False and ledger["wall_spent_s"] >= 10800
                and 0 < ledger["observed_wall_s_before_seal"] < ledger["wall_spent_s"], "Invalid fail-closed publication accounting")
    require(not common._MODELS, "Offline audit unexpectedly loaded a model")
    regression_path = root / "outputs/adaptive-strategy-full-regression.json"
    regression_sha = file_sha(regression_path)
    regression = read_json(regression_path)
    require(regression["baseline_artifacts"]["before"] == regression["baseline_artifacts"]["after"] == baseline,
            "Reported regression historical inventory mismatch")
    research = research_summary(manifest, records, novelty, rebuilt)
    source_files = {str(root / name): file_sha(root / name) for name in
                    ("scripts/audit_adaptive_results.py", "tests/test_adaptive_results_audit.py")}
    require(verify_frozen_files(files, root, commit)[0] == actual, "Active/frozen inputs changed during audit")
    require({name: tree_snapshot(name) for name in before} == before, "Original evidence tree changed during audit")
    after_baseline = {str(p.relative_to(base)): file_sha(p) for d in sorted((base / "outputs").glob("profile-learning-*"))
                      for p in sorted(d.rglob("*")) if p.is_file()}
    require(after_baseline == baseline, "Historical artifacts changed during audit")
    require(file_sha(regression_path) == regression_sha
            and all(file_sha(name) == digest for name, digest in source_files.items()), "Audit/regression source changed during verification")
    return {"kind": "OFFLINE_ADAPTIVE_RESULTS_AUDIT", "schema": 1, "audit_verified": True,
        "episode_evidence_complete": len(records) == len(manifest["jobs"]) and all(r["complete"] for r in records),
        "original_run_complete": original["complete"],
        "runtime_certification": "UNCONFIRMED_FINAL_PUBLICATION" if ledger["errors"] else "ORIGINAL_CERTIFICATION_REPORTED_NOT_REMEASURED",
        "new_native_steps": 0, "new_native_episodes": 0, "new_model_samples": 0, "new_models_loaded": 0,
        "new_optimizer_updates": 0, "training_authorized": False, "original_artifacts_overwritten": False,
        "producer_commit": commit, "historical_producer_git_bound": historical, "helper_ast_sha256": helper_hashes,
        "audit_source_files_sha256": source_files, "frozen_input_count": len(files), "frozen_files_sha256": files,
        "actual_input_files_sha256": actual, "policy_episode_count": len(records), "reference_receipt_count": len(nominal + validated),
        "reference_classifications": dict(Counter(validation.reference_summary(r, manifest=reference)["classification"]
                                                  for r in nominal + validated)),
        "checkpoints": manifest["checkpoints"], "research": research, "limitations": LIMITATIONS,
        "original_report_reproduced": True, "operational_warnings": ledger["errors"],
        "freeze_before_policy_evidence": {"benchmark_sha256": manifest["benchmark_sha256"],
            "policy_manifest_value_sha256": value_sha(manifest), "policy_queries_before_freeze": 0,
            "scope": "All receipt identities bind the frozen benchmark via the plan; not independent wall-clock timestamp certification."},
        "origin_run_report_sha256": file_sha(policy_run / "report.json"),
        "evidence_trees": {name: {"files_sha256": inventory, "file_count": len(inventory), "before_sha256": value_sha(inventory),
                           "after_sha256": value_sha(inventory), "unchanged": True} for name, inventory in before.items()},
        "historical_snapshot": {"file_count": len(baseline), "before_sha256": value_sha(baseline),
            "after_sha256": value_sha(after_baseline), "files_sha256": baseline, "unchanged": True},
        "resources": {"policy_observed_wall_s_before_seal": ledger["observed_wall_s_before_seal"],
            "policy_charged_wall_s": ledger["wall_spent_s"], "policy_actual_total_wall_s": None,
            "policy_peak_sampled_rss_bytes": ledger["peak_rss_bytes"],
            "policy_timing_scope": "Pre-seal observed wall includes invocation preflight and persistence, excludes unconfirmed final publication; charged wall is conservative, not measured elapsed.",
            "reference": {k: read_json(study / "execution.json")[k] for k in
                          ("wall_spent_s", "prior_wall_spent_s", "peak_rss_bytes")},
            "audit_observed_wall_s_before_publication": time.monotonic() - started},
        "reported_regression_artifact": {"path": str(regression_path), "sha256": regression_sha,
            "tests_run": regression["unittest"]["tests_run"], "successful": regression["successful"],
            "skipped": regression["unittest"]["skipped"], "rerun_by_this_audit": False}}


def markdown(report):
    research = report["research"]
    lines = ["# Offline Adaptive Results Audit", "", f"Episode evidence complete: **{report['episode_evidence_complete']}**.",
        f"Original run complete: **{report['original_run_complete']}**.",
        f"Runtime certification: **{report['runtime_certification']}**.",
        "This independent audit does not retroactively seal or resume the original program.", "", "## Evidence", "",
        f"Verified {report['frozen_input_count']} frozen inputs, {report['policy_episode_count']} policy episodes, "
        f"{report['reference_receipt_count']} reference receipts, and the unchanged {report['historical_snapshot']['file_count']}-file historical snapshot.",
        f"Producer: `{report['producer_commit']}`.", f"Original report SHA256: `{report['origin_run_report_sha256']}`.",
        "New native steps, model samples, model loads and optimizer updates: **0**.", "", "## Outcomes", "",
        "| Arm | Goals / Episodes | Preferred / Labeled |", "| --- | ---: | ---: |"]
    for name, arm in research["arms"].items():
        lines.append(f"| {name} | {arm['goals']}/{arm['episodes']} | {arm['preferred_count']}/{arm['labeled_denominator']} |")
    lines += ["", "| Case | Validation | Reliable Preferred Recipes |", "| --- | --- | --- |"]
    for case in research["case_validation"]:
        lines.append(f"| {case['case_id']} | {case['validation_status']} | {','.join(case['preferred_routes']) or 'None'} |")
    lines += ["", f"Scientific tier: `{research['scientific_tiers'].get('tier')}`; robust profile crossovers: "
        f"{research['scientific_tiers']['robust_profile_crossover_count']}.",
        f"Profile-only identity cases: {', '.join(research['profile_only_identity_cases']) or 'None'}.",
        f"Recorded source/action intervals: {research['native_source_intervals']}/{research['native_action_intervals']}.",
        f"Paired comparisons: {research['paired_episode_count']}; all outcome deltas zero: "
              f"{research['paired_all_outcome_deltas_zero']}; saved inputs/physics exact: {research['paired_all_saved_inputs_and_physics_exact']}.",
        f"Quality-only matches true recipes: {research['quality_rule_matches_true_recipes']}.",
        f"Robust fixed A/B controls: `{json.dumps(research['fixed_A_B_robust_controls'], sort_keys=True)}`.",
        research["incremental_profile_benefit"], "", "## Timing", "",
        f"Observed policy pre-seal wall: {report['resources']['policy_observed_wall_s_before_seal']:.6f} seconds.",
        f"Conservative policy wall charged: {report['resources']['policy_charged_wall_s']:.6f} seconds; **not measured total elapsed**.",
        "Actual final-publication elapsed time remains unconfirmed. No timing gap was filled or budget refunded.",
        f"Historical regression artifact reports {report['reported_regression_artifact']['tests_run']} tests; "
        f"successful={report['reported_regression_artifact']['successful']}. It was **not rerun** by this audit.",
        "", "## Limitations", ""]
    lines += [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--policy-run", type=Path, required=True)
    parser.add_argument("--producer-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        study, run, output = [checked_path(p if p.is_absolute() else ROOT / p, ROOT / "outputs")
                              for p in (args.study, args.policy_run, args.output)]
        require(output.parent == ROOT / "outputs" and output not in (study, run)
                and not output.exists(), "Audit output must be a NEW exclusive direct outputs child")
        report = audit(study, run, args.producer_commit)
        text = markdown(report)
        output.mkdir(exist_ok=False)
        for name, payload in (("report.json", json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"),
                              ("report.md", text)):
            with (output / name).open("x", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        for directory in (output, output.parent):
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        require(read_json(output / "report.json") == report, "Audit publication readback mismatch")
        print(json.dumps({"output": str(output), "episode_evidence_complete": report["episode_evidence_complete"],
                          "original_run_complete": report["original_run_complete"],
                          "runtime_certification": report["runtime_certification"], "new_native_steps": 0}, sort_keys=True))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, ImportError, subprocess.CalledProcessError) as failure:
        print(f"Offline adaptive audit refused: {type(failure).__name__}: {failure}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
