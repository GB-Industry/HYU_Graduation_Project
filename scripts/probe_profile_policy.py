#!/usr/bin/env python3
"""Offline Scope A actor probes; never construct environments or update a learner.

Use --dataset with a manifest.json and one NPZ containing obs__KEY, masks,
actions, case_index, trajectory_index and step_index. Alternatively,
--initial-observations selects trained-case00..08-seed7001.json from the old
evaluation. Checkpoints are trusted SB3 MaskablePPO archives, loaded without env.
All checkpoints see exactly the same actor Dict and unchanged structural mask.
Synthetic matched interventions are not certified native counterfactuals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import metadata
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path
import sys

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {
    "action_mask": (37,), "contacts": (4, 10), "control": (25,),
    "control_reference": (32,), "feet": (2, 5), "hands": (2, 6),
    "holds": (9, 12), "motor_limits": (25,), "observation_valid": (1,),
    "profile": (14,), "progress": (4,), "qpos": (32,), "qvel": (31,),
    "warmstart": (31,),
}
BINARY_KEYS = {"action_mask", "contacts", "observation_valid"}
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
# Static fixture order: static stance, single_hand, hand_family, foot, rl_fixture.
# No fixture factory may be called to discover this order.
HOLD_IDS = ("left_foot", "left_hand", "right_foot", "right_hand", "reach_target",
            "left_reach_target", "unreachable_target", "foot_target", "right_foot_target")
QUALITY_SIDES = {"left_hand": "left", "left_reach_target": "left",
                 "right_hand": "right", "reach_target": "right"}
ACTION_LABELS = tuple(f"{limb}:{hold}" for limb in LIMBS for hold in HOLD_IDS) + ("WAIT",)
LEFT_UPPER = ACTION_LABELS.index("LEFT_HAND:left_reach_target")
RIGHT_UPPER = ACTION_LABELS.index("RIGHT_HAND:reach_target")
FROZEN_KEYS = tuple(k for k in SHAPES if k not in ("profile", "holds", "hands"))


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def observation_sha(observation):
    result = hashlib.sha256()
    for key in sorted(observation):
        array = np.ascontiguousarray(observation[key])
        result.update(str((key, array.shape, array.dtype.str)).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def scope_declarations():
    """Import existing declarations lazily; no native factory/reset is invoked."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from boulder_v1.pretraining import scope_cases

    result = []
    for case in scope_cases("A"):
        p = case.profile
        result.append({"name": case.name, "profile_name": p.name, "task_name": case.task_name,
            "profile": [p.torso_length, p.shoulder_width, p.hip_width, p.upper_arm_length,
                        p.forearm_length, p.thigh_length, p.shin_length, p.mass_scale,
                        p.rom_scale, p.strength_scale, p.power_scale, p.grip_capacity / 1000.,
                        p.grip_fatigue_rate / .1, p.grip_recovery_rate / .1],
            "left_quality": case.task.left_quality, "right_quality": case.task.right_quality})
    return result


def validate_hold_metadata(value):
    """Validate full maps and partial trace labels, without using them as features."""
    witnesses = 0
    if isinstance(value, dict):
        if "hold_ids" in value:
            if tuple(value["hold_ids"]) != HOLD_IDS:
                raise ValueError("Stored hold_ids disagree with the frozen nine-hold order")
            witnesses += 1
        labels = value.get("action_labels")
        if isinstance(labels, dict) and len(labels) == 37:
            labels = [labels[str(i)] if str(i) in labels else labels[i] for i in range(37)]
        if isinstance(labels, list) and len(labels) == 37:
            if tuple(labels) != ACTION_LABELS:
                raise ValueError("Stored action_labels disagree with the canonical action columns")
            witnesses += 1
        pairs = []
        if isinstance(labels, list) and "actions" in value:
            if len(value["actions"]) != len(labels):
                raise ValueError("Malformed trajectory action label columns")
            pairs.extend(zip(value["actions"], labels))
        if "action_index" in value and "action_label" in value:
            pairs.append((value["action_index"], value["action_label"]))
        if "allowed_action_indices" in value and "allowed_action_labels" in value:
            if len(value["allowed_action_indices"]) != len(value["allowed_action_labels"]):
                raise ValueError("Malformed allowed-action label columns")
            pairs.extend(zip(value["allowed_action_indices"], value["allowed_action_labels"]))
        for index, label in pairs:
            if type(index) is not int or not 0 <= index < 37 or ACTION_LABELS[index] != label:
                raise ValueError("Stored action index/label disagrees with canonical action columns")
            witnesses += 1
        witnesses += sum(validate_hold_metadata(child) for child in value.values())
    elif isinstance(value, list):
        witnesses += sum(validate_hold_metadata(child) for child in value)
    return witnesses


def restore_observation(raw, space):
    if set(raw) != set(SHAPES) or set(space.spaces) != set(SHAPES):
        raise ValueError("Only the original fourteen schema-2 actor fields are allowed")
    observation = {}
    for key, shape in SHAPES.items():
        array = np.asarray(raw[key])
        expected_dtype = np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
        if (array.shape != shape or space.spaces[key].shape != shape
                or np.dtype(space.spaces[key].dtype) != expected_dtype
                or array.dtype.kind not in "biuf" or not np.isfinite(array).all()):
            raise ValueError(f"Invalid shape/dtype/nonfinite actor field: {key}")
        if key in BINARY_KEYS and not np.isin(array, (0, 1)).all():
            raise ValueError(f"Nonbinary actor field: {key}")
        observation[key] = array.astype(expected_dtype, copy=True)
    if not space.contains(observation):
        raise ValueError("Observation is outside the original policy space")
    mask = observation["action_mask"].astype(bool)
    if observation["observation_valid"][0] != 1 or not mask.any():
        raise ValueError("Invalid observation or all-zero decision mask")
    return observation, mask


def validate_scope_observation(observation, case):
    if not np.array_equal(observation["profile"], np.asarray(case["profile"], dtype=np.float32)):
        raise ValueError("Observation profile is outside its named Scope A cell (including morphology)")
    grasp = observation["holds"][:, 9]
    expected_grasp = np.array([h in (*QUALITY_SIDES, "unreachable_target") for h in HOLD_IDS])
    if not np.array_equal(grasp, expected_grasp):
        raise ValueError("Hold GRASP columns disagree with the canonical hold metadata")
    for hold, side in QUALITY_SIDES.items():
        if observation["holds"][HOLD_IDS.index(hold), 7] != np.float32(case[f"{side}_quality"]):
            raise ValueError("Observed hand-column quality disagrees with the named task")
    contacts = observation["contacts"][:2]
    if (not (contacts.sum(axis=1) == 1).all() or contacts[:, -1].any()
            or not (observation["hands"][:, 4:6] == 1).all()):
        raise ValueError("Probes require two actually attached, valid hands")
    for row in contacts:
        if not expected_grasp[int(row.argmax())]:
            raise ValueError("Hand contact is not a GRASP hold")


def load_samples(dataset, initial_observations, space, cases):
    samples, files, source_metadata = [], [], []
    if dataset is not None:
        directory = Path(dataset)
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path)
        report_path = directory / "report.json"
        dataset_report = read_json(report_path)
        archives = sorted(directory.glob("*.npz"))
        if len(archives) != 1:
            raise ValueError("Dataset must contain exactly one observation NPZ")
        if (dataset_report.get("complete") is not True or dataset_report.get("data_valid") is not True
                or dataset_report.get("errors") != []
                or dataset_report.get("manifest_sha256") != file_sha(manifest_path)
                or dataset_report.get("dataset_sha256") != file_sha(archives[0])):
            raise ValueError("Dataset report is incomplete or its manifest/NPZ hashes disagree")
        witnesses = validate_hold_metadata(manifest)
        for relative, expected in dataset_report.get("episode_hashes", {}).items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory.resolve()) or file_sha(path) != expected:
                raise ValueError("Dataset episode hash/path mismatch")
            episode = read_json(path)
            if episode.get("data_valid") is not True:
                raise ValueError("Invalid demonstration episode")
            witnesses += validate_hold_metadata(episode)
            files.append(path)
        if not witnesses:
            raise ValueError("Dataset manifest/episode metadata must include hold_ids or action labels")
        files.extend([manifest_path, report_path, archives[0]])
        source_metadata.append(manifest)
        with np.load(archives[0], allow_pickle=False) as data:
            required = {f"obs__{key}" for key in SHAPES} | {
                "masks", "actions", "case_index", "trajectory_index", "step_index"}
            if set(data.files) != required:
                raise ValueError("Dataset is missing actor fields or row metadata")
            n = len(data["actions"])
            if not n:
                raise ValueError("Empty demonstration dataset")
            for key in ("actions", "case_index", "trajectory_index", "step_index"):
                array = data[key]
                if array.shape != (n,) or array.dtype.kind not in "iu" or (array < 0).any():
                    raise ValueError(f"Invalid integer dataset column: {key}")
            if data["masks"].shape != (n, 37) or data["masks"].dtype != np.bool_:
                raise ValueError("Invalid dataset masks")
            if any(data[f"obs__{key}"].shape != (n, *shape)
                   or data[f"obs__{key}"].dtype != np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
                   for key, shape in SHAPES.items()):
                raise ValueError("Misaligned observation arrays or changed original dtypes")
            for row in range(n):
                index, action = int(data["case_index"][row]), int(data["actions"][row])
                if not 0 <= index < len(cases):
                    raise ValueError("case_index is outside Scope A")
                observation, mask = restore_observation({k: data[f"obs__{k}"][row] for k in SHAPES}, space)
                if not np.array_equal(mask, data["masks"][row]) or not 0 <= action < 37 or not mask[action]:
                    raise ValueError("Dataset mask/action disagrees with its pre-action observation")
                samples.append({"observation": observation, "mask": mask, "row": row,
                    "case_index": index, "trajectory_index": int(data["trajectory_index"][row]),
                    "step_index": int(data["step_index"][row]), "demonstrated_action": action})
            for trajectory in np.unique(data["trajectory_index"]):
                rows = np.flatnonzero(data["trajectory_index"] == trajectory)
                if (len(np.unique(data["case_index"][rows])) != 1
                        or not np.array_equal(data["step_index"][rows], np.arange(len(rows)))):
                    raise ValueError("Trajectory case/zero-based step ordering differs")
    else:
        directory = Path(initial_observations)
        for index, case in enumerate(cases):
            path = directory / f"trained-case{index:02d}-seed7001.json"
            record = read_json(path)
            identity = record["identity"]
            if (record.get("complete") is not True or identity.get("case_index") != index
                    or identity.get("scope_case") != case["name"] or identity.get("policy") != "trained"
                    or identity.get("seed") != 7001
                    or record.get("payload_sha256") != value_sha({k: v for k, v in record.items() if k != "payload_sha256"})
                    or record.get("initial_observation_sha256") != value_sha(record["initial_observation"])):
                raise ValueError(f"Invalid archived initial-observation identity/hash: {path}")
            if not validate_hold_metadata(record.get("traces", [])):
                raise ValueError("Archived traces do not validate the action/hold mapping")
            observation, mask = restore_observation(record["initial_observation"], space)
            samples.append({"observation": observation, "mask": mask, "row": index,
                "case_index": index, "trajectory_index": index, "step_index": 0})
            files.append(path)
        inputs_path = directory.parent / "run_inputs.json"
        if inputs_path.is_file():
            files.append(inputs_path)
            source_metadata.append(read_json(inputs_path))
    for sample in samples:
        validate_scope_observation(sample["observation"], cases[sample["case_index"]])
    return samples, files, source_metadata


def counterfactual(observation, case):
    """Re-express observed loads at fixed stamina, not simulated fatigue/forces."""
    target_profile = np.asarray(case["profile"], dtype=np.float32)
    if not np.array_equal(observation["profile"][:11], target_profile[:11]):
        raise ValueError("Morphology/ROM/strength interventions are outside Scope A")
    changed = {k: v.copy() for k, v in observation.items()}
    changed["profile"][11:14] = target_profile[11:14]
    for hold, side in QUALITY_SIDES.items():
        index = HOLD_IDS.index(hold)
        if observation["holds"][index, 9] != 1:
            raise ValueError("Quality intervention attempted on a non-GRASP hold")
        changed["holds"][index, 7] = case[f"{side}_quality"]
    old_grip = 1000. * float(observation["profile"][11])
    new_grip = 1000. * float(changed["profile"][11])
    if not old_grip > 0 or not new_grip > 0:
        raise ValueError("Grip capacities must be positive")
    loads = observation["hands"][:, 1].astype(np.float64) * old_grip
    contacts = observation["contacts"][:2]
    if (not (contacts.sum(axis=1) == 1).all() or contacts[:, -1].any()
            or not (observation["hands"][:, 4:6] == 1).all()):
        raise ValueError("Cannot intervene on invalid/detached hand contacts")
    held = contacts.argmax(axis=1)
    capacities = new_grip * observation["hands"][:, 0].astype(np.float64) * changed["holds"][held, 7]
    evidence = {"observed_load_N": loads.tolist(), "new_capacity_N": capacities.tolist(),
                "admissible": bool((capacities > 0).all() and (loads <= capacities).all())}
    if not evidence["admissible"]:
        return None, dict(evidence, exclusion_reason="OBSERVED_LOAD_EXCEEDS_NEW_CAPACITY_OR_ZERO_CAPACITY")
    changed["hands"][:, 1] = loads / new_grip
    changed["hands"][:, 2] = capacities / new_grip
    changed["hands"][:, 3] = loads / capacities
    if any(changed[k].tobytes() != observation[k].tobytes() for k in FROZEN_KEYS):
        raise ValueError("Matched intervention changed frozen dynamics/controller/mask fields")
    if (changed["profile"][:11].tobytes() != observation["profile"][:11].tobytes()
            or changed["hands"][:, [0, 4, 5]].tobytes() != observation["hands"][:, [0, 4, 5]].tobytes()):
        raise ValueError("Matched intervention changed morphology, stamina or validity")
    allowed_holds = observation["holds"].copy()
    allowed_holds[:, 7] = changed["holds"][:, 7]
    if allowed_holds.tobytes() != changed["holds"].tobytes() or not all(np.isfinite(v).all() for v in changed.values()):
        raise ValueError("Invalid matched feature intervention")
    return changed, evidence


def feature_statistics(observation):
    return {key: {"rms": float(np.sqrt(np.mean(value.astype(np.float64) ** 2))),
                  "max_abs": float(np.max(np.abs(value.astype(np.float64))))}
            for key, value in observation.items()}


def policy_readout(model, observation, mask):
    """Same obs_to_tensor/get_distribution API as the pilot, without sampling."""
    import torch

    before = observation_sha(observation)
    mask = np.asarray(mask)
    if (mask.dtype != np.bool_ or mask.shape != (37,) or not mask.any()
            or not np.array_equal(observation["action_mask"], mask)
            or observation["observation_valid"][0] != 1
            or not all(np.isfinite(v).all() for v in observation.values())):
        raise ValueError("Invalid/nonfinite observation or all-zero/mismatched mask")
    policy = model.policy
    policy.set_training_mode(False)
    saturation, handles = {}, []

    def capture(name):
        def hook(module, inputs):
            z = inputs[0].detach().cpu().numpy().astype(np.float64)
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite Tanh preactivation")
            saturation[name] = {"units": int(z.size), "abs_z_gt_3_fraction": float(np.mean(np.abs(z) > 3.)),
                                "max_abs_z": float(np.abs(z).max()), "rms_z": float(np.sqrt(np.mean(z ** 2)))}
        return hook

    for branch, network in (("actor", policy.mlp_extractor.policy_net), ("critic", policy.mlp_extractor.value_net)):
        for name, module in network.named_modules():
            if isinstance(module, torch.nn.Tanh):
                handles.append(module.register_forward_pre_hook(capture(f"{branch}.{name}")))
    try:
        with torch.no_grad():
            tensor, _ = policy.obs_to_tensor(observation)
            distribution = policy.get_distribution(tensor, action_masks=mask)
            probabilities = distribution.distribution.probs.detach().cpu().numpy().reshape(-1).astype(np.float64)
            values = policy.predict_values(tensor).detach().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
    if (probabilities.shape != (37,) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or np.any(probabilities[~mask] != 0)
            or not np.isclose(probabilities.sum(), 1., atol=1e-6, rtol=0)
            or values.size != 1 or not np.isfinite(values).all()):
        raise ValueError("Invalid masked probabilities or critic value")
    if observation_sha(observation) != before:
        raise ValueError("Policy readout mutated the actor observation")
    positive = probabilities[probabilities > 0]
    argmax = int(probabilities.argmax())
    return {"probabilities": probabilities.tolist(), "entropy_nats": float(-np.sum(positive * np.log(positive))),
            "argmax": argmax, "argmax_label": ACTION_LABELS[argmax], "value": float(values.item()),
            "left_minus_right_own_upper_probability": float(probabilities[LEFT_UPPER] - probabilities[RIGHT_UPPER]),
            "both_own_upper_actions_structural": bool(mask[LEFT_UPPER] and mask[RIGHT_UPPER]),
            "tanh_preactivations": saturation}


def checkpoint_comparisons(readouts):
    return [{"a": a, "b": b, "l1": float(np.abs(np.asarray(readouts[a]["probabilities"])
                                                   - readouts[b]["probabilities"]).sum()),
             "argmax_changed": readouts[a]["argmax"] != readouts[b]["argmax"]}
            for a, b in combinations(readouts, 2)]


def variation(rows, checkpoint):
    readouts = [row["policies"][checkpoint] for row in rows if row.get("admissible", True)]
    probabilities = np.asarray([r["probabilities"] for r in readouts])
    return {"admissible_cells": len(readouts),
            "max_single_action_probability_range": float(np.ptp(probabilities, axis=0).max()) if len(readouts) else None,
            "max_pairwise_l1": max((float(np.abs(a - b).sum()) for a, b in combinations(probabilities, 2)), default=0.),
            "distinct_argmax_actions": sorted({r["argmax"] for r in readouts})}


def probe_samples(samples, cases, models, readout=policy_readout):
    groups = {}
    for sample in samples:
        digest = observation_sha(sample["observation"])
        group = groups.setdefault(digest, {"sample": sample, "members": []})
        group["members"].append({k: v for k, v in sample.items() if k not in ("observation", "mask")})
    observed, matched = [], []
    for digest, group in groups.items():
        sample, members = group["sample"], group["members"]
        observation, mask = sample["observation"], sample["mask"]
        before = observation_sha(observation)
        is_source = bool(observation["progress"][3] == 1 and observation["progress"][2] == 0)
        original = {name: readout(model, observation, mask) for name, model in models.items()}
        observed.append({"observation_sha256": digest, "members": members, "multiplicity": len(members),
            "is_initial_source": is_source, "feature_blocks": feature_statistics(observation),
            "policies": original, "checkpoint_comparisons": checkpoint_comparisons(original)})
        rows = []
        for index, case in enumerate(cases):
            changed, evidence = counterfactual(observation, case)
            row = {"case_index": index, "scope_case": case["name"], **evidence,
                   "expected_source_witness_preference": None}
            if changed is not None:
                policies = {name: readout(model, changed, mask) for name, model in models.items()}
                if is_source and case["profile"][11] == .425 and case["task_name"] != "symmetric":
                    left = case["task_name"] == "left_grip_easy"
                    row["expected_source_witness_preference"] = "LH_OWN_UPPER_ROUTE_B" if left else "RH_OWN_UPPER_ROUTE_A"
                    for result in policies.values():
                        margin = result["left_minus_right_own_upper_probability"]
                        result["source_witness_margin_sign_satisfied"] = bool(margin > 0 if left else margin < 0)
                        result["argmax_is_source_witness_first_action"] = result["argmax"] == (LEFT_UPPER if left else RIGHT_UPPER)
                row.update(observation_sha256=observation_sha(changed), feature_blocks=feature_statistics(changed),
                           policies=policies, checkpoint_comparisons=checkpoint_comparisons(policies))
            rows.append(row)
        summaries = {}
        for name in models:
            profile_names = list(dict.fromkeys(c["profile_name"] for c in cases))
            task_names = list(dict.fromkeys(c["task_name"] for c in cases))
            flips = []
            for profile in profile_names:
                pair = {cases[r["case_index"]]["task_name"]: r for r in rows
                        if r["admissible"] and cases[r["case_index"]]["profile_name"] == profile}
                if {"left_grip_easy", "right_grip_easy"} <= set(pair):
                    left = pair["left_grip_easy"]["policies"][name]
                    right = pair["right_grip_easy"]["policies"][name]
                    flips.append({"profile": profile, "argmax_flipped": left["argmax"] != right["argmax"],
                        "source_witness_margin_switch": bool(left["left_minus_right_own_upper_probability"] > 0
                            and right["left_minus_right_own_upper_probability"] < 0)
                            if is_source and pair["left_grip_easy"]["expected_source_witness_preference"] else None})
            summaries[name] = {"all_cells": variation(rows, name), "left_right_task_pairs": flips,
                "tasks_within_profile": {p: variation([r for r in rows if cases[r["case_index"]]["profile_name"] == p], name)
                                         for p in profile_names},
                "profiles_within_task": {t: variation([r for r in rows if cases[r["case_index"]]["task_name"] == t], name)
                                         for t in task_names}}
        matched.append({"base_observation_sha256": digest, "multiplicity": len(members),
            "is_initial_source": is_source, "frozen_fields_sha256": observation_sha({k: observation[k] for k in FROZEN_KEYS}),
            "interventions": rows, "summaries": summaries})
        if observation_sha(observation) != before:
            raise ValueError("Probing mutated an original observation")
    initial = []
    seen = set()
    for row in observed:
        if row["is_initial_source"]:
            for member in row["members"]:
                if member["case_index"] not in seen:
                    initial.append(row)
                    seen.add(member["case_index"])
    source_matched = [row for row in matched if row["is_initial_source"]]
    source_summary = {}
    for name in models:
        interventions = [r for row in source_matched for r in row["interventions"] if r["admissible"]]
        expected = [r["policies"][name] for r in interventions if r["expected_source_witness_preference"]]
        source_summary[name] = {
            "source_observations": len(source_matched), "admissible_interventions": len(interventions),
            "weak_asymmetric_margin_signs_satisfied": sum(r["source_witness_margin_sign_satisfied"] for r in expected),
            "weak_asymmetric_margin_signs_tested": len(expected),
            "maximum_matched_pairwise_l1": max((r["summaries"][name]["all_cells"]["max_pairwise_l1"]
                                                 for r in source_matched), default=0.),
            "actor_first_tanh_saturation_max": max((r["policies"][name]["tanh_preactivations"].get("actor.1", {})
                .get("abs_z_gt_3_fraction", 0.) for r in interventions), default=0.)}
    return {"sample_count": len(samples), "unique_observations": len(groups),
        "duplicate_rows": len(samples) - len(groups), "case_row_counts": dict(Counter(s["case_index"] for s in samples)),
        "weighting": "Each unique byte-identical actor observation/mask probed once; multiplicities/members retained. No IID claim.",
        "observed": observed, "matched_interventions": matched,
        "observed_initial_across_cells": {"case_indices": sorted(seen),
            "interpretation": "Observed resets across cells may differ physically; NOT a matched-state causal comparison.",
            "policies": {name: variation(initial, name) for name in models}},
        "matched_initial_summary": source_summary,
        "matched_interpretation": "Synthetic representation interventions at fixed observed dynamics, reference, warmstart, contacts, control, progress and mask. Rates change at fixed stamina, not evolved fatigue. Capacity admissibility is NOT certified native feasibility.",
        "preference_scope": "Only four weak/asymmetric INITIAL cells have source route-witness sign expectations. Strong/symmetric ties and all postdecision states have no oracle correctness labels.",
        "actor_fields": list(SHAPES), "native_steps": 0, "ppo_decisions": 0, "ppo_updates": 0,
        "stochastic_actions_sampled": 0, "actor_preprocessing_changed": False}


def freeze_files(files, source_metadata):
    sources = [p for p in (ROOT / "src").rglob("*") if p.is_file()
               and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    sources += [ROOT / "scripts" / name for name in (
        "train_ppo_pilot.py", "ppo_pilot_support.py", "evaluate_ppo_pilot.py", "audit_pilot_masks.py",
        "probe_profile_policy.py")]
    sources.append(ROOT / "tests/test_profile_probes.py")
    for document in source_metadata:
        for mapping in (document.get("source_hashes", {}), document.get("frozen", {}).get("source_hashes", {})):
            for name, expected in mapping.items():
                path = (ROOT / name).resolve()
                if not path.is_relative_to(ROOT) or file_sha(path) != expected:
                    raise ValueError(f"Producer/core source hash mismatch: {name}")
                sources.append(path)
    return {str(p.resolve()): file_sha(p) for p in sorted(set(map(Path, [*files, *sources])))}


def check_freeze(frozen):
    for path, expected in frozen.items():
        if file_sha(path) != expected:
            raise ValueError(f"Frozen input/source changed: {path}")


def policy_state_sha(model):
    return observation_sha({name: value.detach().cpu().numpy() for name, value in model.policy.state_dict().items()})


def load_model(path):
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import torch
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if torch.version.cuda is not None:
        raise ValueError("Use the standard CPU-only Torch installation")
    torch.use_deterministic_algorithms(True)
    model = MaskablePPO.load(str(path), env=None, device="cpu")
    if model.action_space.n != 37 or model.policy.net_arch not in ([64, 64], {"pi": [64, 64], "vf": [64, 64]}):
        raise ValueError("Expected original 37-action, 64x64 MultiInputPolicy")
    policy = model.policy
    if (model.get_env() is not None or model.get_vec_normalize_env() is not None
            or not policy.share_features_extractor or policy.features_dim != 402
            or list(policy.features_extractor.parameters()) or list(policy.features_extractor.buffers())
            or any(type(layer) is not torch.nn.Flatten for layer in policy.features_extractor.extractors.values())
            or list(policy.features_extractor.extractors) != list(model.observation_space.spaces)):
        raise ValueError("Expected no environment/normalization and the original shared flatten-only extractor")
    for network in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
        if ([type(layer) for layer in network] != [torch.nn.Linear, torch.nn.Tanh, torch.nn.Linear, torch.nn.Tanh]
                or (network[0].in_features, network[0].out_features, network[2].in_features, network[2].out_features)
                != (402, 64, 64, 64)):
            raise ValueError("Expected original two-layer Tanh actor/critic")
    model.policy.set_training_mode(False)
    if any(not torch.isfinite(p).all().item() for p in model.policy.parameters()):
        raise ValueError("Nonfinite checkpoint parameters")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--initial-observations", type=Path)
    parser.add_argument("--checkpoints", nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing outputs are never overwritten")
    args = parser.parse_args(argv)
    try:
        output = args.output.absolute()
        if output.exists() or output.is_symlink() or not output.parent.is_dir():
            raise ValueError("Output must be a NEW directory with an existing parent")
        checkpoints = {}
        for item in args.checkpoints:
            name, separator, path = item.partition("=")
            if not separator or not name or not path or name in checkpoints:
                raise ValueError("Use distinct nonempty checkpoint names as NAME=PATH")
            checkpoints[name] = Path(path).resolve(strict=True)
        # Capture files before parsing/deserialization; a later hash is not evidence
        # for bytes consumed earlier. New collector metadata is checked separately.
        directory = args.dataset or args.initial_observations
        if args.dataset:
            input_files = [directory / "manifest.json", directory / "report.json", *directory.glob("*.npz"),
                           *(directory / "episodes").glob("*.json")]
        else:
            input_files = [directory / f"trained-case{i:02d}-seed7001.json" for i in range(9)]
            if (directory.parent / "run_inputs.json").is_file():
                input_files.append(directory.parent / "run_inputs.json")
        frozen_before_load = freeze_files([*input_files, *checkpoints.values()], [])
        archive_hashes = {str(p): frozen_before_load[str(p)] for p in checkpoints.values()}
        models = {name: load_model(path) for name, path in checkpoints.items()}
        first = next(iter(models.values()))
        if any(model.observation_space != first.observation_space for model in models.values()):
            raise ValueError("Checkpoints have different actor observation spaces")
        cases = scope_declarations()
        samples, files, source_metadata = load_samples(args.dataset, args.initial_observations, first.observation_space, cases)
        frozen = freeze_files([*files, *checkpoints.values()], source_metadata)
        check_freeze(frozen_before_load)
        if not {str(p.resolve()) for p in files} <= set(frozen_before_load):
            raise ValueError("Input file set changed during loading")
        policy_states = {name: policy_state_sha(model) for name, model in models.items()}
        counters = {name: (model.num_timesteps, getattr(model, "_n_updates", None)) for name, model in models.items()}
        manifest = {"kind": "OFFLINE_SCOPE_A_PROFILE_POLICY_PROBES", "files_sha256": frozen,
            "input_mode": "dataset" if args.dataset else "archived_initial_observations",
            "checkpoints": {name: {"path": str(path), "sha256": archive_hashes[str(path)],
                "loaded_ppo_timesteps": models[name].num_timesteps, "policy_state_sha256": policy_states[name]}
                for name, path in checkpoints.items()},
            "cases": cases, "hold_ids": list(HOLD_IDS), "action_labels": list(ACTION_LABELS),
            "hold_mapping_basis": "Static frozen fixture source order, checked against stored metadata/trace label columns; never inferred from x coordinates.",
            "versions": {name: metadata.version(name) for name in ("numpy", "gymnasium", "torch", "stable-baselines3", "sb3-contrib")},
            "device": "cpu", "torch_threads": 1, "native_steps": 0, "ppo_updates": 0}
        check_freeze(frozen)
        report = probe_samples(samples, cases, models)
        check_freeze(frozen)
        for name, model in models.items():
            if (policy_state_sha(model) != policy_states[name]
                    or (model.num_timesteps, getattr(model, "_n_updates", None)) != counters[name]):
                raise ValueError("Read-only probe changed policy tensors or PPO counters")
        report.update(complete=True, frozen_inputs_stable=True, policy_tensors_and_counters_unchanged=True,
                      manifest_sha256=value_sha(manifest))
        output.mkdir()
        for name, value in (("manifest.json", manifest), ("report.json", report)):
            with (output / name).open("x") as stream:
                json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
        print(json.dumps({"output": str(output), "samples": report["sample_count"],
            "unique_observations": report["unique_observations"], "duplicate_rows": report["duplicate_rows"],
            "checkpoints": list(models), "native_steps": 0, "ppo_updates": 0,
            "observed_initial_across_cells": report["observed_initial_across_cells"],
            "matched_initial_summary": report["matched_initial_summary"]}, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"Profile probes failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
