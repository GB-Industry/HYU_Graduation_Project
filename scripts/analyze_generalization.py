#!/usr/bin/env python3
"""Read-only post-hoc analysis of the frozen 144-episode held-out evaluation.

Run with the historical CPU Python and PYTHONPATH=<active>/src:<active>, -B.
No environment, native solve, action sampling, training, or model selection is
performed. Only the eight declared targets are used. Matched inputs are synthetic
representations at fixed observed load/stamina, not physical counterfactuals.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np

from scripts import probe_profile_policy as probe

MODELS = ("bc", "ppo", "scratch")
KINEMATICS = {
    "root_generalized_linear_speed_m_s": "m/s",
    "root_generalized_angular_speed_rad_s": "rad/s",
    "hinge_velocity_rad_s": "rad/s",
    "fd_acceleration_rad_s2": "rad/s^2",
    "fd_jerk_rad_s3": "rad/s^3",
}
LIMITS = [
    "Capability/hold-quality transfer at fixed morphology and geometry, not unseen geometry generalization.",
    "Observed across-case resets can differ physically; only within-base interventions hold non-capability fields fixed.",
    "Matched inputs freeze observed loads, stamina, qpos/qvel, warmstart, reference, control, progress, contacts and action_mask. Rates do not evolve fatigue.",
    "Load-admissible synthetic inputs are not certified native trajectories or feasibility witnesses; overloads are excluded, never repaired into healthy observations.",
    "L1, entropy and argmax changes establish input sensitivity, not automatically useful or correct adaptation.",
    "Both stock routes succeed on all six witness-supported cases: either simple fixed A/B route would succeed there. Adaptation benefit is unidentifiable here; no unique correct held-out route or necessary conditioning claim.",
    "H5/H6 have neither stock goal witness. Their failures do not establish global infeasibility or necessary conditioned generalization.",
    "Successful transfer outside exact training inputs does not fully disprove memorization, route templates, or other shortcuts. Exact-demo novelty is not a distance or distributional generalization guarantee.",
    "H7/H8 qualities are individually within training ranges but outside the joint training convex hull: their sum is 1.1, below the training minimum 1.3. Historical IDs containing interpolation are retained, not endorsed as joint interpolation.",
    "Quality is recorded native telemetry, not naturalness or metabolic energy. Work is native torque times midpoint generalized hinge velocity times dt.",
    "Four action-RNG samples per policy/case share deterministic reset physics; counts are descriptive, not independent physical trials. No future outcome enters an actor input.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def restore_observation(raw, space=None):
    """JSON has no dtype: restore and verify the producer's original schema."""
    require(isinstance(raw, dict) and set(raw) == set(probe.SHAPES), "Expected exactly fourteen actor fields")
    result = {}
    for key, shape in probe.SHAPES.items():
        value = np.asarray(raw[key])
        require(value.shape == shape and value.dtype.kind in "biuf" and np.isfinite(value).all(),
                f"Invalid actor field: {key}")
        if key in probe.BINARY_KEYS:
            require(np.isin(value, (0, 1)).all(), f"Nonbinary actor field: {key}")
        result[key] = value.astype(np.int8 if key in probe.BINARY_KEYS else np.float32)
        require(result[key].tolist() == raw[key], f"Not an original-dtype actor snapshot: {key}")
    require(result["observation_valid"][0] == 1 and result["action_mask"].any(), "Invalid decision observation")
    if space is not None:
        restored, _ = probe.restore_observation(raw, space)
        require(probe.observation_sha(restored) == probe.observation_sha(result), "Policy schema/dtype mismatch")
    return result


def target_mapping(case):
    """Adapt declared profile/task dictionaries to the old pure helper's keys.

    Profile/task names are metadata, not a finite training-name lookup. Import
    active declarations only; neither constructor creates native state.
    """
    from boulder_v1.schema import ClimberProfile
    from boulder_v1.rl_fixture import TaskConfig

    profile = ClimberProfile(**case["profile"])
    task = TaskConfig(**case["task"])
    names = ("torso_length", "shoulder_width", "hip_width", "upper_arm_length",
             "forearm_length", "thigh_length", "shin_length", "mass_scale",
             "rom_scale", "strength_scale", "power_scale")
    baseline = ClimberProfile("baseline")
    require(all(getattr(profile, k) == getattr(baseline, k) for k in names), "Fixed morphology required")
    return {"profile": [*[getattr(profile, k) for k in names], profile.grip_capacity / 1000.,
                        profile.grip_fatigue_rate / .1, profile.grip_recovery_rate / .1],
            "left_quality": task.left_quality, "right_quality": task.right_quality}


def readout(probabilities, mask):
    p = np.asarray(probabilities, dtype=np.float64)
    require(p.shape == (37,) and np.isfinite(p).all() and (p >= 0).all()
            and (p[~mask] == 0).all() and np.isclose(p.sum(), 1., atol=1e-6, rtol=0),
            "Invalid masked distribution")
    positive = p[p > 0]
    action = int(p.argmax())
    return {"probabilities": p.tolist(), "p_own_LH": float(p[probe.LEFT_UPPER]),
            "p_own_RH": float(p[probe.RIGHT_UPPER]), "confidence_max_probability": float(p.max()),
            "entropy_nats": float(-np.sum(positive * np.log(positive))),
            "argmax": action, "argmax_label": probe.ACTION_LABELS[action]}


def response_summary(readouts):
    p = [np.asarray(r["probabilities"]) for r in readouts]
    return {"observations": len(p), "max_pairwise_l1": max(
        (float(np.abs(a - b).sum()) for i, a in enumerate(p) for b in p[i + 1:]), default=0.),
        "entropy_range_nats": float(np.ptp([r["entropy_nats"] for r in readouts])) if p else None,
        "distinct_argmax_actions": sorted({r["argmax"] for r in readouts})}


def analyze_sources(sources, targets, models, probabilities):
    """Exactly one actual + seven matched readouts/model/base when admissible."""
    require(len(sources) == len(targets) == 8 and tuple(models) == MODELS, "Expected 8 bases/targets and 3 frozen models")
    observed, matched, reads, excluded = [], [], 0, 0
    for index, original in enumerate(sources):
        before = probe.observation_sha(original)
        probe.validate_scope_observation(original, targets[index])
        require(original["progress"][2] == 0 and original["progress"][3] == 1, "Not an initial source")
        mask = original["action_mask"].astype(bool)
        require(mask[probe.LEFT_UPPER] and mask[probe.RIGHT_UPPER], "Own-upper actions must remain structural")
        actual = {name: readout(probabilities(model, original, mask), mask) for name, model in models.items()}
        require(probe.observation_sha(original) == before, "Readout mutated actual observation")
        reads += len(models)
        observed.append({"base_index": index, "observation_sha256": before, "policies": actual})
        rows = []
        for target_index, target in enumerate(targets):
            changed, evidence = probe.counterfactual(original, target)
            require(probe.observation_sha(original) == before, "Intervention mutated source")
            row = {"target_index": target_index, **evidence, "unique_correct_route": None,
                   "input_kind": "actual_source" if target_index == index else "synthetic_fixed_state"}
            if changed is None:
                require(target_index != index, "Actual source is load-inadmissible")
                excluded += 1
                rows.append(row)
                continue
            if target_index == index:
                # Preserve the actual float32 snapshot, not a self round-trip.
                changed, policies = original, actual
            else:
                digest = probe.observation_sha(changed)
                policies = {name: readout(probabilities(model, changed, mask), mask) for name, model in models.items()}
                require(probe.observation_sha(changed) == digest, "Readout mutated matched observation")
                reads += len(models)
            deltas = {}
            for name, result in policies.items():
                source = actual[name]
                deltas[name] = {"l1_from_actual": float(np.abs(np.asarray(result["probabilities"])
                    - source["probabilities"]).sum()), "entropy_delta_nats": result["entropy_nats"] - source["entropy_nats"],
                    "argmax_changed": result["argmax"] != source["argmax"]}
            row.update(observation_sha256=probe.observation_sha(changed), policies=policies, response_from_actual=deltas)
            rows.append(row)
        require(probe.observation_sha(original) == before, "Probe mutated source observation")
        matched.append({"base_index": index, "base_observation_sha256": before,
            "frozen_fields_sha256": probe.observation_sha({k: original[k] for k in probe.FROZEN_KEYS}),
            "interventions": rows, "policies": {name: response_summary(
                [r["policies"][name] for r in rows if r["admissible"]]) for name in models}})
    return {"observed_sources": observed, "matched_bases": matched, "neural_probability_reads": reads,
            "planned_maximum_reads": 192, "excluded_cells": excluded, "admissible_cells": 64 - excluded,
            "observed_across_cases_not_matched": {name: response_summary([r["policies"][name] for r in observed])
                                                   for name in models},
            "matched_summary": {name: {"max_within_base_pairwise_l1": max(r["policies"][name]["max_pairwise_l1"] for r in matched),
                "argmax_changes_from_actual": sum(r["response_from_actual"][name]["argmax_changed"]
                    for base in matched for r in base["interventions"] if r["admissible"])} for name in models}}


def novelty_analysis(sources, targets, training, records):
    """Exact all-field byte equality, not just the fourteen-element profile."""
    train_hashes = {probe.observation_sha(o) for o in training}
    profiles = np.unique(np.asarray([o["profile"][11:14] for o in training]), axis=0)
    qualities = np.unique(np.asarray([[o["holds"][probe.HOLD_IDS.index(h), 7]
        for h in ("left_hand", "right_hand")] for o in training]), axis=0).astype(float)
    require(qualities.shape == (3, 2), "Expected original three quality vertices")
    vertices = np.vstack((qualities.T, np.ones(3)))
    cases = []
    for index, (source, target) in enumerate(zip(sources, targets)):
        q = np.array([target["left_quality"], target["right_quality"]], dtype=np.float32).astype(float)
        weights = np.linalg.solve(vertices, np.r_[q, 1.])
        cases.append({"case_index": index, "exact_demo_match": probe.observation_sha(source) in train_hashes,
            "capability_triplet_novel_float32": not np.any(np.all(profiles == np.asarray(target["profile"][11:14], dtype=np.float32), axis=1)),
            "joint_quality_pair_novel_float32": not np.any(np.all(qualities == q, axis=1)),
            "qualities_individually_within_training_ranges": bool(((q >= qualities.min(axis=0)) & (q <= qualities.max(axis=0))).all()),
            "inside_joint_training_quality_convex_hull": bool((weights >= -1e-7).all()),
            "quality_sum": float(q.sum()), "minimum_training_quality_sum": float(qualities.sum(axis=1).min()),
            "quality_barycentric_weights": weights.tolist()})
    decisions = {}
    for name in ("bc", "ppo"):
        hashes = [probe.observation_sha(restore_observation(t["observation"])) for r in records
                  if r["identity"]["policy"] == name for t in r["traces"]]
        decisions[name] = {"recorded_decisions": len(hashes), "unique_original_inputs": len(set(hashes)),
                           "exact_demo_matching_decisions": sum(h in train_hashes for h in hashes),
                           "unique_exact_demo_matches": len(set(hashes) & train_hashes)}
    return {"comparison": "All fourteen schema-2 fields, including original dtypes and unchanged mask; byte-exact, no tolerances",
            "training_rows": len(training), "training_unique_inputs": len(train_hashes),
            "training_quality_vertices": qualities.tolist(), "cases": cases, "recorded_heldout_decisions": decisions,
            "scope": "Against 42 BC demos, not a claim that every historical PPO observation was retained or compared"}


def route_evidence(cases, records):
    result = []
    for index, case in enumerate(cases):
        selected = [r for r in records if r["identity"]["case_index"] == index]
        valid = [r["identity"]["policy"] for r in selected if r["identity"]["policy"] in ("route_A", "route_B")
                 and r["complete"] and r["source_valid"] and r["episode"]["evidence_valid"]
                 and r["episode"]["goal_reached"] and not r["episode"]["physical_failure"]
                 and r["episode"]["contact_invalid_decisions"] == 0]
        result.append({"case_id": case["id"], "valid_stock_routes": sorted(valid), "unique_correct_route": None,
            "route_label_basis": "both stock routes attain goal, no unique oracle" if len(valid) == 2 else
                "neither stock goal; global feasibility unknown" if not valid else "one observed stock witness, not a unique global oracle",
            "goals": {name: {"goals": sum(r["episode"]["goal_reached"] for r in selected if r["identity"]["policy"] == name),
                             "episodes": sum(r["identity"]["policy"] == name for r in selected)}
                      for name in (*MODELS, "random")}})
    return result


def pool_moments(rows, unit):
    available = [r for r in rows if r["samples"]]
    if not available:
        return {"unit": unit, "interval_samples": 0, "scalar_samples": 0, "sum": None,
                "mean": None, "rms": None, "min": None, "max_abs": None}
    components = np.asarray(available[0]["rms"]).size
    require(all(np.asarray(r["rms"]).size == components for r in available), "Metric component count changed")
    intervals = sum(r["samples"] for r in available)
    total = sum(float(np.asarray(r["sum"]).sum()) for r in available)
    squares = sum(float(np.square(r["rms"]).sum()) * r["samples"] for r in available)
    return {"unit": unit, "interval_samples": intervals, "components_per_interval": components,
            "scalar_samples": intervals * components, "sum": total, "mean": total / (intervals * components),
            "rms": math.sqrt(squares / (intervals * components)),
            "min": min(float(np.asarray(r["min"]).min()) for r in available),
            "max_abs": max(float(np.asarray(r["max_abs"]).max()) for r in available)}


def quality_analysis(records):
    result = []
    for case_index in (None, *range(8)):
        for name in (*MODELS, "random", "route_A", "route_B"):
            selected = [r for r in records if r["identity"]["policy"] == name
                        and (case_index is None or r["identity"]["case_index"] == case_index)]
            if not selected:
                continue
            for phase in ("source", "actions"):
                buckets = [(r["source_quality"] if phase == "source" else r["quality"])[phase] for r in selected]
                result.append({"case_index": case_index, "policy": name, "phase": phase, "episodes": len(selected),
                    "native_intervals": sum(b["native_intervals"] for b in buckets),
                    "duration_s": sum(b["duration_s"] for b in buckets),
                    "kinematics": {k: pool_moments([b["metrics"][k] for b in buckets], unit) for k, unit in KINEMATICS.items()},
                    "hand_margin_N": {epoch: {hand: pool_moments([b["hands"][epoch][hand]["margin_N"] for b in buckets], "N")
                        for hand in ("LEFT_HAND", "RIGHT_HAND")} for epoch in ("applied", "endpoint")},
                    "work": {k: {"total_J": sum(float(np.asarray(b["metrics"][k]["sum"]).sum()) for b in buckets
                                                        if b["metrics"][k]["samples"]),
                                  "interval_samples": sum(b["metrics"][k]["samples"] for b in buckets),
                                  "joint_count": len(selected[0]["quality"]["actuator_joints"])}
                             for k in ("work_positive_J", "work_negative_J", "work_absolute_J")}})
    return {"groups": result, "denominators": "Kinematic RMS is pooled over measured interval x component samples, not a mean of episode RMS. Root norms have one component; hinges use the recorded actuator joint order. Work totals sum joints and intervals. Hand margin samples are attached/measured hand-intervals, separately by hand and force epoch. Source/actions are disjoint; use only final cumulative actions once per episode, never sum cumulative trace summaries. Failed-goal episodes are retained; unequal durations are explicit, not efficiency rankings."}


def output_path(value, baseline):
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    require(path == path.resolve() and not any(p.is_symlink() for p in (path, *path.parents)), "Noncanonical/symlink output")
    require(path.parent == ROOT / "outputs" and path.parent.is_dir() and not path.is_relative_to(baseline)
            and not path.name.startswith(("profile-learning", "stage6")) and not path.exists(), "Output must be NEW/exclusive in active outputs")
    return path


def directory_snapshot(directory):
    paths = sorted(directory.rglob("*"))
    require(not directory.is_symlink() and not any(p.is_symlink() for p in paths), "Symlink evidence forbidden")
    return {str(p): probe.file_sha(p) for p in paths if p.is_file()}


def markdown(report):
    analysis = report["source_analysis"]
    goals = "; ".join(f"{name}: {sum(r['goals'][name]['goals'] for r in report['routes'])}/"
                      f"{sum(r['goals'][name]['episodes'] for r in report['routes'])}" for name in (*MODELS, "random"))
    lines = ["# Offline Generalization Analysis", "", f"Validated episodes: 144. Neural probability reads: {analysis['neural_probability_reads']}/192; "
             f"excluded matched cells: {analysis['excluded_cells']}. Native steps, sampled actions and updates: 0.", "",
             f"Recorded policy goals over all eight cases: {goals}.", "",
             "## Actual Source Observations", "", "Each entry is P(own LH upper) / P(own RH upper) on the original source snapshot, not a route correctness score.", "",
             "| Case | Stock Goals | BC | PPO | Scratch |", "| --- | --- | --- | --- | --- |"]
    for case, source in zip(report["routes"], analysis["observed_sources"]):
        values = [f"{source['policies'][n]['p_own_LH']:.6f} / {source['policies'][n]['p_own_RH']:.6f}" for n in MODELS]
        lines.append("| " + " | ".join([case["case_id"], ", ".join(case["valid_stock_routes"]) or "neither; unknown feasibility", *values]) + " |")
    lines += ["", "## Capability Sensitivity", "", "Observed across cases is not matched-state evidence. Within-base synthetic controls freeze every non-capability field. "
              "No unique correct route labels are assigned; confidence c is only max action probability, not statistical confidence or physical feasibility.", "",
              "| Model | Observed Across-Case Max L1 | Matched Within-Base Max L1 | Matched Argmax Changes From Actual |", "| --- | --- | --- | --- |"]
    for name in MODELS:
        lines.append(f"| {name} | {analysis['observed_across_cases_not_matched'][name]['max_pairwise_l1']:.9g} | "
                     f"{analysis['matched_summary'][name]['max_within_base_pairwise_l1']:.9g} | "
                     f"{analysis['matched_summary'][name]['argmax_changes_from_actual']} |")
    for name in MODELS:
        lines += ["", f"### {name.upper()} Matched Matrix", "", "Rows: physical source base H1..H8. Columns: declared target H1..H8. "
                  "Cells: P(LH)/P(RH); c=max probability. Diagonal reuses the ACTUAL source, all off-diagonals are synthetic. Entropy and signed deltas: report.json.", "",
                  "| Base / Target | " + " | ".join(f"H{i + 1}" for i in range(8)) + " |",
                  "| --- | " + " | ".join(["---"] * 8) + " |"]
        for base in analysis["matched_bases"]:
            cells = []
            for cell in base["interventions"]:
                if not cell["admissible"]:
                    cells.append("EXCLUDED: overload")
                else:
                    p = cell["policies"][name]
                    cells.append(f"{p['p_own_LH']:.4f}/{p['p_own_RH']:.4f}; c={p['confidence_max_probability']:.4f}")
            lines.append(f"| H{base['base_index'] + 1} | " + " | ".join(cells) + " |")
    novelty = report["novelty"]
    lines += ["", "## Exact-Demo Novelty", "", f"Training observations: {novelty['training_rows']} rows; all fourteen original fields and dtypes compared.", "",
              "| Case | Exact Demo Match | Novel Capability Triple | Novel Joint Quality | In Joint Quality Hull |", "| --- | --- | --- | --- | --- |"]
    for c in novelty["cases"]:
        lines.append(f"| H{c['case_index'] + 1} | {c['exact_demo_match']} | {c['capability_triplet_novel_float32']} | "
                     f"{c['joint_quality_pair_novel_float32']} | {c['inside_joint_training_quality_convex_hull']} |")
    for name, c in novelty["recorded_heldout_decisions"].items():
        lines.append(f"\n{name}: {c['exact_demo_matching_decisions']}/{c['recorded_decisions']} recorded held-out decision inputs exactly match a BC demo; "
                     f"{c['unique_original_inputs']} unique original inputs.")
    lines += ["", "## Recorded Quality", "", report["quality"]["denominators"], "",
              "Below: all eight cases pooled per arm, including non-goals. RMS/max columns retain units; work is summed J, not per-episode energy or metabolic cost. Full root angular, hinge acceleration/jerk, per-case and per-hand/epoch counts: report.json.", "",
              "| Arm | Phase | Episodes | Intervals | Seconds | Root Speed RMS/Max m/s | Hinge Speed RMS/Max rad/s | Applied Min Margin N (LH/RH Samples) | Abs Work J |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for group in report["quality"]["groups"]:
        if group["case_index"] is not None:
            continue
        root = group["kinematics"]["root_generalized_linear_speed_m_s"]
        hinge = group["kinematics"]["hinge_velocity_rad_s"]
        hands = group["hand_margin_N"]["applied"]
        margins = [h["min"] for h in hands.values() if h["min"] is not None]
        lines.append(f"| {group['policy']} | {group['phase']} | {group['episodes']} | {group['native_intervals']} | {group['duration_s']:.3f} | "
                     f"{root['rms']:.6g}/{root['max_abs']:.6g} | {hinge['rms']:.6g}/{hinge['max_abs']:.6g} | "
                     f"{min(margins):.6g} ({hands['LEFT_HAND']['scalar_samples']}/{hands['RIGHT_HAND']['scalar_samples']}) | "
                     f"{group['work']['work_absolute_J']['total_J']:.6g} |")
    lines += ["", "| Arm | Phase | Root Angular RMS/Max rad/s | Hinge Acceleration RMS/Max rad/s^2 | Hinge Jerk RMS/Max rad/s^3 | Jerk Scalar Samples |",
              "| --- | --- | --- | --- | --- | --- |"]
    for group in report["quality"]["groups"]:
        if group["case_index"] is not None:
            continue
        metrics = [group["kinematics"][k] for k in ("root_generalized_angular_speed_rad_s", "fd_acceleration_rad_s2", "fd_jerk_rad_s3")]
        lines.append("| " + " | ".join([group["policy"], group["phase"],
            *[f"{m['rms']:.6g}/{m['max_abs']:.6g}" for m in metrics], str(metrics[-1]["scalar_samples"])]) + " |")
    lines += ["", "## Interpretation Limits", "", *[f"- {line}" for line in LIMITS], "", "## Integrity", "",
              f"Historical profile-learning snapshot: {report['historical_artifact_files']} files, unchanged. "
              "Evaluation tree, baseline/core provenance, checkpoint policy/optimizer tensors, counters and readout RNG states verified unchanged. "
              "manifest.json records hashes, actual source snapshots/dtypes, checkpoint paths and read-only runtime. No fixed cases or selection changed."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path("outputs/heldout-generalization"))
    parser.add_argument("--output", type=Path, default=Path("outputs/generalization-analysis"))
    parser.add_argument("--artifact-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        from scripts import evaluate_generalization as runner
        from scripts.audit_policy_integrity import artifact_snapshot

        require(args.artifact_root.is_absolute(), "--artifact-root must be absolute")
        baseline = runner.checked_path(args.artifact_root)
        output = output_path(args.output, baseline)
        evaluation = runner.checked_path(args.evaluation if args.evaluation.is_absolute() else ROOT / args.evaluation, ROOT / "outputs")
        require(not output.is_relative_to(evaluation), "Output cannot be inside evaluation evidence")
        historical_before = artifact_snapshot(baseline)
        evaluation_before = directory_snapshot(evaluation)
        manifest = runner.read_json(evaluation / "manifest.json")
        require(manifest["active_source_root"] == str(ROOT) and manifest["artifact_root"] == str(baseline)
                and manifest["output_root"] == str(evaluation) and manifest["kind"] == "FROZEN_HELDOUT_GENERALIZATION"
                and manifest["requested_episodes"] == 144, "Not the declared fixed held-out evaluation")
        runner.validate_config(manifest["config"])
        runner.validate_freeze(manifest, header=True)
        frozen = dict(manifest["files_sha256"])
        core = runner.freeze_core(ROOT, baseline, frozen)
        checkpoints, absent = runner.freeze_artifacts(baseline, ROOT, frozen, core)
        require(core == manifest["package_core35"] and checkpoints == manifest["checkpoints"]
                and absent == manifest["absent_paths"], "Evaluation checkpoint/provenance drift")
        for relative in ("scripts/analyze_generalization.py", "tests/test_generalization_analysis.py"):
            frozen[str(ROOT / relative)] = probe.file_sha(ROOT / relative)
        report = runner.read_json(evaluation / "report.json")
        require(report["complete"] is True and report["errors"] == [] and report["record_count"] == report["valid_episodes"] == 144
                and report["manifest_sha256"] == runner.value_sha(manifest)
                and all(report["manifest_gates"].get(k) is True for k in ("all_144_records", "all_evidence_valid", "no_runtime_errors",
                    "publication_verified", "source_hashes_stable", "wall_within_limit")), "Incomplete/unbound evaluation report")
        jobs = runner.job_matrix(manifest["config"])
        expected = {runner.episode_key(job) + ".json" for job in jobs}
        require(set(report["episode_files_sha256"]) == expected
                and {p.name for p in (evaluation / "episodes").iterdir()} == expected, "Expected exactly 144 bound episodes")
        records = [runner.resume_episode(evaluation / "episodes" / (runner.episode_key(job) + ".json"),
                   runner.episode_identity(manifest, job), report["episode_files_sha256"][runner.episode_key(job) + ".json"]) for job in jobs]
        require(all(r and r["complete"] for r in records), "Incomplete episode matrix")
        routes = route_evidence(manifest["config"]["cases"], records)
        for route, candidate in zip(routes, report["candidates"]):
            require(route["case_id"] == candidate["id"] and route["valid_stock_routes"] == sorted(candidate["valid_witness_routes"]), "Route summary drift")
        for cell in report["per_case_policies"]:
            counts = next(r for r in routes if r["case_id"] == cell["case_id"])["goals"][cell["policy"]]
            require((cell["goals"], cell["n"]) == (counts["goals"], counts["episodes"]), "Goal summary drift")
        models = {name: runner.EvaluationPolicy(name, manifest["checkpoints"][name]) for name in MODELS}
        space = models["bc"].model.observation_space
        require(all(m.model.observation_space == space for m in models.values()), "Checkpoint spaces differ")
        sources, source_paths = [], []
        for index in range(8):
            selected = [r for r in records if r["identity"]["case_index"] == index]
            witness = next(r for r in selected if r["identity"]["policy"] == "route_A")
            require(all(r["initial_observation"] == witness["initial_observation"] for r in selected), "Case arms do not share actual source")
            sources.append(restore_observation(witness["initial_observation"], space))
            source_paths.append(str(evaluation / "episodes" / f"route_A-case{index:02d}-seed9301.json"))
        targets = [target_mapping(c) for c in manifest["config"]["cases"]]
        bc_manifest = runner.read_json(baseline / "outputs/profile-learning-bc/manifest.json")
        dataset = Path(bc_manifest["frozen"]["dataset"]["path"])
        require(str(dataset) in frozen, "Demo dataset absent from validated provenance")
        training, _, _ = probe.load_samples(dataset.parent, None, space, probe.scope_declarations())
        require(len(training) == 42, "Expected 42 original BC demonstration rows")
        novelty = novelty_analysis(sources, targets, [r["observation"] for r in training], records)
        quality = quality_analysis(records)
        import torch
        from scripts.train_profile_bc import policy_hashes

        def model_state(actor):
            model = actor.model
            optimizer = model.policy.optimizer.state_dict()
            tensors = {f"{index}.{key}": value.detach().cpu().numpy()
                       for index, state in optimizer["state"].items() for key, value in state.items()}
            return {**policy_hashes(model), "optimizer_tensors_sha256": probe.observation_sha(tensors),
                    "optimizer_groups": optimizer["param_groups"], "timesteps": model.num_timesteps, "updates": model._n_updates}

        states = {name: model_state(actor) for name, actor in models.items()}
        torch_rng, numpy_rng, python_rng = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        source_analysis = analyze_sources(sources, targets, models, lambda actor, obs, mask: actor.probabilities(obs, mask))
        require(torch.equal(torch_rng, torch.get_rng_state()) and random.getstate() == python_rng
                and all(np.array_equal(a, b) for a, b in zip(numpy_rng, np.random.get_state())), "Probability reads consumed RNG")
        require(states == {name: model_state(actor) for name, actor in models.items()}, "Readouts changed policy/optimizer/counters")
        parity = {}
        for name in MODELS:
            differences = [np.abs(np.asarray(source_analysis["observed_sources"][r["identity"]["case_index"]]["policies"][name]["probabilities"])
                          - r["traces"][0]["policy_diagnostics"]["masked_probabilities"])
                           for r in records if r["identity"]["policy"] == name]
            parity[name] = {"recorded_source_decisions": len(differences),
                            "max_absolute_probability_error": float(np.max(differences)),
                            "max_l1_error": max(float(d.sum()) for d in differences)}
            require(parity[name]["max_absolute_probability_error"] <= 5e-7, "Archived source probability parity failed")
        runner.validate_freeze(manifest, header=True)
        probe.check_freeze(frozen)
        require(evaluation_before == directory_snapshot(evaluation), "Evaluation files changed during analysis")
        require(historical_before == artifact_snapshot(baseline), "Historical artifacts changed during analysis")
        analysis_manifest = {"kind": "OFFLINE_POSTHOC_HELDOUT_GENERALIZATION_ANALYSIS", "schema": 1,
            "evaluation": str(evaluation), "artifact_root": str(baseline), "runtime": manifest["runtime"],
            "files_sha256": frozen, "evaluation_files_sha256": evaluation_before, "historical_profile_learning_sha256": historical_before,
            "checkpoints": manifest["checkpoints"], "loaded_model_states_before_and_after": states,
            "cases": manifest["config"]["cases"], "counterfactual_target_mappings": targets,
            "hold_ids": list(probe.HOLD_IDS), "action_labels": list(probe.ACTION_LABELS),
            "source_observations": [{"case_index": i, "path": path, "observation_sha256": probe.observation_sha(obs),
                "fields": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in obs.items()},
                "original_observation": {k: v.tolist() for k, v in obs.items()}}
                for i, (path, obs) in enumerate(zip(source_paths, sources))]}
        result = {"complete": True, "eval_only": True, "native_steps": 0, "stochastic_actions_sampled": 0, "ppo_updates": 0,
            "model_selection_changed": False, "fixed_cases_changed": False, "unique_correct_heldout_route_claimed": False,
            "adaptation_benefit_identifiable": False, "memorization_fully_disproved": False,
            "frozen_inputs_stable": True, "policy_optimizer_counters_unchanged": True, "readout_rng_unchanged": True,
            "historical_artifact_files": len(historical_before), "routes": routes, "source_analysis": source_analysis,
            "archived_source_probability_parity": parity, "novelty": novelty, "quality": quality,
            "limits": LIMITS, "manifest_sha256": runner.value_sha(analysis_manifest)}
        text = markdown(result)
        result["wall_s"] = time.monotonic() - started
        output.mkdir(exist_ok=False)
        for name, value in (("manifest.json", analysis_manifest), ("report.json", result), ("finalreport.md", text)):
            runner.atomic_write(output / name, value, exclusive=True, text=name.endswith(".md"))
        print(json.dumps({"output": str(output), "episodes": 144, "wall_s": time.monotonic() - started,
            "historical_files_unchanged": len(historical_before), "neural_probability_reads": source_analysis["neural_probability_reads"],
            "excluded_cells": source_analysis["excluded_cells"], "matched_summary": source_analysis["matched_summary"],
            "recorded_decision_novelty": novelty["recorded_heldout_decisions"], "native_steps": 0, "ppo_updates": 0}, sort_keys=True))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as error:
        print(f"Generalization analysis refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
