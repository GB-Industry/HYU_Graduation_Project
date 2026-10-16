"""Fast synthetic discovery/validation guards. No native reset or actor loading."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from scripts import validate_adaptive_strategies as study


def manifest(output="/unused"):
    cases = []
    for family in range(6):
        for side, qualities in (("left", (1., .3)), ("right", (.3, 1.))):
            cases.append({"id": f"p{family}-{side}", "category": "synthetic", "family_id": f"p{family}",
                "side": side, "profile": {"name": f"p{family}", "grip_capacity": 500. + family * 20.,
                    "grip_fatigue_rate": .03, "grip_recovery_rate": .055},
                "task": dict(zip(("left_quality", "right_quality"), qualities))})
    return {"config": {"cases": cases}, "output_root": str(output), "seed": 9301,
        "config_sha256": "a" * 64, "recipe_order": list("ABCD"), "recipe_definitions": {
            "A": [["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"], ["LEFT_HAND", "left_reach_target"]],
            "B": [["LEFT_HAND", "left_reach_target"], ["RIGHT_FOOT", "right_foot_target"], ["RIGHT_HAND", "reach_target"]],
            "C": [["RIGHT_HAND", "reach_target"], ["LEFT_HAND", "left_reach_target"], ["LEFT_FOOT", "foot_target"]],
            "D": [["LEFT_HAND", "left_reach_target"], ["RIGHT_HAND", "reach_target"], ["RIGHT_FOOT", "right_foot_target"]]},
        "novelty": {"nominal_values": [[c["profile"]["grip_capacity"], .03, .055,
            c["task"]["left_quality"], c["task"]["right_quality"]] for c in cases]}}


def seal(value):
    value.pop("payload_sha256", None)
    value["payload_sha256"] = study.value_sha(value)
    return value


def result(job, goal=False, *, margin=20., work=100., ready=True, rejection=False, abort=False,
           source_valid=True, abort_steps=20):
    """Value-only native-shaped evidence, including safe zero-action negatives."""
    from scripts.evaluation_support import EvaluationCase, _METRICS
    from scripts.ppo_pilot_support import evidence_value
    from scripts.probe_profile_policy import ACTION_LABELS, HOLD_IDS, LIMBS, observation_sha
    from scripts.strategy_support import ROUTES
    case = EvaluationCase.from_dict(job["case"])
    dt, source_steps = job["timestep"], round(2. / job["timestep"])
    model_sha = "b" * 64
    contacts = dict(zip(LIMBS, ("left_hand", "right_hand", "left_foot", "right_foot")))

    def state(steps, places, z, healthy=True):
        hands, fatigue = {}, {}
        for limb in LIMBS[:2]:
            active = limb in places
            quality = case.task.left_quality if limb == "LEFT_HAND" else case.task.right_quality
            capacity = case.profile.grip_capacity * quality * .95
            hands[limb] = {"active": active, "valid": active, "measurement_valid": True,
                "region_id": places.get(limb), "load": 20. if active else 0., "capacity": capacity,
                "margin": capacity - 20., "force_world": [0., 0., 20.] if active else [0., 0., 0.], "loaded": active}
            fatigue[limb] = {"attached": active, "region_id": places.get(limb), "stamina": .95,
                "step_count": steps, "time": steps * dt, "interval_start_time": (steps - 1) * dt,
                "dt": dt, "force_epoch": "applied_preintegration_solve" if active else "detached_recovery",
                "base_capacity": capacity / .95, "effective_capacity": capacity, "load": 20. if active else 0.}
        return {"contacts_valid": healthy, "contact_measurement_valid": True,
            "contact_force_epoch": "fresh_endpoint_solve", "native_time_s": steps * dt,
            "pelvis_world_m": [0., 0., z], "climber_com_world_m": [0., 0., z + .1],
            "contacts": deepcopy(places), "hands": hands, "fatigue": fatigue,
            "feet": {limb: {"measurement_valid": True, "supporting": True, "slipping": False,
                "normal_force": 300., "tangential_force": 0., "tangential_speed": 0.,
                "support_regions": [places[limb]]} for limb in LIMBS[2:]}}

    def observation(before):
        raw = {key: np.zeros(shape, dtype=np.int8 if key in study.old.BINARY_KEYS else np.float32)
               for key, shape in study.old.SHAPES.items()}
        p = case.profile
        raw["profile"][:] = [p.torso_length, p.shoulder_width, p.hip_width, p.upper_arm_length,
            p.forearm_length, p.thigh_length, p.shin_length, p.mass_scale, p.rom_scale,
            p.strength_scale, p.power_scale, p.grip_capacity / 1000., p.grip_fatigue_rate / .1, p.grip_recovery_rate / .1]
        raw["observation_valid"][:] = 1
        raw["qpos"][3] = raw["control_reference"][3] = 1.
        for index, hold in enumerate(HOLD_IDS):
            raw["holds"][index, 7] = (case.task.left_quality if hold in ("left_hand", "left_reach_target") else
                case.task.right_quality if hold in ("right_hand", "reach_target") else 1.)
            raw["holds"][index, 9] = int(hold in ("left_hand", "right_hand", "reach_target", "left_reach_target", "unreachable_target"))
            raw["holds"][index, 10] = int(hold in ("left_foot", "right_foot", "foot_target", "right_foot_target"))
        for index, limb in enumerate(LIMBS):
            raw["contacts"][index, HOLD_IDS.index(before["contacts"][limb])] = 1
            if index < 2:
                hand = before["hands"][limb]
                raw["hands"][index] = [.95, hand["load"] / p.grip_capacity, hand["capacity"] / p.grip_capacity,
                                        hand["load"] / hand["capacity"], 1., 1.]
        occupied = set(before["contacts"].values())
        raw["action_mask"][:] = [int(raw["holds"][i % 9, 9 if i // 9 < 2 else 10] and
                                    HOLD_IDS[i % 9] not in occupied) for i in range(36)] + [1]
        return raw

    def metric(n, value=0., vector=False):
        if not n:
            return dict(samples=0, **{k: None for k in ("sum", "mean", "rms", "min", "max", "max_abs")})
        v = [value] * 25 if vector else value
        return {"samples": n, "sum": [value * n] * 25 if vector else value * n,
                "mean": v, "rms": v, "min": v, "max": v, "max_abs": v}

    def bucket(n):
        metrics = {key: metric(n, work / (25 * n) if key.startswith("work_") and n else 0., key.startswith("work_"))
                   for key in _METRICS}
        if n:
            for key in ("work_positive_J", "work_negative_J", "work_absolute_J"):
                value = -work if key == "work_negative_J" else work
                metrics[key]["sum"] = [value] + [0.] * 24
                for name in ("mean", "min", "max", "rms", "max_abs"):
                    metrics[key][name] = [abs(value) / n if name in ("rms", "max_abs") else value / n] + [0.] * 24
        contact = {"native_intervals": n, "sampled_intervals": n, "available": bool(n),
                   "coverage_fraction": 1. if n else None}
        for name in ("required_stance_valid", "raw_both_feet_support", "feet_measurement_valid", "attached_hands_valid"):
            contact.update({name + "_samples": n, name + "_intervals": n, name + "_fraction": 1. if n else None})
        return {"native_intervals": n, "fatigue_updates": n, "duration_s": n * dt, "fatigue_duration_s": n * dt,
            "counts": {"native_intervals": n, "fatigue_updates": n, "control_queries": n, "observed_unavailable_intervals": 0},
            "metrics": metrics, "contacts": {epoch: deepcopy(contact) for epoch in ("applied", "endpoint")},
            "hands": {epoch: {limb: {"margin_N": metric(n, margin)} for limb in LIMBS[:2]}
                      for epoch in ("applied", "endpoint")}, "completion_readiness": None}

    initial_state = state(source_steps, contacts, 1.)
    traces, total, previous = [], source_steps, initial_state
    for index, (limb, target) in enumerate(ROUTES[job["recipe"]][:1] if rejection or abort else ROUTES[job["recipe"]]):
        raw = observation(previous)
        obs, mask = study.old.actor_snapshot(raw, raw["action_mask"])
        native_steps = 0 if rejection else abort_steps if abort else round(.6 / dt)
        total += native_steps
        if abort:
            contacts.pop("RIGHT_HAND")
        elif not rejection:
            contacts[limb] = target
        z = previous["pelvis_world_m"][2] + (.03 if goal else .01) if not (rejection or abort) else previous["pelvis_world_m"][2]
        after = deepcopy(previous) if rejection else state(total, contacts, z, healthy=not abort)
        final_goal = bool(goal and index == 2)
        status = "CONTROL_FAILURE" if abort else "BOUNDED_CANDIDATE_SET_EXHAUSTED" if rejection else "SUCCESS"
        reason = "PHYSICAL_FAILURE" if abort else "GOAL" if final_goal else None
        successful = not (abort or rejection)
        readiness = {"ready": ready and not abort, "duration": .5 if ready and not abort else 0., "time": total * dt}
        info = {"status": status, "goal_reached": final_goal, "physical_failure": abort,
            "transfer_success": successful, "termination_reason": reason, "fatigue_enabled": True,
            "observation_valid": True, "observation_schema_version": 2, "actions_taken": index + 1,
            "fatigue": deepcopy(after["fatigue"]), "readiness": readiness, "native_time_s": total * dt,
            "action_duration_s": native_steps * dt, "native_terminated": final_goal or abort,
            "scope_budget_terminal": False, "reward_terms": {"synthetic": 1.}}
        label = f"{limb}:{target}"
        traces.append({"decision": index + 1, "seed": job["seed"], "scope_case": case.id,
            "action_label": label, "action": label, "action_index": ACTION_LABELS.index(label),
            "before": deepcopy(previous), "after": after, "compiled_model_sha256": model_sha,
            "state_fatigue_reference_checks_passed": True, "observation": obs, "actor_observation": deepcopy(obs),
            "observation_sha256": study.value_sha(obs), "actor_observation_sha256": study.value_sha(obs),
            "raw_observation_bytes_sha256": observation_sha(raw), "mask": mask, "mask_count": 11,
            "allowed_action_indices": [i for i, b in enumerate(mask) if b],
            "allowed_action_labels": [ACTION_LABELS[i] for i, b in enumerate(mask) if b],
            "action_structurally_admitted": True, "native_intervals": native_steps, "actor_steps": native_steps,
            "action_duration_s": native_steps * dt, "episode_physical_time_s": (total - source_steps) * dt,
            "info": info, "status": status, "goal_reached": final_goal, "physical_failure": abort,
            "transfer_success": successful, "terminated": final_goal or abort, "truncated": False,
            "termination_reason": reason, "preexecution_rejection": rejection, "invalid_action": False,
            "contact_invalid": abort, "large_fall": False, "reward": 1., "reward_terms": {"synthetic": 1.}})
        previous = after
    actions = bucket(total - source_steps)
    actions["completion_readiness"] = {"ready": ready and not abort, "duration_s": .5 if ready and not abort else 0.,
        "time_s": total * dt, "reference_matches_final": None if abort or rejection else True}
    episode = {"evidence_valid": True, "initial": initial_state, "final": previous,
        "action_count": len(traces), "action_labels": [r["action_label"] for r in traces], "goal_reached": goal,
        "physical_failure": abort, "terminated": goal or abort, "truncated": False, "native_terminal": goal or abort,
        "termination_reason": traces[-1]["termination_reason"], "source_native_intervals": source_steps,
        "native_intervals": total - source_steps, "fatigue_updates": total, "rejections": int(rejection),
        "invalid_actions": 0, "contact_invalid_decisions": int(abort), "source_duration_s": 2.,
        "native_duration_s": (total - source_steps) * dt, "return": float(len(traces)), "compiled_model_sha256": model_sha}
    source_quality = bucket(source_steps)
    source_applied = source_quality["contacts"]["applied"]
    source_applied.update(sampled_intervals=0, available=False, coverage_fraction=0.)
    for name in ("required_stance_valid", "raw_both_feet_support", "feet_measurement_valid", "attached_hands_valid"):
        source_applied.update({name + "_samples": 0, name + "_intervals": 0, name + "_fraction": None})
    return seal({"schema_version": 2, "producer": "adaptive_strategy_v2", "case": evidence_value(case),
        "seed": job["seed"], "timestep_s": dt, "max_requests": 3, "stop_on_rejection": True,
        "transform": None, "complete": True, "source_valid": source_valid, "native_replayed": False,
        "stop_reason": "native_terminal" if goal or abort else "first_non_success" if rejection else "max_requests",
        "source": {"source_native_steps": source_steps, "seed": job["seed"], "scope_case": case.id,
            "compiled_model_sha256": model_sha, "initial": initial_state},
        "initial_observation": traces[0]["observation"], "initial_observation_sha256": study.value_sha(traces[0]["observation"]),
        "traces": traces, "episode": episode, "quality": {"enabled": True, "available": True,
            "unavailable_reason": None, "timestep_s": dt, "source": source_quality, "actions": actions}})


def envelope(common, job, native):
    return seal({"job": job, "result": native, "manifest_sha256": study.value_sha(common)})


def discovery(common, goals=None, quality=None):
    goals, quality = goals or {}, quality or {}
    records = []
    for job in study.job_specs(common, "discover"):
        cid, recipe = job["case_id"], job["recipe"]
        record = result(job, recipe in goals.get(cid, []), rejection=recipe not in goals.get(cid, []),
                        **quality.get((cid, recipe), {}))
        records.append(envelope(common, job, record))
    return records


def validation(common, selection, overrides=None):
    overrides = overrides or {}
    records = []
    for job in study.job_specs(common, "validate", selection):
        nominee = next(n for n in selection["nominees"] if n["case_id"] == job["case_id"])
        nominal = next(r["result"] for r in selection["nominal_records"]
                       if r["job"]["case_id"] == job["case_id"] and r["job"]["recipe"] == job["recipe"])
        change = overrides.get((job["case_id"], job["recipe"], job["condition"]), {})
        goal = change.get("goal", nominal["episode"]["goal_reached"])
        metric = nominal["quality"]["actions"]["metrics"]["work_absolute_J"]["sum"]
        margin = nominal["quality"]["actions"]["hands"]["applied"]["LEFT_HAND"]["margin_N"]["min"]
        record = result(job, goal, rejection=not goal, margin=margin or 20., work=sum(metric) if metric else 0.)
        record.update({k: v for k, v in change.items() if k != "goal"})
        records.append(envelope(common, job, seal(record)))
    return records


def persist_study(common, selected, validation_records):
    """Publish synthetic authoritative receipts, not unchecked embedded copies."""
    output = Path(common["output_root"])
    (output / "records").mkdir(parents=True, exist_ok=True)
    for name, value in (("manifest.json", common), ("selection.json", selected)):
        path = output / name
        if not path.exists() or study.read_json(path) != value:
            study.atomic_write(path, value)
    ledger = {"manifest_sha256": study.value_sha(common), "max_native_total_s": 14400,
        "wall_spent_s": 1., "wall_reserved_s": 0., "peak_rss_bytes": 1, "errors": [], "phases": {}, "dispatched": {}}
    for phase, records in (("discover", selected["nominal_records"]), ("validate", validation_records)):
        jobs = study.job_specs(common, phase, selected if phase == "validate" else None)
        ledger["phases"][phase] = {"jobs_sha256": study.value_sha(jobs), "jobs": jobs}
        for record in records:
            key = record["job"]["id"]
            path = output / "records" / f"{key}.json"
            if not path.exists() or study.read_json(path) != record:
                study.atomic_write(path, record)
            ledger["dispatched"][key] = {"job": record["job"], "phase": phase, "state": "recorded", "file_sha256": study.file_sha(path)}
    study.atomic_write(output / "execution.json", seal(ledger))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = temporary.name
        guard = patch.object(study.old, "validate_freeze")
        guard.start()
        self.addCleanup(guard.stop)

    def freeze(self, common, selection, records):
        persist_study(common, selection, records)
        return study.freeze_benchmark(common, selection, records)

    def test_exact_job_caps_full_case_bytes_and_neighbor_physics(self):
        common = manifest(self.folder)
        original = deepcopy(common)
        jobs = study.job_specs(common, "discover")
        self.assertEqual(len(jobs), 48)
        self.assertEqual(len({j["id"] for j in jobs}), 48)
        selection = study.select_nominees(common, discovery(common, {
            "p0-left": ["A"], "p0-right": ["B"], "p1-left": ["A"], "p1-right": ["B"]}))
        jobs = study.job_specs(common, "validate", selection)
        self.assertEqual(len(jobs), 40)
        self.assertEqual(len(selection["nominees"]), 4)
        for job in jobs:
            self.assertEqual(set(job["case"]), {"id", "category", "profile", "task", "scope"})
            self.assertIn("family_id", job["declared_case"])
            self.assertEqual(job["case_sha256"], study.value_sha(job["case"]))
            self.assertEqual(job["seed"], 9301 + 100003 * job["case_index"])
            self.assertEqual(job["selection_sha256"], study.value_sha(selection))
            self.assertEqual(job["case"]["task"], job["declared_case"]["task"])
            if "minus" in job["condition"]:
                self.assertEqual(job["case"]["profile"]["grip_capacity"], job["declared_case"]["profile"]["grip_capacity"] * .99)
                self.assertEqual(job["case"]["profile"]["grip_fatigue_rate"], .03 * 1.01)
                self.assertEqual(job["case"]["profile"]["grip_recovery_rate"], .055 * .99)
            self.assertEqual(job["timestep"], .001 if "1ms" in job["condition"] else .002)
        self.assertEqual(common, original)

    def test_crossover_has_priority_but_mirror_is_not_profile_crossover(self):
        common = manifest(self.folder)
        goals = {"p0-left": ["A", "C"], "p0-right": ["B", "D"],
                 "p1-left": ["B"], "p1-right": ["A"]}
        selected = study.select_nominees(common, discovery(common, goals))
        self.assertEqual(selected["rule"], "profile_crossover")
        self.assertEqual(selected["crossover_candidates"][0], ["p0-left", "p1-left"])
        nominees = selected["nominees"]
        self.assertEqual([n["case_id"] for n in nominees], ["p0-left", "p1-left", "p0-right", "p1-right"])
        self.assertEqual(nominees[0]["contrast_routes"], ["A", "B"])
        self.assertEqual(nominees[1]["contrast_routes"], ["B", "A"])
        self.assertEqual(nominees[2]["contrast_routes"], ["B", "A"])
        mirrored = study.select_nominees(common, discovery(common, {"p0-left": ["A"], "p0-right": ["B"]}))
        self.assertEqual(mirrored["rule"], "single_recipe")
        self.assertEqual(mirrored["crossover_candidates"], [])

    def test_unique_goal_uses_first_canonical_failure_not_best_counterfactual(self):
        common = manifest(self.folder)
        selected = study.select_nominees(common, discovery(common, {"p0-left": ["C"], "p0-right": ["D"]}))
        self.assertEqual(selected["nominees"][0]["contrast_routes"], ["C", "A"])
        self.assertEqual(selected["nominees"][1]["contrast_routes"], ["D", "A"])
        self.assertEqual(len(selected["nominal_records"]), 48)
        self.assertEqual(len(selected["candidates"]), 12)
        self.assertEqual(sum(c["selected"] for c in selected["candidates"]), 2)

    def test_quality_thresholds_no_invented_risk_work_utility(self):
        common = manifest(self.folder)
        goals = {"p0-left": ["A", "B"], "p0-right": ["A", "B"]}
        quality = {(cid, r): {"margin": 40. if r == "A" else 30., "work": 105. if r == "A" else 100.}
                   for cid in goals for r in "AB"}
        selected = study.select_nominees(common, discovery(common, goals, quality))
        self.assertEqual(selected["rule"], "quality_dominance")
        self.assertEqual(selected["nominees"][0]["contrast_routes"], ["A", "B"])
        benchmark = self.freeze(common, selected, validation(common, selected))
        self.assertTrue(all(c["validation_status"] == "ROBUST_QUALITY_DOMINANCE" for c in benchmark["cases"]))
        for change in ({"work": 105.01}, {"margin": 39.99}):
            changed = deepcopy(quality)
            for cid in goals:
                changed[cid, "A"].update(change)
            selected = study.select_nominees(common, discovery(common, goals, changed))
            self.assertEqual(selected["rule"], "diagnostic_fallback")

    def test_failed_validation_never_replaces_nominees_and_checks_all_six_conditions(self):
        common = manifest(self.folder)
        goals = {f"p{i}-{side}": ["A" if side == "left" else "B"] for i in range(3) for side in ("left", "right")}
        selected = study.select_nominees(common, discovery(common, goals))
        frozen_ids = [n["case_id"] for n in selected["nominees"]]
        self.assertEqual(frozen_ids, ["p0-left", "p0-right", "p1-left", "p1-right"])
        for condition, *_ in study.CONDITIONS[1:]:
            records = validation(common, selected, {("p0-left", "A", condition): {"goal": False}})
            benchmark = self.freeze(common, selected, records)
            self.assertEqual(benchmark["case_ids"], frozen_ids)
            self.assertEqual(benchmark["cases"][0]["validation_status"], "INCONCLUSIVE")
            self.assertEqual(benchmark["cases"][0]["preferred_routes"], [])
            self.assertEqual(len(benchmark["cases"][0]["conditions"]), 6)
            self.assertNotIn("p2-left", benchmark["case_ids"])
            self.assertTrue(benchmark["cases"][1]["robust"])

    def test_one_failed_crossover_anchor_invalidates_crossover_claim(self):
        common = manifest(self.folder)
        selected = study.select_nominees(common, discovery(common, {"p0-left": ["A"], "p0-right": ["B"],
            "p1-left": ["B"], "p1-right": ["A"]}))
        benchmark = self.freeze(common, selected, validation(common, selected))
        self.assertEqual(len(benchmark["reliable_subset"]), 4)
        records = validation(common, selected, {("p1-left", "B", "nominal-1ms"): {"goal": False}})
        benchmark = self.freeze(common, selected, records)
        self.assertEqual(benchmark["reliable_subset"], [])

    def test_fallback_is_not_ground_truth_even_if_later_runs_succeed(self):
        common = manifest(self.folder)
        records = discovery(common)
        selected = study.select_nominees(common, records)
        benchmark = self.freeze(common, selected, validation(common, selected))
        self.assertEqual(benchmark["case_ids"], ["p0-left", "p0-right"])
        self.assertEqual(benchmark["reliable_subset"], [])
        self.assertTrue(benchmark["frozen"])
        self.assertTrue(all(c["validation_status"] == "INCONCLUSIVE" for c in benchmark["cases"]))
        selected["nominees"][0]["preferred_route"] = "D"
        with self.assertRaisesRegex(ValueError, "changed"):
            study.freeze_benchmark(common, selected, [])
        with self.assertRaisesRegex(ValueError, "nonnominal"):
            study.select_nominees(common, validation(common, study.select_nominees(common, records)))

    def test_local_failure_classification_does_not_claim_physical_impossibility(self):
        job = study.job_specs(manifest(), "discover")[0]
        for kwargs, expected in (({"rejection": True}, "preexecution_rejection"),
                                 ({"abort": True}, "integrated_guard_abort"),
                                 ({"abort": True, "abort_steps": 0}, "integrated_guard_abort")):
            summary = study.reference_summary(result(job, **kwargs), job)
            self.assertEqual(summary["classification"], expected)
            self.assertFalse(summary["goal"])
            self.assertIn("unknown", summary["physical_feasibility"])
            self.assertTrue(summary["evidence_valid"], summary["validation_error"])
        for bad in (result(job, True, source_valid=False), {"complete": False, "error": "native warning"}):
            self.assertFalse(study.reference_summary(bad, job)["goal"])
            self.assertFalse(study.reference_summary(bad, job)["evidence_valid"])
        short = result(job, True)
        short["traces"].pop()
        self.assertFalse(study.reference_summary(short, job)["goal"])


class ReferenceValidationTests(unittest.TestCase):
    def test_producer_schema_matches_actual_support_v2_and_rejects_other_versions(self):
        from scripts.strategy_support import SCHEMA_VERSION
        job = study.job_specs(manifest(), "discover")[0]
        native = result(job, True)
        self.assertEqual(SCHEMA_VERSION, 2)
        self.assertEqual(native["schema_version"], SCHEMA_VERSION)
        self.assertIs(study.validate_reference_result(native, job), native)
        for version in (0, 1, 3, 2., True):
            incompatible = deepcopy(native)
            incompatible["schema_version"] = version
            with self.assertRaisesRegex(ValueError, "producer/flags"):
                study.validate_reference_result(seal(incompatible), job)

    def test_healthy_three_transfer_goals_and_normalized_sparse_cases_at_both_timesteps(self):
        common = manifest()
        for recipe in "ABCD":
            for timestep in (.001, .002):
                job = deepcopy(next(j for j in study.job_specs(common, "discover") if j["recipe"] == recipe))
                job["timestep"] = timestep
                native = result(job, True)
                self.assertGreater(len(native["case"]["profile"]), len(job["case"]["profile"]))
                self.assertIs(study.validate_reference_result(native, job), native)
                summary = study.reference_summary(native, job)
                self.assertTrue(summary["evidence_valid"], summary["validation_error"])
                self.assertTrue(summary["goal"])
                self.assertEqual(native["source"]["source_native_steps"], 2000 if timestep == .001 else 1000)

    def test_review_mutations_never_become_goals_or_valid_negative_evidence(self):
        job = study.job_specs(manifest(), "discover")[0]
        mutations = [
            ("old_producer", lambda r: r.update(producer="adaptive_strategy_v1")),
            ("missing_fatigue_enabled", lambda r: r["traces"][0]["info"].pop("fatigue_enabled")),
            ("false_fatigue_enabled", lambda r: r["traces"][0]["info"].update(fatigue_enabled=False)),
            ("missing_fatigue", lambda r: r["traces"][0]["info"].pop("fatigue")),
            ("missing_readiness", lambda r: r["traces"][0]["info"].pop("readiness")),
            ("foreign_id", lambda r: r["case"].update(id="foreign")),
            ("foreign_category", lambda r: r["case"].update(category="foreign")),
            ("foreign_scope", lambda r: r["case"].update(scope="training")),
            ("foreign_profile", lambda r: r["case"]["profile"].update(grip_capacity=999.)),
            ("foreign_seed", lambda r: r.update(seed=17)),
            ("foreign_timestep", lambda r: r.update(timestep_s=.123)),
            ("unavailable_quality", lambda r: r["quality"].update(available=False)),
            ("source_count", lambda r: r["source"].update(source_native_steps=17)),
            ("source_measured_contacts", lambda r: r["source"]["initial"].update(contact_measurement_valid=False)),
            ("source_quality_count", lambda r: r["quality"]["source"].update(native_intervals=17)),
            ("action_fatigue_count", lambda r: r["quality"]["actions"].update(fatigue_updates=17)),
            ("action_quality_count", lambda r: r["quality"]["actions"]["counts"].update(native_intervals=17)),
            ("actor_steps", lambda r: r["traces"][0].update(actor_steps=17)),
            ("trace_duration", lambda r: r["traces"][0].update(action_duration_s=.123)),
            ("compiled_model", lambda r: r["traces"][0].update(compiled_model_sha256="c" * 64)),
            ("callbacks", lambda r: r["traces"][0].update(state_fatigue_reference_checks_passed=False)),
            ("reference_ownership", lambda r: r["quality"]["actions"]["completion_readiness"].update(reference_matches_final=False)),
            ("false_work_samples", lambda r: r["quality"]["actions"]["metrics"]["work_absolute_J"].update(samples=17)),
            ("native_warning", lambda r: r["quality"]["source"]["metrics"]["native_warning_count"].update(max_abs=1.)),
            ("recipe", lambda r: r["traces"][0].update(action_label="LEFT_HAND:unreachable_target")),
            ("transform", lambda r: r.update(transform="profile_only_nominal")),
            ("actor_observation", lambda r: r["traces"][0]["actor_observation"]["qvel"].__setitem__(0, 1.)),
            ("mask_count", lambda r: r["traces"][0].update(mask_count=10)),
            ("chosen_not_allowed", lambda r: r["traces"][0]["mask"].__setitem__(r["traces"][0]["action_index"], False)),
            ("raw_hash", lambda r: r["traces"][0].update(raw_observation_bytes_sha256="0" * 64)),
            ("before_state", lambda r: r["traces"][0]["before"]["pelvis_world_m"].__setitem__(0, 1.)),
        ]
        for goal in (True, False):
            healthy = result(job, goal, rejection=not goal)
            for name, mutate in mutations:
                with self.subTest(goal=goal, mutation=name):
                    broken = deepcopy(healthy)
                    mutate(broken)
                    seal(broken)
                    with self.assertRaises(ValueError):
                        study.validate_reference_result(broken, job)
                    summary = study.reference_summary(broken, job)
                    self.assertFalse(summary["goal"])
                    self.assertFalse(summary["evidence_valid"])
                    self.assertEqual(summary["classification"], "unmeasured_or_infrastructure_error")
            broken = deepcopy(healthy)
            broken["payload_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "checksum"):
                study.validate_reference_result(broken, job)
            self.assertFalse(study.reference_summary(broken, job)["evidence_valid"])

    def test_goal_native_readiness_terminal_truth_and_no_later_action(self):
        job = study.job_specs(manifest(), "discover")[0]
        mutations = [
            lambda r: r["quality"]["actions"]["completion_readiness"].update(ready=False),
            lambda r: r["quality"]["actions"]["completion_readiness"].update(duration_s=.49),
            lambda r: r["traces"][-1]["info"]["readiness"].update(duration=.49),
            lambda r: r["traces"][-1].update(terminated=False),
            lambda r: r["traces"][-1]["info"].update(native_terminated=False),
            lambda r: r["traces"][-1]["info"].update(scope_budget_terminal=True),
            lambda r: r["episode"].update(goal_reached=False),
            lambda r: r["traces"][0].update(terminated=True),
            lambda r: r["traces"].pop(),
        ]
        for mutate in mutations:
            native = result(job, True)
            mutate(native)
            with self.assertRaises(ValueError):
                study.validate_reference_result(seal(native), job)
        native = result(job, True)
        native["traces"][-1].update(goal_reached=False, terminated=False, termination_reason=None)
        native["traces"][-1]["info"].update(goal_reached=False, native_terminated=False, termination_reason=None)
        with self.assertRaisesRegex(ValueError, "False native goal"):
            study.validate_reference_result(seal(native), job)

    def test_nonfinite_observations_and_zero_action_missingness_are_not_sanitized(self):
        job = study.job_specs(manifest(), "discover")[0]
        for payload in (float("nan"), "0"):
            native = result(job, True)
            native["traces"][0]["observation"]["qvel"][0] = payload
            if isinstance(payload, str):
                seal(native)
            with self.assertRaises(ValueError):
                study.validate_reference_result(native, job)
        native = result(job, rejection=True)
        actions = native["quality"]["actions"]
        self.assertIsNone(actions["metrics"]["work_absolute_J"]["sum"])
        self.assertFalse(actions["contacts"]["endpoint"]["available"])
        self.assertIs(study.validate_reference_result(native, job), native)
        actions["metrics"]["work_absolute_J"]["sum"] = [0.] * 25
        with self.assertRaisesRegex(ValueError, "missingness"):
            study.validate_reference_result(seal(native), job)

    def test_zero_integration_physical_abort_may_change_equality_state(self):
        job = study.job_specs(manifest(), "discover")[0]
        native = result(job, abort=True, abort_steps=0)
        row = native["traces"][0]
        self.assertNotEqual(row["before"], row["after"])
        self.assertFalse(row["after"]["contacts_valid"])
        self.assertEqual(row["native_intervals"], 0)
        self.assertTrue(study.reference_summary(native, job)["evidence_valid"])
        self.assertEqual(study.reference_summary(native, job)["classification"], "integrated_guard_abort")
        row["preexecution_rejection"] = True
        with self.assertRaises(ValueError):
            study.validate_reference_result(seal(native), job)

    def test_endpoint_only_source_and_goal_coverage_is_honest_not_a_guard_bypass(self):
        for timestep in (.001, .002):
            job = deepcopy(study.job_specs(manifest(), "discover")[0])
            job["timestep"] = timestep
            for goal in (True, False):
                native = result(job, goal, rejection=not goal)
                for phase in ("source", "actions"):
                    bucket = native["quality"][phase]
                    applied = bucket["contacts"]["applied"]
                    applied.update(sampled_intervals=0, available=False,
                                   coverage_fraction=0. if bucket["native_intervals"] else None)
                    for name in ("required_stance_valid", "raw_both_feet_support", "feet_measurement_valid", "attached_hands_valid"):
                        applied.update({name + "_samples": 0, name + "_intervals": 0, name + "_fraction": None})
                    for hand in bucket["hands"]["applied"].values():
                        for metric in hand.values():
                            metric.update(samples=0, **{k: None for k in ("sum", "mean", "rms", "min", "max", "max_abs")})
                self.assertIs(study.validate_reference_result(seal(native), job), native)
                summary = study.reference_summary(native, job)
                self.assertTrue(summary["evidence_valid"], summary["validation_error"])
                self.assertEqual(summary["goal"], goal)
                for phase in ("source", "actions"):
                    broken = deepcopy(native)
                    broken["quality"][phase]["contacts"]["applied"]["available"] = True
                    with self.assertRaisesRegex(ValueError, "coverage"):
                        study.validate_reference_result(seal(broken), job)
                broken = deepcopy(native)
                broken["source"]["initial"]["feet"]["LEFT_FOOT"]["measurement_valid"] = False
                with self.assertRaisesRegex(ValueError, "Unmeasured foot"):
                    study.validate_reference_result(seal(broken), job)
                broken = deepcopy(native)
                broken["traces"][0]["state_fatigue_reference_checks_passed"] = False
                with self.assertRaisesRegex(ValueError, "callback handoff"):
                    study.validate_reference_result(seal(broken), job)
                broken = deepcopy(native)
                endpoint = broken["quality"]["source"]["contacts"]["endpoint"]
                endpoint.update(sampled_intervals=0, available=False, coverage_fraction=0.)
                for name in ("required_stance_valid", "raw_both_feet_support", "feet_measurement_valid", "attached_hands_valid"):
                    endpoint.update({name + "_samples": 0, name + "_intervals": 0, name + "_fraction": None})
                with self.assertRaisesRegex(ValueError, "fresh source/goal"):
                    study.validate_reference_result(seal(broken), job)


class AuthoritativeReceiptTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.common = manifest(self.output)
        self.records = discovery(self.common, {"p0-left": ["A"], "p0-right": ["B"],
                                               "p1-left": ["A"], "p1-right": ["B"]})
        self.selected = study.select_nominees(self.common, self.records)
        self.validations = validation(self.common, self.selected)
        self.reset()
        guard = patch.object(study.old, "validate_freeze")
        guard.start()
        self.addCleanup(guard.stop)

    def reset(self):
        persist_study(self.common, self.selected, self.validations)

    def rewrite_receipt(self, record):
        key = record["job"]["id"]
        path = self.output / "records" / f"{key}.json"
        study.atomic_write(path, seal(record))
        ledger = study.read_json(self.output / "execution.json")
        ledger["dispatched"][key]["file_sha256"] = study.file_sha(path)
        study.atomic_write(self.output / "execution.json", seal(ledger))

    def test_exact_receipts_load_and_benchmark_links_every_actual_phase_record(self):
        self.assertEqual(study.verified_study_records(self.output, self.common, "discover"), self.records)
        self.assertEqual(study.verified_study_records(self.output, self.common, "validate"), self.validations)
        benchmark = study.freeze_benchmark(self.common, self.selected, self.validations)
        self.assertEqual(len(benchmark["cases"]), 4)
        for phase, size in (("discover", 48), ("validate", 40)):
            receipts = benchmark["phases"][phase]["records"]
            self.assertEqual(len(receipts), size)
            for receipt in receipts:
                self.assertEqual(study.file_sha(receipt["path"]), receipt["file_sha256"])
                actual = study.read_json(receipt["path"])
                self.assertEqual(actual["payload_sha256"], receipt["payload_sha256"])
                self.assertEqual(actual["result"]["payload_sha256"], receipt["result_payload_sha256"])

    def test_rehashed_foreign_or_malformed_results_cannot_enter_selection_or_freeze(self):
        for phase in ("discover", "validate"):
            for corruption in ("case", "quality", "timestep", "ownership", "outer_manifest", "outer_payload"):
                with self.subTest(phase=phase, corruption=corruption):
                    self.reset()
                    records = self.records if phase == "discover" else self.validations
                    broken = deepcopy(records[0])
                    native = broken["result"]
                    if corruption == "case":
                        native["case"]["id"] = "foreign"
                    elif corruption == "quality":
                        native["quality"]["available"] = False
                    elif corruption == "timestep":
                        native["timestep_s"] = .123
                    elif corruption == "ownership":
                        native["quality"]["actions"]["completion_readiness"]["reference_matches_final"] = False
                    elif corruption == "outer_manifest":
                        broken["manifest_sha256"] = "0" * 64
                    seal(native)
                    self.rewrite_receipt(broken)
                    if corruption == "outer_payload":
                        path = self.output / "records" / f"{broken['job']['id']}.json"
                        altered = study.read_json(path)
                        altered["payload_sha256"] = "0" * 64
                        study.atomic_write(path, altered)
                    with self.assertRaises(ValueError):
                        study.verified_study_records(self.output, self.common, phase)
                    with self.assertRaises(ValueError):
                        study.freeze_benchmark(self.common, self.selected, self.validations)
        corrupted = deepcopy(self.records)
        corrupted[0]["manifest_sha256"] = "0" * 64
        seal(corrupted[0])
        with self.assertRaises(ValueError):
            study.select_nominees(self.common, corrupted)

    def test_missing_extra_unconfirmed_receipts_and_selection_tampering_fail_closed(self):
        for corruption in ("missing_file", "missing_entry", "unconfirmed", "phase_jobs", "selection", "extra"):
            with self.subTest(corruption=corruption):
                self.reset()
                key = self.validations[0]["job"]["id"]
                ledger = study.read_json(self.output / "execution.json")
                if corruption == "missing_file":
                    (self.output / "records" / f"{key}.json").unlink()
                elif corruption == "missing_entry":
                    del ledger["dispatched"][key]
                elif corruption == "unconfirmed":
                    ledger["dispatched"][key]["state"] = "dispatched"
                elif corruption == "phase_jobs":
                    ledger["phases"]["validate"]["jobs"].pop()
                elif corruption == "selection":
                    selected = deepcopy(self.selected)
                    selected["candidates"][-1]["selected"] = True
                    study.atomic_write(self.output / "selection.json", selected)
                else:
                    ledger["dispatched"]["foreign"] = deepcopy(ledger["dispatched"][key])
                study.atomic_write(self.output / "execution.json", seal(ledger))
                with self.assertRaises(ValueError):
                    study.verified_study_records(self.output, self.common, "validate")
        with self.assertRaisesRegex(ValueError, "48"):
            study.select_nominees(self.common, self.records[:-1])

    def test_newly_hashed_embedded_copies_are_not_a_substitute_for_actual_receipts(self):
        unchecked = deepcopy(self.validations)
        unchecked[0]["result"]["label"] = "new unchecked dictionary"
        seal(unchecked[0]["result"])
        seal(unchecked[0])
        study.validate_reference_result(unchecked[0]["result"], unchecked[0]["job"])
        with self.assertRaisesRegex(ValueError, "actual complete persisted"):
            study.freeze_benchmark(self.common, self.selected, unchecked)
        selected = deepcopy(self.selected)
        selected["nominal_records"][0]["result"]["label"] = "unchecked nominal copy"
        seal(selected["nominal_records"][0]["result"])
        seal(selected["nominal_records"][0])
        with self.assertRaisesRegex(ValueError, "audit changed"):
            study.freeze_benchmark(self.common, selected, self.validations)


class FakePool:
    def __init__(self, *, hung=False, worker_error=False):
        self.hung, self.worker_error, self.futures, self.jobs = hung, worker_error, [], []

    def submit(self, worker, job, workspace, common):
        self.jobs.append(job)
        future = Future()
        if self.hung:
            future.set_running_or_notify_cancel()
        elif self.worker_error:
            future.set_exception(RuntimeError("fatal original native warning"))
        else:
            future.set_result({"complete": True, "value": job["id"]})
        self.futures.append(future)
        return future


class RestartTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.active = Path(temporary.name)
        self.prior = self.active / "outputs/stopped-v1"
        self.output = self.active / "outputs/stopped-v1-v2"
        (self.prior / "records").mkdir(parents=True)
        (self.active / "configs").mkdir()
        common = manifest(self.output)
        common.update(active_source_root=str(self.active), artifact_root=str(study.ARTIFACT_ROOT),
            baseline_commit=study.BASELINE_COMMIT, limits=deepcopy(study.LIMITS),
            conditions=[dict(zip(("id", "G", "f", "r", "timestep"), c)) for c in study.CONDITIONS],
            quality_thresholds={"min_attached_grip_margin_advantage_N": 10., "max_work_ratio": 1.05},
            selection_rules=["Synthetic immutable priority"], selection_limit=4, contrast_recipes_per_nominee=2,
            validation_rule="All six conditions", source_settling={"duration_s": 2., "steps_at_2ms": 1000, "steps_at_1ms": 2000},
            fatigue_enabled=True, stop_on_rejection=True, max_requests=3, final_ledger_io_allowance_s=1.,
            package_core35={f"src/core{i}.py": "0" * 64 for i in range(35)}, files_sha256={})
        common["config"].update(name="adaptive-strategy-validation-v1", seed=common["seed"], **study.LIMITS)
        prior_config = self.active / "configs/v1.json"
        study.atomic_write(prior_config, common["config"])
        previous = deepcopy(common)
        previous.update(output_root=str(self.prior), config_path=str(prior_config), config_sha256=study.file_sha(prior_config))
        self.original_producer = b"original committed metadata producer\n"
        previous["files_sha256"] = {str(prior_config): study.file_sha(prior_config)} | {
            str(self.active / name): hashlib.sha256(self.original_producer).hexdigest() for name in (
                "scripts/strategy_support.py", "scripts/validate_adaptive_strategies.py", "scripts/evaluation_support.py")}
        previous["discovery_jobs"] = study.job_specs(previous, "discover")
        study.atomic_write(self.prior / "manifest.json", previous)
        study.atomic_write(self.prior / "case_config.json", previous["config"])
        self.spent = 138.64656002493575
        jobs = previous["discovery_jobs"]
        receipt = envelope(previous, jobs[2], {"complete": False, "error": study.PRIOR_RESULT_ERROR})
        receipt_path = self.prior / "records" / f"{jobs[2]['id']}.json"
        study.atomic_write(receipt_path, receipt)
        ledger = {"manifest_sha256": study.value_sha(previous), "max_native_total_s": 14400,
            "wall_spent_s": self.spent, "observed_wall_s_before_seal": self.spent - 1., "wall_reserved_s": 0.,
            "peak_rss_bytes": 1, "errors": [study.PRIOR_STOP_ERROR],
            "phases": {"discover": {"jobs": jobs, "jobs_sha256": study.value_sha(jobs)}}, "dispatched": {}}
        for job in jobs[:4]:
            ledger["dispatched"][job["id"]] = {"job": job, "phase": "discover", "state": "unconfirmed", "error": study.PRIOR_STOP_ERROR}
        ledger["dispatched"][jobs[2]["id"]] = {"job": jobs[2], "phase": "discover", "state": "recorded",
                                                   "file_sha256": study.file_sha(receipt_path)}
        study.atomic_write(self.prior / "execution.json", seal(ledger))
        common["config"]["name"] = "adaptive-strategy-validation-v2"
        common["config"]["restart_of"] = {"manifest": str(self.prior / "manifest.json"),
            "execution": str(self.prior / "execution.json"), "producer_commit": study.RESTART_PRODUCER_COMMIT,
            "reason": study.RESTART_REASON}
        self.patch_git = patch.object(study.subprocess, "run", side_effect=self.git)
        self.patch_git.start()
        self.addCleanup(self.patch_git.stop)
        common["restart"] = study.verify_restart(common)
        common["files_sha256"].update(common["restart"]["files_sha256"])
        self.common = common

    def git(self, command, **kwargs):
        self.assertEqual(kwargs["cwd"], self.active)
        self.assertTrue(kwargs["check"])
        if command[1] == "rev-parse":
            self.assertEqual(command[2], "2a8deb7^{commit}")
            return SimpleNamespace(stdout="2a8deb7f829cafa5ec9ccc150c53fdb431f8cd00\n")
        if command[1] == "merge-base":
            self.assertEqual(command[2:], ["--is-ancestor", "2a8deb7f829cafa5ec9ccc150c53fdb431f8cd00", "HEAD"])
            return SimpleNamespace(stdout=b"")
        self.assertEqual(command[1], "show")
        return SimpleNamespace(stdout=self.original_producer)

    def run_fake(self, *, phase="discover", clock=None, poll=None, pool=None):
        pool = pool or FakePool()
        result = study.run_jobs([{"id": phase + "-fresh"}], self.output, None, self.common, phase,
            authorize_native=True, executor_factory=lambda **kwargs: pool,
            wait_fn=poll or (lambda futures, **kwargs: (tuple(futures), set())), clock=clock or (lambda: 0.),
            rss_fn=lambda: {"rss_bytes": 1}, shutdown_fn=lambda *args, **kwargs: [], verify_fn=lambda *args, **kwargs: None)
        return result, pool

    def test_carry_is_verified_from_prior_ledger_before_submit_and_never_added_twice(self):
        before = {str(p): study.file_sha(p) for p in self.prior.rglob("*") if p.is_file()}
        pool, clock = FakePool(), [0.]
        submit = pool.submit
        def observed_submit(*args):
            initial = study.read_json(self.output / "execution.json")
            self.assertEqual(initial["wall_spent_s"], self.spent)
            self.assertEqual(initial["prior_wall_spent_s"], self.spent)
            self.assertEqual(initial["wall_reserved_s"], 14400. - self.spent)
            self.assertEqual(len(initial["dispatched"]), 1)
            return submit(*args)
        pool.submit = observed_submit
        def poll(futures, **kwargs):
            clock[0] += 100.
            return tuple(futures), set()
        first, _ = self.run_fake(pool=pool, clock=lambda: clock[0], poll=poll)
        self.assertTrue(first["complete"], first["errors"])
        self.assertEqual(first["ledger"]["wall_spent_s"], self.spent + 101.)
        second, _ = self.run_fake(phase="validate")
        self.assertTrue(second["complete"], second["errors"])
        self.assertEqual(second["ledger"]["wall_spent_s"], self.spent + 102.)
        self.assertEqual(before, {str(p): study.file_sha(p) for p in self.prior.rglob("*") if p.is_file()})
        self.assertEqual(study.verify_restart(self.common)["prior_dispatched_attempts"], 4)

    def test_carried_cost_reaches_the_same_four_hour_reserve_not_a_fresh_budget(self):
        clock, pool = [0.], FakePool(hung=True)
        def poll(futures, **kwargs):
            clock[0] = 14340. - self.spent
            return set(), set(futures)
        stopped, _ = self.run_fake(pool=pool, clock=lambda: clock[0], poll=poll)
        self.assertFalse(stopped["complete"])
        self.assertIn("finalization reserve", stopped["errors"][0])
        self.assertEqual(len(pool.jobs), 1)
        self.assertAlmostEqual(stopped["ledger"]["observed_wall_s_before_seal"], 14340.)

    def test_forged_carry_or_old_file_changes_cannot_refund_prior_work(self):
        broken = deepcopy(self.common)
        broken["restart"]["prior_wall_spent_s"] = 0.
        with self.assertRaisesRegex(ValueError, "carried cost changed"):
            study.verify_restart(broken)
        broken = deepcopy(self.common)
        broken["config"]["restart_of"]["wall_spent_s"] = 0.
        with self.assertRaisesRegex(ValueError, "only the original"):
            study.verify_restart(broken)
        ledger = study.read_json(self.prior / "execution.json")
        ledger.update(wall_spent_s=1., observed_wall_s_before_seal=0.)
        study.atomic_write(self.prior / "execution.json", seal(ledger))
        with self.assertRaisesRegex(ValueError, "carried cost changed"):
            self.run_fake()
        self.assertFalse(self.output.exists())

    def test_new_ledger_cannot_erase_prior_carry_or_restart_identity(self):
        initial, _ = self.run_fake()
        self.assertTrue(initial["complete"])
        original = study.read_json(self.output / "execution.json")
        for change in ({"wall_spent_s": 0.}, {"prior_wall_spent_s": 0.}, {"restart_sha256": "0" * 64}):
            forged = deepcopy(original)
            forged.update(change)
            study.atomic_write(self.output / "execution.json", seal(forged))
            stopped, pool = self.run_fake(phase="validate")
            self.assertFalse(stopped["complete"])
            self.assertIn("prior-attempt cost", stopped["errors"][0])
            self.assertEqual(pool.jobs, [])

    def test_physical_recipes_conditions_thresholds_limits_and_reason_cannot_change(self):
        mutations = [
            lambda m: m["config"]["cases"][0]["profile"].update(grip_capacity=999.),
            lambda m: m["config"]["cases"][0]["task"].update(left_quality=.5),
            lambda m: m["recipe_definitions"]["C"][0].__setitem__(1, "unreachable_target"),
            lambda m: m["conditions"][2].update(G=.98),
            lambda m: m["quality_thresholds"].update(min_attached_grip_margin_advantage_N=9.),
            lambda m: m["limits"].update(max_native_total_s=14401),
            lambda m: m["config"]["restart_of"].update(reason="Selected after physical failures"),
            lambda m: m.update(output_root=str(self.prior)),
            lambda m: m.update(output_root=str(self.active / "outputs/another-budget")),
        ]
        for mutate in mutations:
            broken = deepcopy(self.common)
            mutate(broken)
            with self.assertRaises(ValueError):
                study.verify_restart(broken)
        study.atomic_write(self.prior / "selection.json", {"not_valid": True})
        with self.assertRaisesRegex(ValueError, "unexpected selection"):
            study.verify_restart(self.common)

    def test_non_metadata_stop_and_nonzero_reservation_are_not_legal_restart_sources(self):
        original = study.read_json(self.prior / "execution.json")
        for change in ({"errors": ["Physical failure"]}, {"wall_reserved_s": 1.}):
            broken = deepcopy(original)
            broken.update(change)
            study.atomic_write(self.prior / "execution.json", seal(broken))
            with self.assertRaisesRegex(ValueError, "metadata-only error"):
                study.verify_restart(self.common)


class RunnerTests(unittest.TestCase):
    def run_fake(self, folder, jobs=None, pool=None, clock=None, poll=None, **kwargs):
        common, pool = manifest(folder), pool or FakePool()
        fake_clock = clock or (lambda: 0.)
        result = study.run_jobs(jobs or [{"id": f"job{i}"} for i in range(7)], Path(folder), None, common,
            kwargs.pop("phase", "discover"), authorize_native=kwargs.pop("authorize_native", True),
            executor_factory=lambda **kw: self.factory(pool, kw),
            wait_fn=poll or (lambda futures, **kw: (tuple(f for f in futures if f.done()), set())),
            clock=fake_clock, rss_fn=kwargs.pop("rss_fn", lambda: {"rss_bytes": 1}),
            shutdown_fn=kwargs.pop("shutdown_fn", lambda *args, **kw: []), verify_fn=lambda *args, **kw: None,
            **kwargs)
        return result, pool

    def factory(self, pool, kwargs):
        self.assertEqual(kwargs["max_workers"], 4)
        self.assertEqual(kwargs["mp_context"].get_start_method(), "spawn")
        return pool

    def test_spawn_bounded_four_futures_and_hash_verified_resume(self):
        with TemporaryDirectory() as folder:
            def poll(futures, **kwargs):
                self.assertLessEqual(len(futures), 4)
                self.assertEqual(kwargs["timeout"], 1.)
                return tuple(futures), set()
            first, pool = self.run_fake(folder, poll=poll)
            self.assertTrue(first["complete"], first["errors"])
            self.assertEqual(len(pool.jobs), 7)
            second, resumed = self.run_fake(folder, authorize_native=False)
            self.assertTrue(second["complete"], second["errors"])
            self.assertEqual(resumed.jobs, [])
            self.assertEqual(first["records"], second["records"])
            path = Path(folder) / "records/job0.json"
            study.atomic_write(path, {"tampered": True})
            failed, pool = self.run_fake(folder)
            self.assertFalse(failed["complete"])
            self.assertIn("checksum", failed["errors"][0])
            self.assertEqual(pool.jobs, [])
            self.assertEqual(study.read_json(path), {"tampered": True})

    def test_hung_deadline_and_dispatched_work_is_never_replayed(self):
        with TemporaryDirectory() as folder:
            clock, pool = [0.], FakePool(hung=True)
            def poll(futures, **kwargs):
                clock[0] = 1800.
                self.assertEqual(len(futures), 4)
                return set(), set(futures)
            failed, _ = self.run_fake(folder, jobs=[{"id": f"job{i}"} for i in range(4)],
                pool=pool, clock=lambda: clock[0], poll=poll)
            self.assertIn("deadline", failed["errors"][0])
            self.assertEqual(len(pool.jobs), 4)
            self.assertTrue(all(e["state"] == "unconfirmed" for e in failed["ledger"]["dispatched"].values()))
            resumed, pool = self.run_fake(folder, jobs=[{"id": f"job{i}"} for i in range(4)], authorize_native=False)
            self.assertFalse(resumed["complete"])
            self.assertEqual(pool.jobs, [])

    def test_phase_budget_is_cumulative_and_interrupted_reservation_is_spent(self):
        with TemporaryDirectory() as folder:
            clock = [0.]
            def poll(futures, **kwargs):
                clock[0] += 100.
                return tuple(futures), set()
            first, _ = self.run_fake(folder, jobs=[{"id": "one"}], clock=lambda: clock[0], poll=poll)
            second, _ = self.run_fake(folder, jobs=[{"id": "two"}], phase="validate", clock=lambda: clock[0], poll=poll)
            self.assertEqual(second["ledger"]["observed_wall_s_before_seal"], 201.)
            self.assertEqual(second["ledger"]["wall_spent_s"], 202.)
            path = Path(folder) / "execution.json"
            ledger = study.read_json(path)
            ledger["wall_reserved_s"] = 14400. - ledger["wall_spent_s"]
            ledger.pop("payload_sha256")
            ledger["payload_sha256"] = study.value_sha(ledger)
            study.atomic_write(path, ledger)
            failed, pool = self.run_fake(folder, jobs=[{"id": "three"}], phase="third")
            self.assertFalse(failed["complete"])
            self.assertIn("four-hour", failed["errors"][0])
            self.assertEqual(pool.jobs, [])

    def test_every_dispatch_fsync_rechecks_budget_before_submit(self):
        original = study.atomic_write
        for crossing in range(1, 5):
            with self.subTest(crossing=crossing), TemporaryDirectory() as folder:
                clock, pool = [0.], FakePool(hung=True)
                def persist(path, document, **kwargs):
                    original(path, document, **kwargs)
                    if Path(path).name == "execution.json" and len(document["dispatched"]) == crossing:
                        clock[0] = 14400.
                with patch.object(study, "atomic_write", side_effect=persist):
                    failed, _ = self.run_fake(folder, pool=pool, clock=lambda: clock[0])
                self.assertEqual(len(pool.jobs), crossing - 1)
                self.assertIn("four-hour", failed["errors"][0])

    def test_completion_record_and_ledger_fsync_each_recheck_reserve(self):
        original = study.atomic_write
        for crossing in ("record", "receipt"):
            with self.subTest(crossing=crossing), TemporaryDirectory() as folder:
                clock = [0.]
                def persist(path, document, **kwargs):
                    original(path, document, **kwargs)
                    if ((crossing == "record" and Path(path).parent.name == "records")
                            or (crossing == "receipt" and Path(path).name == "execution.json"
                                and any(e["state"] == "recorded" for e in document["dispatched"].values()))):
                        clock[0] = 14341.
                with patch.object(study, "atomic_write", side_effect=persist):
                    failed, pool = self.run_fake(folder, clock=lambda: clock[0])
                self.assertIn("finalization reserve", failed["errors"][0])
                self.assertEqual(len(pool.jobs), 4)
                self.assertEqual(len(list((Path(folder) / "records").glob("*.json"))), 1)

    def test_rss_warning_and_final_publication_fail_closed(self):
        for mode in ("rss", "warning", "publication"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                clock = [0.]
                def finalize(records):
                    clock[0] = 14401.
                failed, pool = self.run_fake(folder, pool=FakePool(worker_error=mode == "warning"),
                    clock=lambda: clock[0], rss_fn=lambda: {"rss_bytes": 9 * 1024**3 if mode == "rss" else 1},
                    finalize_fn=finalize if mode == "publication" else None)
                self.assertFalse(failed["complete"])
                self.assertTrue(failed["errors"])
                if mode == "rss":
                    self.assertEqual(pool.jobs, [])
                if mode == "warning":
                    self.assertIn("native warning", failed["errors"][0])

    def test_corrupt_ledger_and_changed_job_bytes_are_not_overwritten(self):
        with TemporaryDirectory() as folder:
            self.run_fake(folder)
            changed, pool = self.run_fake(folder, jobs=[{"id": "job0", "case": {"changed": True}}])
            self.assertFalse(changed["complete"])
            self.assertEqual(pool.jobs, [])
            path = Path(folder) / "execution.json"
            study.atomic_write(path, {"bad": "ledger"})
            original = path.read_bytes()
            failed, pool = self.run_fake(folder)
            self.assertFalse(failed["complete"])
            self.assertEqual(path.read_bytes(), original)

    def test_slow_final_ledger_io_cannot_escape_cumulative_accounting(self):
        original = study.atomic_write
        with TemporaryDirectory() as folder:
            clock = [0.]
            def persist(path, document, **kwargs):
                original(path, document, **kwargs)
                if Path(path).name == "execution.json" and document["wall_reserved_s"] == 0.:
                    clock[0] += 2.
            with patch.object(study, "atomic_write", side_effect=persist):
                failed, _ = self.run_fake(folder, jobs=[{"id": "one"}], clock=lambda: clock[0])
            self.assertFalse(failed["complete"])
            self.assertIn("one-second allowance", failed["errors"][-1])
            self.assertEqual(failed["ledger"]["wall_spent_s"] + failed["ledger"]["wall_reserved_s"], 14400.)

    def test_no_authorization_no_dispatch_and_no_historical_writes(self):
        with TemporaryDirectory() as folder:
            failed, pool = self.run_fake(folder, authorize_native=False)
            self.assertFalse(failed["complete"])
            self.assertEqual(pool.jobs, [])
        for root in (study.ARTIFACT_ROOT, study.INTEGRITY_ROOT):
            with self.assertRaisesRegex(ValueError, "historical"):
                study.run_jobs([], root / "outputs/no-write", None, manifest(root / "outputs/no-write"), "plan")


class ImportAndWorkerTests(unittest.TestCase):
    def test_actual_v2_preregistration_preserves_v1_files_cases_and_verified_cost_read_only(self):
        config = study.ACTIVE_ROOT / "configs/adaptive_strategy_cases_v2.json"
        prior = study.ACTIVE_ROOT / "outputs/adaptive-strategy-study"
        before = {str(p): study.file_sha(p) for p in prior.rglob("*") if p.is_file()}
        original = study.read_json(prior / "manifest.json")
        ledger = study.read_json(prior / "execution.json")
        from scripts import strategy_support
        with patch.object(study.old, "EvaluationPolicy", side_effect=AssertionError("No actor")), \
                patch.object(strategy_support, "execute_episode", side_effect=AssertionError("No native source")):
            frozen = study.build_manifest(config)
        self.assertEqual(frozen["config"]["cases"], original["config"]["cases"])
        self.assertEqual({k: v for k, v in frozen["config"].items() if k not in ("name", "restart_of")},
                         {k: v for k, v in original["config"].items() if k != "name"})
        self.assertEqual(frozen["restart"]["prior_wall_spent_s"], ledger["wall_spent_s"])
        self.assertEqual(frozen["restart"]["prior_wall_spent_s"], 138.64656002493575)
        self.assertEqual(frozen["restart"]["prior_dispatched_attempts"], 4)
        self.assertEqual(frozen["cost_caps"]["total_attempts_including_prior"], 92)
        self.assertEqual(frozen["cost_caps"]["total_reference_episodes"], 88)
        self.assertEqual(frozen["reference_producer"], "adaptive_strategy_v2")
        self.assertEqual(frozen["output_root"], str(study.ACTIVE_ROOT / "outputs/adaptive-strategy-study-v2"))
        self.assertEqual(study.verify_restart(frozen), frozen["restart"])
        self.assertTrue(all(frozen["files_sha256"][path] == sha for path, sha in before.items()))
        old_job = original["discovery_jobs"][2]
        old_native = study.read_json(prior / "jobs" / old_job["id"] / "native.json")
        with self.assertRaisesRegex(ValueError, "producer/flags"):
            study.validate_reference_result(old_native, old_job)
        self.assertFalse(study.reference_summary(old_native, old_job)["evidence_valid"])
        self.assertFalse((prior / "selection.json").exists())
        self.assertEqual(before, {str(p): study.file_sha(p) for p in prior.rglob("*") if p.is_file()})

    def test_import_never_imports_actors_or_native_modules(self):
        code = ("import sys; from scripts import validate_adaptive_strategies; "
                "assert not any(n in sys.modules for n in ('torch','sb3_contrib','stable_baselines3','mujoco','numpy'))")
        completed = subprocess.run([str(study.old.RUNTIME_PYTHON), "-c", code], cwd=study.ACTIVE_ROOT,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": f"{study.ACTIVE_ROOT}/src:{study.ACTIVE_ROOT}"},
            capture_output=True, text=True, timeout=20)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_worker_uses_support_dict_chooser_order_and_private_warning_cwd(self):
        with TemporaryDirectory() as folder:
            common, workspace = manifest(folder), Path(folder)
            job = study.job_specs(common, "discover")[0]
            before = Path.cwd()
            def episode(case, chooser, **kwargs):
                self.assertEqual(case, job["case"])
                self.assertEqual(Path.cwd(), workspace)
                self.assertEqual(kwargs["output"], workspace / "native.json")
                self.assertEqual(kwargs["timestep"], .002)
                self.assertEqual(kwargs["max_requests"], 3)
                self.assertTrue(kwargs["stop_on_rejection"])
                env = SimpleNamespace(action_index=lambda limb, target: 13)
                self.assertEqual(chooser({}, [True] * 37, env, 0), 13)
                return result(job, True)
            try:
                from scripts import strategy_support
                with patch.object(study.old, "validate_freeze"), \
                        patch.object(strategy_support, "execute_episode", side_effect=episode):
                    self.assertTrue(study.execute_job(job, workspace, common)["complete"])
            finally:
                os.chdir(before)

    def test_plan_provenance_verifies_only_core35_and_explicit_producers(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            active, baseline = root / "active", root / "baseline"
            active.mkdir()
            baseline.mkdir()
            lines = []
            for index in range(35):
                name, data = f"src/core{index}.py", b"# original core\n"
                oid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
                lines.append(f"100644 blob {oid}\t{name}")
                for directory in (active, baseline):
                    (directory / "src").mkdir(exist_ok=True)
                    (directory / name).write_bytes(data)
            producers = ("scripts/validate_adaptive_strategies.py", "tests/test_adaptive_discovery.py",
                "scripts/strategy_support.py", "tests/test_strategy_support.py", "scripts/evaluation_support.py",
                "tests/test_evaluation_support.py", "scripts/evaluate_generalization.py", "scripts/evaluate_ppo_pilot.py",
                "scripts/evaluate_profile_learning.py", "scripts/probe_profile_policy.py", "scripts/ppo_pilot_support.py")
            for name in producers:
                (active / name).parent.mkdir(exist_ok=True)
                (active / name).write_text("# current explicit producer, including timestep-aware quality v2\n")
            # An unrelated historical test need not match an old baseline blob.
            (active / "tests/unrelated.py").write_text("# intentionally not frozen\n")
            (active / "configs").mkdir()
            config = active / "configs/cases.json"
            study.atomic_write(config, manifest()["config"])
            bank_path = baseline / "outputs/profile-learning-demos"
            bank_path.mkdir(parents=True)
            study.atomic_write(bank_path / "manifest.json", {"frozen": {"cases": [
                {"profile": {"grip_capacity": 850. + i, "grip_fatigue_rate": .01, "grip_recovery_rate": .05},
                 "task": {"left_quality": 1., "right_quality": 1.}} for i in range(9)]}})
            with patch.object(study, "ACTIVE_ROOT", active), patch.object(study, "ARTIFACT_ROOT", baseline), \
                    patch.object(study.subprocess, "run", return_value=SimpleNamespace(stdout="\n".join(lines))) as tree, \
                    patch.object(study.old, "runtime_guard", return_value={"synthetic": "runtime"}), \
                    patch.object(study.old, "freeze_artifacts", return_value=({}, [])), \
                    patch.object(study.old, "EvaluationPolicy", side_effect=AssertionError("No actor")):
                frozen = study.build_manifest(config, baseline)
                self.assertEqual(tree.call_args.args[0][2:], ["-r", study.BASELINE_COMMIT, "--", "src"])
                self.assertEqual(len(frozen["package_core35"]), 35)
                self.assertEqual(len(frozen["discovery_jobs"]), 48)
                self.assertEqual(frozen["config_sha256"], study.file_sha(config))
                self.assertFalse(frozen["model_deserialization"])
                self.assertEqual(frozen["source_settling"]["steps_at_1ms"], 2000)
                self.assertEqual(frozen["cost_caps"]["total_reference_episodes"], 88)
                self.assertNotIn(str(active / "tests/unrelated.py"), frozen["files_sha256"])
                self.assertIn(str(active / "scripts/evaluation_support.py"), frozen["files_sha256"])
                (active / "src/core0.py").write_text("# changed physical core\n")
                with self.assertRaisesRegex(RuntimeError, "Original core changed"):
                    study.build_manifest(config, baseline)

    def test_plan_cli_is_idempotent_no_native_and_authorization_precedes_preflight(self):
        with patch.object(study, "build_manifest", side_effect=AssertionError("No preflight")), \
                patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(study.main(["--phase", "discover"]), 1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, output = root / "config.json", root / "outputs/study"
            common = manifest(output)
            common.update(cost_caps={"total_reference_episodes": 88})
            study.atomic_write(config, common["config"])
            common["config_sha256"] = study.file_sha(config)
            with patch.object(study, "build_manifest", return_value=common), \
                    patch.object(study.old, "validate_freeze"), \
                    patch.object(study, "run_jobs", side_effect=AssertionError("Plan must not dispatch")), \
                    patch("sys.stdout", new_callable=io.StringIO) as stdout:
                args = ["--phase", "plan", "--config", str(config), "--output", str(output)]
                self.assertEqual(study.main(args), 0)
                original = (output / "manifest.json").read_bytes()
                self.assertEqual(study.main(args), 0)
                self.assertEqual((output / "manifest.json").read_bytes(), original)
                self.assertEqual((output / "case_config.json").read_bytes(), config.read_bytes())
                self.assertIn('"checkpoint_models_loaded": 0', stdout.getvalue())

    def test_freeze_revokes_artifact_when_final_publication_crosses_cap(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config, output = root / "config.json", root / "outputs/study"
            common = manifest(output)
            study.atomic_write(config, common["config"])
            common["config_sha256"] = study.file_sha(config)
            records = discovery(common, {"p0-left": ["A"], "p0-right": ["B"]})
            selection = study.select_nominees(common, records)
            output.mkdir(parents=True)
            study.atomic_write(output / "manifest.json", common)
            study.atomic_write(output / "selection.json", selection)
            def collect(jobs, destination, worker, common, phase, **kwargs):
                if phase == "discover":
                    return {"complete": True, "records": records, "errors": []}
                native_records = validation(common, selection)
                persist_study(common, selection, native_records)
                kwargs["finalize_fn"](native_records)
                self.assertTrue(study.read_json(output / "benchmark.json")["frozen"])
                return {"complete": False, "errors": ["Finalization/publication exceeded four-hour cap"]}
            with patch.object(study, "build_manifest", return_value=common), \
                    patch.object(study.old, "validate_freeze"), patch.object(study, "run_jobs", side_effect=collect), \
                    patch("sys.stderr", new_callable=io.StringIO):
                persist_study(common, selection, validation(common, selection))
                self.assertEqual(study.main(["--phase", "freeze", "--config", str(config), "--output", str(output)]), 1)
                self.assertFalse(study.read_json(output / "benchmark.json")["frozen"])


if __name__ == "__main__":
    unittest.main()
