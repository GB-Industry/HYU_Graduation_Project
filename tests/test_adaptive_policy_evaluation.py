"""Focused synthetic tests: no native reset, model deserialization or training."""
import copy
from concurrent.futures import Future
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import evaluate_adaptive_policies as evaluation
from scripts import strategy_support as support


def benchmark(n=4):
    rows = []
    for i in range(n):
        rows.append({"case_id": f"case-{i}", "case": {"id": f"case-{i}", "category": "synthetic",
            "profile": {"name": f"new-name-{i}", "grip_capacity": 543. + i},
            "task": {"left_quality": .9, "right_quality": .7}, "scope": "held_out"},
            "reference_summary": {k: {"goal": k == "A", "classification": "synthetic"} for k in "ABCD"},
            "preferred_routes": ["A"] if i != n - 1 else [], "disfavored_routes": ["B"] if i != n - 1 else [], "robust": i != n - 1,
            "validation_status": "ROBUST_SINGLE_RECIPE" if i != n - 1 else "INCONCLUSIVE", "conditions": []})
    return {"frozen": True, "config_sha256": "a" * 64, "case_ids": [r["case_id"] for r in rows],
            "cases": rows, "selection": {}, "recipe_definitions": copy.deepcopy(support.ROUTES)}


def crossover_benchmark():
    bank = benchmark()
    anchors = bank["case_ids"][:2]
    bank["selection"] = {"rule": "profile_crossover", "nominees": [{"crossover_case_ids": anchors}]}
    for i, row in enumerate(bank["cases"]):
        preferred = "A" if i in (0, 3) else "B"
        other = "B" if preferred == "A" else "A"
        row.update(robust=True, preferred_routes=[preferred], disfavored_routes=[other],
            selected_contrast_routes=[preferred, other], mode="profile_crossover", validation_status="ROBUST_PROFILE_CROSSOVER")
        row["case"]["profile"]["grip_capacity"] = 500. if i % 2 == 0 else 600.
        row["reference_summary"] = {k: {"goal": k == preferred} for k in "ABCD"}
        if i >= 2:
            row["case"]["task"] = {"left_quality": .7, "right_quality": .9}
    return bank


def manifest(output="/unused", n=4):
    bank = benchmark(n)
    return {"benchmark": bank, "output_root": str(output), "artifact_root": "/unused-artifacts",
        "jobs": [list(j) for j in evaluation.job_matrix(bank)], "config": dict(evaluation.LIMITS),
        "checkpoints": {p: {"decisions": steps, "sha256": p + "-synthetic"} for p, steps in (("bc", 0), ("ppo", 256))},
        "scientific_tiers": evaluation.scientific_tiers(bank), "intervention_scope": "Synthetic, partial sensor ablations"}


def observation():
    obs = {k: np.zeros(shape, dtype=np.int8 if k in evaluation.old.BINARY_KEYS else np.float32)
           for k, shape in evaluation.old.SHAPES.items()}
    obs["action_mask"][:] = 1
    obs["observation_valid"][:] = 1
    obs["profile"][11:14] = [.543, .3, .7]
    obs["control"][:] = .125
    obs["hands"][:] = [.8, .1, .7, .15, 1., 1.]
    for row, (source, target, q) in enumerate((("left_hand", "left_reach_target", .9), ("right_hand", "reach_target", .7))):
        obs["contacts"][row, support.HOLD_IDS.index(source)] = 1
        for hold in (source, target):
            obs["holds"][support.HOLD_IDS.index(hold), 7] = q
            obs["holds"][support.HOLD_IDS.index(hold), 9] = 1
    return obs


def demos(*, overlap=False):
    obs = observation()
    if not overlap:
        obs["qvel"][0] = 1.
    return {k: np.repeat(v[None], 42, axis=0) for k, v in obs.items()}


def quality(intervals):
    return {"enabled": True, "available": True, "timestep_s": .002,
            "source": {"native_intervals": 1000, "fatigue_updates": 1000, "duration_s": 2.},
            "actions": {"native_intervals": intervals, "fatigue_updates": intervals, "duration_s": intervals * .002}}


def probabilities():
    p = np.zeros(37)
    p[[13, 5, 25]] = [.6, .3, .1]
    return p


def payload(obs):
    return {k: v.tolist() for k, v in obs.items()}


def native_result(rows):
    initial = {"contacts_valid": True, "contact_measurement_valid": True}
    episode = {"evidence_valid": True, "action_count": len(rows), "action_labels": [t["action_label"] for t in rows],
        "goal_reached": not rows[-1]["preexecution_rejection"], "return": float(len(rows)),
        "physical_failure": False, "large_fall": False, "pelvis_gain_m": .1, "com_gain_m": .08,
        "native_duration_s": .02 * len(rows), "native_intervals": sum(t["native_intervals"] for t in rows),
        "source_native_intervals": 1000, "source_duration_s": 2., "initial": initial, "final": initial}
    return {"complete": True, "source_valid": True, "source": {"source_native_steps": 1000, "initial": initial},
            "traces": rows, "episode": episode, "quality": quality(episode["native_intervals"])}


class FakeActor:
    instances = []

    def __init__(self, name, checkpoint):
        self.name, self.loaded_timesteps = name, checkpoint["decisions"]
        self.hashes, self.cache_hit, self.seen = {"actor_sha256": "actor", "critic_sha256": "critic"}, False, []
        self.model = SimpleNamespace(device=SimpleNamespace(type="cpu"), get_env=lambda: None,
            observation_space=SimpleNamespace(contains=lambda obs: True), learn=Mock(side_effect=AssertionError("No training")))
        self.instances.append(self)

    def start_episode(self, seed):
        self.seed = seed

    def act(self, obs, mask):
        action = (13, 25, 5)[len(self.seen) % 3]
        self.seen.append(copy.deepcopy(obs))
        return action, evaluation.old.probability_diagnostics(probabilities(), mask)


def fake_execute(case, chooser, *, output, seed, timestep, transform, stop_on_rejection, max_requests, label, reject=False):
    assert isinstance(case, dict) and case["scope"] == "held_out"
    assert output.suffix == ".json" and timestep == .002 and not stop_on_rejection and max_requests == 12
    env = SimpleNamespace(observation_space=SimpleNamespace(contains=lambda obs: True), wait_action=36,
        _native_steps=1000, _updates=1000, quality=quality(0),
        env=SimpleNamespace(unwrapped=SimpleNamespace(initial_static={"success": True})),
        action_index=lambda limb, target: {("RIGHT_HAND", "reach_target"): 13, ("LEFT_HAND", "left_reach_target"): 5,
            ("LEFT_FOOT", "foot_target"): 25, ("RIGHT_FOOT", "right_foot_target"): 35}[(limb.value, target)])
    rows = []
    count = 12 if reject else 3
    for i in range(count):
        raw = observation()
        changed = transform(raw)
        mask = raw["action_mask"].astype(bool)
        action = chooser(changed, mask, env, i)
        rows.append({"action_index": action, "action_label": {13: "RIGHT_HAND:reach_target", 25: "LEFT_FOOT:foot_target",
            5: "LEFT_HAND:left_reach_target", 35: "RIGHT_FOOT:right_foot_target", 36: "WAIT"}[action],
            "native_intervals": 0 if reject else 10, "terminated": i == count - 1, "truncated": False,
            "preexecution_rejection": reject, "physical_failure": False, "transfer_success": not reject,
            "status": "LOCAL_REFERENCE_REJECTION" if reject else "SUCCESS", "observation": payload(raw),
            "actor_observation": payload(changed), "mask": mask.tolist(), "post_execution": {"selected_candidate": "synthetic"}})
    return native_result(rows)


def seal(record):
    record.pop("payload_sha256", None)
    record["payload_sha256"] = evaluation.value_sha(record)
    return record


def saved_record(common, job):
    obs, mask = observation(), observation()["action_mask"].astype(bool)
    decisions, rows = [], []
    for i, action in enumerate((13, 25, 5)):
        diagnostic = evaluation.old.probability_diagnostics(probabilities(), mask)
        decisions.append({"raw_observation": payload(obs), "actor_observation": payload(obs), "mask": mask.tolist(),
            "action_index": action, "log_choice_probability": math.log(probabilities()[action]),
            "exact_demo_matches": [], **diagnostic})
        rows.append({"action_index": action, "action_label": ["RIGHT_HAND:reach_target", "LEFT_FOOT:foot_target", "LEFT_HAND:left_reach_target"][i],
            "native_intervals": 10, "terminated": i == 2, "truncated": False, "physical_failure": False,
            "preexecution_rejection": False, "transfer_success": True, "status": "SUCCESS",
            "observation": payload(obs), "actor_observation": payload(obs), "mask": mask.tolist(), "post_execution": {}})
    record = native_result(rows)
    record.update(identity=evaluation.identity(common, job), policy_decisions=decisions,
        checkpoint_loaded_timesteps=evaluation.identity(common, job)["checkpoint_decisions"],
        recipe_signature=evaluation.recipe_signature(rows, common["benchmark"]["recipe_definitions"]),
        preferred_recipe=True if common["benchmark"]["cases"][job[1]]["robust"]
            and common["benchmark"]["cases"][job[1]]["preferred_routes"] else None)
    return seal(record)


class DeclarationTests(unittest.TestCase):
    def test_exact_seven_arm_matrix_and_paired_shifted_seeds(self):
        bank = evaluation.validate_benchmark(benchmark())
        jobs = evaluation.job_matrix(bank)
        self.assertEqual(len(jobs), 100)
        self.assertEqual(len(set(jobs)), 100)
        self.assertEqual(sum(j[0] == "quality_only" for j in jobs), 4)
        self.assertFalse(any(j[0] in "ABCD" for j in jobs))
        common = manifest()
        for i in range(4):
            self.assertEqual({evaluation.identity(common, (a, i, 9401))["action_seed"] for a in evaluation.ARMS}, {9401 + 100003 * i})
        self.assertIs(evaluation.EvaluationPolicy, evaluation.old.EvaluationPolicy)

    def test_benchmark_fails_closed_without_dropping_inconclusive_nominees(self):
        self.assertFalse(evaluation.validate_benchmark(benchmark())["cases"][-1]["robust"])
        for kind in ("frozen", "ids", "recipes", "scope", "preferred", "sha", "too_many"):
            bad = benchmark()
            if kind == "frozen":
                bad["frozen"] = False
            elif kind == "ids":
                bad["case_ids"].reverse()
            elif kind == "recipes":
                bad["recipe_definitions"]["C"] = bad["recipe_definitions"]["A"]
            elif kind == "scope":
                bad["cases"][0]["case"]["scope"] = "training"
            elif kind == "preferred":
                bad["cases"][0]["preferred_routes"] = ["B"]
            elif kind == "sha":
                bad["config_sha256"] = "not-a-sha"
            else:
                bad["cases"].append(copy.deepcopy(bad["cases"][0]))
            with self.subTest(kind=kind), self.assertRaises((ValueError, TypeError)):
                evaluation.validate_benchmark(bad)

    def test_scientific_tiers_separate_profile_crossover_mirrors_and_quality(self):
        bank = crossover_benchmark()
        tiers = evaluation.scientific_tiers(bank)
        self.assertEqual(tiers["robust_profile_crossover_count"], 2)
        self.assertEqual(len(tiers["environment_mirror_discrimination"]), 2)
        bank["cases"] = bank["cases"][:2]
        bank["cases"][1]["case"]["profile"]["grip_capacity"] = 500.
        self.assertEqual(evaluation.scientific_tiers(bank)["robust_profile_crossover_count"], 0)
        for row in bank["cases"]:
            row["reference_summary"]["B"]["goal"] = True
        self.assertEqual(evaluation.scientific_tiers(bank)["tier"], "both_feasible_quality_comparison")

    def test_overlapping_quality_goal_sets_never_become_profile_crossover(self):
        bank = crossover_benchmark()
        bank["selection"]["rule"] = "quality_dominance"
        for row in bank["cases"]:
            row.update(mode="quality_dominance", validation_status="ROBUST_QUALITY_DOMINANCE")
            row["reference_summary"] = {k: {"goal": k in "AB"} for k in "ABCD"}
        tiers = evaluation.scientific_tiers(bank)
        self.assertEqual(tiers["robust_profile_crossover_count"], 0)
        self.assertEqual(tiers["tier"], "quality_preference_flip_overlapping_goals")
        self.assertEqual(len(tiers["same_environment_quality_preference_flips"]), 2)
        self.assertTrue(all(v == ["A", "B"] for v in tiers["nominal_goal_routes"].values()))

    def test_crossover_requires_full_goal_sets_and_validated_selection_anchors(self):
        for kind in ("shared_C", "empty_goal_set", "no_selection", "unvalidated_anchor", "nonopposing_contrast", "names_only"):
            bank = crossover_benchmark()
            if kind == "shared_C":
                for row in bank["cases"]:
                    row["reference_summary"]["C"]["goal"] = True
            elif kind == "empty_goal_set":
                bank["cases"][0]["reference_summary"]["A"]["goal"] = False
            elif kind == "no_selection":
                bank["selection"] = {}
            elif kind == "unvalidated_anchor":
                bank["cases"][0]["validation_status"] = "INCONCLUSIVE"
            elif kind == "nonopposing_contrast":
                bank["cases"][1]["selected_contrast_routes"] = ["B", "C"]
            else:
                for row in bank["cases"]:
                    row["case"]["profile"]["grip_capacity"] = 500.
            with self.subTest(kind=kind):
                self.assertEqual(evaluation.scientific_tiers(bank)["robust_profile_crossover_count"], 0)

    def test_exact_demo_overlap_uses_all_fourteen_original_dtype_fields(self):
        obs = observation()
        self.assertEqual(evaluation.demo_overlap(obs, demos(overlap=True)), list(range(42)))
        obs["qvel"][0] = np.nextafter(np.float32(0), np.float32(1))
        self.assertEqual(evaluation.demo_overlap(obs, demos(overlap=True)), [])
        obs = observation()
        obs["profile"][11] += np.float32(.001)
        self.assertEqual(evaluation.demo_overlap(obs, demos(overlap=True)), [])
        obs["case_id"] = "renaming-does-not-make-a-new-input"
        with self.assertRaisesRegex(RuntimeError, "original schema"):
            evaluation.demo_overlap(obs, demos())
        obs = observation()
        obs["control"] = obs["control"].astype(np.float64)
        with self.assertRaisesRegex(RuntimeError, "actor field"):
            evaluation.demo_overlap(obs, demos())

    def test_route_signatures_do_not_invent_A_from_shared_RH_prefix(self):
        row = {"action_label": "RIGHT_HAND:reach_target", "transfer_success": False,
               "preexecution_rejection": True, "physical_failure": False}
        signature = evaluation.recipe_signature([row] * 12, support.ROUTES)
        self.assertIsNone(signature["chosen_recipe"])
        self.assertEqual(signature["failed_prefix"], ["A", "C"])
        traces = [{"action_label": f"{l}:{t}", "transfer_success": True} for l, t in support.ROUTES["C"]]
        signature = evaluation.recipe_signature(traces, support.ROUTES)
        self.assertEqual(signature["exact_requests"], ["C"])
        traces.insert(1, {"action_label": "WAIT", "transfer_success": False})
        self.assertEqual(evaluation.recipe_signature(traces, support.ROUTES)["kind"], "successful_transfer_order")

    def test_import_is_lazy_and_does_not_select_a_native_or_training_protocol(self):
        code = ("import sys; from scripts import evaluate_adaptive_policies as e; "
                "assert not any(n in sys.modules for n in ('torch','numpy','mujoco','sb3_contrib')); "
                "assert e.os.environ['OPENBLAS_NUM_THREADS']=='1'")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=evaluation.ROOT,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "12"}, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_reused_actor_predict_is_stochastic_on_unchanged_37_mask(self):
        from contextlib import nullcontext
        obs = observation()
        mask = obs["action_mask"].astype(bool)
        tensor = SimpleNamespace(detach=lambda: tensor, cpu=lambda: tensor, numpy=lambda: probabilities())
        actor = evaluation.EvaluationPolicy("random")
        actor.model = SimpleNamespace(policy=SimpleNamespace(obs_to_tensor=lambda obs: (obs, None),
            get_distribution=lambda obs, action_masks: SimpleNamespace(distribution=SimpleNamespace(probs=tensor))),
            predict=Mock(return_value=(np.asarray(13), None)), learn=Mock(side_effect=AssertionError("No training")))
        with patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=nullcontext)}):
            action, diagnostic = actor.act(obs, mask)
        self.assertEqual(action, 13)
        self.assertEqual(len(diagnostic["masked_probabilities"]), 37)
        self.assertIs(actor.model.predict.call_args.args[0], obs)
        self.assertIs(actor.model.predict.call_args.kwargs["action_masks"], mask)
        self.assertFalse(actor.model.predict.call_args.kwargs["deterministic"])
        actor.model.learn.assert_not_called()


class EpisodeTests(unittest.TestCase):
    def run_episode(self, arm, *, overlap=False, reject=False, execute=None, labeled=True):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "episodes").mkdir()
            (root / "workers").mkdir()
            common, job = manifest(root), (arm, 1, 9402)
            if not labeled:
                common["benchmark"]["cases"][1].update(robust=False, preferred_routes=[], disfavored_routes=[])
            fake = lambda *a, **kw: fake_execute(*a, **kw, reject=reject)
            with patch.object(evaluation.old, "validate_freeze"), patch.object(evaluation.os, "chdir"), \
                    patch.object(evaluation, "EvaluationPolicy", FakeActor), \
                    patch.object(evaluation, "load_demos", return_value=demos(overlap=overlap)), \
                    patch.object(support, "execute_episode", side_effect=execute or fake) as native, \
                    patch.object(evaluation.old, "validate_loaded_model"), \
                    patch.dict(sys.modules, {"scripts.train_profile_bc": SimpleNamespace(policy_hashes=lambda model:
                        {"actor_sha256": "actor", "critic_sha256": "critic"})}):
                receipt = evaluation.evaluate_episode(common, job)
            path = root / "episodes" / f"{receipt['key']}.json"
            record = evaluation.resume_episode(path, evaluation.identity(common, job), receipt["file_sha256"])
            return record, native.call_args

    def test_all_six_learned_variants_preserve_raw_state_and_full_probabilities(self):
        for arm in evaluation.ARMS[:-1]:
            with self.subTest(arm=arm):
                record, call = self.run_episode(arm)
                self.assertTrue(record["complete"], record.get("error"))
                self.assertEqual(call.kwargs["seed"], 9402 + 100003)
                self.assertFalse(call.kwargs["stop_on_rejection"])
                event = record["policy_decisions"][0]
                raw, actor = event["raw_observation"], event["actor_observation"]
                self.assertEqual(raw, payload(observation()))
                self.assertEqual(len(event["masked_probabilities"]), 37)
                self.assertEqual(event["source_recipe_first_action_mass"], {"A": .6, "B": .3, "C": .6, "D": .3})
                self.assertAlmostEqual(event["source_A_B_sum"], .9)
                self.assertAlmostEqual(event["log_choice_probability"], math.log(.6))
                self.assertEqual(raw["control"], actor["control"])
                self.assertEqual(raw["holds"], actor["holds"])
                self.assertEqual(raw["action_mask"], actor["action_mask"])
                if "_true" in arm:
                    self.assertEqual(raw, actor)
                else:
                    np.testing.assert_array_equal(np.asarray(actor["profile"][11:]), np.asarray([.425, .5, .5], dtype=np.float32))
                    if "profile_only" in arm:
                        self.assertEqual(raw["hands"], actor["hands"])
                    else:
                        self.assertEqual(actor["hands"][0][0], 1.)
                        self.assertAlmostEqual(actor["hands"][0][1], 42.2 / 425., places=7)
                        self.assertAlmostEqual(actor["hands"][0][2], .9, places=6)
                FakeActor.instances[-1].model.learn.assert_not_called()

    def test_quality_only_scripts_B_from_visible_quality_without_actor(self):
        before = len(FakeActor.instances)
        record, _ = self.run_episode("quality_only")
        self.assertTrue(record["complete"], record.get("error"))
        self.assertEqual(record["recipe_signature"]["chosen_recipe"], "B")
        self.assertEqual(len(FakeActor.instances), before)

    def test_local_rejection_does_not_early_terminate_the_learned_baseline(self):
        record, _ = self.run_episode("bc_true", reject=True)
        self.assertTrue(record["complete"], record.get("error"))
        self.assertEqual(len(record["policy_decisions"]), 12)
        self.assertFalse(record["episode"]["goal_reached"])
        self.assertEqual(record["quality"]["actions"]["native_intervals"], 0)

    def test_inconclusive_case_emits_no_preference_label(self):
        record, _ = self.run_episode("bc_true", labeled=False)
        self.assertTrue(record["complete"], record.get("error"))
        self.assertEqual(record["recipe_signature"]["chosen_recipe"], "A")
        self.assertIsNone(record["preferred_recipe"])

    def test_exact_training_overlap_blocks_first_action_instead_of_replacing_case(self):
        record, _ = self.run_episode("ppo_true", overlap=True)
        self.assertFalse(record["complete"])
        self.assertTrue(record["held_out_claim_blocked"])
        self.assertEqual(record["exact_demo_matches"], list(range(42)))
        self.assertEqual(FakeActor.instances[-1].seen, [])

    def test_source_exception_is_unmeasured_not_a_global_physics_rejection(self):
        record, _ = self.run_episode("bc_true", execute=RuntimeError("arbitrary source failure"))
        self.assertFalse(record["complete"])
        self.assertIsNone(record["source_valid"])
        self.assertIsNone(record["source_admission"])

    def test_resume_requires_sha_payload_masks_probabilities_and_native_counts(self):
        common, job = manifest(), ("bc_true", 0, 9401)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "record.json"
            original = saved_record(common, job)
            evaluation.atomic_write(path, original, exclusive=True)
            with self.assertRaises(FileExistsError):
                evaluation.atomic_write(path, original, exclusive=True)
            with self.assertRaisesRegex(RuntimeError, "SHA"):
                evaluation.resume_episode(path, original["identity"], "wrong")
            for kind in ("payload", "mask", "probability", "native_count", "terminal", "oracle", "overlap"):
                bad = copy.deepcopy(original)
                if kind == "payload":
                    bad["episode"]["return"] += 1
                elif kind == "mask":
                    bad["policy_decisions"][0]["mask"][13] = False
                elif kind == "probability":
                    bad["policy_decisions"][0]["masked_probabilities"][13] = .2
                elif kind == "native_count":
                    bad["quality"]["source"]["native_intervals"] = 999
                elif kind == "terminal":
                    bad["traces"][-1]["terminated"] = False
                elif kind == "oracle":
                    bad["policy_decisions"][0]["actor_observation"]["route"] = "A"
                else:
                    bad["policy_decisions"][0]["exact_demo_matches"] = [0]
                if kind != "payload":
                    seal(bad)
                evaluation.atomic_write(path, bad)
                with self.subTest(kind=kind), self.assertRaises((RuntimeError, ValueError)):
                    evaluation.resume_episode(path, original["identity"], evaluation.file_sha(path))


class RunnerTests(unittest.TestCase):
    def study_fixture(self, root, study_name="adaptive-strategy-study"):
        """Persist a complete synthetic receipt tree; only measurement validation is mocked."""
        from scripts import validate_adaptive_strategies as study_driver
        study = root / "outputs" / study_name
        study.mkdir(parents=True)
        for name in ("scripts/evaluate_adaptive_policies.py", "tests/test_adaptive_policy_evaluation.py",
                     "scripts/strategy_support.py", "tests/test_strategy_support.py", "scripts/evaluation_support.py",
                     "scripts/evaluate_generalization.py", "scripts/validate_adaptive_strategies.py"):
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("# synthetic producer\n")
        cases = [{"id": f"p{family}-{side}", "category": "synthetic", "family_id": f"p{family}", "side": side,
                  "profile": {"name": f"profile-{family}", "grip_capacity": 543. + 20 * family,
                              "grip_fatigue_rate": .03, "grip_recovery_rate": .055},
                  "task": {"left_quality": q[0], "right_quality": q[1]}}
                 for family in range(6) for side, q in (("left", (.9, .7)), ("right", (.7, .9)))]
        config = root / "config.json"
        evaluation.atomic_write(config, {"cases": cases})
        discovery = {"config_path": str(config), "config": {"cases": cases}, "output_root": str(study), "seed": 9301,
            "active_source_root": str(root), "reference_producer": study_driver.REFERENCE_PRODUCER, "reference_schema_version": 2,
            "config_sha256": evaluation.file_sha(config), "files_sha256": {str(config): evaluation.file_sha(config)},
            "recipe_order": list("ABCD"), "recipe_definitions": copy.deepcopy(support.ROUTES),
            "novelty": {"nominal_values": [[c["profile"]["grip_capacity"], .03, .055,
                c["task"]["left_quality"], c["task"]["right_quality"]] for c in cases]}}
        evaluation.atomic_write(study / "manifest.json", discovery)
        (study / "records").mkdir()
        ledger = {"manifest_sha256": evaluation.value_sha(discovery), "max_native_total_s": 14400,
                  "errors": [], "wall_spent_s": 100., "wall_reserved_s": 0., "peak_rss_bytes": 1,
                  "phases": {}, "dispatched": {}}

        def persist_jobs(phase, selection=None):
            jobs = study_driver.job_specs(discovery, phase, selection)
            ledger["phases"][phase] = {"jobs": jobs, "jobs_sha256": evaluation.value_sha(jobs)}
            records = []
            for job in jobs:
                result = seal({"complete": True, "error": None, "case": job["case"], "source_valid": True,
                    "producer": discovery["reference_producer"], "schema_version": discovery["reference_schema_version"],
                    "source": {"source_native_steps": round(2. / job["timestep"])},
                    "episode": {"evidence_valid": True, "goal_reached": False, "physical_failure": False},
                    "traces": [{"transfer_success": False, "preexecution_rejection": True,
                        "physical_failure": False, "contact_invalid": False, "invalid_action": False}],
                    "quality": {"actions": {"completion_readiness": None, "metrics": {}, "hands": {}}}})
                record = seal({"job": job, "result": result, "manifest_sha256": evaluation.value_sha(discovery)})
                workspace = study / "jobs" / job["id"]
                workspace.mkdir(parents=True)
                evaluation.atomic_write(workspace / "native.json", result)
                path = study / "records" / f"{job['id']}.json"
                evaluation.atomic_write(path, record)
                ledger["dispatched"][job["id"]] = {"job": job, "phase": phase, "state": "recorded",
                                                       "file_sha256": evaluation.file_sha(path)}
                records.append(record)
            return records

        nominal = persist_jobs("discover")
        selection = study_driver.select_nominees(discovery, nominal)
        evaluation.atomic_write(study / "selection.json", selection)
        validation = persist_jobs("validate", selection)
        evaluation.atomic_write(study / "execution.json", seal(ledger))
        bank = study_driver.freeze_benchmark(discovery, selection, validation)
        evaluation.atomic_write(study / "benchmark.json", bank)
        return study, discovery

    @staticmethod
    def validate_synthetic_result(result, job):
        if (result.get("payload_sha256") != evaluation.value_sha({k: v for k, v in result.items() if k != "payload_sha256"})
                or result["source"]["source_native_steps"] != round(2. / job["timestep"])
                or result["case"] != job["case"] or result.get("complete") is not True):
            raise ValueError("Synthetic source/result mismatch")
        return result

    def test_versioned_study_root_accepts_exact_owner_without_relocation_or_fallback(self):
        with TemporaryDirectory() as folder, patch("os.fsync", return_value=None):
            root = Path(folder)
            prior = root / "outputs/adaptive-strategy-study"
            prior.mkdir(parents=True)
            evaluation.atomic_write(prior / "invalid-attempt.json", {"valid": False, "wall_spent_s": 138.64656002493575})
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation.old, "runtime_guard", return_value={}), \
                    patch.object(evaluation.old, "freeze_core", return_value={}), \
                    patch.object(evaluation.old, "freeze_artifacts", return_value=({"bc": {}, "ppo": {}}, [])), \
                    patch.object(evaluation.old, "validate_freeze"), \
                    patch("scripts.validate_adaptive_strategies.validate_reference_result", side_effect=self.validate_synthetic_result), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor")), \
                    patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No native")):
                study, discovery = self.study_fixture(root, "adaptive-strategy-study-v2")
                before = {str(p): evaluation.file_sha(p) for p in (root / "outputs").rglob("*.json")}
                common = evaluation.build_manifest(study / "benchmark.json", evaluation.old.ARTIFACT_ROOT,
                    root / "outputs/adaptive-strategy-policy-evaluation")
                self.assertEqual(common["benchmark_path"], str(study / "benchmark.json"))
                self.assertEqual(common["benchmark"], evaluation.read_json(study / "benchmark.json"))
                self.assertEqual(common["benchmark"]["reference_producer"], "adaptive_strategy_v2")
                self.assertEqual(common["config_sha256"], discovery["config_sha256"])
                self.assertEqual(len(common["benchmark"]["selection"]["nominal_records"]), 48)
                self.assertEqual(len(common["benchmark"]["validation_records"]), 20)
                self.assertEqual(before, {str(p): evaluation.file_sha(p) for p in (root / "outputs").rglob("*.json")})
                self.assertFalse((root / "outputs/adaptive-strategy-policy-evaluation").exists())
                (study / "benchmark.json").unlink()
                with self.assertRaises(FileNotFoundError):
                    evaluation.build_manifest(study / "benchmark.json", evaluation.old.ARTIFACT_ROOT,
                        root / "outputs/adaptive-strategy-policy-evaluation")

    def test_versioned_study_root_rejects_forged_owner_missing_prior_and_case_overrides(self):
        with TemporaryDirectory() as folder, patch("os.fsync", return_value=None):
            root = Path(folder)
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation.old, "runtime_guard", return_value={}), \
                    patch.object(evaluation.old, "freeze_core", return_value={}), \
                    patch.object(evaluation.old, "freeze_artifacts", return_value=({"bc": {}, "ppo": {}}, [])), \
                    patch.object(evaluation.old, "validate_freeze"), \
                    patch("scripts.validate_adaptive_strategies.validate_reference_result", side_effect=self.validate_synthetic_result), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor")):
                study, discovery = self.study_fixture(root, "adaptive-strategy-study-v2")
                original_config = evaluation.read_json(Path(discovery["config_path"]))
                original_benchmark = evaluation.read_json(study / "benchmark.json")
                for mode in ("relocated_owner", "foreign_project", "missing_prior", "embedded_case", "case_hash"):
                    with self.subTest(mode=mode):
                        forged = copy.deepcopy(discovery)
                        ledger = evaluation.read_json(study / "execution.json")
                        entry = next(iter(ledger["dispatched"].values()))
                        receipt = study / "records" / f"{entry['job']['id']}.json"
                        original_receipt = evaluation.read_json(receipt)
                        if mode == "relocated_owner":
                            forged["output_root"] = str(root / "outputs/adaptive-strategy-study")
                        elif mode == "foreign_project":
                            forged["active_source_root"] = str(root / "other-project")
                        elif mode == "missing_prior":
                            from scripts import validate_adaptive_strategies as study_driver
                            forged["config"]["restart_of"] = {"manifest": str(root / "outputs/adaptive-strategy-study/manifest.json"),
                                "execution": str(root / "outputs/adaptive-strategy-study/execution.json"),
                                "producer_commit": study_driver.RESTART_PRODUCER_COMMIT, "reason": study_driver.RESTART_REASON}
                            evaluation.atomic_write(Path(forged["config_path"]), forged["config"])
                            forged["config_sha256"] = evaluation.file_sha(Path(forged["config_path"]))
                            altered_benchmark = copy.deepcopy(original_benchmark)
                            altered_benchmark.update(config_sha256=forged["config_sha256"], manifest_sha256=evaluation.value_sha(forged))
                            evaluation.atomic_write(study / "benchmark.json", altered_benchmark)
                        elif mode == "embedded_case":
                            forged["config"]["cases"][0]["profile"]["grip_capacity"] += 1.
                        else:
                            changed = copy.deepcopy(original_receipt)
                            changed["job"]["case_sha256"] = "0" * 64
                            evaluation.atomic_write(receipt, seal(changed))
                            entry["file_sha256"] = evaluation.file_sha(receipt)
                            evaluation.atomic_write(study / "execution.json", seal(ledger))
                        evaluation.atomic_write(study / "manifest.json", forged)
                        expected = FileNotFoundError if mode == "missing_prior" else (ValueError, RuntimeError, OSError)
                        with self.assertRaises(expected):
                            evaluation.build_manifest(study / "benchmark.json", evaluation.old.ARTIFACT_ROOT,
                                root / "outputs/adaptive-strategy-policy-evaluation")
                        evaluation.atomic_write(study / "manifest.json", discovery)
                        evaluation.atomic_write(study / "benchmark.json", original_benchmark)
                        evaluation.atomic_write(Path(discovery["config_path"]), original_config)
                        evaluation.atomic_write(receipt, original_receipt)
                        entry["file_sha256"] = evaluation.file_sha(receipt)
                        evaluation.atomic_write(study / "execution.json", seal(ledger))
                for path in (root / "outputs/adaptive-strategy-study-v2/nested/benchmark.json",
                             root / "outputs/adaptive-strategy-study-forged/nested/benchmark.json",
                             root / "outputs/unrelated/benchmark.json", root / "outputs/adaptive-strategy-studyv2/benchmark.json",
                             root / "other-root/outputs/adaptive-strategy-study-v2/benchmark.json"):
                    with self.subTest(path=path), self.assertRaisesRegex(ValueError, "direct active|escapes"):
                        evaluation.build_manifest(path, evaluation.old.ARTIFACT_ROOT,
                            root / "outputs/adaptive-strategy-policy-evaluation")
                self.assertFalse((root / "outputs/adaptive-strategy-policy-evaluation").exists())

    def test_manifest_binds_discovery_config_support_sources_and_old_archives_before_actors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation.old, "runtime_guard", return_value={}), \
                    patch.object(evaluation.old, "freeze_core", return_value={}), \
                    patch.object(evaluation.old, "freeze_artifacts", return_value=({"bc": {"decisions": 0}, "ppo": {"decisions": 256}}, [])), \
                    patch.object(evaluation.old, "validate_freeze"), \
                    patch("scripts.validate_adaptive_strategies.validate_reference_result", side_effect=self.validate_synthetic_result), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor during planning")):
                study, discovery = self.study_fixture(root)
                common = evaluation.build_manifest(study / "benchmark.json", evaluation.old.ARTIFACT_ROOT,
                    root / "outputs/adaptive-strategy-policy-evaluation")
            config = Path(discovery["config_path"])
            self.assertEqual(common["config_sha256"], evaluation.file_sha(config))
            self.assertEqual(common["benchmark_sha256"], evaluation.file_sha(study / "benchmark.json"))
            self.assertIn(str(root / "tests/test_adaptive_policy_evaluation.py"), common["files_sha256"])
            self.assertIn(str(root / "scripts/strategy_support.py"), common["files_sha256"])
            self.assertEqual(set(common["checkpoints"]), {"bc", "ppo"})
            self.assertEqual(len(common["benchmark"]["selection"]["nominal_records"]), 48)
            self.assertEqual(len(common["benchmark"]["validation_records"]), 20)
            native = next((study / "jobs").glob("*/native.json"))
            self.assertEqual(common["files_sha256"][str(native)], evaluation.file_sha(native))
            (root / "scripts/strategy_support.py").write_text("# changed sensor intervention\n")
            with patch.object(evaluation.old, "runtime_guard", return_value={}), self.assertRaisesRegex(RuntimeError, "Frozen input changed"):
                evaluation.old.validate_freeze(common)

    def test_corrupt_reference_files_receipts_or_embedded_summaries_block_planning(self):
        modes = ("missing_discovery", "missing_validation", "outer_sha", "outer_payload", "job_id", "manifest_id",
                 "source_result", "result_payload", "missing_native", "changed_native", "native_encoding",
                 "persisted_selection", "embedded_nominal", "embedded_validation", "benchmark_summary", "ledger_payload")
        for mode in modes:
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                root = Path(folder)
                with patch.object(evaluation, "ROOT", root), patch.object(evaluation.old, "runtime_guard", return_value={}), \
                        patch.object(evaluation.old, "freeze_core", return_value={}), \
                        patch.object(evaluation.old, "freeze_artifacts", return_value=({"bc": {}, "ppo": {}}, [])), \
                        patch.object(evaluation.old, "validate_freeze"), \
                        patch("scripts.validate_adaptive_strategies.validate_reference_result", side_effect=self.validate_synthetic_result), \
                        patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor")):
                    study, discovery = self.study_fixture(root)
                    ledger = evaluation.read_json(study / "execution.json")
                    entry = next(e for e in ledger["dispatched"].values() if e["phase"] == ("validate" if mode == "missing_validation" else "discover"))
                    key = entry["job"]["id"]
                    record_path = study / "records" / f"{key}.json"
                    record = evaluation.read_json(record_path)
                    native = study / "jobs" / key / "native.json"
                    bank = evaluation.read_json(study / "benchmark.json")
                    if mode in ("missing_discovery", "missing_validation"):
                        record_path.unlink()
                    elif mode in ("outer_sha", "outer_payload", "job_id", "manifest_id", "source_result", "result_payload"):
                        if mode in ("outer_sha", "outer_payload", "source_result"):
                            record["result"]["source"]["source_native_steps"] -= 1
                        elif mode == "job_id":
                            record["job"]["id"] = "foreign-job"
                        elif mode == "manifest_id":
                            record["manifest_sha256"] = "foreign-manifest"
                        else:
                            record["result"]["payload_sha256"] = "wrong-result-payload"
                        if mode != "outer_payload":
                            if mode not in ("result_payload", "job_id", "manifest_id"):
                                seal(record["result"])
                            seal(record)
                        evaluation.atomic_write(record_path, record)
                        if mode != "outer_sha":
                            entry["file_sha256"] = evaluation.file_sha(record_path)
                            evaluation.atomic_write(study / "execution.json", seal(ledger))
                    elif mode == "missing_native":
                        native.unlink()
                    elif mode == "changed_native":
                        value = evaluation.read_json(native)
                        value["source"]["source_native_steps"] -= 1
                        evaluation.atomic_write(native, seal(value))
                    elif mode == "native_encoding":
                        evaluation.atomic_write(native, json.dumps(evaluation.read_json(native), separators=(",", ":")), text=True)
                    elif mode == "persisted_selection":
                        selection = evaluation.read_json(study / "selection.json")
                        selection["rule"] = "foreign-selection"
                        evaluation.atomic_write(study / "selection.json", selection)
                    elif mode == "embedded_nominal":
                        bank["selection"]["nominal_records"][0]["result"]["episode"]["goal_reached"] = True
                    elif mode == "embedded_validation":
                        bank["validation_records"][0]["result"]["episode"]["goal_reached"] = True
                    elif mode == "benchmark_summary":
                        bank["cases"][0]["reference_summary"]["A"]["goal"] = True
                    else:
                        ledger["payload_sha256"] = "wrong-ledger-payload"
                        evaluation.atomic_write(study / "execution.json", ledger)
                    evaluation.atomic_write(study / "benchmark.json", bank)
                    with self.assertRaises((OSError, ValueError, RuntimeError)):
                        evaluation.build_manifest(study / "benchmark.json", evaluation.old.ARTIFACT_ROOT,
                            root / "outputs/adaptive-strategy-policy-evaluation")
                    self.assertFalse((root / "outputs/adaptive-strategy-policy-evaluation").exists())

    def test_hung_tasks_are_bounded_and_retained_as_incomplete_after_shutdown(self):
        class Pool:
            def submit(self, *args):
                future = Future()
                future.set_running_or_notify_cancel()
                return future
        for mode in ("timeout", "rss", "reserve"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                root, clock = Path(folder), [0.]
                (root / "episodes").mkdir()
                common = manifest(root)
                ledger = {"wall_spent_s": 0., "wall_reserved_s": 10800., "peak_rss_bytes": 0, "errors": [], "dispatched": {}}
                def poll(futures, **kwargs):
                    self.assertEqual(len(futures), 4)
                    clock[0] = 1800. if mode == "timeout" else 10740. if mode == "reserve" else 1.
                    return set(), set(futures)
                with patch.object(evaluation, "ProcessPoolExecutor", return_value=Pool()) as factory, \
                        patch.object(evaluation, "wait", side_effect=poll), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation.old, "validate_freeze"), \
                        patch.object(evaluation.old, "process_tree_rss", side_effect=lambda: {"rss_bytes": 9 * 1024**3 if mode == "rss" and clock[0] else 1}), \
                        patch.object(evaluation.old, "shutdown_pool", return_value=[]) as shutdown:
                    errors = evaluation.collect_episodes(common, evaluation.job_matrix(common["benchmark"])[:4], ledger, 0.)
                self.assertTrue(errors)
                self.assertEqual(factory.call_args.kwargs["max_workers"], 4)
                self.assertEqual(factory.call_args.kwargs["mp_context"].get_start_method(), "spawn")
                self.assertTrue(shutdown.call_args.kwargs["abort"])
                self.assertEqual(shutdown.call_args.kwargs["grace_s"], 5.)
                for entry in ledger["dispatched"].values():
                    job = tuple(entry["job"])
                    record = evaluation.resume_episode(root / "episodes" / f"{evaluation.old.episode_key(job)}.json",
                        evaluation.identity(common, job), entry["file_sha256"])
                    self.assertFalse(record["complete"])
                    self.assertIsNone(record["source_valid"])

    def test_persistence_spending_reserve_prevents_dispatch(self):
        with TemporaryDirectory() as folder:
            root, clock = Path(folder), [0.]
            (root / "episodes").mkdir()
            common = manifest(root)
            ledger = {"wall_spent_s": 0., "wall_reserved_s": 10800., "peak_rss_bytes": 0, "errors": [], "dispatched": {}}
            original = evaluation.old.write_execution
            def persist(path, value):
                original(path, value)
                clock[0] = 10800.
            pool = SimpleNamespace(submit=Mock(side_effect=AssertionError("No native submit")))
            with patch.object(evaluation, "ProcessPoolExecutor", return_value=pool), \
                    patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(evaluation.old, "write_execution", side_effect=persist), \
                    patch.object(evaluation.old, "validate_freeze"), \
                    patch.object(evaluation.old, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation.old, "shutdown_pool", return_value=[]):
                errors = evaluation.collect_episodes(common, evaluation.job_matrix(common["benchmark"]), ledger, 0.)
            pool.submit.assert_not_called()
            self.assertIn("three-hour", errors[0])

    def test_slow_hash_verification_is_charged_before_each_submit(self):
        for mode in ("wall", "rss"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                root, clock, checks = Path(folder), [0.], [0]
                (root / "episodes").mkdir()
                common = manifest(root)
                ledger = {"wall_spent_s": 0., "wall_reserved_s": 10800., "peak_rss_bytes": 0, "errors": [], "dispatched": {}}
                def verify(*args, **kwargs):
                    checks[0] += 1
                    if checks[0] == 3:
                        clock[0] = 10740. if mode == "wall" else 1.
                pool = SimpleNamespace(submit=Mock(side_effect=AssertionError("Verification already exhausted the budget")))
                with patch.object(evaluation, "ProcessPoolExecutor", return_value=pool), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation.old, "validate_freeze", side_effect=verify), \
                        patch.object(evaluation.old, "process_tree_rss", side_effect=lambda: {"rss_bytes":
                            9 * 1024**3 if mode == "rss" and clock[0] else 1}), \
                        patch.object(evaluation.old, "shutdown_pool", return_value=[]) as shutdown:
                    errors = evaluation.collect_episodes(common, evaluation.job_matrix(common["benchmark"]), ledger, 0.)
                pool.submit.assert_not_called()
                self.assertEqual(checks[0], 3)
                self.assertIn("three-hour" if mode == "wall" else "RSS", errors[0])
                self.assertTrue(shutdown.call_args.kwargs["abort"])

    def test_watchdog_counts_hash_verification_time_for_running_workers(self):
        with TemporaryDirectory() as folder:
            root, clock, polled, futures = Path(folder), [0.], [False], []
            (root / "episodes").mkdir()
            common = manifest(root)
            ledger = {"wall_spent_s": 0., "wall_reserved_s": 10800., "peak_rss_bytes": 0, "errors": [], "dispatched": {}}
            def submit(*args):
                future = Future()
                future.set_running_or_notify_cancel()
                futures.append(future)
                return future
            def poll(*args, **kwargs):
                polled[0] = True
                return set(), set(futures)
            def verify(*args, **kwargs):
                if polled[0]:
                    clock[0] = 1800.
            with patch.object(evaluation, "ProcessPoolExecutor", return_value=SimpleNamespace(submit=submit)), \
                    patch.object(evaluation, "wait", side_effect=poll), \
                    patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(evaluation.old, "validate_freeze", side_effect=verify), \
                    patch.object(evaluation.old, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation.old, "shutdown_pool", return_value=[]) as shutdown:
                errors = evaluation.collect_episodes(common, evaluation.job_matrix(common["benchmark"])[:4], ledger, 0.)
            self.assertIn("1800-second", errors[0])
            self.assertEqual(set(shutdown.call_args.args[1]), set(futures))
            self.assertTrue(shutdown.call_args.kwargs["abort"])

    def test_each_receipt_persistence_rechecks_budget_with_another_worker_pending(self):
        with TemporaryDirectory() as folder:
            root, clock, persisted = Path(folder), [0.], [0]
            (root / "episodes").mkdir()
            common = manifest(root)
            jobs = evaluation.job_matrix(common["benchmark"])[:4]
            receipts = []
            for job in jobs[:3]:
                path = root / "episodes" / f"{evaluation.old.episode_key(job)}.json"
                evaluation.atomic_write(path, saved_record(common, job))
                receipts.append({"key": evaluation.old.episode_key(job), "file_sha256": evaluation.file_sha(path), "complete": True})
            futures = []
            def submit(*args):
                future = Future()
                if len(futures) < 3:
                    future.set_result(receipts[len(futures)])
                else:
                    future.set_running_or_notify_cancel()
                futures.append(future)
                return future
            ledger = {"wall_spent_s": 10720., "wall_reserved_s": 80., "peak_rss_bytes": 0, "errors": [], "dispatched": {}}
            original = evaluation.old.write_execution
            def persist(path, value):
                original(path, value)
                count = sum(e["state"] == "recorded" for e in value["dispatched"].values())
                if not value["errors"] and count > persisted[0]:
                    persisted[0] = count
                    clock[0] += 35.
            with patch.object(evaluation, "ProcessPoolExecutor", return_value=SimpleNamespace(submit=submit)), \
                    patch.object(evaluation, "wait", side_effect=lambda *a, **kw: (futures[:3], futures[3:])), \
                    patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(evaluation.old, "write_execution", side_effect=persist), \
                    patch.object(evaluation.old, "validate_freeze"), \
                    patch.object(evaluation.old, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation.old, "shutdown_pool", return_value=[]) as shutdown:
                errors = evaluation.collect_episodes(common, jobs, ledger, 0.)
            self.assertEqual(persisted[0], 1)
            self.assertIn("reserve", errors[0])
            self.assertIn(futures[3], shutdown.call_args.args[1])
            self.assertFalse(futures[3].done())

    def completed_policy_fixture(self, root, base=10700.):
        output = root / "outputs/adaptive-strategy-policy-evaluation-future"
        (output / "episodes").mkdir(parents=True)
        common = manifest(output, n=1)
        common.update(publication_protocol="prepaid_final_io_v2", completion_file="execution.json",
                      final_ledger_io_allowance_s=evaluation.FINAL_IO_ALLOWANCE_S)
        evaluation.atomic_write(output / "manifest.json", common)
        ledger = {"manifest_sha256": evaluation.value_sha(common), "wall_spent_s": base, "wall_reserved_s": 0.,
                  "peak_rss_bytes": 1, "errors": [], "dispatched": {}}
        for job in evaluation.job_matrix(common["benchmark"]):
            key = evaluation.old.episode_key(job)
            path = output / "episodes" / f"{key}.json"
            evaluation.atomic_write(path, saved_record(common, job))
            ledger["dispatched"][key] = {"job": list(job), "state": "recorded", "file_sha256": evaluation.file_sha(path)}
        evaluation.old.write_execution(output / "execution.json", ledger)
        return output, common

    def test_final_wall_includes_resume_preflight_publication_and_timing_seal(self):
        successful = {"report_2s", "report_20s", "completion_20s", "within_budget"}
        for mode in (*sorted(successful), "report_61s", "completion_61s", "seal_rss", "seal_failure",
                     "failed_correction", "precharge_crossing", "deadline_crossing"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                root, clock, reports, ledger_delayed = Path(folder), [0.], [0], [False]
                base = 10730. if mode == "precharge_crossing" else 10700.
                output, common = self.completed_policy_fixture(root, base)
                original = evaluation.atomic_write
                def publish(path, value, **kwargs):
                    if path.name == "report.json":
                        reports[0] += 1
                        prepaid = evaluation.read_json(output / "execution.json")
                        self.assertEqual(prepaid["charged_wall_s"], prepaid["wall_spent_s"])
                        self.assertGreaterEqual(prepaid["wall_spent_s"] + prepaid["wall_reserved_s"], 10800.)
                        if prepaid["publication_state"] == "pending":
                            self.assertEqual(prepaid["wall_spent_s"], prepaid["observed_pre_final_io"] + evaluation.RESERVE_S)
                            self.assertIsNone(value["resources"]["actual_observed_final_io"])
                        if mode == "failed_correction" or mode == "seal_failure" and reports[0] == 1:
                            raise OSError("synthetic timing-seal fsync failure")
                    original(path, value, **kwargs)
                    if path.name == "report.json" and reports[0] == 1:
                        clock[0] += {"report_2s": 2., "report_20s": 20., "report_61s": 61.,
                                     "deadline_crossing": 101.}.get(mode, 0.)
                original_ledger = evaluation.old.write_execution
                def persist(path, value):
                    original_ledger(path, value)
                    if mode.startswith("completion_") and value.get("publication_state") == "complete" and not ledger_delayed[0]:
                        ledger_delayed[0] = True
                        clock[0] += 20. if mode == "completion_20s" else 61.
                def verify(*args, **kwargs):
                    clock[0] = max(clock[0], 17.)
                with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "build_manifest", return_value=common), \
                        patch.object(evaluation.old, "validate_freeze", side_effect=verify), \
                        patch.object(evaluation, "atomic_write", side_effect=publish), \
                        patch.object(evaluation.old, "write_execution", side_effect=persist), \
                        patch.object(evaluation.old, "process_tree_rss", side_effect=lambda: {"rss_bytes":
                            9 * 1024**3 if mode == "seal_rss" and reports[0] >= 1 else 1}), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation, "collect_episodes", side_effect=AssertionError("No replay")), \
                        patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor query")), \
                        patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    status = evaluation.main(["--artifact-root", str(evaluation.old.ARTIFACT_ROOT), "--output", str(output),
                                              "--resume", "--authorize-native"])
                final_ledger = evaluation.read_json(output / "execution.json")
                success = mode in successful
                self.assertEqual(status, 0 if success else 1, stderr.getvalue())
                self.assertEqual(final_ledger["final_io_allowance_s"], evaluation.RESERVE_S)
                self.assertEqual(final_ledger["observed_pre_final_io"], base + 17.)
                self.assertEqual(final_ledger["publication_state"], "complete" if success else "failed")
                self.assertEqual(final_ledger["charged_wall_s"], final_ledger["wall_spent_s"])
                if success:
                    self.assertEqual(reports[0], 1)
                    self.assertEqual(final_ledger["wall_spent_s"], base + 17. + evaluation.RESERVE_S)
                    self.assertEqual(final_ledger["actual_observed_final_io"], {"report_2s": 2., "report_20s": 20.}.get(mode, 0.))
                    self.assertIn("excludes completion-ledger", final_ledger["actual_observed_final_io_scope"])
                else:
                    self.assertGreaterEqual(final_ledger["wall_spent_s"], max(10800., base + clock[0]))
                self.assertEqual(final_ledger["wall_reserved_s"], 0.)
                self.assertEqual((output / "execution.lock").exists(), mode == "failed_correction")
                if mode != "failed_correction":
                    report = evaluation.read_json(output / "report.json")
                    self.assertEqual(report["complete"], success)
                    self.assertEqual(report["completion_file"], "execution.json")
                    self.assertEqual(final_ledger["report_sha256"], evaluation.file_sha(output / "report.json"))
                    self.assertEqual(report["resources"]["wall_spent_s"], final_ledger["wall_spent_s"])

    def test_resume_never_refunds_prepaid_or_uncertain_final_io(self):
        with TemporaryDirectory() as folder:
            root, clock = Path(folder), [0.]
            output, common = self.completed_policy_fixture(root, base=10400.)
            original = evaluation.atomic_write
            def publish(path, value, **kwargs):
                original(path, value, **kwargs)
                if path.name == "report.json":
                    clock[0] += 2.
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "build_manifest", return_value=common), \
                    patch.object(evaluation.old, "validate_freeze"), patch.object(evaluation, "atomic_write", side_effect=publish), \
                    patch.object(evaluation.old, "process_tree_rss", return_value={"rss_bytes": 1}), \
                    patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(evaluation, "collect_episodes", side_effect=AssertionError("No replay")), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No actor query")):
                args = ["--artifact-root", str(evaluation.old.ARTIFACT_ROOT), "--output", str(output), "--resume", "--authorize-native"]
                for expected in (10460., 10520.):
                    self.assertEqual(evaluation.main(args), 0)
                    ledger = evaluation.read_json(output / "execution.json")
                    self.assertEqual(ledger["wall_spent_s"], expected)
                    self.assertEqual(ledger["actual_observed_final_io"], 2.)
                ledger.update(publication_state="pending", wall_reserved_s=10800. - ledger["wall_spent_s"])
                evaluation.old.write_execution(output / "execution.json", ledger)
                self.assertEqual(evaluation.main(args), 1)
            spent = evaluation.read_json(output / "execution.json")
            self.assertGreaterEqual(spent["wall_spent_s"], 10800.)
            self.assertFalse(evaluation.read_json(output / "report.json")["complete"])

    def test_frozen_historical_output_is_refused_without_rewrite_or_resume(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "outputs/adaptive-strategy-policy-evaluation"
            output.mkdir(parents=True)
            evaluation.atomic_write(output / "manifest.json", {"producer_commit": "6e03a90", "final_ledger_io_allowance_s": 1.})
            evaluation.atomic_write(output / "execution.json", {"wall_spent_s": 10800., "wall_reserved_s": 0.})
            evaluation.atomic_write(output / "report.json", {"complete": False, "error": "Historical one-second seal failed"})
            before = {p.name: evaluation.file_sha(p) for p in output.iterdir()}
            proposed = manifest(output, n=1)
            proposed.update(publication_protocol="prepaid_final_io_v2", final_ledger_io_allowance_s=evaluation.RESERVE_S)
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "build_manifest", return_value=proposed), \
                    patch.object(evaluation, "finalize_report", side_effect=AssertionError("No historical republication")), \
                    patch.object(evaluation, "collect_episodes", side_effect=AssertionError("No historical resume")), \
                    patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(evaluation.main(["--artifact-root", str(evaluation.old.ARTIFACT_ROOT), "--resume", "--authorize-native"]), 1)
            self.assertEqual(before, {p.name: evaluation.file_sha(p) for p in output.iterdir()})

    def test_report_retains_every_nominee_and_explains_nonadaptive_rule_matches(self):
        common = manifest()
        records = [saved_record(common, j) for j in evaluation.job_matrix(common["benchmark"])]
        report = evaluation.summarize(common, records)
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["candidates"]), 4)
        self.assertEqual(len(report["per_case_policies"]), 28)
        self.assertIn("No incremental profile benefit", report["incremental_profile_benefit"])
        self.assertFalse(report["global_infeasibility_claimed"])
        for cell in report["per_case_policies"]:
            if cell["case_id"] == common["benchmark"]["case_ids"][-1]:
                self.assertEqual(cell["preferred_recipe_labeled_denominator"], 0)
                self.assertIsNone(cell["preferred_recipe_rate"])
            else:
                self.assertEqual(cell["preferred_recipe_labeled_denominator"], cell["planned_n"])
                self.assertEqual(cell["preferred_recipe_rate"], 1.)
        records[-1].update(complete=False, error="timeout")
        self.assertFalse(evaluation.summarize(common, records)["complete"])
        self.assertEqual(len(evaluation.summarize(common, [])["candidates"]), 4)
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            evaluation.summarize(common, records + [records[0]])

    def test_cli_requires_authorization_and_frozen_benchmark_before_new_outputs(self):
        with patch.object(evaluation, "build_manifest", side_effect=AssertionError("No preflight")), \
                patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(evaluation.main(["--artifact-root", str(evaluation.old.ARTIFACT_ROOT)]), 1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "outputs").mkdir()
            output = root / "outputs/adaptive-strategy-policy-evaluation"
            args = ["--artifact-root", str(evaluation.old.ARTIFACT_ROOT), "--plan"]
            with patch.object(evaluation, "ROOT", root), patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(evaluation.main(args), 1)
                self.assertFalse(output.exists())
            common = manifest(output)
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation, "build_manifest", return_value=common), \
                    patch.object(evaluation.old, "validate_freeze"), \
                    patch.object(evaluation, "EvaluationPolicy", side_effect=AssertionError("No model")), \
                    patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No pool")), \
                    patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(evaluation.main(args), 0)
                first = (output / "manifest.json").read_bytes()
                self.assertEqual(evaluation.main(args), 0)
                self.assertEqual((output / "manifest.json").read_bytes(), first)
                self.assertIn('"checkpoint_models_loaded": 0', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
