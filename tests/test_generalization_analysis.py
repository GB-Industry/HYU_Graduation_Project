"""Fast synthetic offline checks; no native constructors, stepping or training."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import analyze_generalization as analysis
from scripts import probe_profile_policy as probe


def targets():
    return [{"profile": [.55, .42, .3, .31, .27, .42, .4, 1., 1., 1., 1., g, f, r],
             "left_quality": left, "right_quality": right}
            for g, f, r, left, right in ((.6375, .3, .55, 1., .3), (.6375, .3, .55, .3, 1.),
                (.85, .5, .2, 1., .3), (.425, .1, 1., .3, 1.), (.3825, .5, .2, 1., .3),
                (.425, .6, 1., .3, 1.), (.425, .5, .2, .65, .45), (.425, .5, .2, .45, .65))]


def observation(target=None):
    target = target or targets()[0]
    obs = {k: np.zeros(shape, dtype=np.int8 if k in probe.BINARY_KEYS else np.float32)
           for k, shape in probe.SHAPES.items()}
    obs["profile"][:] = target["profile"]
    obs["progress"][3] = obs["observation_valid"][0] = 1
    obs["action_mask"][[probe.LEFT_UPPER, probe.RIGHT_UPPER, 36]] = 1
    for row, hold in enumerate((1, 3, 0, 2)):
        obs["contacts"][row, hold] = 1
    for key in ("qpos", "qvel", "warmstart", "control", "control_reference", "motor_limits", "feet"):
        obs[key][:] = np.arange(obs[key].size).reshape(obs[key].shape) / 7.
    obs["holds"][:, 0] = 999.  # Quality side must come from IDs, not x coordinates.
    obs["holds"][:, 7] = 1
    for hold in (*probe.QUALITY_SIDES, "unreachable_target"):
        obs["holds"][probe.HOLD_IDS.index(hold), 9] = 1
    for hold, side in probe.QUALITY_SIDES.items():
        obs["holds"][probe.HOLD_IDS.index(hold), 7] = target[f"{side}_quality"]
    grip = float(obs["profile"][11]) * 1000.
    for row, hold in enumerate((1, 3)):
        stamina, load = .8 - row * .1, 30. + row * 5.
        capacity = grip * stamina * float(obs["holds"][hold, 7])
        obs["hands"][row] = stamina, load / grip, capacity / grip, load / capacity, 1., 1.
    return obs


def probabilities(model, obs, mask):
    p = np.zeros(37)
    left = float(obs["holds"][1, 7])
    p[[probe.LEFT_UPPER, probe.RIGHT_UPPER, 36]] = (.8 * left, .9 - .8 * left, .1)
    return p


def moments(values):
    a = np.asarray(values, dtype=float)
    return {"samples": len(a), "sum": a.sum(axis=0).tolist(), "rms": np.sqrt(np.mean(a * a, axis=0)).tolist(),
            "min": a.min(axis=0).tolist(), "max_abs": np.abs(a).max(axis=0).tolist()}


class MatchedTests(unittest.TestCase):
    def test_exact_frozen_fields_load_capacity_and_input_immutability(self):
        original = observation()
        before = probe.observation_sha(original)
        changed, evidence = probe.counterfactual(original, targets()[7])
        self.assertTrue(evidence["admissible"])
        for key in probe.FROZEN_KEYS:
            self.assertEqual(original[key].tobytes(), changed[key].tobytes(), key)
        self.assertEqual(original["profile"][:11].tobytes(), changed["profile"][:11].tobytes())
        self.assertEqual(original["hands"][:, [0, 4, 5]].tobytes(), changed["hands"][:, [0, 4, 5]].tobytes())
        allowed = original["holds"].copy()
        for hold, side in probe.QUALITY_SIDES.items():
            allowed[probe.HOLD_IDS.index(hold), 7] = targets()[7][f"{side}_quality"]
        self.assertEqual(allowed.tobytes(), changed["holds"].tobytes())
        loads = original["hands"][:, 1].astype(float) * (1000. * float(original["profile"][11]))
        grip = 1000. * float(changed["profile"][11])
        capacities = grip * original["hands"][:, 0] * changed["holds"][[1, 3], 7]
        np.testing.assert_allclose(evidence["observed_load_N"], loads)
        np.testing.assert_allclose(changed["hands"][:, 1] * grip, loads, rtol=1e-6)
        np.testing.assert_allclose(changed["hands"][:, 2] * grip, capacities, rtol=1e-6)
        np.testing.assert_allclose(changed["hands"][:, 3], loads / capacities, rtol=1e-6)
        self.assertEqual(before, probe.observation_sha(original))

    def test_all_192_reads_diagonal_actual_no_oracle_or_rng(self):
        sources = [observation(t) for t in targets()]
        hashes = [probe.observation_sha(o) for o in sources]
        rng = np.random.get_state()
        result = analysis.analyze_sources(sources, targets(), dict.fromkeys(analysis.MODELS), probabilities)
        self.assertEqual(result["neural_probability_reads"], 192)
        self.assertEqual(result["admissible_cells"], 64)
        self.assertEqual(result["excluded_cells"], 0)
        self.assertEqual(hashes, [probe.observation_sha(o) for o in sources])
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(rng, np.random.get_state())))
        for i, base in enumerate(result["matched_bases"]):
            diagonal = base["interventions"][i]
            self.assertEqual(diagonal["observation_sha256"], hashes[i])
            self.assertEqual(diagonal["input_kind"], "actual_source")
            for cell in base["interventions"]:
                self.assertIsNone(cell["unique_correct_route"])
                self.assertNotIn("correct", cell["policies"]["bc"])
            self.assertGreater(base["policies"]["bc"]["max_pairwise_l1"], .5)
        self.assertEqual(result["matched_summary"]["bc"]["argmax_changes_from_actual"], 32)

    def test_overload_excluded_not_faked_or_read(self):
        declarations = targets()
        declarations[4] = deepcopy(declarations[4])
        declarations[4]["profile"][11] = .01
        sources = [observation(t) for t in declarations]
        # Keep the very weak base valid, but other bases overload this target.
        sources[4]["hands"][:, 1] = .01
        sources[4]["hands"][:, 3] = sources[4]["hands"][:, 1] / sources[4]["hands"][:, 2]
        before = [probe.observation_sha(o) for o in sources]
        result = analysis.analyze_sources(sources, declarations, dict.fromkeys(analysis.MODELS), probabilities)
        excluded = [c for b in result["matched_bases"] for c in b["interventions"] if not c["admissible"]]
        self.assertEqual(len(excluded), 7)
        self.assertEqual(result["neural_probability_reads"], 192 - 7 * 3)
        for cell in excluded:
            self.assertNotIn("policies", cell)
            self.assertIn("EXCEEDS", cell["exclusion_reason"])
        self.assertEqual(before, [probe.observation_sha(o) for o in sources])

    def test_readout_mutation_and_invalid_probabilities_fail_closed(self):
        def mutate(model, obs, mask):
            obs["warmstart"][0] += 1
            return probabilities(model, obs, mask)
        with self.assertRaisesRegex(ValueError, "mutated"):
            analysis.analyze_sources([observation(t) for t in targets()], targets(), dict.fromkeys(analysis.MODELS), mutate)
        obs = observation()
        for p in (np.zeros(37), np.full(37, np.nan), np.ones(37) / 37.):
            with self.assertRaisesRegex(ValueError, "distribution"):
                analysis.readout(p, obs["action_mask"].astype(bool))


class InterpretationTests(unittest.TestCase):
    def test_unknown_declared_names_map_to_exact_pure_helper_keys(self):
        target = targets()[6]
        fields = ("torso_length", "shoulder_width", "hip_width", "upper_arm_length", "forearm_length",
                  "thigh_length", "shin_length", "mass_scale", "rom_scale", "strength_scale", "power_scale")
        def profile(name, **kwargs):
            return SimpleNamespace(**dict(zip(fields, target["profile"][:11])),
                grip_capacity=kwargs.get("grip_capacity", 850.), grip_fatigue_rate=kwargs.get("grip_fatigue_rate", .01),
                grip_recovery_rate=kwargs.get("grip_recovery_rate", .05))
        declared = {"id": "unknown-H-new", "profile": {"name": "unknown-H-new", "grip_capacity": 425.,
                    "grip_fatigue_rate": .05, "grip_recovery_rate": .02},
                    "task": {"left_quality": .65, "right_quality": .45}}
        with patch.dict(sys.modules, {"boulder_v1.schema": SimpleNamespace(ClimberProfile=profile),
                                      "boulder_v1.rl_fixture": SimpleNamespace(TaskConfig=lambda **kw: SimpleNamespace(**kw))}):
            mapped = analysis.target_mapping(declared)
        self.assertEqual(set(mapped), {"profile", "left_quality", "right_quality"})
        np.testing.assert_array_equal(np.asarray(mapped["profile"], dtype=np.float32), np.asarray(target["profile"], dtype=np.float32))
        self.assertEqual(mapped["left_quality"], target["left_quality"])
        self.assertEqual(mapped["right_quality"], target["right_quality"])
        changed, evidence = probe.counterfactual(observation(), mapped)
        self.assertTrue(evidence["admissible"])
        self.assertEqual(changed["holds"][1, 7], np.float32(.65))

    def test_full_fourteen_fields_and_original_dtypes_not_profile_only(self):
        obs = observation()
        raw = {k: v.tolist() for k, v in obs.items()}
        restored = analysis.restore_observation(raw)
        self.assertEqual(probe.observation_sha(obs), probe.observation_sha(restored))
        for key in probe.SHAPES:
            self.assertEqual(restored[key].dtype, np.int8 if key in probe.BINARY_KEYS else np.float32)
        raw["profile"][0] = .123456789
        with self.assertRaisesRegex(ValueError, "original-dtype"):
            analysis.restore_observation(raw)
        raw["route"] = "oracle"
        with self.assertRaisesRegex(ValueError, "fourteen"):
            analysis.restore_observation(raw)

    def test_novelty_full_inputs_and_joint_hull_not_coordinate_ranges(self):
        training = [observation(dict(targets()[6], left_quality=l, right_quality=r))
                    for l, r in ((1., 1.), (1., .3), (.3, 1.))]
        sources = [observation(t) for t in targets()]
        records = [{"identity": {"policy": "bc"}, "traces": [{"observation": {k: v.tolist() for k, v in sources[0].items()}}]}]
        novelty = analysis.novelty_analysis(sources, targets(), training, records)
        self.assertTrue(all(not c["exact_demo_match"] for c in novelty["cases"]))
        for c in novelty["cases"][6:]:
            self.assertTrue(c["qualities_individually_within_training_ranges"])
            self.assertFalse(c["inside_joint_training_quality_convex_hull"])
            self.assertAlmostEqual(c["quality_sum"], 1.1, places=6)
            self.assertAlmostEqual(c["minimum_training_quality_sum"], 1.3, places=6)
        training.append(deepcopy(sources[0]))
        changed = deepcopy(sources[0])
        changed["warmstart"][0] += 1
        records[0]["traces"].append({"observation": {k: v.tolist() for k, v in changed.items()}})
        novelty = analysis.novelty_analysis(sources, targets(), training, records)
        self.assertTrue(novelty["cases"][0]["exact_demo_match"])
        self.assertEqual(novelty["recorded_heldout_decisions"]["bc"]["exact_demo_matching_decisions"], 1)

    def test_neither_and_both_stock_routes_never_become_unique_correct_labels(self):
        cases = [{"id": f"H{i + 1}"} for i in range(8)]
        records = [{"identity": {"case_index": i, "policy": p}, "complete": True, "source_valid": True,
                    "episode": {"evidence_valid": True, "goal_reached": i not in (4, 5),
                                "physical_failure": i in (4, 5), "contact_invalid_decisions": 0}}
                   for i in range(8) for p in ("route_A", "route_B")]
        routes = analysis.route_evidence(cases, records)
        self.assertTrue(all(r["unique_correct_route"] is None for r in routes))
        self.assertEqual(sum(len(r["valid_stock_routes"]) == 2 for r in routes), 6)
        self.assertIn("unknown", routes[4]["route_label_basis"])
        self.assertIn("unidentifiable", " ".join(analysis.LIMITS))
        self.assertIn("does not fully disprove memorization", " ".join(analysis.LIMITS))
        training = [observation(dict(targets()[6], left_quality=l, right_quality=r))
                    for l, r in ((1., 1.), (1., .3), (.3, 1.))]
        sources = [observation(t) for t in targets()]
        report = {"routes": routes, "source_analysis": analysis.analyze_sources(
            sources, targets(), dict.fromkeys(analysis.MODELS), probabilities),
            "novelty": analysis.novelty_analysis(sources, targets(), training, []),
            "quality": {"groups": [], "denominators": "Measured interval denominators"}, "historical_artifact_files": 312}
        text = analysis.markdown(report)
        self.assertIn("Diagonal reuses the ACTUAL source", text)
        self.assertIn("not statistical confidence or physical feasibility", text)
        self.assertIn("below the training minimum 1.3", text)
        self.assertNotIn("source_witness_margin_sign_satisfied", text)

    def test_pooled_rms_uses_interval_component_denominator_and_work_sum(self):
        rows = [moments([[3., 4.]]), moments([[0., 0.], [0., 0.], [0., 0.]])]
        pooled = analysis.pool_moments(rows, "rad/s")
        self.assertEqual(pooled["interval_samples"], 4)
        self.assertEqual(pooled["scalar_samples"], 8)
        self.assertAlmostEqual(pooled["rms"], np.sqrt(25. / 8.))
        self.assertEqual(pooled["sum"], 7.)
        self.assertEqual(pooled["max_abs"], 4.)
        self.assertIsNone(analysis.pool_moments([{"samples": 0}], "N")["rms"])

    def test_quality_uses_final_actions_once_and_separates_source_and_epochs(self):
        def bucket(n, scale):
            return {"native_intervals": n, "duration_s": n * .002,
                    "metrics": {k: moments([scale] * n) for k in (*analysis.KINEMATICS,
                        "work_positive_J", "work_negative_J", "work_absolute_J")},
                    "hands": {epoch: {hand: {"margin_N": moments([margin] * n)}
                        for hand in ("LEFT_HAND", "RIGHT_HAND")} for epoch, margin in (("applied", 3.), ("endpoint", 2.))}}
        records = [{"identity": {"policy": "bc", "case_index": 0}, "source_quality": {"source": bucket(1, 1.)},
                    "quality": {"actions": bucket(3, 2.), "actuator_joints": ["hinge"]},
                    "traces": [{"quality": "Do not sum cumulative trace quality"}]} for _ in range(2)]
        result = analysis.quality_analysis(records)
        source = next(g for g in result["groups"] if g["case_index"] is None and g["phase"] == "source")
        actions = next(g for g in result["groups"] if g["case_index"] is None and g["phase"] == "actions")
        self.assertEqual(source["native_intervals"], 2)
        self.assertEqual(actions["native_intervals"], 6)
        self.assertEqual(actions["duration_s"], .012)
        self.assertEqual(actions["work"]["work_absolute_J"]["total_J"], 12.)
        self.assertEqual(actions["hand_margin_N"]["applied"]["LEFT_HAND"]["min"], 3.)
        self.assertEqual(actions["hand_margin_N"]["endpoint"]["LEFT_HAND"]["min"], 2.)

    def test_new_exclusive_output_cannot_touch_historical_or_existing(self):
        with TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            (root / "outputs").mkdir()
            baseline = root / "historical"
            with patch.object(analysis, "ROOT", root):
                self.assertEqual(analysis.output_path("outputs/new", baseline), root / "outputs/new")
                (root / "outputs/new").mkdir()
                for path in ("outputs/new", "outputs/../escape", baseline / "new", "outputs/profile-learning-new"):
                    with self.assertRaises(ValueError):
                        analysis.output_path(path, baseline)

    def test_module_import_is_native_free_and_does_not_rebind_old_root(self):
        command = [sys.executable, "-B", "-c", "import sys; from scripts import probe_profile_policy as p; "
                   "root = p.ROOT; from scripts import analyze_generalization; "
                   "assert p.ROOT == root; assert 'mujoco' not in sys.modules; assert 'boulder_v1' not in sys.modules"]
        subprocess.run(command, cwd=analysis.ROOT, check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
