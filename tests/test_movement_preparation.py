"""Pure contract tests: load the file without the engine-importing package init."""

import copy
import importlib.util
import itertools
import json
import os
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("movement_preparation_contract", ROOT / "src/boulder_v1/movement_preparation.py")
movement = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(movement)


def concrete_goal(scenario="near_hold", objective="redistribution", kind="next_contact"):
    target = dict(limb="LH" if kind == "next_contact" else "PELVIS", normal3=[0, -1, 0],
                  half_size_m3=[0.08, 0.04, 0.03])
    target["position_m3" if kind == "next_contact" else "center_m3"] = [0.2, 0.1, 0.9]
    return dict(schema=movement.SCHEMA, id="example", scenario=scenario, objective=objective,
                target_foot="LF", **{kind: target})


def strategy(**metrics):
    return dict(match_signature=dict(start_state_sha256="1" * 64, movement_goal_sha256="2" * 64,
                                    layout_geometry_id="fixed-layout", physical_constraints_sha256="3" * 64),
                 physical_valid=True, task_success=True, totals=metrics)


class RewardSpecTests(unittest.TestCase):
    def test_default_v1_metadata_is_exactly_the_original_declaration(self):
        expected = dict(id="movement_preparation_task_reward_v1", valid_support_per_s=1.,
            measured_force_progress_per_s=2., preparation_ready_per_s=1., attained_per_s=6.,
            physical_failure_base=100., physical_failure_remaining_per_s=50., task_miss=10.,
            learning_reward_scale=.02, quality_costs="report_only_no_universal_penalties")
        self.assertEqual(movement.movement_reward_spec(), expected)
        self.assertEqual(list(movement.movement_reward_spec().items()), list(expected.items()))
        self.assertEqual(movement.movement_reward_spec("v1", .03), dict(expected, learning_reward_scale=.03))

    def test_progress_v2_is_explicit_fresh_finite_metadata_without_quality_penalties(self):
        expected = dict(id="movement_preparation_progress_reward_v2", valid_support_per_s=1.,
            preparation_ready_per_s=1., attained_per_s=20., measured_force_potential_gain=30.,
            potential_discount_per_0_02s=.999, physical_failure_base=100.,
            physical_failure_remaining_per_s=0., task_miss=10.,
            learning_reward_scale=.02, quality_costs="report_only_no_universal_penalties")
        self.assertEqual(movement.movement_reward_spec("progress_v2"), expected)
        self.assertEqual(json.loads(json.dumps(expected, allow_nan=False)), expected)
        for profile in ("v1", "progress_v2"):
            spec = movement.movement_reward_spec(profile)
            spec["attained_per_s"] = -1.
            self.assertGreater(movement.movement_reward_spec(profile)["attained_per_s"], 0.)
        for profile in (None, "", "v2", "progress_v1", True):
            with self.assertRaisesRegex(ValueError, "reward_profile"):
                movement.movement_reward_spec(profile)


class GoalContractTests(unittest.TestCase):
    def test_normalized_finite_json_defaults_no_mutation_and_hash_idempotence(self):
        goal = concrete_goal()
        goal["next_contact"]["normal3"] = [1, 2, 3]
        original = copy.deepcopy(goal)
        normalized = movement.validate_goal(goal)
        self.assertEqual(goal, original)
        self.assertEqual(json.loads(json.dumps(normalized, allow_nan=False)), normalized)
        self.assertEqual(movement.validate_goal(normalized), normalized)
        self.assertEqual(movement.goal_id(goal), movement.goal_id(normalized))
        self.assertEqual(len(movement.goal_id(goal)), 64)
        self.assertEqual(normalized["desired_force_ratio"], 0.5)
        self.assertEqual(normalized["stable_window_s"], 0.5)
        self.assertEqual(normalized["minimum_reach_margin_m"], 0)
        self.assertEqual(normalized["readiness_scope"], "outer_reach_only")
        self.assertFalse(normalized["physical_qualified"])
        self.assertFalse(normalized["target_landing_required"])
        self.assertFalse(normalized["target_collision_object"])
        np.testing.assert_allclose(np.linalg.norm(normalized["next_contact"]["normal3"]), 1)

    def test_extreme_finite_normals_are_unit_and_hash_stable(self):
        for normal in ([5e-324, 5e-324, 0], [1e-300, -1e-300, 1e-300], [1e38, 1e38, -1e38]):
            goal = concrete_goal()
            goal["next_contact"]["normal3"] = normal
            normalized = movement.validate_goal(goal)
            np.testing.assert_allclose(np.linalg.norm(normalized["next_contact"]["normal3"]), 1)
            self.assertEqual(movement.goal_id(goal), movement.goal_id(normalized))
            self.assertTrue(np.all(np.isfinite(movement.goal_arrays([goal])["target_frames"])))

    def test_six_scenarios_are_coverage_labels_not_prescriptive(self):
        for scenario, objective, kind in itertools.product(movement.SCENARIOS, movement.OBJECTIVES, movement.GOAL_KINDS):
            with self.subTest(scenario=scenario, objective=objective, kind=kind):
                self.assertEqual(movement.validate_goal(concrete_goal(scenario, objective, kind))["scenario"], scenario)

    def test_exactly_one_target_and_strict_nested_schema(self):
        cases = []
        neither = concrete_goal()
        del neither["next_contact"]
        cases.append(neither)
        both = concrete_goal()
        both["preparation_region"] = concrete_goal(kind="preparation_region")["preparation_region"]
        cases.append(both)
        for key, value in (("limb", "PELVIS"), ("shape", "SPHERE"), ("normal3", [0, 0, 0]),
                           ("half_size_m3", [0.1, 0, 0.1]), ("position_m3", [0, 0]),
                           ("position_m3", [0, float("nan"), 0]), ("half_size_m3", [1, -1, 1]),
                           ("normal3", [0, float("inf"), 0]), ("position_m3", [0, True, 0]),
                           ("position_m3", [0, 1e100, 0]), ("joint_angles", [0, 0, 0])):
            goal = concrete_goal()
            goal["next_contact"][key] = value
            cases.append(goal)
        region = concrete_goal(kind="preparation_region")
        region["preparation_region"]["limb"] = "LF"
        cases.append(region)
        for goal in cases:
            with self.subTest(goal=goal), self.assertRaises(ValueError):
                movement.validate_goal(goal)

    def test_unknown_technique_direction_thresholds_state_and_qualification_rejected(self):
        for key, value in (("pelvis_supportward", True), ("technique_pose", "named"),
                           ("reward_arm_penalty", 1), ("direction", "left"), ("joint_angles", {}),
                           ("unload_gap_min_m", 0), ("unload_normal_max_N", 100),
                           ("unload_contact_count", 1), ("start_state_sha256", "a" * 64),
                           ("target_landing_required", True), ("target_collision_object", True),
                           ("physical_qualified", True), ("future_rom_certified", True),
                           ("future_collision_certified", True), ("support_certified", True),
                           ("readiness_scope", "certified_reachable"), ("target_foot", "LH"),
                           ("scenario", "technique"), ("objective", "pose"), ("schema", "other")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                movement.validate_goal(dict(concrete_goal(), **{key: value}))
        for value in (0, None, "false"):
            with self.assertRaises(ValueError):
                movement.validate_goal(dict(concrete_goal(), physical_qualified=value))

    def test_force_stability_reach_limits_and_unload_release_spec(self):
        for ratio in (0, 0.5, 1):
            self.assertEqual(movement.validate_goal(dict(concrete_goal(), desired_force_ratio=ratio))["desired_force_ratio"], ratio)
        for key, values in (("desired_force_ratio", (-0.01, 1.01, float("nan"), True, "0.5")),
                            ("minimum_reach_margin_m", (-0.001, 0.201, float("inf"))),
                            ("stable_window_s", (0.499999, -1, float("nan")))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    movement.validate_goal(dict(concrete_goal(), **{key: value}))
        movement.validate_goal(dict(concrete_goal(), minimum_reach_margin_m=0.2, stable_window_s=0.8))
        unload = concrete_goal(objective="unload")
        self.assertEqual(movement.validate_goal(unload)["desired_force_ratio"], 0)
        self.assertTrue(movement.validate_goal(unload)["contact_free_required"])
        for change in (dict(desired_force_ratio=0.001), dict(contact_free_required=False)):
            with self.assertRaises(ValueError):
                movement.validate_goal(dict(unload, **change))
        arrays = movement.goal_arrays([unload])
        np.testing.assert_array_equal(arrays["unload_gap_min_m"], np.float32(0.0002))
        np.testing.assert_array_equal(arrays["unload_normal_max_N"], 1)
        np.testing.assert_array_equal(arrays["unload_contact_count"], 0)
        self.assertTrue(arrays["unload_gap_strict"][0])

    def test_rest_recovery_require_all_four_sources(self):
        for objective in ("rest", "recovery"):
            goal = concrete_goal(objective=objective, kind="preparation_region")
            self.assertEqual(movement.validate_goal(goal)["required_source_contacts"], list(movement.SOURCE_LIMBS))
            for source in (["LF", "RF"], ["LH", "RH", "LF"], ["LH", "RH", "LF", "LF"]):
                with self.assertRaises(ValueError):
                    movement.validate_goal(dict(goal, required_source_contacts=source))
            reordered = dict(goal, required_source_contacts=["RF", "LF", "RH", "LH"])
            self.assertEqual(movement.goal_id(goal), movement.goal_id(reordered))

    def test_hash_binds_all_context_and_parameters_not_key_order(self):
        goal = concrete_goal()
        goal["context"] = dict(layout_geometry_id="layout", source_contacts_sha256="a" * 64,
                               physical_constraints_sha256="b" * 64)
        digest = movement.goal_id(goal)
        self.assertEqual(digest, movement.goal_id(dict(reversed(list(goal.items())))))
        changes = [dict(id="other"), dict(scenario="wide_lateral"), dict(target_foot="RF"),
                   dict(objective="unload"), dict(minimum_reach_margin_m=0.1), dict(stable_window_s=0.6),
                   dict(desired_force_ratio=0.4), dict(required_source_contacts=["LH", "RF"])]
        for key, value in (("layout_geometry_id", "layout2"), ("source_contacts_sha256", "c" * 64),
                           ("physical_constraints_sha256", "d" * 64)):
            changes.append(dict(context=dict(goal["context"], **{key: value})))
        for change in changes:
            self.assertNotEqual(digest, movement.goal_id(dict(goal, **change)))
        for context in ({"start_state_sha256": "a" * 64}, {"source_contacts_sha256": "bad"}):
            with self.assertRaises(ValueError):
                movement.validate_goal(dict(goal, context=context))

    def test_config_is_six_unqualified_templates_not_a_generator_or_authorization(self):
        config = json.loads((ROOT / "configs/macro2_movement_scenarios_v1.json").read_text())
        self.assertEqual(config["scope"], "UNQUALIFIED")
        self.assertEqual(config["campaign_status"], "HALTED")
        self.assertFalse(config["physical_qualified"])
        self.assertFalse(config["scenario_labels_are_prescriptive"])
        self.assertEqual([item["scenario"] for item in config["scenarios"]], list(movement.SCENARIOS))
        for item in config["scenarios"]:
            self.assertEqual(item["scope"], "UNQUALIFIED")
            self.assertEqual(item["goal_geometry"]["scope"], "PROPOSAL_ONLY")
            self.assertEqual(item["goal_geometry"]["shape"], "BOX")
            with self.assertRaises(ValueError):
                movement.validate_goal(item)
            for kind, objective in itertools.product(item["goal_kinds"], item["objectives"]):
                movement.validate_goal(concrete_goal(item["scenario"], objective, kind))
        asymmetric = config["scenarios"][3]
        self.assertIn("actually asymmetric", asymmetric["required_source_condition"])


class FeatureTests(unittest.TestCase):
    def test_exact_47_feature_order_codes_geometry_and_readiness(self):
        goals = [concrete_goal(), concrete_goal("recovery", "recovery", "preparation_region")]
        arrays = movement.goal_arrays(goals)
        readiness = dict(reach_margin_m=[0.03, -0.01], goal_ready_window_s=[0.5, 0.2],
                         preparation_region_valid=[False, True])
        features = movement.goal_features(arrays, [0.1, 0, 0.5], np.eye(3), np.array([0, 2]), readiness)
        self.assertEqual(len(movement.FEATURE_NAMES), 47)
        self.assertEqual(len(set(movement.FEATURE_NAMES)), 47)
        self.assertEqual(movement.FEATURE_SIZE, 47)
        self.assertEqual(features.shape, (2, 47))
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_array_equal(features[:, :2], np.eye(2))
        np.testing.assert_array_equal(features[:, 2:8], np.eye(6)[[0, 5]])
        np.testing.assert_array_equal(features[:, 8:12], np.eye(4)[[0, 3]])
        np.testing.assert_array_equal(features[:, 12:17], np.eye(5)[[0, 4]])
        np.testing.assert_array_equal(features[:, 17:19], [[1, 0], [1, 0]])
        np.testing.assert_array_equal(features[:, 19:22], np.eye(3)[[0, 2]])
        np.testing.assert_allclose(features[:, 22:25], [[0.1, 0.1, 0.4]] * 2)
        np.testing.assert_array_equal(features[:, 25:28], [[0, -1, 0]] * 2)
        np.testing.assert_array_equal(features[:, 28:37], arrays["target_frames"].reshape(2, 9))
        np.testing.assert_allclose(features[:, 37:40], [[0.08, 0.04, 0.03]] * 2)
        np.testing.assert_allclose(features[:, 40:44], [[0.5, 0, 0.5, 0], [1, 0, 0.5, 0]])
        np.testing.assert_allclose(features[:, 44:], [[0.03, 0.5, 0], [-0.01, 0.2, 1]])
        unavailable = movement.goal_features(arrays, [0, 0, 0], np.eye(3), 0)
        np.testing.assert_array_equal(unavailable[:, 44:], 0)
        self.assertEqual(arrays["target_foot_codes"].dtype, np.int32)
        np.testing.assert_array_equal(arrays["requires_outer_reach"], [True, False])
        np.testing.assert_array_equal(arrays["requires_preparation_region"], [False, True])

    def test_same_foot_different_contact_and_cross_body_geometry_change_id_and_observation(self):
        left = concrete_goal("cross_body")
        right = copy.deepcopy(left)
        right["next_contact"]["position_m3"][0] *= -1
        goals = [left, right]
        self.assertNotEqual(movement.goal_id(left), movement.goal_id(right))
        features = movement.goal_features(movement.goal_arrays(goals), [0, 0, 0], np.eye(3), 0)
        np.testing.assert_array_equal(features[0, :22], features[1, :22])
        self.assertNotEqual(features[0, 22], features[1, 22])
        for key, value in (("limb", "RH"), ("normal3", [0, 1, 0]), ("half_size_m3", [0.1, 0.04, 0.03])):
            changed = copy.deepcopy(left)
            changed["next_contact"][key] = value
            self.assertNotEqual(movement.goal_id(left), movement.goal_id(changed))
            other = movement.goal_features(movement.goal_arrays([changed]), [0, 0, 0], np.eye(3), 0)
            self.assertFalse(np.array_equal(features[:1], other))

    def test_body_relative_rotation_and_common_translation(self):
        arrays = movement.goal_arrays([concrete_goal()])
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        root = np.array([0.1, -0.1, 0.6])
        features = movement.goal_features(arrays, root, rotation, 1)
        np.testing.assert_allclose(features[0, 22:25], rotation.T @ (arrays["target_positions_m"][0] - root))
        np.testing.assert_allclose(features[0, 25:28], rotation.T @ arrays["target_normals"][0])
        np.testing.assert_allclose(features[0, 28:37].reshape(3, 3), rotation.T @ arrays["target_frames"][0])
        shifted = copy.deepcopy(arrays)
        offset = np.array([2, -3, 1], np.float32)
        shifted["target_positions_m"] += offset
        np.testing.assert_allclose(movement.goal_features(shifted, root + offset, rotation, 1), features, atol=2e-7)

    def test_deterministic_frames_for_axis_and_oblique_normals(self):
        goals = []
        for normal in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1],
                       [0, 0, -1], [1, 1, 1], [0.1, -0.3, 0.7]):
            goal = concrete_goal()
            goal["next_contact"]["normal3"] = normal
            goals.append(goal)
        arrays = movement.goal_arrays(goals)
        frame = arrays["target_frames"]
        np.testing.assert_allclose(frame.swapaxes(-1, -2) @ frame, np.broadcast_to(np.eye(3), frame.shape), atol=1e-7)
        np.testing.assert_allclose(np.linalg.det(frame), 1, atol=1e-7)
        np.testing.assert_allclose(frame[..., 2], arrays["target_normals"], atol=1e-7)
        np.testing.assert_array_equal(frame, movement.goal_arrays(goals)["target_frames"])

    def test_region_is_oriented_volume_not_single_pose_or_virtual_root(self):
        goal = concrete_goal("rest", "rest", "preparation_region")
        goal["preparation_region"]["normal3"] = [1, 0, 0]
        goal["preparation_region"]["half_size_m3"] = [0.2, 0.1, 0.05]
        arrays = movement.goal_arrays([goal])
        center = arrays["target_positions_m"][0]
        frame = arrays["target_frames"][0]
        for local in ([0, 0, 0], [0.19, 0.09, 0.04], [-0.15, -0.05, -0.03]):
            self.assertTrue(movement.preparation_region_contains(arrays, center + frame @ local)[0])
        for local in ([0.21, 0, 0], [0, 0.11, 0], [0, 0, 0.051]):
            self.assertFalse(movement.preparation_region_contains(arrays, center + frame @ local)[0])
        self.assertFalse(movement.preparation_region_contains(arrays, [float("nan"), 0, 0])[0])
        self.assertFalse(movement.preparation_region_contains(movement.goal_arrays([concrete_goal()]), center)[0])
        axis_box = concrete_goal(kind="preparation_region")
        axis_box["preparation_region"].update(center_m3=[0, 0, 0], normal3=[0, 0, 1], half_size_m3=[1, 2, 3])
        self.assertTrue(movement.preparation_region_contains(movement.goal_arrays([axis_box]), [1, 2, 3])[0])

    def test_host_root_phase_readiness_validation(self):
        arrays = movement.goal_arrays([concrete_goal()])
        for root, rotation in (([0, 0], np.eye(3)), ([float("nan"), 0, 0], np.eye(3)),
                               ([1e100, 0, 0], np.eye(3)),
                               ([0, 0, 0], np.diag([-1, 1, 1])), ([0, 0, 0], np.eye(3) * 2),
                               ([0, 0, 0], np.full((3, 3), 1e100)),
                               ([0, 0, 0], np.full((3, 3), float("inf"))), ([0, 0, 0], [1, 0, 0, 0])):
            with self.subTest(root=root, rotation=rotation), self.assertRaises(ValueError):
                movement.goal_features(arrays, root, rotation, 0)
        for phase in (-1, 3, 0.0, True):
            with self.assertRaises(ValueError):
                movement.goal_features(arrays, [0, 0, 0], np.eye(3), phase)
        valid = dict(reach_margin_m=0.1, goal_ready_window_s=0.5, preparation_region_valid=True)
        for bad in ({}, dict(valid, invented=True), dict(valid, reach_margin_m=float("nan")),
                    dict(valid, reach_margin_m=1e100),
                    dict(valid, goal_ready_window_s=-1), dict(valid, preparation_region_valid=1)):
            with self.assertRaises(ValueError):
                movement.goal_features(arrays, [0, 0, 0], np.eye(3), 0, bad)

    def test_empty_and_multidimensional_broadcast_batches(self):
        empty = movement.goal_arrays([])
        self.assertEqual(movement.goal_features(empty, [0, 0, 0], np.eye(3), 0).shape, (0, 47))
        arrays = movement.goal_arrays([concrete_goal(), concrete_goal(kind="preparation_region")])
        roots = np.zeros((3, 2, 3))
        features = movement.goal_features(arrays, roots, np.eye(3), np.array([[0], [1], [2]]))
        self.assertEqual(features.shape, (3, 2, 47))
        np.testing.assert_array_equal(features[:, 0, 19:22], np.eye(3))

    def test_phase_feedback_truth_table_no_clock_or_force_only_unload_success(self):
        for objective, force, released, stable in itertools.product(movement.OBJECTIVES, (False, True), (False, True), (False, True)):
            actual = force and (objective != "unload" or released)
            expected = 2 if actual and stable else 1 if force or released else 0
            self.assertEqual(int(movement.classify_phase(objective, force, released, stable)), expected)
        self.assertEqual(movement.PHASE_INDICES, dict(zip(movement.PHASE_NAMES, range(3))))
        for objective in ("other", -1, 4, 1.0):
            with self.assertRaises(ValueError):
                movement.classify_phase(objective, False, False, False)


class StrategyComparisonTests(unittest.TestCase):
    def test_default_report_preserves_phase_and_whole_metrics_without_arm_judgment(self):
        a = strategy(arm_peak_Nm=10, total_work_J=100, duration_s=3, final_stable_quality=0.9)
        b = strategy(arm_peak_Nm=20, total_work_J=80, duration_s=2, final_stable_quality=0.95)
        for record in (a, b):
            record["phases"] = {"contact_transition": dict(arm_peak_Nm=record["totals"]["arm_peak_Nm"],
                                                           arm_absolute_integral_Nm_s=12, leg_absolute_integral_Nm_s=20,
                                                           arm_normalized_integral_s=0.4, leg_normalized_integral_s=0.7,
                                                           leg_peak_Nm=30, total_work_J=25, jerk_integral=2,
                                                           duration_s=0.8, final_stable_quality=0.8)}
        original = copy.deepcopy((a, b))
        result = movement.compare_strategies(a, b)
        self.assertEqual((a, b), original)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["pareto_relation"], "not_requested")
        self.assertNotIn("score", result)
        self.assertNotIn("winner", result)
        self.assertNotIn("unnatural", json.dumps(result))
        self.assertEqual(result["strategies"]["b"]["phases"]["contact_transition"], b["phases"]["contact_transition"])
        self.assertIsNone(result["strategies"]["a"]["phases"]["movement_preparation"]["duration_s"])
        self.assertIsNone(result["metric_deltas_b_minus_a"]["totals"]["jerk_integral"])
        self.assertEqual(result["metric_deltas_b_minus_a"]["totals"]["total_work_J"], -20)
        json.dumps(result, allow_nan=False)

    def test_only_declared_metrics_pareto_tradeoff_or_dominance_not_universal_arm_penalty(self):
        a, b = strategy(arm_peak_Nm=10, total_work_J=100), strategy(arm_peak_Nm=20, total_work_J=80)
        declaration = {"totals.arm_peak_Nm": "min", "totals.total_work_J": "min"}
        for record in (a, b):
            record["pareto_metrics"] = declaration
        self.assertEqual(movement.compare_strategies(a, b)["pareto_relation"], "tradeoff")
        for record in (a, b):
            record["pareto_metrics"] = {"totals.total_work_J": "min"}
        self.assertEqual(movement.compare_strategies(a, b)["pareto_relation"], "b_dominates")
        self.assertEqual(movement.compare_strategies(b, a)["pareto_relation"], "a_dominates")
        self.assertEqual(movement.compare_strategies(a, a)["pareto_relation"], "equivalent")
        for record, quality in ((a, 0.8), (b, 0.9)):
            record["pareto_metrics"] = {"totals.final_stable_quality": "max"}
            record["totals"]["final_stable_quality"] = quality
        self.assertEqual(movement.compare_strategies(a, b)["pareto_relation"], "b_dominates")

    def test_missing_phase_metric_unknown_never_fabricated_from_total(self):
        a, b = strategy(arm_peak_Nm=20), strategy(arm_peak_Nm=5)
        for record in (a, b):
            record["pareto_metrics"] = {"phases.contact_transition.arm_peak_Nm": "min"}
        result = movement.compare_strategies(a, b)
        self.assertEqual(result["pareto_relation"], "unknown")
        self.assertIsNone(result["metric_deltas_b_minus_a"]["phases"]["contact_transition"]["arm_peak_Nm"])
        a["phases"] = {"contact_transition": {"arm_peak_Nm": 2}}
        b["phases"] = {"contact_transition": {"arm_peak_Nm": 3}}
        self.assertEqual(movement.compare_strategies(a, b)["pareto_relation"], "a_dominates")

    def test_all_signature_context_mismatches_and_missing_fields_rejected(self):
        for field in movement.MATCH_SIGNATURE_FIELDS:
            a, b = strategy(), strategy()
            b["match_signature"][field] = "different-layout" if field == "layout_geometry_id" else "f" * 64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "match_signature mismatch"):
                movement.compare_strategies(a, b)
            del b["match_signature"][field]
            with self.assertRaises(ValueError):
                movement.compare_strategies(a, b)

    def test_failed_or_missing_physical_task_flags_cannot_be_cheap_efficiency_wins(self):
        for field, value, side in itertools.product(("physical_valid", "task_success"), (False, None), (0, 1)):
            records = [strategy(total_work_J=100), strategy(total_work_J=0)]
            records[side][field] = value
            for record in records:
                record["pareto_metrics"] = {"totals.total_work_J": "min"}
            result = movement.compare_strategies(*records)
            self.assertFalse(result["eligible"])
            self.assertEqual(result["pareto_relation"], "ineligible")
            self.assertIsNone(result["metric_deltas_b_minus_a"])
            self.assertIn(f"{'a' if side == 0 else 'b'}.{field}", result["ineligible_reasons"])
        missing = strategy(total_work_J=0)
        del missing["physical_valid"]
        self.assertFalse(movement.compare_strategies(strategy(), missing)["eligible"])

    def test_malformed_metrics_declarations_or_boolean_claims_rejected(self):
        for value in (float("nan"), float("inf"), -1, True):
            with self.assertRaises(ValueError):
                movement.compare_strategies(strategy(total_work_J=value), strategy())
        for change in (dict(physical_valid=1), dict(pareto_metrics={"totals.arm_penalty": "min"}),
                       dict(pareto_metrics={"totals.total_work_J": 1}), dict(totals={"reward_arm_penalty": 1}),
                       dict(phases={"clock_phase": {}}), dict(reward_weights={})):
            with self.assertRaises(ValueError):
                movement.compare_strategies(dict(strategy(), **change), strategy())
        with self.assertRaisesRegex(ValueError, "declarations must match"):
            movement.compare_strategies(dict(strategy(), pareto_metrics={"totals.total_work_J": "min"}), strategy())


class JaxCpuParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("JAX_PLATFORMS", "cpu") != "cpu":
            raise RuntimeError("Movement preparation tests permit JAX CPU only")
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        try:
            import jax
            import jax.numpy as jp
        except ImportError:
            raise unittest.SkipTest("JAX is not installed; NumPy contracts still tested")
        cls.jax, cls.jp = jax, jp
        if any(device.platform != "cpu" for device in jax.devices()):
            raise RuntimeError("Movement preparation tests permit CPU devices only")

    def test_pack_features_jit_vmap_and_phase_numpy_jax_parity(self):
        goals = [concrete_goal("cross_body"), concrete_goal("rest", "rest", "preparation_region"),
                 concrete_goal("wide_lateral", "unload")]
        arrays, device_arrays = movement.goal_arrays(goals), movement.goal_arrays(goals, xp=self.jp)
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], device_arrays[key])
        root = np.array([[0.1, 0, 0.4], [0, 0, 0.5], [-0.1, 0.2, 0.3]], np.float32)
        rotation = np.broadcast_to(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32), (3, 3, 3))
        phase = np.array([0, 1, 2], np.int32)
        readiness = dict(reach_margin_m=np.array([0.1, 0.02, -0.03], np.float32),
                         goal_ready_window_s=np.array([0, 0.5, 0.1], np.float32),
                         preparation_region_valid=np.array([False, True, False]))
        movement.validate_root_frame(root, rotation)
        expected = movement.goal_features(arrays, root, rotation, phase, readiness)
        feature_fn = lambda a, p, r, phase, ready: movement.goal_features(a, p, r, phase, ready, xp=self.jp)
        actual = self.jax.jit(feature_fn)(device_arrays, root, rotation, phase, readiness)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        mapped = self.jax.jit(self.jax.vmap(feature_fn))(device_arrays, root, rotation, phase, readiness)
        np.testing.assert_allclose(mapped, expected, atol=1e-7)
        no_readiness = self.jax.jit(lambda a, p, r: movement.goal_features(a, p, r, 0, xp=self.jp))
        np.testing.assert_allclose(no_readiness(device_arrays, root, rotation),
                                   movement.goal_features(arrays, root, rotation, 0), atol=1e-7)
        region_fn = self.jax.jit(lambda a, p: movement.preparation_region_contains(a, p, xp=self.jp))
        np.testing.assert_array_equal(region_fn(device_arrays, root), movement.preparation_region_contains(arrays, root))
        objectives = np.repeat(np.arange(4, dtype=np.int32), 8)
        flags = np.tile(np.array(list(itertools.product((False, True), repeat=3))), (4, 1))
        classify = self.jax.jit(lambda o, f, c, s: movement.classify_phase(o, f, c, s, xp=self.jp))
        np.testing.assert_array_equal(classify(objectives, *flags.T), movement.classify_phase(objectives, *flags.T))

    def test_randomized_oblique_frames_batch_parity_and_input_immutability(self):
        rng = np.random.default_rng(18)
        goals = []
        for index in range(32):
            kind = movement.GOAL_KINDS[index % 2]
            goal = concrete_goal(movement.SCENARIOS[index % 6], movement.OBJECTIVES[index % 4], kind)
            target = goal[kind]
            target["normal3"] = rng.normal(size=3).tolist()
            target["position_m3" if kind == "next_contact" else "center_m3"] = rng.normal(size=3).tolist()
            target["half_size_m3"] = rng.uniform(0.01, 0.2, 3).tolist()
            goal["target_foot"] = movement.TARGET_FEET[index % 2]
            if kind == "next_contact":
                target["limb"] = movement.SOURCE_LIMBS[index % 4]
            goals.append(goal)
        arrays = movement.goal_arrays(goals)
        roots = rng.normal(size=(32, 3)).astype(np.float32)
        rotations, _ = np.linalg.qr(rng.normal(size=(32, 3, 3)))
        rotations *= np.linalg.det(rotations)[..., None, None]
        phases = rng.integers(0, 3, size=32, dtype=np.int32)
        before = {key: value.copy() for key, value in arrays.items()}
        for value in arrays.values():
            value.setflags(write=False)
        expected = movement.goal_features(arrays, roots, rotations, phases)
        actual = self.jax.jit(lambda a, p, r, f: movement.goal_features(a, p, r, f, xp=self.jp))(
            arrays, roots, rotations, phases)
        np.testing.assert_allclose(actual, expected, atol=5e-7)
        for key, original in before.items():
            np.testing.assert_array_equal(arrays[key], original)


if __name__ == "__main__":
    unittest.main()
