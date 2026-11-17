"""Pure dict/array tests: no model owners, dynamics, force solves or GPU.

CPU-only JAX parity additionally requires JAX_PLATFORMS=cpu.
"""
from copy import deepcopy
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

# Import only pure contracts, not boulder_v1.__init__ and its engine stack.
PACKAGE = ModuleType("_contact_task_contract_pure_test")
PACKAGE.__path__ = [str(Path(__file__).resolve().parents[1] / "src/boulder_v1")]
with patch.dict(sys.modules, {PACKAGE.__name__: PACKAGE}):
    task = importlib.import_module(PACKAGE.__name__ + ".contact_task")
    canonical_geometry = importlib.import_module(PACKAGE.__name__ + ".contact_geometry").canonical_geometry


def scene_fixture():
    rows = []
    targets = ("left_reach_target", "reach_target", "foot_target", "right_foot_target")
    for i, limb in enumerate(task.LIMBS):
        hand, sign = i < 2, -1 if i % 2 == 0 else 1
        source = dict(id=limb.lower(), source_type="HOLD", position=[sign * .2, -.08, 1.4 if hand else .25],
            normal=[0., -1., 0.], friction=.9, affordances=["GRASP" if hand else "STEP"],
            radius=.02 if hand else .06, half_size=None if hand else [.06, .075, .03], grip_quality=1.)
        target = deepcopy(source)
        target.update(id=targets[i], position=[source["position"][0] + sign * .13, -.08, source["position"][2] + .06])
        rows.extend((source, target))
    return dict(coordinate_system="world metres", scale=1., walls=[dict(id="wall", center=[0., .05, 1.5],
        size=[1., .05, 1.5], normal=[0., -1., 0.], friction=.9)], contact_regions=rows,
        start_configuration={l: l.lower() for l in task.LIMBS}, goal_regions=[], metadata={})


def task_fixture(operation="unload", limb="LEFT_FOOT"):
    moving = None if operation == "rest" else limb
    targets = dict(zip(task.LIMBS, ("left_reach_target", "reach_target", "foot_target", "right_foot_target")))
    source = {l: l.lower() for l in task.LIMBS}
    desired = {l: h for l, h in source.items() if operation != "release" or l != moving}
    if operation == "transfer":
        desired[moving] = targets[moving]
    return dict(schema=task.SCHEMA, id="example", operation=operation, moving_limb=moving,
        target_hold=targets[moving] if moving else None, source_contacts=source,
        required_during=[l for l in task.LIMBS if operation not in ("release", "transfer") or l != moving],
        desired_after=desired, desired_force_ratio=.5 if operation == "unload" else 0 if operation == "release" else 1,
        stable_window_s=.5, target_tolerance_m=.01, target_landing_required=operation == "transfer")


class ContactTaskTests(unittest.TestCase):
    def test_event_and_controller_context_are_strict_hashed_not_features_or_goal_relaxation(self):
        scene = scene_fixture()
        holds = [r["id"] for r in scene["contact_regions"]]
        for op in ("prepare", "unload", "release", "transfer"):
            original = task_fixture(op)
            baseline = task.task_arrays([original], scene, holds)
            self.assertFalse(baseline["event_completion"][0])
            self.assertEqual(baseline["positive_controller_codes"][0], 1)
            for code, controller in enumerate(("fraction_v1", "force_feedback_v3")):
                candidate = original | dict(context=dict(completion_mode="event", positive_controller=controller))
                normalized = task.validate_task(candidate)
                self.assertEqual(normalized["context"], candidate["context"])
                self.assertIsNot(normalized["context"], candidate["context"])
                self.assertNotEqual(task.task_id(candidate, scene), task.task_id(original, scene))
                arrays = task.task_arrays([candidate], scene, holds)
                self.assertEqual(arrays["event_completion"].dtype, np.bool_)
                self.assertEqual(arrays["positive_controller_codes"].dtype, np.int32)
                self.assertEqual(arrays["positive_controller_codes"].tolist(), [code])
                self.assertEqual(arrays["event_completion"].tolist(), [True])
                inputs = (np.zeros((4, 3)), np.ones(4, bool), np.ones(4), 0., 0,
                    np.zeros(9), np.zeros(3), True)
                np.testing.assert_array_equal(task.task_features(arrays, *inputs), task.task_features(baseline, *inputs))
                measured = dict(active_contacts=original["desired_after"], force_ratio=original["desired_force_ratio"],
                    stable_window_s=.499, source_released=op in ("release", "transfer"),
                    target_distance_m=0., target_reference_feasible=True)
                self.assertFalse(task.task_satisfied(candidate, **measured))
        for key, invalid in (("completion_mode", (None, True, 1, {}, [], "", "horizon", "Event")),
                ("positive_controller", (None, True, 0, {}, [], "", "fraction", "force_feedback_v2"))):
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    task.validate_task(task_fixture("prepare") | dict(context={key: value}))
            for op in ("rest", "recovery"):
                value = "event" if key == "completion_mode" else "fraction_v1"
                with self.assertRaisesRegex(ValueError, key):
                    task.validate_task(task_fixture(op) | dict(context={key: value}))
        empty = task.task_arrays([], scene, holds)
        self.assertEqual(empty["event_completion"].shape, (0,))
        self.assertEqual(empty["positive_controller_codes"].shape, (0,))

    def test_positive_control_ablation_context_is_strict_detached_and_digest_pinned(self):
        self.assertEqual(task.POSITIVE_CONTROL_ABLATIONS, ("none", "body_only", "support_only", "combined"))
        scene = scene_fixture()
        for op in ("prepare", "unload"):
            for limb in task.LIMBS:
                original = task_fixture(op, limb)
                default_id = task.task_id(original, scene)
                self.assertEqual(task.task_id(original | dict(context={}), scene), default_id)
                self.assertEqual(task.validate_task(original)["context"], {})
                identities = {default_id}
                for variant in task.POSITIVE_CONTROL_ABLATIONS:
                    context = dict(positive_control_ablation=variant, model_sha256="a" * 64, profile_sha256="b" * 64)
                    candidate = original | dict(context=context)
                    normalized = task.validate_task(candidate)
                    self.assertEqual(normalized["context"], context)
                    self.assertIsNot(normalized["context"], context)
                    self.assertEqual(task.validate_task(normalized), normalized)
                    bound = task.bind_task(candidate, scene)
                    self.assertEqual(bound["context"]["positive_control_ablation"], variant)
                    self.assertEqual(bound["task_id"], task.task_id(normalized, scene))
                    identities.add(bound["task_id"])
                    # The variant alone, without other identity changes, pins a new task.
                    self.assertNotEqual(task.task_id(original | dict(context=dict(positive_control_ablation=variant)), scene), default_id)
                    normalized["context"]["positive_control_ablation"] = "none"
                    self.assertEqual(context["positive_control_ablation"], variant)
                self.assertEqual(len(identities), 5)

    def test_positive_control_ablation_rejects_types_aliases_empty_and_other_operations(self):
        invalid = (True, False, None, 0, 1, 3., [], {}, "", "NONE", "Combined", "body", "support",
            "body-only", "support-only", "off", "zero", "default", "both", "combined ", " none")
        for op in ("prepare", "unload"):
            for value in invalid:
                with self.subTest(operation=op, value=value), self.assertRaisesRegex(ValueError, "positive_control_ablation"):
                    task.validate_task(task_fixture(op) | dict(context=dict(positive_control_ablation=value)))
            for key in ("ablation", "positive_control", "positive_control_ablation_code"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unknown task context"):
                    task.validate_task(task_fixture(op) | dict(context={key: "combined"}))
            for key in ("geometry_id", "model_sha256", "profile_sha256"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "SHA256"):
                    task.validate_task(task_fixture(op) | dict(context={"positive_control_ablation": "none", key: "none"}))
        for op in ("rest", "release", "transfer", "recovery"):
            for variant in task.POSITIVE_CONTROL_ABLATIONS:
                with self.subTest(operation=op, variant=variant), self.assertRaisesRegex(ValueError, "positive_control_ablation"):
                    task.validate_task(task_fixture(op) | dict(context=dict(positive_control_ablation=variant)))
        for op in ("prepare", "unload"):
            with self.assertRaises(ValueError):
                task.validate_task(task_fixture(op) | dict(moving_limb=None, context=dict(positive_control_ablation="combined")))

    def test_positive_control_ablation_codes_are_not_learned_task_features(self):
        scene = scene_fixture()
        tasks = [task_fixture(op, limb) for op in ("prepare", "unload") for limb in task.LIMBS
            for _ in task.POSITIVE_CONTROL_ABLATIONS]
        holds = [r["id"] for r in scene["contact_regions"]]
        baseline = task.task_arrays(tasks, scene, holds)
        for i, candidate in enumerate(tasks):
            candidate["context"] = dict(positive_control_ablation=task.POSITIVE_CONTROL_ABLATIONS[i % 4])
        arrays = task.task_arrays(tasks, scene, holds)
        codes = arrays["positive_control_ablation_codes"]
        self.assertEqual(codes.shape, (32,))
        self.assertEqual(codes.dtype, np.int32)
        self.assertEqual(codes[0].shape, ())
        np.testing.assert_array_equal(codes, np.tile(np.arange(4), 8))
        np.testing.assert_array_equal(baseline["positive_control_ablation_codes"], np.full(32, 3))
        for key in baseline:
            if key != "positive_control_ablation_codes":
                np.testing.assert_array_equal(arrays[key], baseline[key])
        state = dict(limb_positions=np.zeros((32, 4, 3)), current_active=np.ones((32, 4), bool),
            force_ratios=np.ones((32, 4)), task_window_s=np.zeros(32), phase=np.zeros(32, np.int32),
            commands=np.zeros((32, 9)), root_position=np.zeros((32, 3)), force_baseline_available=np.ones(32, bool))
        expected = task.task_features(baseline, **state)
        actual = task.task_features(arrays, **state)
        self.assertEqual(actual.shape, (32, 64))
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(any("ablation" in name for name in task.FEATURE_NAMES))
        empty = task.task_arrays([], scene, holds)["positive_control_ablation_codes"]
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(empty.dtype, np.int32)

    def test_positive_control_ablation_never_changes_measured_task_predicates(self):
        for op in ("prepare", "unload"):
            for limb in task.LIMBS:
                original = task_fixture(op, limb)
                good = dict(active_contacts=original["source_contacts"], force_ratio=.4, stable_window_s=.5,
                    target_reference_feasible=True)
                blocked = ({"target_reference_feasible": False}, {"stable_window_s": .499}, {"source_released": True},
                    {"active_contacts": {l: h for l, h in original["source_contacts"].items() if l != "RIGHT_FOOT"}},
                    {"force_ratio": float("nan")}, {"force_ratio": .50001})
                for variant in task.POSITIVE_CONTROL_ABLATIONS:
                    candidate = original | dict(context=dict(positive_control_ablation=variant))
                    self.assertTrue(task.task_satisfied(candidate, **good))
                    for change in blocked:
                        with self.subTest(operation=op, limb=limb, variant=variant, change=change):
                            self.assertEqual(task.task_satisfied(candidate, **(good | change)),
                                task.task_satisfied(original, **(good | change)))

    def test_schema_and_full_mask_semantics_for_every_operation_and_limb(self):
        self.assertEqual(task.LIMBS, ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT"))
        for op in task.OPERATIONS:
            for limb in task.LIMBS:
                original = task_fixture(op, limb)
                normalized = task.validate_task(original)
                self.assertIsNot(normalized, original)
                self.assertEqual(task.validate_task(normalized), normalized)
                self.assertEqual(len(normalized["required_during"]), 3 if op in ("release", "transfer") else 4)
                self.assertEqual(len(normalized["desired_after"]), 3 if op == "release" else 4)
                for other in task.LIMBS:
                    if other != normalized["moving_limb"]:
                        self.assertEqual(normalized["desired_after"][other], original["source_contacts"][other])
                if op in ("rest", "prepare", "unload", "recovery"):
                    self.assertEqual(normalized["desired_after"], original["source_contacts"])
                self.assertNotIn("context", original)
                self.assertIsNone(normalized["root_region"])

    def test_optional_root_region_is_detached_normalized_world_xyz_not_a_posture(self):
        region = dict(center_m3=[0, -2, 3], half_size_m3=[.05, .06, .012])
        for op in task.OPERATIONS:
            original = task_fixture(op)
            original["root_region"] = deepcopy(region)
            normalized = task.validate_task(original)
            self.assertEqual(normalized["root_region"], region)
            self.assertTrue(all(type(v) is float for values in normalized["root_region"].values() for v in values))
            self.assertIsNot(normalized["root_region"], original["root_region"])
            self.assertEqual(task.validate_task(normalized), normalized)
            normalized["root_region"]["center_m3"][0] = .01
            self.assertEqual(original["root_region"], region)
        for invalid in (False, 1, [], {}, dict(center_m3=[0., 0., 0.]),
                        region | dict(joint_pose=[0.] * 25), region | dict(orientation=[1., 0., 0., 0.]),
                        region | dict(center_m3=(0., 0., 0.)), region | dict(center_m3=np.zeros(3)),
                        region | dict(half_size_m3=[.1, .1]), region | dict(center_m3=[0.] * 4)):
            with self.subTest(region=invalid), self.assertRaises(ValueError):
                task.validate_task(task_fixture("rest") | dict(root_region=invalid))
        for key in ("center_m3", "half_size_m3"):
            for value in (True, False, None, ".01", float("nan"), float("inf"), -float("inf"), 10**1000):
                invalid = deepcopy(region)
                invalid[key][1] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    task.validate_task(task_fixture("prepare") | dict(root_region=invalid))
        for value in (0., -.01):
            invalid = deepcopy(region)
            invalid["half_size_m3"][2] = value
            with self.assertRaises(ValueError):
                task.validate_task(task_fixture("recovery") | dict(root_region=invalid))

    def test_strict_fields_numbers_context_and_nonselected_release_fail_closed(self):
        changes = [
            lambda t: t.update(schema="other"), lambda t: t.update(id=" name "),
            lambda t: t.update(operation="technique"), lambda t: t.update(moving_limb=None),
            lambda t: t.update(target_hold=None), lambda t: t.update(target_foot=0),
            lambda t: t["source_contacts"].pop("RIGHT_HAND"),
            lambda t: t["source_contacts"].update(RIGHT_HAND=12),
            lambda t: t.update(required_during=["LEFT_HAND", "RIGHT_HAND", "RIGHT_FOOT"]),
            lambda t: t["desired_after"].pop("RIGHT_HAND"),
            lambda t: t.update(desired_force_ratio=.4), lambda t: t.update(stable_window_s=.499),
            lambda t: t.update(target_tolerance_m=.011), lambda t: t.update(target_tolerance_m=0),
            lambda t: t.update(target_landing_required=True), lambda t: t.update(target_landing_required=0),
            lambda t: t.update(context={"pose": [0., 0., 0.]}),
            lambda t: t.update(context={"geometry_id": "A" * 64}),
            lambda t: t.update(required_during=tuple(task.LIMBS)),
        ]
        for field in ("stable_window_s", "target_tolerance_m", "desired_force_ratio"):
            for value in (True, False, "0.5", float("nan"), float("inf"), -float("inf"), 10**1000):
                changes.append(lambda t, k=field, v=value: t.update({k: v}))
        for change in changes:
            t = task_fixture()
            change(t)
            with self.subTest(task=t), self.assertRaises(ValueError):
                task.validate_task(t)
        for key in task_fixture():
            t = task_fixture()
            del t[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                task.validate_task(t)
        for op in ("rest", "release", "transfer"):
            t = task_fixture(op)
            if op == "rest":
                t["moving_limb"] = "LEFT_HAND"
            elif op == "release":
                t["desired_force_ratio"] = .5
            else:
                t["desired_after"]["LEFT_FOOT"] = "left_foot"
            with self.assertRaises(ValueError):
                task.validate_task(t)

    def test_bind_requires_real_distinct_affordance_compatible_holds(self):
        scene = scene_fixture()
        before = deepcopy(scene)
        for limb in task.LIMBS:
            bound = task.bind_task(task_fixture("transfer", limb), scene)
            self.assertEqual(bound["task_id"], task.task_id(task_fixture("transfer", limb), scene))
            self.assertNotIn("target_position", bound)
            self.assertNotIn("target_foot", bound)
            self.assertEqual(len(bound["task_id"]), 64)
        self.assertEqual(scene, before)
        for target in ("missing", "left_foot", "right_foot", "reach_target"):
            t = task_fixture()
            t["target_hold"] = target
            with self.subTest(target=target), self.assertRaises(ValueError):
                task.bind_task(t, scene)
        for change in (
            lambda s: s["contact_regions"].append(deepcopy(s["contact_regions"][0])),
            lambda s: s["contact_regions"][0].update(affordances=["STEP"]),
            lambda s: s["contact_regions"][5].update(source_type="WALL"),
            lambda s: s["contact_regions"][5].update(position=s["contact_regions"][4]["position"]),
        ):
            changed = deepcopy(scene)
            change(changed)
            with self.assertRaises(ValueError):
                task.bind_task(task_fixture(), changed)

    def test_task_hash_binds_every_normalized_field_and_actual_geometry(self):
        scene, t = scene_fixture(), task_fixture()
        identity = task.task_id(t, scene)
        changes = [lambda t: t.update(id="other"), lambda t: t.update(stable_window_s=.6),
            lambda t: t.update(target_tolerance_m=.009),
            lambda t: t.update(context={"model_sha256": "a" * 64}),
            lambda t: t.update(context={"profile_sha256": "b" * 64})]
        for change in changes:
            changed = deepcopy(t)
            change(changed)
            self.assertNotEqual(task.task_id(changed, scene), identity)
        t["required_during"].reverse()
        self.assertEqual(task.task_id(t, scene), identity)
        scene["contact_regions"][5]["position"][2] += .001
        self.assertNotEqual(task.task_id(t, scene), identity)
        t["context"] = {"geometry_id": "0" * 64}
        with self.assertRaises(ValueError):
            task.bind_task(t, scene)

    def test_root_region_is_in_normalized_bound_task_identity(self):
        scene, maintenance = scene_fixture(), task_fixture("rest")
        identity = task.task_id(maintenance, scene)
        self.assertEqual(task.task_id(maintenance | dict(root_region=None), scene), identity)
        root_goal = maintenance | dict(root_region=dict(center_m3=[0., -.6, .8], half_size_m3=[.05, .06, .012]))
        bound = task.bind_task(root_goal, scene)
        self.assertEqual(bound["root_region"], root_goal["root_region"])
        self.assertNotEqual(bound["task_id"], identity)
        for field in ("center_m3", "half_size_m3"):
            for axis in range(3):
                changed = deepcopy(root_goal)
                changed["root_region"][field][axis] += .001
                self.assertNotEqual(task.task_id(changed, scene), bound["task_id"])
        zero = deepcopy(root_goal)
        zero["root_region"]["center_m3"][0] = -0.
        self.assertEqual(task.task_id(zero, scene), bound["task_id"])

    def test_numeric_array_shapes_codes_masks_and_actual_canonical_frames(self):
        scene = scene_fixture()
        hold_ids = tuple(reversed([r["id"] for r in scene["contact_regions"]]))
        tasks = [task_fixture(op, limb) for op in task.OPERATIONS for limb in task.LIMBS]
        arrays = task.task_arrays(tasks, scene, hold_ids)
        self.assertNotIn("target_rotations", arrays)
        for key in ("source_ids", "target_ids", "desired_after_ids", "required_mask", "desired_after_mask", "hand_mask", "foot_mask"):
            self.assertEqual(arrays[key].shape, (24, 4))
        for key in ("target_positions", "target_normals", "target_sizes", "source_positions", "source_normals",
                    "root_region_centers", "root_region_sizes"):
            self.assertEqual(arrays[key].shape, (24, 3))
        for key in ("operation_codes", "moving_codes", "desired_force_ratios", "stable_windows", "target_tolerances",
                    "target_landing_required", "root_region_required"):
            self.assertEqual(arrays[key].shape, (24,))
        for i, t in enumerate(tasks):
            np.testing.assert_array_equal(arrays["required_mask"][i], [l in t["required_during"] for l in task.LIMBS])
            self.assertEqual(arrays["operation_codes"][i], task.OPERATIONS.index(t["operation"]))
            self.assertEqual(arrays["moving_codes"][i], -1 if t["operation"] == "rest" else task.LIMBS.index(t["moving_limb"]))
            for j, limb in enumerate(task.LIMBS):
                self.assertEqual(arrays["source_ids"][i, j], hold_ids.index(t["source_contacts"][limb]))
                self.assertEqual(arrays["desired_after_ids"][i, j], hold_ids.index(t["desired_after"][limb]) if limb in t["desired_after"] else -1)
            if t["moving_limb"]:
                _, regions = task._regions(scene)
                region = regions[t["target_hold"]]
                g = canonical_geometry(region)
                frame = g.hand_frame if t["moving_limb"].endswith("HAND") else g.foot_frame
                np.testing.assert_allclose(arrays["target_positions"][i], frame.position)
                np.testing.assert_allclose(arrays["target_normals"][i], frame.normal)
        self.assertTrue(all(v.dtype.kind in "fib" for v in arrays.values()))
        for ids in (hold_ids[:-1], hold_ids + (hold_ids[0],)):
            with self.assertRaises(ValueError):
                task.task_arrays(tasks, scene, ids)
        empty = task.task_arrays([], scene, hold_ids)
        self.assertEqual(empty["source_ids"].shape, (0, 4))
        self.assertEqual(empty["target_positions"].shape, (0, 3))
        self.assertEqual(empty["root_region_centers"].shape, (0, 3))
        self.assertEqual(empty["root_region_sizes"].shape, (0, 3))
        self.assertEqual(empty["root_region_required"].shape, (0,))

    def test_root_region_arrays_are_separate_from_unchanged_64_feature_prefix(self):
        scene = scene_fixture()
        tasks = [task_fixture("rest"), task_fixture("transfer", "LEFT_HAND")]
        hold_ids = [r["id"] for r in scene["contact_regions"]]
        baseline = task.task_arrays(tasks, scene, hold_ids)
        tasks[0]["root_region"] = dict(center_m3=[0., -.6, .8], half_size_m3=[.05, .06, .012])
        arrays = task.task_arrays(tasks, scene, hold_ids)
        np.testing.assert_allclose(arrays["root_region_centers"], [[0., -.6, .8], [0., 0., 0.]])
        np.testing.assert_allclose(arrays["root_region_sizes"], [[.05, .06, .012], [0., 0., 0.]])
        np.testing.assert_array_equal(arrays["root_region_required"], [True, False])
        self.assertEqual(arrays["root_region_centers"].dtype, np.float32)
        self.assertEqual(arrays["root_region_sizes"].dtype, np.float32)
        self.assertEqual(arrays["root_region_required"].dtype, np.bool_)
        for key in baseline:
            if not key.startswith("root_region_"):
                np.testing.assert_array_equal(arrays[key], baseline[key])
        state = dict(limb_positions=np.zeros((2, 4, 3)), current_active=np.ones((2, 4), bool),
            force_ratios=np.ones((2, 4)), task_window_s=np.zeros(2), phase=np.zeros(2, np.int32),
            commands=np.zeros((2, 9)), root_position=np.zeros((2, 3)), force_baseline_available=np.ones(2, bool))
        expected = task.task_features(baseline, **state)
        actual = task.task_features(arrays, **state)
        self.assertEqual(task.FEATURE_SIZE, 64)
        self.assertEqual(actual.shape, (2, 64))
        np.testing.assert_array_equal(actual, expected)

    def test_feature_exact_64_map_actual_pose_not_force_or_commands(self):
        scene = scene_fixture()
        arrays = task.task_arrays([task_fixture("rest"), task_fixture("transfer", "LEFT_HAND")], scene,
            [r["id"] for r in scene["contact_regions"]])
        positions = np.zeros((2, 4, 3))
        positions[1, 0] = [-.1, -.1, 1.3]
        active = np.ones((2, 4), bool)
        forces = np.ones((2, 4)) * .7
        commands = np.arange(18).reshape(2, 9)
        def features():
            return task.task_features(arrays, positions, active, forces, np.array([0., .2]),
                np.array([0, 1]), commands, np.zeros((2, 3)), np.ones(2, bool))
        result = features()
        self.assertEqual(result.shape, (2, 64))
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(len(set(task.FEATURE_NAMES)), 64)
        self.assertEqual(task.FEATURE_INDEX["target_minus_limb_x_m"], 19)
        self.assertEqual(task.FEATURE_INDEX["source_distance_m"], 62)
        np.testing.assert_allclose(result[1, 19:22], arrays["target_positions"][1] - positions[1, 0])
        np.testing.assert_array_equal(result[:, 36:45], commands)
        np.testing.assert_array_equal(result[0, 19:30], np.zeros(11))
        old = result.copy()
        forces *= 0
        commands *= 0
        np.testing.assert_array_equal(features()[:, 19:28], old[:, 19:28])
        positions[1, 0, 0] += .02
        self.assertNotEqual(features()[1, 19], old[1, 19])
        forces[1, 0] = np.nan
        self.assertEqual(features()[1, 28], 0.)
        self.assertEqual(features()[1, 63], 0.)
        self.assertTrue(np.isnan(forces[1, 0]))

    def test_policy_ratio_availability_does_not_sanitize_diagnostics_or_award_unload(self):
        scene = scene_fixture()
        tasks = [task_fixture("unload", limb) for limb in task.LIMBS[:2]] * 4 + [task_fixture("rest")]
        arrays = task.task_arrays(tasks, scene, [r["id"] for r in scene["contact_regions"]])
        # An active hand equality can have three assembled rows but zero load.
        # Its zero baseline leaves the physical ratio undefined, not unloaded.
        selected_ratios = np.asarray([np.nan, np.nan, 0., 0., np.nan, np.inf, -.1, .25, np.nan])
        flags = np.asarray([False, False, True, True, True, True, True, False, True])
        ratios = np.ones((len(tasks), 4))
        for i, t in enumerate(tasks):
            if t["moving_limb"]:
                ratios[i, task.LIMBS.index(t["moving_limb"])] = selected_ratios[i]
            else:
                ratios[i] = np.nan
        before = ratios.copy()
        kwargs = dict(limb_positions=np.zeros((len(tasks), 4, 3)), current_active=np.ones((len(tasks), 4), bool),
            force_ratios=ratios, task_window_s=np.zeros(len(tasks)), phase=np.zeros(len(tasks), np.int32),
            commands=np.zeros((len(tasks), 9)), root_position=np.zeros((len(tasks), 3)), force_baseline_available=flags)
        features = task.task_features(arrays, **kwargs)
        self.assertEqual(features.shape, (len(tasks), 64))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(features[:, 28], np.zeros(len(tasks)))
        np.testing.assert_array_equal(features[:, 63], [0., 0., 1., 1., 0., 0., 0., 0., 0.])
        np.testing.assert_array_equal(features[:, 15:19], np.ones((len(tasks), 4)))
        np.testing.assert_array_equal(ratios, before)
        np.testing.assert_array_equal(features[-1, 19:30], np.zeros(11))
        np.testing.assert_array_equal(features[-1, 53:64], np.zeros(11))
        context = np.arange(len(tasks) * (636 - 64), dtype=np.float32).reshape(len(tasks), -1)
        observation = np.concatenate((features, context), axis=-1)
        self.assertEqual(observation.shape, (len(tasks), 636))
        self.assertTrue(np.isfinite(observation).all())
        np.testing.assert_array_equal(observation[:, 64:], context)
        for i in (0, 1, 4, 5, 6):
            self.assertFalse(task.task_satisfied(tasks[i], active_contacts=tasks[i]["source_contacts"],
                force_ratio=float(selected_ratios[i]), stable_window_s=.5, target_reference_feasible=True))
        for i in (2, 3):
            self.assertTrue(task.task_satisfied(tasks[i], active_contacts=tasks[i]["source_contacts"],
                force_ratio=float(selected_ratios[i]), stable_window_s=.5, target_reference_feasible=True))
        valid = task.task_features(arrays, **(kwargs | dict(force_ratios=np.ones_like(ratios),
            force_baseline_available=np.ones_like(flags))))
        untouched = [i for i in range(64) if i not in (28, 63)]
        np.testing.assert_array_equal(features[:, untouched], valid[:, untouched])
        other_bad_measurement = np.zeros((len(tasks), 9))
        other_bad_measurement[0, 0] = np.nan
        self.assertTrue(np.isnan(task.task_features(arrays, **(kwargs | dict(commands=other_bad_measurement)))[0, 36]))

    @unittest.skipUnless(os.environ.get("JAX_PLATFORMS") == "cpu", "JAX parity requires explicit JAX_PLATFORMS=cpu")
    def test_numpy_jax_cpu_zero_hand_baseline_parity_finite_636_without_force_credit(self):
        import jax
        from jax._src import xla_bridge
        import jax.numpy as jp

        scene = scene_fixture()
        tasks = [task_fixture("unload", limb) for limb in task.LIMBS[:2]] * 3 + [task_fixture("rest")]
        arrays = task.task_arrays(tasks, scene, [r["id"] for r in scene["contact_regions"]])
        n = len(tasks)
        loads, baselines = np.ones((n, 4), np.float32), np.ones((n, 4), np.float32)
        for i in range(n - 1):
            loads[i, i % 2] = 0.
            baselines[i, i % 2] = 0. if i < 2 or i >= 4 else 1.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = loads / baselines
        ratios[-1] = np.nan
        flags = np.asarray([False, False, True, True, True, True, True])
        state = dict(limb_positions=np.zeros((n, 4, 3), np.float32), current_active=np.ones((n, 4), bool),
            force_ratios=ratios, task_window_s=np.zeros(n, np.float32), phase=np.zeros(n, np.int32),
            commands=np.zeros((n, 9), np.float32), root_position=np.zeros((n, 3), np.float32), force_baseline_available=flags)
        context = np.arange(n * (636 - 64), dtype=np.float32).reshape(n, -1)
        expected_prefix = task.task_features(arrays, **state)
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            compiled = jax.jit(lambda a, s, c: jp.concatenate((task.task_features(a, **s, xp=jp), c), axis=-1))
            actual = np.asarray(compiled(arrays, state, context))
        self.assertEqual(actual.shape, (n, 636))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual[:, :64], expected_prefix, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(actual[:, 64:], context)
        np.testing.assert_array_equal(actual[:, 28], np.zeros(n))
        np.testing.assert_array_equal(actual[:, 63], [0., 0., 1., 1., 0., 0., 0.])
        self.assertTrue(np.isnan(ratios[0, 0]))
        self.assertTrue(np.isnan(ratios[1, 1]))
        for i in (0, 1, 4, 5):
            self.assertFalse(task.task_satisfied(tasks[i], active_contacts=tasks[i]["source_contacts"],
                force_ratio=float(ratios[i, i % 2]), stable_window_s=.5, target_reference_feasible=True))

    def test_allocator_order_is_explicit_not_inferred_from_foot_positions(self):
        np.testing.assert_array_equal(task.allocator_mask([[10, 20, 30, 40], [1, 0, 0, 1]]),
            [[30, 40, 10, 20], [0, 1, 1, 0]])

    def test_features_broadcast_scalar_state_and_reject_wrong_feature_widths(self):
        scene = scene_fixture()
        arrays = task.task_arrays([task_fixture(), task_fixture("transfer", "LEFT_HAND")], scene,
            [r["id"] for r in scene["contact_regions"]])
        inputs = [np.zeros((4, 3)), np.ones(4, bool), np.ones(4), 0., 0, np.zeros(9), np.zeros(3), True]
        self.assertEqual(task.task_features(arrays, *inputs).shape, (2, 64))
        single = {k: v[0] for k, v in arrays.items()}
        self.assertEqual(task.task_features(single, *inputs).shape, (64,))
        inputs[0] = np.zeros((3, 2, 4, 3))
        self.assertEqual(task.task_features(arrays, *inputs).shape, (3, 2, 64))
        inputs[5] = np.zeros(10)
        with self.assertRaises(ValueError):
            task.task_features(arrays, *inputs)
        inputs[5] = np.zeros(9)
        arrays["required_mask"] = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            task.task_features(arrays, *inputs)

    def test_phase_requires_measured_bools_and_never_invents_release(self):
        evidence = dict(required_support_valid=True, force_ratio_met=False, source_released=False,
            target_landed=False, stable_window_met=False)
        self.assertEqual(task.phase_from_measurements(**evidence), "prepare")
        evidence["force_ratio_met"] = True
        self.assertEqual(task.phase_from_measurements(**evidence), "unloaded")
        evidence["source_released"] = True
        self.assertEqual(task.phase_from_measurements(**evidence), "released")
        evidence["target_landed"] = True
        self.assertEqual(task.phase_from_measurements(**evidence), "landed")
        evidence["stable_window_met"] = True
        self.assertEqual(task.phase_from_measurements(**evidence), "stable")
        evidence["required_support_valid"] = False
        self.assertEqual(task.phase_from_measurements(**evidence), "prepare")
        evidence["source_released"] = .5
        with self.assertRaises(ValueError):
            task.phase_from_measurements(**evidence)

    def test_feature_phase_codes_have_integer_dtype_and_no_extra_batch_axis(self):
        scene = scene_fixture()
        arrays = task.task_arrays([task_fixture()] * 5, scene, [r["id"] for r in scene["contact_regions"]])
        inputs = dict(arrays=arrays, limb_positions=np.zeros((5, 4, 3)), current_active=np.ones((5, 4), bool),
            force_ratios=np.ones((5, 4)), task_window_s=np.zeros(5), commands=np.zeros((5, 9)),
            root_position=np.zeros((5, 3)), force_baseline_available=np.ones(5, bool))
        self.assertEqual(task.PHASES, ("prepare", "unloaded", "released", "landed", "stable"))
        result = task.task_features(phase=np.arange(5, dtype=np.int32), **inputs)
        self.assertEqual(result.shape, (5, 64))
        np.testing.assert_array_equal(result[:, 31:36], np.eye(5))
        scalar = task.task_features(phase=2, **inputs)
        np.testing.assert_array_equal(scalar[:, 31:36], np.tile([0., 0., 1., 0., 0.], (5, 1)))
        for phase in (np.eye(5, dtype=np.int32), np.zeros((5, 1), dtype=np.int32),
                      np.zeros(5, dtype=float), np.zeros(5, dtype=bool), "prepare"):
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                task.task_features(phase=phase, **inputs)

    def test_attached_unload_is_not_release_and_nonselected_contacts_are_mandatory(self):
        for limb in task.LIMBS:
            unload, release, transfer = (task_fixture(op, limb) for op in ("unload", "release", "transfer"))
            contacts = dict(unload["source_contacts"])
            measured = dict(active_contacts=contacts, force_ratio=.4, stable_window_s=.5, target_reference_feasible=True)
            self.assertTrue(task.task_satisfied(unload, **measured))
            self.assertFalse(task.task_satisfied(release, **measured))
            contacts.pop(limb)
            self.assertFalse(task.task_satisfied(unload, **measured))
            measured.update(force_ratio=0., source_released=True)
            self.assertTrue(task.task_satisfied(release, **measured))
            self.assertFalse(task.task_satisfied(transfer, target_distance_m=0., **measured))
            contacts[limb] = transfer["target_hold"]
            self.assertTrue(task.task_satisfied(transfer, target_distance_m=.01, **measured))
            self.assertFalse(task.task_satisfied(transfer, target_distance_m=.011, **measured))
            other = next(l for l in task.LIMBS if l != limb)
            contacts.pop(other)
            self.assertFalse(task.task_satisfied(transfer, target_distance_m=0., **measured))

    def test_prepare_unload_release_fail_closed_without_measured_root_endpoint_feasibility(self):
        for op in ("prepare", "unload", "release"):
            t = task_fixture(op, "LEFT_HAND")
            measured = dict(active_contacts=dict(t["desired_after"]), force_ratio=t["desired_force_ratio"],
                stable_window_s=.5, source_released=op == "release")
            self.assertFalse(task.task_satisfied(t, **measured))
            for value in (None, False, np.bool_(True), 1, 1., "True"):
                self.assertFalse(task.task_satisfied(t, target_reference_feasible=value, **measured))
            self.assertTrue(task.task_satisfied(t, target_reference_feasible=True, **measured))
        transfer = task_fixture("transfer", "RIGHT_FOOT")
        measured = dict(active_contacts=dict(transfer["desired_after"]), force_ratio=1., stable_window_s=.5,
            source_released=True, target_distance_m=.001)
        self.assertTrue(task.task_satisfied(transfer, **measured))
        self.assertTrue(task.task_satisfied(transfer, target_reference_feasible=False, **measured))
        measured["active_contacts"]["RIGHT_FOOT"] = "right_foot"
        self.assertFalse(task.task_satisfied(transfer, target_reference_feasible=True, **measured))

    def test_root_region_needs_finite_exact_xyz_and_every_axis_inside_supported_goal(self):
        region = dict(center_m3=[1., -2., 3.], half_size_m3=[.05, .06, .012])
        center, size = np.asarray(region["center_m3"]), np.asarray(region["half_size_m3"])
        for op in ("rest", "prepare", "recovery"):
            t = task_fixture(op) | dict(root_region=deepcopy(region))
            measured = dict(active_contacts=dict(t["source_contacts"]), force_ratio=1., stable_window_s=.5,
                target_reference_feasible=True)
            self.assertFalse(task.task_satisfied(t, **measured))
            self.assertTrue(task.task_satisfied(t, root_position=center, **measured))
            self.assertTrue(task.task_satisfied(t, root_position=center.tolist(), **measured))
            for axis in range(3):
                for sign in (-1., 1.):
                    position = center.copy()
                    position[axis] += sign * size[axis]
                    self.assertTrue(task.task_satisfied(t, root_position=position, **measured))
                    position[axis] += sign * .001
                    self.assertFalse(task.task_satisfied(t, root_position=position, **measured))
            for invalid in (None, [1., -2.], [1., -2., 3., 4.], [[1., -2., 3.]], ["1", "-2", "3"],
                            np.ones(3, bool), np.ones(3, complex), np.asarray(center, dtype=object),
                            [1., -2., float("nan")], [1., -2., float("inf")], dict(x=1., y=-2., z=3.)):
                with self.subTest(operation=op, position=invalid):
                    self.assertFalse(task.task_satisfied(t, root_position=invalid, **measured))
            contacts = dict(measured["active_contacts"])
            del contacts["RIGHT_HAND"]
            self.assertFalse(task.task_satisfied(t, **(measured | dict(active_contacts=contacts, root_position=center))))

    def test_rest_without_region_is_only_support_maintenance_not_a_root_acquisition_goal(self):
        t = task_fixture("rest")
        measured = dict(active_contacts=dict(t["source_contacts"]), force_ratio=1., stable_window_s=.5)
        self.assertTrue(task.task_satisfied(t, **measured))
        self.assertTrue(task.task_satisfied(t, root_position=[100., -200., 300.], **measured))
        self.assertTrue(task.task_satisfied(t, target_reference_feasible=False, **measured))
        self.assertFalse(task.task_satisfied(t, **(measured | dict(stable_window_s=.49))))

    def test_comparison_requires_same_physical_task_support_type_not_naturalness_rank(self):
        left = dict(geometry_id="a" * 64, model_sha256="b" * 64, profile_sha256="c" * 64,
            task_id="d" * 64, support_type="four_actual_contacts", naturalness_rank=1)
        right = left | dict(naturalness_rank=999, upper_effort=0.)
        self.assertTrue(task.task_match_quality(left, right))
        for key in ("geometry_id", "model_sha256", "profile_sha256", "task_id", "support_type"):
            self.assertFalse(task.task_match_quality(left, right | {key: "different"}))
            changed = dict(right)
            del changed[key]
            self.assertFalse(task.task_match_quality(left, changed))


if __name__ == "__main__":
    unittest.main()
