"""Pure comparator diagnostics: no engine, account, GPU or learned-action rules.

Run with JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python tests/test_contact_task_control.py
"""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_contact_task import scene_fixture, task_fixture, task


SOURCE = Path(__file__).resolve().parents[1] / "src/boulder_v1/contact_task_control.py"
SPEC = importlib.util.spec_from_file_location("_contact_task_control_pure_test", SOURCE)
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)


def feedback_fixture(shape=()):
    command = np.asarray([.005, -.002, .003, .02, .25, .006, .004, .8, .4], np.float32)
    root = np.asarray([0., -.6, .8], np.float32)
    points = np.asarray([[-.2, -.08, 1.4], [.2, -.08, 1.4], [-.2, -.08, .25], [.2, -.08, .25]], np.float32)
    feedback = dict(commands=np.broadcast_to(command, shape + (9,)).copy(),
        cold_root_position=np.broadcast_to(root, shape + (3,)).copy(),
        root_position=np.broadcast_to(root, shape + (3,)).copy(),
        moving_limb_points=np.broadcast_to(points, shape + (4, 3)).copy())
    for key, value in dict(reference_rate_max=0., selected_load_N=100., selected_load_ratio=.8,
            source_window_s=.6, target_distance=.13, task_window_s=.2).items():
        feedback[key] = np.full(shape, value, np.float32)
    for key, value in dict(required_support_valid=True, stable=True, released=False, landed=False,
            selected_attached=True, target_reference_feasible=True).items():
        feedback[key] = np.full(shape, value, bool)
    return feedback


class ContactTaskControlTests(unittest.TestCase):
    def setUp(self):
        self.scene = scene_fixture()
        self.holds = [r["id"] for r in self.scene["contact_regions"]]

    def test_scalar_and_batched_zero26_body_support_and_combined_channel_masks(self):
        for op in ("prepare", "unload"):
            for limb in task.LIMBS:
                original = task_fixture(op, limb)
                tasks = [original] + [original | dict(context=dict(positive_control_ablation=v))
                    for v in task.POSITIVE_CONTROL_ABLATIONS]
                arrays = task.task_arrays(tasks, self.scene, self.holds)
                feedback = feedback_fixture((5,))
                before = deepcopy(feedback)
                actions = control.positive_action(arrays, feedback)
                self.assertEqual(actions.shape, (5, 26))
                self.assertEqual(actions.dtype, np.float32)
                self.assertGreater(np.linalg.norm(actions[0, :3]), 0.)
                self.assertAlmostEqual(float(actions[0, 7]), .6 if op == "unload" else 0.)
                np.testing.assert_array_equal(actions[1], np.zeros(26, np.float32))
                for row, channels in ((2, [0, 1, 2]), (3, [7])):
                    expected = np.zeros(26, np.float32)
                    expected[channels] = actions[0, channels]
                    np.testing.assert_array_equal(actions[row], expected)
                np.testing.assert_array_equal(actions[4].view(np.uint32), actions[0].view(np.uint32))
                np.testing.assert_array_equal(actions[:, [3, 4, 5, 6, 8]], 0.)
                np.testing.assert_array_equal(actions[:, 9:], 0.)
                for i in range(5):
                    scalar = control.positive_action({k: v[i] for k, v in arrays.items()},
                        {k: v[i] for k, v in feedback.items()})
                    self.assertEqual(scalar.shape, (26,))
                    np.testing.assert_array_equal(scalar.view(np.uint32), actions[i].view(np.uint32))
                for key in feedback:
                    np.testing.assert_array_equal(feedback[key], before[key])

    def test_default_combined_bit_identity_across_measurement_and_command_branches(self):
        tasks = [task_fixture(op, limb) for op in ("prepare", "unload") for limb in task.LIMBS]
        baseline = task.task_arrays(tasks, self.scene, self.holds)
        combined = task.task_arrays([t | dict(context=dict(positive_control_ablation="combined")) for t in tasks],
            self.scene, self.holds)
        feedback = feedback_fixture((len(tasks),))
        cases = ({}, dict(required_support_valid=False), dict(reference_rate_max=.030001), dict(stable=False),
            dict(target_reference_feasible=False), dict(source_window_s=.499), dict(selected_load_ratio=.1),
            dict(selected_load_ratio=np.nan), dict(selected_load_N=np.nan), dict(landed=True),
            dict(root_position=np.asarray([np.nan, -.6, .8])), dict(commands=np.zeros(9, np.float32)))
        for change in cases:
            measured = deepcopy(feedback)
            for key, value in change.items():
                measured[key][...] = value
            with self.subTest(change=change):
                default_action = control.positive_action(baseline, measured)
                explicit_action = control.positive_action(combined, measured)
                np.testing.assert_array_equal(default_action.view(np.uint32), explicit_action.view(np.uint32))

    def test_support_only_retains_offload_measurement_readiness_and_landing_gates(self):
        for limb in task.LIMBS:
            original = task_fixture("unload", limb)
            arrays = task.task_arrays([original, original | dict(context=dict(positive_control_ablation="support_only"))],
                self.scene, self.holds)
            feedback = feedback_fixture((2,))
            cases = (({}, .6), (dict(required_support_valid=False), 0.),
                (dict(reference_rate_max=.030001), 0.), (dict(reference_rate_max=.03), .6),
                (dict(selected_load_N=np.nan, selected_load_ratio=np.nan), 0.),
                (dict(selected_load_N=-1., selected_load_ratio=-1.), 0.),
                (dict(selected_load_N=np.nan), .6), (dict(selected_load_ratio=np.nan), .6),
                (dict(landed=True), -.4), (dict(commands=np.zeros(9, np.float32)), 0.),
                (dict(stable=False, target_reference_feasible=False, source_window_s=.1), .6))
            for change, expected_support in cases:
                measured = deepcopy(feedback)
                for key, value in change.items():
                    measured[key][...] = value
                with self.subTest(limb=limb, change=change):
                    actions = control.positive_action(arrays, measured)
                    self.assertAlmostEqual(float(actions[1, 7]), expected_support)
                    self.assertEqual(actions[1, 7], actions[0, 7])
                    np.testing.assert_array_equal(np.delete(actions[1], 7), 0.)

    def test_body_only_preserves_measured_and_command_root_tracking_gates(self):
        for limb in task.LIMBS[:2]:
            original = task_fixture("unload", limb)
            arrays = task.task_arrays([original, original | dict(context=dict(positive_control_ablation="body_only"))],
                self.scene, self.holds)
            desired = np.asarray([-.0325 if limb == "LEFT_HAND" else .0325, .015, .06], np.float32)
            for track_command in (False, True):
                feedback = feedback_fixture((2,))
                if track_command:
                    feedback["commands"][:, :3] = desired
                else:
                    feedback["root_position"] += desired
                actions = control.positive_action(arrays, feedback)
                np.testing.assert_allclose(actions[:, :3], 0., rtol=0, atol=4e-6)
                np.testing.assert_array_equal(actions[1, :3], actions[0, :3])
                np.testing.assert_array_equal(actions[1, 3:], 0.)

    def test_ablation_never_bypasses_missing_invalid_boolean_or_nonfinite_feedback(self):
        tasks = [task_fixture("unload", limb) | dict(context=dict(positive_control_ablation=v))
            for limb in task.LIMBS for v in task.POSITIVE_CONTROL_ABLATIONS]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        feedback = feedback_fixture((len(tasks),))
        for key in feedback:
            if key == "target_reference_feasible":
                continue
            measured = dict(feedback)
            del measured[key]
            with self.subTest(missing=key):
                np.testing.assert_array_equal(control.positive_action(arrays, measured), 0.)
        for key in ("required_support_valid", "stable", "released", "landed", "selected_attached", "target_reference_feasible"):
            for dtype in (np.int32, np.float32, str):
                with self.subTest(boolean=key, dtype=dtype):
                    measured = feedback | {key: feedback[key].astype(dtype)}
                    np.testing.assert_array_equal(control.positive_action(arrays, measured), 0.)
        for key in ("commands", "cold_root_position", "root_position", "reference_rate_max", "source_window_s",
                "target_distance", "task_window_s", "moving_limb_points"):
            for value in (np.nan, np.inf, -np.inf):
                measured = deepcopy(feedback)
                measured[key][...] = value
                with self.subTest(nonfinite=key, value=value):
                    np.testing.assert_array_equal(control.positive_action(arrays, measured), 0.)
        empty = task.task_arrays([], self.scene, self.holds)
        self.assertEqual(control.positive_action(empty, feedback_fixture((0,))).shape, (0, 26))

    @unittest.skipUnless(os.environ.get("JAX_PLATFORMS") == "cpu", "JAX parity requires explicit JAX_PLATFORMS=cpu")
    def test_numpy_cpu_jax_binding_jit_vmap_and_scalar_parity(self):
        if importlib.util.find_spec("jax") is None:
            self.skipTest("JAX not installed")
        import jax
        from jax._src import xla_bridge
        import jax.numpy as jp

        tasks = [task_fixture(op, limb) | dict(context=dict(positive_control_ablation=v))
            for op in ("prepare", "unload") for limb in task.LIMBS for v in task.POSITIVE_CONTROL_ABLATIONS]
        tasks += [task_fixture(op, limb) for op in task.OPERATIONS for limb in task.LIMBS]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        feedback = feedback_fixture((len(tasks),))
        feedback["required_support_valid"][4:8] = False
        feedback["selected_load_N"][8:12] = np.nan
        feedback["selected_load_ratio"][8:12] = np.nan
        feedback["reference_rate_max"][16:20] = .030001
        feedback["root_position"][24:28] = np.nan
        feedback["selected_load_N"][32:] = 10.
        expected = control.positive_action(arrays, feedback)
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            bound = task.task_arrays(tasks, self.scene, self.holds, xp=jp)
            for key in arrays:
                np.testing.assert_array_equal(bound[key], arrays[key])
            compiled = jax.jit(lambda a, f: control.positive_action(a, f, xp=jp))
            actual = compiled(bound, feedback)
            vmapped = jax.jit(jax.vmap(lambda a, f: control.positive_action(a, f, xp=jp)))(bound, feedback)
            for result in (actual, vmapped):
                np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)
                self.assertEqual(result.shape, (len(tasks), 26))
                self.assertEqual(result.dtype, np.float32)
            for i in range(4):
                single = compiled({k: v[i] for k, v in bound.items()}, {k: v[i] for k, v in feedback.items()})
                self.assertEqual(single.shape, (26,))
                np.testing.assert_allclose(single, expected[i], rtol=0, atol=1e-6)
            features = dict(limb_positions=feedback["moving_limb_points"], current_active=np.ones((len(tasks), 4), bool),
                force_ratios=np.ones((len(tasks), 4), np.float32), task_window_s=feedback["task_window_s"],
                phase=np.zeros(len(tasks), np.int32), commands=feedback["commands"], root_position=feedback["cold_root_position"],
                force_baseline_available=np.ones(len(tasks), bool))
            expected_features = task.task_features(arrays, **features)
            actual_features = jax.jit(lambda a, f: task.task_features(a, **f, xp=jp))(bound, features)
            np.testing.assert_allclose(actual_features, expected_features, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
