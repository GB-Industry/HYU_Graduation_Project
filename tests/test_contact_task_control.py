"""Pure comparator diagnostics: no engine, account, GPU or learned-action rules.

Run with JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python tests/test_contact_task_control.py
"""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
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
    @classmethod
    def setUpClass(cls):
        revision_path = "31c386b:src/boulder_v1/contact_task_control.py"
        source = subprocess.check_output(["git", "show", revision_path], cwd=SOURCE.parents[2], text=True)
        cls.legacy_control = ModuleType("_contact_task_control_fraction_v1_reference")
        exec(compile(source, revision_path, "exec"), cls.legacy_control.__dict__)

    def setUp(self):
        self.scene = scene_fixture()
        self.holds = [r["id"] for r in self.scene["contact_regions"]]

    def test_scalar_and_batched_zero26_body_support_and_combined_channel_masks(self):
        for controller in (0, 1):
            for op in ("prepare", "unload"):
                for limb in task.LIMBS:
                    original = task_fixture(op, limb)
                    tasks = [original] + [original | dict(context=dict(positive_control_ablation=v))
                        for v in task.POSITIVE_CONTROL_ABLATIONS]
                    arrays = task.task_arrays(tasks, self.scene, self.holds)
                    arrays["positive_controller_codes"] = np.full(5, controller, np.int32)
                    feedback = feedback_fixture((5,))
                    before = deepcopy(feedback)
                    actions = control.positive_action(arrays, feedback)
                    self.assertEqual(actions.shape, (5, 26))
                    self.assertEqual(actions.dtype, np.float32)
                    if controller == 1 and op == "prepare" and limb in task.LIMBS[2:]:
                        np.testing.assert_array_equal(actions[0, :3], 0.)
                    else:
                        self.assertGreater(np.linalg.norm(actions[0, :3]), 0.)
                    self.assertAlmostEqual(float(actions[0, 7]), (.6 if controller == 0 else .25) if op == "unload" else 0.)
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

    def test_fraction_v1_all_actions_match_pinned_legacy_scalar_and_batch(self):
        tasks = [task_fixture(op, limb) for op in task.OPERATIONS for limb in task.LIMBS]
        tasks += [task_fixture(op, limb) | dict(context=dict(positive_control_ablation=v))
            for op in ("prepare", "unload") for limb in task.LIMBS for v in task.POSITIVE_CONTROL_ABLATIONS]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        arrays["positive_controller_codes"] = np.zeros(len(tasks), np.int32)
        # Include signed/zero target deltas, not only the original upward fixture.
        arrays["target_positions"][::3] = arrays["source_positions"][::3] + [-.2, .02, -.06]
        arrays["target_positions"][1::3] = arrays["source_positions"][1::3]
        cases = ({}, dict(required_support_valid=False), dict(reference_rate_max=.030001),
            dict(stable=False, target_reference_feasible=False, source_window_s=.1),
            dict(selected_load_N=10., selected_load_ratio=.1), dict(selected_load_N=np.nan),
            dict(selected_load_ratio=np.nan), dict(selected_load_N=np.nan, selected_load_ratio=np.nan),
            dict(selected_load_N=-1., selected_load_ratio=-1.), dict(landed=True),
            dict(selected_attached=False, released=True, target_distance=.001),
            dict(commands=np.zeros(9, np.float32)), dict(root_position=[.02, -.59, .83]))
        for change in cases:
            feedback = feedback_fixture((len(tasks),))
            for key, value in change.items():
                feedback[key][...] = value
            with self.subTest(change=change):
                expected = self.legacy_control.positive_action(arrays, feedback)
                actual = control.positive_action(arrays, feedback)
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
                for i in range(len(tasks)):
                    a, f = ({k: v[i] for k, v in data.items()} for data in (arrays, feedback))
                    scalar = control.positive_action(a, f)
                    reference = self.legacy_control.positive_action(a, f)
                    np.testing.assert_array_equal(scalar.view(np.uint32), reference.view(np.uint32))
                    np.testing.assert_array_equal(scalar.view(np.uint32), actual[i].view(np.uint32))
        del feedback["target_reference_feasible"]
        np.testing.assert_array_equal(control.positive_action(arrays, feedback).view(np.uint32),
            self.legacy_control.positive_action(arrays, feedback).view(np.uint32))

    def test_default_controller_completion_metadata_and_rest_bit_identity(self):
        rests = [task_fixture("rest")] + [task_fixture("rest") | dict(root_region=dict(
            center_m3=center, half_size_m3=[.05, .06, .012]))
            for center in ([.02, -.59, .81], [.3, -.2, 1.], [-.3, -.9, .4])]
        tasks = rests + [task_fixture(op, limb) for op in task.OPERATIONS for limb in task.LIMBS]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        arrays.pop("positive_controller_codes", None)
        feedback = feedback_fixture((len(tasks),))
        for change in ({}, dict(commands=np.zeros(9, np.float32)), dict(landed=True),
                dict(root_position=[.02, -.59, .83]), dict(required_support_valid=False, stable=False),
                dict(source_window_s=.1, target_reference_feasible=False), dict(reference_rate_max=np.nan)):
            measured = deepcopy(feedback)
            for key, value in change.items():
                measured[key][...] = value
            expected = control.positive_action(arrays, measured)
            legacy = self.legacy_control.positive_action(arrays, measured)
            rest = arrays["moving_codes"] < 0
            np.testing.assert_array_equal(expected[rest].view(np.uint32), legacy[rest].view(np.uint32))
            for completion in (False, True):
                explicit = arrays | dict(positive_controller_codes=np.ones(len(tasks), np.int32),
                    event_completion=np.full(len(tasks), completion, bool))
                np.testing.assert_array_equal(control.positive_action(explicit, measured).view(np.uint32),
                    expected.view(np.uint32))
                for controller in (0, 1):
                    explicit["positive_controller_codes"][:] = controller
                    actual = control.positive_action(explicit, measured)
                    np.testing.assert_array_equal(actual[rest].view(np.uint32), legacy[rest].view(np.uint32))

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
            cases = (({}, .25), (dict(required_support_valid=False), 0.),
                (dict(reference_rate_max=.030001), 0.), (dict(reference_rate_max=.03), .25),
                (dict(selected_load_N=np.nan, selected_load_ratio=np.nan), 0.),
                (dict(selected_load_N=-1., selected_load_ratio=-1.), 0.),
                (dict(selected_load_N=np.nan), .25), (dict(selected_load_ratio=np.nan), 0.),
                (dict(selected_load_ratio=np.inf), 0.), (dict(selected_load_ratio=-np.inf), 0.),
                (dict(selected_load_ratio=-.001), 0.), (dict(selected_load_ratio=0.), -.15),
                (dict(landed=True), -.4), (dict(commands=np.zeros(9, np.float32)), .25),
                (dict(stable=False), 0.), (dict(target_reference_feasible=False), 0.),
                (dict(source_window_s=.499), 0.), (dict(source_window_s=.5), .25))
            for change, expected_support in cases:
                measured = deepcopy(feedback)
                for key, value in change.items():
                    measured[key][...] = value
                with self.subTest(limb=limb, change=change):
                    actions = control.positive_action(arrays, measured)
                    self.assertAlmostEqual(float(actions[1, 7]), expected_support)
                    self.assertEqual(actions[1, 7], actions[0, 7])
                    np.testing.assert_array_equal(np.delete(actions[1], 7), 0.)
            del feedback["target_reference_feasible"]
            np.testing.assert_array_equal(control.positive_action(arrays, feedback)[:, 7], 0.)

    def test_measured_ratio_feedback_scalar_batch_direction_deadband_and_bounds(self):
        self.assertEqual(control.POSITIVE_CONTROL_VERSION, "contact_task_positive_control_v3")
        cases = (("unload", .5, .8, .25), ("unload", .5, .53, .1),
            ("unload", .5, .48, 0.), ("unload", .5, .485, 0.), ("unload", .5, .475, 0.),
            ("unload", .5, .491, .022), ("unload", .5, .469, -.022),
            ("unload", .5, .45, -.06), ("unload", .5, 0., -.15),
            ("unload", .01, 0., 0.), ("unload", .01, .04, .08),
            ("release", 0., .8, .25), ("release", 0., .14, .08),
            ("release", 0., .105, 0.), ("release", 0., .095, 0.), ("release", 0., 0., -.15),
            ("transfer", 1., .8, .25), ("transfer", 1., .1, 0.), ("transfer", 1., .07, -.06))
        tasks = [task_fixture(op, limb)
            for limb in task.LIMBS for op, desired, _, _ in cases]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        # Exercise the numeric target floor without relaxing the unload task schema.
        arrays["desired_force_ratios"][:] = np.tile([desired for _, desired, _, _ in cases], 4)
        feedback = feedback_fixture((len(tasks),))
        feedback["selected_load_ratio"][:] = np.tile([ratio for _, _, ratio, _ in cases], 4)
        expected = np.tile([rate for _, _, _, rate in cases], 4)
        baseline = control.positive_action(arrays, feedback)
        np.testing.assert_allclose(baseline[:, 7], expected, rtol=0, atol=1e-7)
        for fraction in (0., .2, .5, 1.):
            feedback["commands"][:, 7] = fraction
            actions = control.positive_action(arrays, feedback)
            np.testing.assert_array_equal(actions.view(np.uint32), baseline.view(np.uint32))
            for i in range(len(tasks)):
                scalar = control.positive_action({k: v[i] for k, v in arrays.items()},
                    {k: v[i] for k, v in feedback.items()})
                np.testing.assert_array_equal(scalar.view(np.uint32), actions[i].view(np.uint32))

    def test_rest_and_landing_fraction_restore_keep_old_logic(self):
        rest = task_fixture("rest") | dict(root_region=dict(
            center_m3=[.02, -.59, .81], half_size_m3=[.05, .06, .012]))
        tasks = [rest] + [task_fixture(op, limb)
            for op in ("unload", "release", "transfer") for limb in task.LIMBS]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        feedback = feedback_fixture((len(tasks),))
        rest_action = control.positive_action({k: v[0] for k, v in arrays.items()}, feedback_fixture())
        expected_rest = np.zeros(26, np.float32)
        expected_rest[:3] = np.clip((arrays["root_region_centers"][0]-feedback["root_position"][0])
            / np.asarray([.025, .015, .02]), -1., 1.)
        np.testing.assert_array_equal(rest_action.view(np.uint32), expected_rest.view(np.uint32))
        feedback["required_support_valid"][:] = False
        feedback["stable"][:] = False
        feedback["target_reference_feasible"][:] = False
        feedback["source_window_s"][:] = .1
        feedback["selected_load_ratio"][:] = np.nan
        feedback["landed"][:] = True
        expected_rest[5] = np.clip(-feedback["commands"][0, 5]/.015, -1., 1.)
        for fraction, expected in ((0., -1.), (.8, -.4), (1., 0.)):
            feedback["commands"][:, 7] = fraction
            actions = control.positive_action(arrays, feedback)
            np.testing.assert_allclose(actions[:, 7], expected, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(np.delete(actions[0], 7).view(np.uint32),
                np.delete(expected_rest, 7).view(np.uint32))

    def test_body_only_preserves_measured_and_command_root_tracking_gates(self):
        for limb in task.LIMBS[:2]:
            original = task_fixture("unload", limb)
            arrays = task.task_arrays([original, original | dict(context=dict(positive_control_ablation="body_only"))],
                self.scene, self.holds)
            desired = np.asarray([-.0195 if limb == "LEFT_HAND" else .0195, 0., .03], np.float32)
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

    def test_v3_body_proposals_are_signed_target_relative_with_no_vertical_foot_bias(self):
        deltas = ([.04, .3, .02], [-.04, -.3, -.02], [0., .3, 0.], [1., 0., 1.], [-1., 0., -1.])
        tasks = [task_fixture("prepare", limb) for limb in task.LIMBS[:2] for _ in deltas]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        arrays["positive_controller_codes"] = np.ones(len(tasks), np.int32)
        arrays["target_positions"] = arrays["source_positions"] + np.tile(np.asarray(deltas, np.float32), (2, 1))
        feedback = feedback_fixture((len(tasks),))
        feedback["commands"][:, :3] = 0.
        actions = control.positive_action(arrays, feedback)
        expected = np.tile([[.24, 0., .5], [-.24, 0., -.5], [0., 0., 0.], [.8, 0., 1.], [-.8, 0., -1.]], (2, 1))
        np.testing.assert_allclose(actions[:, :3], expected, rtol=0, atol=2e-6)
        for displacement, direction in ((.02, -1.), (-.02, 1.)):
            measured = deepcopy(feedback)
            measured["root_position"][:, 2] += displacement
            self.assertEqual(np.sign(control.positive_action(arrays, measured)[0, 2]), direction)

        tasks = [task_fixture(op, limb) for op in ("unload", "release", "transfer") for limb in task.LIMBS[2:]]
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        feedback = feedback_fixture((len(tasks),))
        feedback["commands"][:, :3] = 0.
        # At 7 cm the new 8 cm proposal remains forward; the old 3.5 cm one reverses.
        signs = np.tile([1., -1.], 3)
        feedback["root_position"][:, 0] += signs * .07
        actions = control.positive_action(arrays, feedback)
        np.testing.assert_allclose(actions[:, 0], signs * .4, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(actions[:, 1:3], 0.)
        for change in (dict(selected_load_ratio=.1, selected_load_N=10.), dict(landed=True)):
            measured = deepcopy(feedback)
            for key, value in change.items():
                measured[key][...] = value
            measured["commands"][:, 0] = signs * .025
            np.testing.assert_array_equal(control.positive_action(arrays, measured)[:, :3], 0.)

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
        cases = (("unload", {}, .25), ("unload", dict(selected_load_ratio=.53), .1),
            ("unload", dict(selected_load_ratio=.485), 0.), ("unload", dict(selected_load_ratio=.475), 0.),
            ("unload", dict(selected_load_ratio=.45), -.06), ("unload", dict(selected_load_ratio=0.), -.15),
            ("unload", dict(required_support_valid=False), 0.), ("unload", dict(stable=False), 0.),
            ("unload", dict(target_reference_feasible=False), 0.), ("unload", dict(source_window_s=.499), 0.),
            ("unload", dict(source_window_s=.5, reference_rate_max=.03), .25),
            ("unload", dict(reference_rate_max=.030001), 0.), ("unload", dict(selected_load_ratio=np.nan), 0.),
            ("unload", dict(selected_load_ratio=np.inf), 0.), ("unload", dict(selected_load_ratio=-.1), 0.),
            ("unload", dict(selected_load_N=np.nan), .25), ("unload", dict(landed=True, stable=False), -.4),
            ("release", dict(selected_load_ratio=.1), 0.), ("transfer", dict(selected_load_ratio=.07), -.06),
            ("rest", {}, 0.), ("rest", dict(landed=True, stable=False), -.4))
        offset = len(tasks)
        tasks += [task_fixture(op, "LEFT_HAND") for op, _, _ in cases]
        count = len(tasks)
        feedback = feedback_fixture((len(tasks),))
        feedback["required_support_valid"][4:8] = False
        feedback["selected_load_N"][8:12] = np.nan
        feedback["selected_load_ratio"][8:12] = np.nan
        feedback["reference_rate_max"][16:20] = .030001
        feedback["root_position"][24:28] = np.nan
        feedback["selected_load_N"][32:] = 10.
        for i, (_, change, _) in enumerate(cases, offset):
            for key, value in change.items():
                feedback[key][i] = value
        tasks *= 2
        arrays = task.task_arrays(tasks, self.scene, self.holds)
        arrays["positive_controller_codes"] = np.repeat(np.arange(2, dtype=np.int32), count)
        feedback = {k: np.concatenate((v, v), axis=0) for k, v in feedback.items()}
        expected = control.positive_action(arrays, feedback)
        legacy_arrays, legacy_feedback = ({k: v[:count] for k, v in data.items()} for data in (arrays, feedback))
        legacy = self.legacy_control.positive_action(legacy_arrays, legacy_feedback)
        np.testing.assert_array_equal(expected[:count].view(np.uint32), legacy.view(np.uint32))
        np.testing.assert_allclose(expected[count+offset:, 7], [rate for _, _, rate in cases], rtol=0, atol=1e-7)
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            bound = task.task_arrays(tasks, self.scene, self.holds, xp=jp)
            bound["positive_controller_codes"] = jp.asarray(arrays["positive_controller_codes"])
            for key in arrays:
                np.testing.assert_array_equal(bound[key], arrays[key])
            compiled = jax.jit(lambda a, f: control.positive_action(a, f, xp=jp))
            actual = compiled(bound, feedback)
            vmapped = jax.jit(jax.vmap(lambda a, f: control.positive_action(a, f, xp=jp)))(bound, feedback)
            for result in (actual, vmapped):
                np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)
                self.assertEqual(result.shape, (len(tasks), 26))
                self.assertEqual(result.dtype, np.float32)
            legacy_jax = jax.jit(lambda a, f: self.legacy_control.positive_action(a, f, xp=jp))(
                {k: v[:count] for k, v in bound.items()}, legacy_feedback)
            rest = legacy_arrays["moving_codes"] < 0
            for result in (actual, vmapped):
                np.testing.assert_array_equal(np.asarray(result[:count]).view(np.uint32),
                    np.asarray(legacy_jax).view(np.uint32))
                np.testing.assert_array_equal(np.asarray(result[count:])[rest].view(np.uint32),
                    np.asarray(legacy_jax)[rest].view(np.uint32))
            default_jax = compiled({k: v[count:] for k, v in bound.items() if k != "positive_controller_codes"},
                {k: v[count:] for k, v in feedback.items()})
            np.testing.assert_allclose(default_jax, expected[count:], rtol=0, atol=1e-6)
            for i in list(range(4)) + list(range(offset, count)) + list(range(count+offset, len(tasks))):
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
