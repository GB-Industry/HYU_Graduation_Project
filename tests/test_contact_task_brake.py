"""Pure arithmetic/ABI tests. Explicit CPU JAX only; no physics or accounts.

JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    .venv/bin/python -B -m unittest tests.test_contact_task_brake
"""
from copy import deepcopy
import os
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import contact_task_native as native, contact_task_worker as worker
from scripts.contact_task_policy import controller_descriptor
from tests.test_contact_task_posture import arguments, fixture, fk, root_rotation, rot, NAMES
from tests.test_contact_task_control import feedback_fixture
from tests.test_contact_task import scene_fixture, task_fixture

brake = worker._pure().brake
posture = sys.modules[brake.__package__ + ".contact_task_posture"]


def solve(args, channel=1., root=None, rotation=None, names=NAMES, xp=np):
    return brake.brake_requests(*args, names, root_position=args[0][..., :3] if root is None else root,
        root_rotation=root_rotation(args[0][3:7]) if rotation is None else rotation, brake=channel, xp=xp)


class BrakeTests(unittest.TestCase):
    def test_neutral_and_threshold_are_bitwise_legacy_for_every_field(self):
        for moving in range(4):
            args = arguments(fixture(True), [.004, .002, -.003, .01, .5, .003, -.002, .4, -1.], moving)
            expected = posture.contact_task_requests(*args, NAMES)
            for channel in (-1., 0., .5):
                actual = solve(args, channel, root=args[0][:3]+.03, rotation=rot(0, .04))
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)
        # A0 remains old following, even if the reference has moved off cold.
        args = arguments(fixture(), np.r_[np.zeros(7), 1., 0.], 0, reference=fixture()[0][7:]+.001)
        np.testing.assert_array_equal(solve(args, 0.).motor_requests,
            posture.contact_task_requests(*args, NAMES).motor_requests)
        self.assertGreater(np.linalg.norm(solve(args, 0.).motor_requests), 0.)

    def test_brake_before_motion_holds_all25_despite_body_support_and_grip(self):
        for moving in range(4):
            args = arguments(fixture(True), [.08, .04, .06, .15, 0., 0., 0., 0., -1.], moving,
                reference=fixture(True)[0][7:]+.001)
            result = solve(args, root=args[0][:3]+[0., 0., .04])
            self.assertTrue(result.valid)
            np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
            np.testing.assert_array_equal(result.target_reference, args[1])
            self.assertEqual(result.valid_fraction, 1.)

    def test_selected_named_arm5_leg6_only_at_measured_root_so3_and_reference_waist(self):
        data = fixture(True)
        reference = data[0][7:].copy()
        reference[:3] += [.01, -.008, .012]
        root = data[0][:3]+[.003, .002, .006]
        rotation = rot(0, .012) @ rot(1, -.017) @ root_rotation(data[0][3:7]) @ rot(2, .02)
        for moving in range(4):
            args = arguments(data, [.08, .04, .06, .15, .5, .003, -.002, .6, -1.], moving, reference=reference)
            before = deepcopy(args)
            result = solve(args, root=root, rotation=rotation)
            self.assertTrue(result.valid)
            self.assertEqual(result.valid_fraction, 1.)
            np.testing.assert_array_equal(result.virtual_root_position, root)
            np.testing.assert_array_equal(result.virtual_root_rotation, rotation)
            np.testing.assert_array_equal(result.target_reference[:3], reference[:3])
            mask = np.zeros(25, bool)
            start, count = (3+moving*5, 5) if moving < 2 else (13+(moving-2)*6, 6)
            mask[start:start+count] = True
            np.testing.assert_array_equal(result.motor_requests[~mask], 0.)
            self.assertGreater(np.linalg.norm(result.motor_requests[mask]), .01)
            np.testing.assert_allclose(result.motor_requests[mask],
                np.clip(2*(result.target_reference-reference)/(1.5*.25), -1, 1)[mask], atol=1e-14)
            actual = fk(root, rotation, result.target_reference)
            points = np.concatenate((data[1], data[3])).copy()
            points[moving] = result.selected_target_position
            np.testing.assert_allclose(np.concatenate((actual[0], actual[2])), points, atol=3e-6, rtol=0.)
            for a, b in zip(args, before):
                np.testing.assert_array_equal(a, b)
            # Body proposals have no influence while braked.
            changed = list(args)
            changed[2] = np.asarray(args[2]).copy()
            changed[2][:4] = 0.
            other = solve(changed, root=root, rotation=rotation)
            for a, b in zip(result, other):
                np.testing.assert_array_equal(a, b)
            permutation = np.arange(25)[::-1]
            changed = list(args)
            changed[0] = np.r_[args[0][:7], args[0][7:][permutation]]
            changed[1], changed[-1] = args[1][permutation], args[-1][permutation]
            other = solve(changed, names=tuple(NAMES[i] for i in permutation), root=root, rotation=rotation)
            np.testing.assert_allclose(other.motor_requests[permutation], result.motor_requests, atol=1e-14)

    def test_full_valid_fallback_and_fail_closed_preserve_reference(self):
        data = fixture()
        args = arguments(data, [.1, .05, .08, .2, 1., 0., 0., 1., -1.], 0,
            target_position=data[1][0]+[0., 0., .04])
        partial = solve(args)
        self.assertTrue(partial.valid)
        self.assertIn(partial.valid_fraction, (.5, .25, .125, .0625))
        for index, value in ((8, np.full(3, 100.)), (1, np.full(25, np.nan)),
                (5, data[2]*.9), (10, np.eye(3)*1.01), (11, np.c_[data[0][7:]-1e-10, data[0][7:]+1e-10])):
            changed = list(args)
            changed[index] = value
            result = solve(changed)
            self.assertFalse(result.valid)
            self.assertEqual(result.valid_fraction, 0.)
            np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
            np.testing.assert_array_equal(result.target_reference, changed[1])
        for rotation in (np.eye(3)*1.01, np.diag([-1., 1., 1.]), np.full((3, 3), np.nan)):
            self.assertFalse(solve(args, rotation=rotation).valid)
        self.assertFalse(solve(args, channel=np.nan).valid)
        with self.assertRaises(ValueError):
            solve(args, names=(*NAMES[:-1], "fake_ankle"))

    def test_multiaxis_broadcast_and_support_grip_do_not_drive_geometry(self):
        args = list(arguments(fixture(True), [0., 0., 0., 0., .5, .003, -.002, .4, -1.], 0))
        args[2] = np.broadcast_to(args[2], (2, 1, 9)).copy()
        args[2][1, 0, 7:] = [1., 1.]
        args[3] = np.array([[0, 1, 2, 3]])
        args[4] = np.broadcast_to(args[4], (2, 1, 2, 3))
        args[6] = np.broadcast_to(args[6], (1, 4, 2, 3))
        result = solve(args, channel=1.)
        self.assertEqual(result.motor_requests.shape, (2, 4, 25))
        for field in result:
            np.testing.assert_array_equal(field[0], field[1])

    def test_scalar_batch_numpy_jax_jit_vmap_parity(self):
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            self.fail("Require explicit JAX_PLATFORMS=cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        rows = [arguments(fixture(True), [.004, .002, -.003, .01, .5, .003, -.002, .4, -1.], i) for i in range(4)]
        rows += [arguments(fixture(True), np.r_[np.zeros(7), 1., 0.], 0),
            arguments(fixture(True), [0., 0., 0., 0., 1., .01, 0., .5, -1.], 1, target_position=np.full(3, 100.))]
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            for x64 in (True, False):
                with jax.enable_x64(x64):
                    dtype = np.float64 if x64 else np.float32
                    batch = tuple(np.stack([row[i] for row in rows]).astype(dtype) for i in range(11))
                    ranges = rows[0][-1].astype(dtype)
                    root = batch[0][:, :3]+np.array([.002, -.001, .004], dtype=dtype)
                    rotation = np.stack([rot(0, .01) @ root_rotation(q[3:7]) for q in batch[0]]).astype(dtype)
                    channel = np.array([1., 1., 1., 0., 1., 1.], dtype=dtype)
                    def run(*a):
                        return brake.brake_requests(*a[:11], ranges, NAMES, root_position=a[11], root_rotation=a[12], brake=a[13], xp=jp)
                    expected = brake.brake_requests(*batch, ranges, NAMES, root_position=root, root_rotation=rotation, brake=channel)
                    for run_jax in (jax.jit(run), jax.jit(jax.vmap(run))):
                        actual = run_jax(*(jp.asarray(a) for a in (*batch, root, rotation, channel)))
                        for a, b in zip(actual, expected):
                            np.testing.assert_allclose(a, b, atol=2e-11 if x64 else 3e-5, rtol=0.)
                    for i, row in enumerate(rows):
                        result = solve((*[a[i] for a in batch], ranges), channel[i], root=root[i], rotation=rotation[i])
                        for a, b in zip(result, expected):
                            np.testing.assert_allclose(a, b[i], atol=2e-11 if x64 else 3e-5, rtol=0.)
                    np.testing.assert_array_equal(expected.valid, [True]*5+[False])

    def test_contract_helpers_are_deep_copies_and_unknown_controller_rejects(self):
        base = dict(model_abi=dict(family=worker.FAMILY, nq=32, nv=31, nu=25, neq=8),
            observation=dict(id=worker.OBSERVATION, size=636, hold_slots=8), profile="baseline",
            action=dict(id=worker.ABI, interface="task_space", size=26, active_actions=9, environment_size=9, inactive_carrier="exact_zero"),
            environment=dict(controller=controller_descriptor(), other_fields=dict(untouched=[1, 2])))
        old = deepcopy(base)
        updated = brake.initializer_contract(base)
        self.assertEqual(base, old)
        self.assertEqual(updated["action"], dict(id="contact_task_brake_motor_v1", interface="task_space_brake",
            size=26, active_actions=10, environment_size=10, inactive_carrier="exact_zero"))
        expected = old["environment"]["controller"] | dict(mode="task_space_brake", id="contact_task_controller_brake_v1",
            reference_brake_channel=9, reference_brake_threshold=.5,
            reference_brake_semantics="hold_support_references_and_track_selected_limb_at_measured_root")
        self.assertEqual(updated["environment"]["controller"], expected)
        self.assertEqual(updated | dict(action=old["action"], environment=old["environment"]), old)
        updated["environment"]["controller"]["task_space_rates"][0] = 99
        updated["environment"]["other_fields"]["untouched"][0] = 99
        self.assertEqual(base, old)
        for mode, abi, active in (("task_space", worker.ABI, 9), ("task_space_brake", brake.ABI, 10), ("motor_rates", worker.ABI, 26)):
            self.assertEqual(brake.action_contract(mode), (abi, active))
            self.assertEqual(worker._ppo_profile(active)["active_actions"], active)
        for mode in ("unknown", None, "task_space_brakes"):
            with self.assertRaises(ValueError):
                brake.action_contract(mode)
            with self.assertRaises(ValueError):
                worker._preflight(dict(controller=mode), {}, None)
            with self.assertRaises(ValueError):
                worker.binding(S(controller=mode))
            with self.assertRaises(ValueError):
                worker._checkpoint(dict(controller=mode), None)

    def test_positive_fraction_preparation_then_explicit_latch_not_teacher_or_actor_mask(self):
        scene = scene_fixture()
        tasks = [task_fixture("release", limb) for limb in ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")]
        arrays = worker._pure().task.task_arrays(tasks, scene, [r["id"] for r in scene["contact_regions"]])
        arrays["positive_controller_codes"] = np.zeros(4, int)
        feedback = feedback_fixture((4,))
        expected = brake.following_positive_action(arrays | dict(positive_controller_codes=np.zeros(4, int)), feedback)
        actual = brake.positive_action(arrays, feedback)
        np.testing.assert_array_equal(actual, expected)
        feedback["positive_brake_ready"] = np.ones(4, bool)
        actual = brake.positive_action(arrays, feedback)
        np.testing.assert_array_equal(actual[:, :4], 0.)
        np.testing.assert_array_equal(actual[:, 4:9], expected[:, 4:9])
        np.testing.assert_array_equal(actual[:, 9], 1.)
        np.testing.assert_array_equal(actual[:, 10:], 0.)
        np.testing.assert_array_equal(native._positive_action(arrays, feedback, "task_space_brake"), actual)
        feedback["stable"][:] = False
        feedback["selected_load_N"][:] = 1.
        feedback["selected_load_ratio"][:] = .01
        actual = brake.positive_action(arrays, feedback)
        np.testing.assert_array_equal(actual[:, 9], 1.)
        np.testing.assert_array_equal(actual[:, [4, 5, 8]], 0.)

    def test_braked_force_feedback_only_changes_support_and_obeys_live_gates(self):
        scene = scene_fixture()
        tasks = [task_fixture("release", "LEFT_HAND"), task_fixture("unload", "LEFT_HAND")]
        arrays = worker._pure().task.task_arrays(tasks, scene, [r["id"] for r in scene["contact_regions"]])
        arrays["positive_controller_codes"] = np.array([1, 0])
        feedback = feedback_fixture((2,))
        feedback["commands"][:, 4:7] = 0.
        legacy = brake.following_positive_action(arrays | dict(positive_controller_codes=np.zeros(2, int)), feedback)
        np.testing.assert_array_equal(brake.positive_action(arrays, feedback), legacy)
        feedback["positive_brake_ready"] = np.ones(2, bool)
        actual = brake.positive_action(arrays, feedback)
        expected = legacy.copy()
        expected[:, :4], expected[:, 9] = 0., 1.
        expected[0, 7] = .25
        np.testing.assert_array_equal(actual, expected)
        for change in (dict(stable=False), dict(source_window_s=.018), dict(target_reference_feasible=False),
                dict(required_support_valid=False), dict(reference_rate_max=.031)):
            changed = deepcopy(feedback)
            for key, value in change.items():
                changed[key][0] = value
            with self.subTest(change=change):
                actual = brake.positive_action(arrays, changed)
                self.assertEqual(actual[0, 7], 0.)
                self.assertEqual(actual[0, 9], 1.)
                np.testing.assert_array_equal(actual[1], expected[1])
        feedback["selected_load_ratio"][0] = .01
        feedback["selected_load_N"][0] = 1.
        self.assertAlmostEqual(float(brake.positive_action(arrays, feedback)[0, 7]), -.15)

    def test_positive_numpy_cpu_jax_jit_vmap_parity(self):
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            self.fail("Require explicit JAX_PLATFORMS=cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        scene = scene_fixture()
        tasks = [task_fixture("release", "LEFT_HAND"), task_fixture("unload", "RIGHT_HAND")]
        arrays = worker._pure().task.task_arrays(tasks, scene, [r["id"] for r in scene["contact_regions"]])
        arrays["positive_controller_codes"] = np.array([1, 0])
        run = lambda a, f: brake.positive_action(a, f, xp=jp)
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            for latched, stable in ((False, True), (True, True), (True, False)):
                feedback = feedback_fixture((2,))
                feedback["positive_brake_ready"] = np.full(2, latched, bool)
                feedback["stable"][:] = stable
                expected = brake.positive_action(arrays, feedback)
                for mapped in (jax.jit(run), jax.jit(jax.vmap(run))):
                    actual = mapped(jax.tree.map(jp.asarray, arrays), jax.tree.map(jp.asarray, feedback))
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.)


if __name__ == "__main__":
    unittest.main()
