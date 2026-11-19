"""Pure CPU geometry plus fenced fake Native/GPU dispatch, never actual jobs.

JAX_PLATFORMS=cpu PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    .venv/bin/python -B -m unittest tests.test_contact_task_stance
"""
from collections import namedtuple
from copy import deepcopy
import os
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_contact_task_brake import brake, native, posture, worker
from tests.test_contact_task_posture import arguments, fixture, fk, root_rotation, rot, NAMES

stance = worker._pure().stance


def solve(args, channel=1., root=None, rotation=None, names=NAMES, xp=np):
    return stance.stance_requests(*args, names, root_position=args[0][..., :3] if root is None else root,
        root_rotation=root_rotation(args[0][3:7]) if rotation is None else rotation, brake=channel, xp=xp)


class StanceTests(unittest.TestCase):
    def test_support_wrench_world_rotation_sign_damping_clamps_and_disabled_zero(self):
        zero, identity = np.zeros(3), np.eye(3)
        current = rot(0, .3) @ rot(1, -.2)
        desired = rot(2, .08) @ current
        velocity, omega = np.array([.005, -.002, .001]), np.array([.01, -.02, .03])
        force, moment = stance.support_wrench(zero, [.001, -.002, .003], current, desired, velocity, omega, True)
        np.testing.assert_allclose(force, 400*np.array([.001, -.002, .003])-40*velocity, atol=1e-14)
        np.testing.assert_allclose(moment, [0., 0., 10*np.sin(.08)]-omega, atol=1e-14)
        force, moment = stance.support_wrench(zero, [1., -1., 1.], identity, rot(0, .8), zero, [0., 100., -100.], True)
        np.testing.assert_array_equal(force, [20., -20., 20.])
        np.testing.assert_array_equal(moment, [5., -5., 5.])
        for field in stance.support_wrench(zero, zero, current, current, zero, zero, True):
            np.testing.assert_array_equal(field, 0.)
        for field in stance.support_wrench(np.full(3, np.nan), zero, np.full((3, 3), np.nan), identity,
                np.full(3, np.nan), np.full(3, np.nan), False):
            np.testing.assert_array_equal(field, 0.)
        with self.assertRaises(ValueError):
            stance.support_wrench(np.zeros(2), zero, identity, identity, zero, zero, True)

    def test_support_wrench_numpy_cpu_jax_jit_vmap_parity(self):
        self.assertEqual(os.environ.get("JAX_PLATFORMS"), "cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            for x64 in (True, False):
                with jax.enable_x64(x64):
                    dtype = np.float64 if x64 else np.float32
                    inputs = tuple(np.asarray(v, dtype=dtype) for v in (
                        [[0., .001, -.002], [1., 2., 3.], [0., 0., 0.]],
                        [[.001, -.002, .003], [0., 0., 0.], [.1, -.1, .1]],
                        [rot(0, .3) @ rot(1, -.2), np.eye(3), np.eye(3)],
                        [rot(2, .08) @ rot(0, .3) @ rot(1, -.2), rot(1, .3), rot(0, .8)],
                        [[.005, -.002, .001], [1., 1., 1.], [.1, 2., -.3]],
                        [[.01, -.02, .03], [1., 1., 1.], [100., -100., 100.]]))
                    mask = np.array([True, False, True])
                    before = deepcopy(inputs)
                    expected = stance.support_wrench(*inputs, mask)
                    run = lambda *args: stance.support_wrench(*args, xp=jp)
                    for mapped in (jax.jit(run), jax.jit(jax.vmap(run))):
                        actual = mapped(*(jp.asarray(v) for v in (*inputs, mask)))
                        for a, b in zip(actual, expected):
                            np.testing.assert_allclose(a, b, atol=2e-13 if x64 else 3e-5, rtol=0.)
                    for a, b in zip(inputs, before):
                        np.testing.assert_array_equal(a, b)

    def test_all_channels_exact_legacy_identity_including_lagged_reference(self):
        for moving in range(4):
            for command in ([.004, .002, -.003, .01, .5, .003, -.002, .4, -1.], np.r_[np.zeros(7), 1., 0.]):
                args = arguments(fixture(True), command, moving, reference=fixture(True)[0][7:]+.001)
                expected = posture.contact_task_requests(*args, NAMES)
                for channel in (-1., 0., .5, 1.):
                    actual = solve(args, channel, root=args[0][:3]+.03, rotation=rot(0, .04))
                    for a, b in zip(actual, expected):
                        np.testing.assert_array_equal(a, b)

    def test_body_goal_tracks_all_source_ENDs_independent_of_measured_root_and_feedback(self):
        data = fixture(True)
        reference = data[0][7:]+.001
        reference[:3] += [.009, -.007, .011]
        for moving in range(4):
            args = arguments(data, [.004, .002, -.003, .01, 0., 0., 0., 0., -1.], moving, reference=reference)
            before = deepcopy(args)
            result = solve(args, root=data[0][:3]+100., rotation=rot(0, .4) @ rot(1, -.3))
            self.assertTrue(result.valid)
            self.assertEqual(result.valid_fraction, 1.)
            np.testing.assert_array_equal(result.virtual_root_position, data[0][:3]+args[2][:3])
            np.testing.assert_allclose(result.virtual_root_rotation, root_rotation(data[0][3:7]) @ rot(2, .01), atol=1e-14)
            np.testing.assert_array_equal(result.target_reference[:3], data[0][7:10])
            self.assertGreater(np.linalg.norm(result.motor_requests[:3]), .01)
            for limb in (slice(3, 8), slice(8, 13), slice(13, 19), slice(19, 25)):
                self.assertGreater(np.linalg.norm(result.motor_requests[limb]), .001)
            for actual, source, tolerance in zip(fk(result.virtual_root_position, result.virtual_root_rotation,
                    result.target_reference), data[1:5],
                    (3e-6, 8e-6, 3e-6, 8e-6)):
                np.testing.assert_allclose(actual, source, atol=tolerance, rtol=0.)
            np.testing.assert_allclose(result.motor_requests,
                np.clip(2*(result.target_reference-reference)/(1.5*.25), -1., 1.), atol=1e-14)
            for a, b in zip(args, before):
                np.testing.assert_array_equal(a, b)
            changed = list(args)
            changed[2] = args[2].copy()
            changed[2][7:] = [1., 1.]
            for a, b in zip(result, solve(changed, channel=0., root=np.full(3, np.nan), rotation=np.full((3, 3), np.nan))):
                np.testing.assert_array_equal(a, b)

    def test_braced_reference_continues_toward_virtual_body_goal_with_original_authority(self):
        data = fixture(True)
        reference = data[0][7:].copy()
        reference[0] += .25
        command = np.array([.008, .002, -.006, .02, 0., 0., 0., 1., 0.])
        # Comparator bracing stops body-command integration, not convergence.
        held_command = native.integrate_commands(command, np.zeros(9), dict(operation="release", moving_limb="LEFT_HAND"))
        np.testing.assert_array_equal(held_command, command)
        args = arguments(data, held_command, 0, reference=reference)
        goal = solve(args, channel=1.)
        self.assertTrue(goal.valid)
        self.assertEqual(goal.valid_fraction, 1.)
        old = brake.brake_requests(*args, NAMES, root_position=data[0][:3],
            root_rotation=root_rotation(data[0][3:7]), brake=1.)
        np.testing.assert_array_equal(old.motor_requests, 0.)
        np.testing.assert_array_equal(old.target_reference, reference)
        initial_error = np.linalg.norm(goal.target_reference-reference)
        rate, peak_rate, dt = np.zeros(25), 0., .002
        for _ in range(600):
            result = solve(arguments(data, held_command, 0, reference=reference), channel=1.)
            self.assertTrue(result.valid)
            np.testing.assert_allclose(result.target_reference, goal.target_reference, atol=1e-12, rtol=0.)
            # Original discrete rate/acceleration arithmetic, away from ROM
            # braking boundaries. These are reference knots, not physical state.
            previous_rate = rate
            rate = np.clip(.5*.25*result.motor_requests,
                np.maximum(-.5, rate-2.*dt), np.minimum(.5, rate+2.*dt))
            reference = reference+dt*rate
            self.assertLessEqual(np.max(np.abs(rate-previous_rate)), 2.*dt+1e-14)
            self.assertLessEqual(np.max(np.abs(rate)), .125+1e-14)
            self.assertTrue(np.all((reference >= data[-1][:, 0]) & (reference <= data[-1][:, 1])))
            peak_rate = max(peak_rate, np.max(np.abs(rate)))
        self.assertAlmostEqual(peak_rate, .125)
        self.assertLess(np.linalg.norm(goal.target_reference-reference), .75*initial_error)
        self.assertGreater(np.linalg.norm(goal.target_reference-old.target_reference), .99*initial_error)

    def test_selected_motion_uses_full_virtual_goal_candidate_and_named_motor_order(self):
        data = fixture(True)
        reference = data[0][7:]+.001
        root = data[0][:3]+[.003, .002, .006]
        rotation = rot(0, .012) @ rot(1, -.017) @ root_rotation(data[0][3:7])
        for moving in range(4):
            args = arguments(data, [.004, .002, -.003, .01, .5, .003, -.002, .6, -1.], moving, reference=reference)
            result = solve(args, root=root, rotation=rotation)
            old = posture.contact_task_requests(*args, NAMES)
            self.assertTrue(result.valid)
            for field in result._fields:
                np.testing.assert_array_equal(getattr(result, field), getattr(old, field))
            np.testing.assert_allclose(result.motor_requests,
                np.clip(2*(result.target_reference-reference)/(1.5*.25), -1., 1.), atol=1e-14)
            points = np.concatenate((data[1], data[3])).copy()
            points[moving] = result.selected_target_position
            actual = fk(result.virtual_root_position, result.virtual_root_rotation, result.target_reference)
            np.testing.assert_allclose(np.concatenate((actual[0], actual[2])), points, atol=3e-6, rtol=0.)
            for limb in (slice(3, 8), slice(8, 13), slice(13, 19), slice(19, 25)):
                self.assertGreater(np.linalg.norm(result.motor_requests[limb]), .001)
            permutation = np.arange(25)[::-1]
            changed = list(args)
            changed[0] = np.r_[args[0][:7], args[0][7:][permutation]]
            changed[1], changed[-1] = args[1][permutation], args[-1][permutation]
            other = solve(changed, root=root, rotation=rotation, names=tuple(NAMES[i] for i in permutation))
            np.testing.assert_allclose(other.motor_requests[permutation], result.motor_requests, atol=1e-14)

    def test_backtracking_and_original_geometry_ROM_gates_fail_closed(self):
        data = fixture()
        args = arguments(data, [.1, .05, .08, .2, 1., .03, .04, 1., -1.], 0)
        self.assertIn(solve(args).valid_fraction, (.5, .25, .125, .0625))
        for index, value in ((8, np.full(3, 100.)), (1, np.full(25, np.nan)),
                (5, data[2]*.9), (10, np.eye(3)*1.01), (2, np.r_[.101, np.zeros(6), 1., 0.]),
                (11, np.c_[data[0][7:]-1e-10, data[0][7:]+1e-10])):
            changed = list(args)
            changed[index] = value
            result = solve(changed)
            self.assertFalse(result.valid)
            np.testing.assert_array_equal(result.motor_requests, 0.)
            np.testing.assert_array_equal(result.target_reference, changed[1])
        zero = arguments(data, np.r_[np.zeros(7), 1., 0.], 0)
        for kwargs in (dict(motor_names=()), dict(reference_tau_s=0.), dict(action_scale=-1.)):
            options = dict(motor_names=NAMES, root_position=data[0][:3], root_rotation=np.eye(3), brake=1.) | kwargs
            with self.assertRaises(ValueError):
                stance.stance_requests(*zero, **options)

    def test_multiaxis_broadcast(self):
        args = list(arguments(fixture(True), np.r_[np.zeros(7), 1., 0.], 0))
        args[2] = np.broadcast_to(args[2], (2, 1, 9)).copy()
        args[2][1, 0, 7:] = [0., -1.]
        args[3] = np.array([[0, 1, 2, 3]])
        args[4] = np.broadcast_to(args[4], (2, 1, 2, 3))
        args[6] = np.broadcast_to(args[6], (1, 4, 2, 3))
        result = solve(args, root=args[0][:3]+[.002, -.001, .004])
        self.assertEqual(result.motor_requests.shape, (2, 4, 25))
        for field in result:
            np.testing.assert_array_equal(field[0], field[1])

    def test_numpy_cpu_jax_jit_vmap_parity(self):
        self.assertEqual(os.environ.get("JAX_PLATFORMS"), "cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        rows = [arguments(fixture(True), [.004, .002, -.003, .01, .5, .003, -.002, .4, -1.], i) for i in range(4)]
        rows += [arguments(fixture(True), np.r_[np.zeros(7), 1., 0.], 0),
            arguments(fixture(True), np.r_[np.zeros(7), 1., 0.], 3),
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
                    channel = np.array([1., 1., 1., .5, 1., 1., 1.], dtype=dtype)
                    def run(*a):
                        return stance.stance_requests(*a[:11], ranges, NAMES,
                            root_position=a[11], root_rotation=a[12], brake=a[13], xp=jp)
                    expected = stance.stance_requests(*batch, ranges, NAMES, root_position=root, root_rotation=rotation, brake=channel)
                    for mapped in (jax.jit(run), jax.jit(jax.vmap(run))):
                        actual = mapped(*(jp.asarray(a) for a in (*batch, root, rotation, channel)))
                        for a, b in zip(actual, expected):
                            np.testing.assert_allclose(a, b, atol=2e-11 if x64 else 3e-5, rtol=0.)
                    np.testing.assert_array_equal(expected.valid, [True]*6+[False])

    def test_contract_and_comparator_are_explicit_and_preserve_old_limits(self):
        from scripts.contact_task_policy import controller_descriptor
        from tests.test_contact_task_control import feedback_fixture
        from tests.test_contact_task import scene_fixture, task_fixture
        base = dict(observation=dict(size=636), environment=dict(controller=controller_descriptor()), action=dict(active_actions=9))
        old = deepcopy(base)
        result = stance.initializer_contract(base)
        self.assertEqual(base, old)
        self.assertEqual(result["action"], dict(id=stance.ABI, interface=stance.MODE, size=26,
            active_actions=10, environment_size=10, inactive_carrier="exact_zero"))
        descriptor = result["environment"]["controller"]
        self.assertEqual(stance.ABI, "contact_task_stance_motor_v2")
        self.assertEqual(descriptor["id"], "contact_task_controller_stance_v2")
        self.assertEqual(descriptor["stance_reference"], "bounded_virtual_body_goal_with_source_END_frames")
        self.assertEqual(descriptor["stance_feedback_channel"], 9)
        self.assertEqual(descriptor["stance_feedback_threshold"], .5)
        self.assertEqual(descriptor["stance_feedback_semantics"], "sole_impedance_on_actual_loaded_support_feet")
        self.assertFalse(any(key.startswith("reference_brake") for key in descriptor))
        self.assertFalse(any(key.startswith("reference_brake") for key in stance.controller_contract(brake.controller_contract(descriptor))))
        self.assertEqual({k: descriptor[k] for k in old["environment"]["controller"] if k not in ("id", "mode", "allocation_points")},
            {k: v for k, v in old["environment"]["controller"].items() if k not in ("id", "mode", "allocation_points")})
        self.assertEqual(descriptor["allocation_points_scope"], "task_only_preparation_retains_original_COP")
        self.assertEqual(descriptor["sole_impedance"]["position_stiffness_N_m"], 400.)
        self.assertEqual(descriptor["sole_impedance"]["linear_damping_Ns_m"], 40.)
        self.assertEqual(descriptor["sole_impedance"]["force_component_limit_N"], 20.)
        self.assertEqual(descriptor["sole_impedance"]["rotation_stiffness_Nm_rad"], 10.)
        self.assertEqual(descriptor["sole_impedance"]["angular_damping_Nms_rad"], 1.)
        self.assertEqual(descriptor["sole_impedance"]["moment_component_limit_Nm"], 5.)
        self.assertEqual(brake.action_contract(stance.MODE), (stance.ABI, 10))
        self.assertIn("src/boulder_v1/contact_task_stance.py", worker._physical_sources())
        scene = scene_fixture()
        arrays = worker._pure().task.task_arrays([task_fixture("release", "LEFT_HAND")], scene,
            [r["id"] for r in scene["contact_regions"]])
        feedback = feedback_fixture((1,))
        feedback["positive_brake_ready"] = np.ones(1, bool)
        expected = brake.positive_action(arrays, feedback)
        np.testing.assert_array_equal(native._positive_action(arrays, feedback, stance.MODE), expected)
        self.assertEqual(expected[0, 9], 1.)

    def test_worker_exact_stance_binding_and_checkpoint_reject_shape_only_compatibility(self):
        from tests import test_contact_task_worker as fixtures
        harness = fixtures.WorkerTests()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        env = fixtures.FakeEnv(6, harness.bank, [harness.task()])
        normal = worker.binding(env)
        contract = stance.initializer_contract(normal)
        env.controller, env.active_actions, env.action_size = stance.MODE, 10, 10
        env.contracts.update(abi=stance.ABI, controller=deepcopy(contract["environment"]["controller"]))
        self.assertEqual(worker.binding(env), contract)
        env.contracts["controller"]["id"] = "contact_task_controller_brake_v1"
        with self.assertRaisesRegex(ValueError, "explicit controller descriptor"):
            worker.binding(env)
        config = harness.c | dict(controller=stance.MODE)
        self.assertEqual(worker._preflight(config, harness.bank, harness.budget)[1]["controller"], stance.MODE)
        job, manifest = harness.sealed_checkpoint("stance-actor", contract=contract)
        harness.jobs[job["id"]] = job
        request = config | dict(checkpoint_job=job["id"], checkpoint="checkpoint")
        self.assertEqual(worker._checkpoint(request, harness.supervisor, contract)[1], manifest)
        for mode in ("task_space", "task_space_brake"):
            with self.assertRaisesRegex(ValueError, "636 checkpoint"):
                worker._checkpoint(request | dict(controller=mode), harness.supervisor)


class FencedDispatchTests(unittest.TestCase):
    def test_native_actual_END_jacobians_exclude_root_swing_invalid_feet_and_keep_motor_caps(self):
        from tests import test_contact_task_native as fixtures
        b = fixtures.FakeBackend(fixtures.Budget(), fixtures.bank_fixture())
        pre, model = deepcopy(b.data), b.model
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        pre.qvel[:3] = [.001, -.002, .003]
        pre.qvel[vi[13]] = .002
        points = np.array([pre.site(l.lower()+"_site").xpos for l in native.LIMBS[2:]])
        shoes = pre.geom_xmat[[2, 3]].reshape(2, 3, 3)
        targets, rotations = points+[.05, -.002, .001], np.stack([rot(0, .03), rot(2, -.04)]) @ shoes
        sample = fixtures.sample_fixture()
        calls = []
        def jac(model, data, jv, jr, point, body):
            self.assertIs(data, pre)
            foot = body-4
            np.testing.assert_array_equal(point, points[foot])
            jv[:, :3] = np.eye(3)*100.
            start = 13 if foot == 0 else 19
            jv[:, vi[start:start+3]] = np.diag([8., 2., -1.])
            jr[:, vi[start+3:start+6]] = np.diag([.5, 1., -2.])
            calls.append((foot, jv.copy(), jr.copy()))
        b.mujoco.mj_jac = jac
        before = deepcopy((pre.qpos, pre.qvel, pre.qfrc_applied, pre.xfrc_applied))
        torque, metrics = native._stance_support_torque(b, model, pre, sample, targets, rotations, 0, True)
        expected = np.zeros(25)
        for foot, jv, jr in calls:
            force, moment = stance.support_wrench(points[foot], targets[foot], shoes[foot], rotations[foot],
                jv @ pre.qvel, jr @ pre.qvel, True)
            np.testing.assert_array_equal(metrics["sole_impedance_force_world_N"][foot], force)
            np.testing.assert_array_equal(metrics["sole_impedance_moment_world_Nm"][foot], moment)
            expected += jv[:, vi].T @ force+jr[:, vi].T @ moment
        np.testing.assert_allclose(torque, expected, atol=1e-13)
        np.testing.assert_array_equal(torque[:13], 0.)
        self.assertGreater(np.linalg.norm(torque[13:]), 0.)
        for a, old in zip((pre.qpos, pre.qvel, pre.qfrc_applied, pre.xfrc_applied), before):
            np.testing.assert_array_equal(a, old)
        calls.clear()
        _, swing = native._stance_support_torque(b, model, pre, sample, targets, rotations, 3, True)
        np.testing.assert_array_equal(swing["sole_impedance_enabled"], [True, False])
        self.assertEqual([row[0] for row in calls], [0])
        for changes, enabled in (({}, False), ({"sole_loads_N": np.array([0., np.nan])}, True),
                ({"support_valid": np.zeros(4, bool)}, True), ({"loaded_contacts_valid": False}, True)):
            calls.clear()
            off, metrics = native._stance_support_torque(b, model, pre, sample | changes, targets, rotations, 0, enabled)
            np.testing.assert_array_equal(off, 0.)
            np.testing.assert_array_equal(metrics["sole_impedance_enabled"], False)
            self.assertEqual(calls, [])
        # Exercise the real torque-control clamp with inert model/data owners.
        with patch.object(fixtures.runtime, "_import_mujoco", return_value=b.mujoco):
            command = fixtures.runtime.compute_pose_control(model, pre,
                dict(zip(NAMES, pre.qpos[7:])), kp=0., kd=0., feedforward=dict(zip(NAMES, torque)))
        np.testing.assert_array_equal(command.commanded_Nm, np.clip(torque, -100., 100.))
        self.assertTrue(any(command.saturated))
        np.testing.assert_array_equal(pre.qfrc_applied, 0.)
        np.testing.assert_array_equal(pre.xfrc_applied, 0.)

    def test_native_dispatch_latch_and_fault_diagnostics_use_endpoint_scratch_only(self):
        from tests import test_contact_task_native as fixtures
        harness = fixtures.NativeTests()
        calls, scratches = [], []
        def setup(b):
            for name in ("qacc", "qfrc_bias", "qfrc_passive", "qfrc_constraint"):
                setattr(b.data, name, np.arange(31, dtype=float))
            b.data.subtree_linvel = np.zeros((b.model.nbody, 3))
            b.data.subtree_angmom = np.zeros((b.model.nbody, 3))
            def subtree(model, data):
                self.assertIsNot(data, b.data)
                self.assertTrue(b.budget.inside)
                data.subtree_angmom[1] = [1., 2., 3.]
                scratches.append(data)
            b.mujoco.mj_subtreeVel = subtree
            b.mujoco.mj_jac = lambda model, data, jv, jr, point, body: None
            allocation = b.allocation
            def allocate(*args, **kwargs):
                self.assertEqual(kwargs.get("patch_center", False), b.steps >= 252)
                return allocation(*args)
            b.allocation = allocate
        def mapper(*args, **kwargs):
            calls.append(deepcopy({k: v for k, v in kwargs.items() if k != "xp"}))
            return fixtures.posture.contact_task_requests(*args, reference_tau_s=kwargs["reference_tau_s"],
                action_scale=kwargs["action_scale"], xp=np)
        with patch.object(native, "PREPARATION_INTERVALS", 252), \
                patch.object(fixtures.posture, "contact_task_endpoint", return_value=type("Endpoint", (), dict(valid=True, valid_fraction=1.))()), \
                patch.object(native._stance_api(), "stance_requests", side_effect=mapper), \
                patch.object(native._brake_api(), "brake_requests", side_effect=AssertionError("Wrong Native mapper")):
            result = harness.execute(config=harness.config(fixtures.task_fixture("release"), native_control="positive",
                controller=stance.MODE, horizon_s=12.), fail_step=654, backend_setup=setup)
        self.assertTrue(result.report["positive_brake_ready"])
        self.assertEqual(result.report["controller"]["id"], "contact_task_controller_stance_v2")
        self.assertEqual(calls[0]["brake"], 0.)
        self.assertEqual(calls[-1]["brake"], 1.)
        np.testing.assert_array_equal(calls[-1]["root_rotation"], result.backend.data.xmat[1].reshape(3, 3))
        diag = result.report["last_fault"]["stance_diagnostics"]
        np.testing.assert_array_equal(diag["subtree_angular_momentum"], [1., 2., 3.])
        np.testing.assert_array_equal(diag["endpoint_qacc"], np.arange(31))
        np.testing.assert_array_equal(result.backend.data.subtree_angmom, 0.)
        self.assertEqual(len(scratches), len([r for r in result.rows if "stance_diagnostics" in r]))
        self.assertTrue(all(r["interval_index"] % 10 == 0 or "stop_reason" in r
            for r in result.rows if "stance_diagnostics" in r))

    def test_gpu_sole_torque_parity_actual_gates_and_legacy_motor_arithmetic(self):
        self.assertEqual(os.environ.get("JAX_PLATFORMS"), "cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        from tests import test_gpu_contact_task_env as fixtures
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            harness = fixtures.ContactTaskTests()
            self.addCleanup(harness.doCleanups)
            harness.document = fixtures.layout_candidate(fixtures._foundation()[0]["fixture_metadata"]["scene"])["scene"]
            harness.setUp()
            env, state, sample = harness.fixture("prepare")
            env.controller = stance.MODE
            bodies = np.asarray(env.effector_bodies[2:])
            ancestors = np.zeros_like(env.dof_ancestors)
            ancestors[bodies[0], [0, 19, 20]] = 1.
            ancestors[bodies[1], [1, 25, 26]] = 1.
            env.dof_ancestors = jp.asarray(ancestors)
            cdof = np.zeros_like(state.data.cdof)
            cdof[:, 0, 3], cdof[:, 1, 4] = 100., 100.
            cdof[:, 19, 3], cdof[:, 25, 4] = 4., 2.
            cdof[:, 20, 2], cdof[:, 26, 0] = 1., -1.
            qvel = jp.zeros_like(state.data.qvel).at[:, :2].set(.00001).at[:, 19].set(.002)
            data = state.data.replace(cdof=jp.asarray(cdof), qvel=qvel)
            points = np.asarray(data.site_xpos[:, env.effectors[2:]])
            desired = points+np.array([.03, -.02, .003])
            env.cold_frames["foot_points"] = env.cold_frames["foot_points"].at[state.start_index].set(desired)
            rotation = np.asarray(data.geom_xmat[:, env.effector_geoms[2:]])
            desired_rotation = np.asarray(rot(0, .04) @ rot(1, -.03)) @ rotation
            env.cold_frames["foot_rotations"] = env.cold_frames["foot_rotations"].at[state.start_index].set(desired_rotation)
            state = state._replace(data=data, metrics=dict(state.metrics,
                raw_action=jp.zeros((2, 10)).at[:, 9].set(1.), low_valid=jp.ones(2, bool), high_valid=jp.ones(2, bool)))
            expected = np.zeros((2, 25))
            for world in range(2):
                for foot, body in enumerate(bodies):
                    com = np.asarray(data.subtree_com[world, env.body_root_ids[body]])
                    jv = ((cdof[world, :, 3:]+np.cross(cdof[world, :, :3], points[world, foot]-com))
                        *ancestors[body, :, None]).T
                    jr = (cdof[world, :, :3]*ancestors[body, :, None]).T
                    force, moment = stance.support_wrench(points[world, foot], desired[world, foot],
                        rotation[world, foot], desired_rotation[world, foot], jv @ qvel[world], jr @ qvel[world], True)
                    expected[world] += jv[:, 6:].T @ force+jr[:, 6:].T @ moment
            torque, sole = jax.jit(env._stance_support_torque)(state, data, sample)
            np.testing.assert_allclose(torque, expected, atol=5e-5, rtol=0.)
            np.testing.assert_array_equal(sole["sole_impedance_enabled"], True)
            np.testing.assert_array_equal(torque[:, :13], 0.)
            for moving, mask in ((jp.array([2, 3]), [[False, True], [True, False]]),):
                _, selected = env._stance_support_torque(state._replace(moving=moving), data, sample)
                np.testing.assert_array_equal(selected["sole_impedance_enabled"], mask)
            for invalid in (sample._replace(sole_normal_load=jp.zeros((2, 2))),
                    sample._replace(sole_normal_load=jp.full((2, 2), jp.nan)),
                    sample._replace(foot_force=jp.zeros_like(sample.foot_force)),
                    sample._replace(bad_contact=jp.ones(2, bool))):
                off, metrics = env._stance_support_torque(state, data, invalid)
                np.testing.assert_array_equal(off, 0.)
                np.testing.assert_array_equal(metrics["sole_impedance_enabled"], False)
            for channel in (0., .5):
                off = state._replace(metrics=dict(state.metrics, raw_action=state.metrics["raw_action"].at[:, 9].set(channel)))
                np.testing.assert_array_equal(env._stance_support_torque(off, data, sample)[0], 0.)
            # Legacy controls ignore even a deliberately huge stance-only metric.
            state = state._replace(metrics=dict(state.metrics, sole_impedance_torque_Nm=jp.full((2, 25), 1e6)))
            args = (state, data, sample, state.reference, state.rate, jp.zeros((2, 26)), state.admitted)
            for preparing in (False, True):
                env._preparing = preparing
                expected_control = jp.clip((env.kp*(state.reference-data.qpos[:, 7:])
                    + env.kd*(env.bank["controller"]["reference_velocity_scale"]*state.rate-data.qvel[:, 6:])
                    + env._feedforward(state))/env.gear, -1., 1.)
                for mode in ("task_space", "task_space_brake", stance.MODE):
                    env.controller = mode
                    control = env.motor_control(*args)[0]
                    if mode == stance.MODE and not preparing:
                        np.testing.assert_array_equal(control, 1.)
                    else:
                        np.testing.assert_array_equal(control, expected_control)
            np.testing.assert_array_equal(data.qfrc_applied, 0.)
            np.testing.assert_array_equal(data.xfrc_applied, 0.)
            # Allocation geometry changes only after independent preparation.
            from boulder_v1 import gpu_contact_task_env as gpu
            original_jac = gpu.point_jacobians
            for preparing in (True, False):
                env._preparing, env.controller = preparing, stance.MODE
                locations = []
                def jac(ancestors, cdof, points, root_com):
                    jax.debug.callback(lambda value: locations.append(np.asarray(value)), points, ordered=True)
                    return original_jac(ancestors, cdof, points, root_com)
                with patch.object(gpu, "point_jacobians", side_effect=jac), harness.fake_allocator([]):
                    allocated = jax.jit(env._refresh_feedforward)(state, jp.zeros(2))
                    jax.block_until_ready(allocated)
                feet = env.effector_geoms[2:]
                if preparing:
                    local = sample.foot_patch[:, :, :3]*env.sizes[feet]
                    expected_points = data.geom_xpos[:, feet]+jp.einsum("nfij,nfj->nfi", data.geom_xmat[:, feet], local)
                else:
                    holds = jp.argmax(sample.foot_force, axis=2)
                    expected_points = sample.foot_points[jp.arange(2)[:, None], jp.arange(2), holds]
                self.assertEqual(len(locations), 3)
                np.testing.assert_allclose(locations[-1][:, :2], expected_points, atol=1e-7, rtol=0.)

    def test_gpu_raw_dispatch_full_requests_metrics_and_636_observation(self):
        self.assertEqual(os.environ.get("JAX_PLATFORMS"), "cpu")
        import jax
        import jax.numpy as jp
        from jax._src import xla_bridge
        from tests import test_gpu_contact_task_env as fixtures
        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            harness = fixtures.ContactTaskTests()
            self.addCleanup(harness.doCleanups)
            harness.document = fixtures.layout_candidate(fixtures._foundation()[0]["fixture_metadata"]["scene"])["scene"]
            harness.setUp()  # All real engine/model/allocator entry points fenced.
            class Data(namedtuple("StanceData", (*fixtures.ContactData._fields, "qacc"), defaults=(jp.ones((2, 31))*7.,))):
                replace = fixtures.ContactData.replace
                where = fixtures.ContactData.where
            with patch.object(fixtures, "ContactData", Data):
                env, state, sample = harness.fixture("prepare", controller=stance.MODE)
                legacy, old, _ = harness.fixture("prepare")
            for e in (env, legacy):
                e._refresh_feedforward = lambda state, grip: state
            np.testing.assert_array_equal(state.obs, old.obs)
            self.assertEqual(state.obs.shape, (2, 636))
            self.assertNotIn("actual_forward_qacc", old.metrics)
            owner = lambda env, state, action: state._replace(previous_action=action)
            with patch.object(fixtures.GpuClimbingEnv, "_native", owner):
                expected = legacy._native(old, jp.ones((2, 9))*.1)
                actual = env._native(state, jp.ones((2, 10)).at[:, :9].set(.1).at[:, 9].set(.5))
                np.testing.assert_array_equal(actual.previous_action, expected.previous_action)
                # Deliberately unstable, unlatched: actor channel 9 is still raw.
                state = state._replace(reference=state.reference+.001,
                    data=state.data.replace(qpos=state.data.qpos.at[:, 2].add(.004),
                        qvel=state.data.qvel.at[:, 0].set(.2)))
                held = jax.jit(env._native)(state, jp.zeros((2, 10)).at[:, 9].set(1.))
                np.testing.assert_array_equal(held.metrics["mapper_valid"], True)
                np.testing.assert_array_equal(held.metrics["positive_brake_ready"], False)
                for limb in (slice(3, 8), slice(8, 13), slice(13, 19), slice(19, 25)):
                    self.assertGreater(float(jp.linalg.norm(held.previous_action[:, limb])), .001)
                np.testing.assert_array_equal(held.data.qpos, state.data.qpos)
                np.testing.assert_array_equal(held.commands[:, :7], 0.)
            measured = env._stance_metrics(state.data, state.reference, state.rate)
            np.testing.assert_array_equal(measured["actual_forward_qacc"], 7.)
            np.testing.assert_array_equal(measured["foot_geom_rotations"], state.data.geom_xmat[:, env.effector_geoms[2:]])
            np.testing.assert_array_equal(measured["tracking_error_rad"], state.reference-state.data.qpos[:, 7:])
            env._target_endpoint_feasible = lambda *args: jp.ones(2, bool)
            latched = state._replace(data=state.data.replace(qvel=jp.zeros_like(state.data.qvel)),
                metrics=dict(state.metrics, source_ticks=jp.full(2, 250, jp.int32)))
            advanced = harness.advance(env, latched, sample)
            np.testing.assert_array_equal(advanced.metrics["positive_brake_ready"], True)
            np.testing.assert_array_equal(advanced.metrics["actual_forward_qacc"], 7.)
            def base(constructed, **kwargs):
                preserved = dict(constructed.__dict__)
                constructed.__dict__.update(legacy.__dict__)
                constructed.__dict__.update(preserved)
                constructed.contracts, constructed.identity = {}, deepcopy(legacy.identity)
                constructed.nworld, constructed.decision_dt = kwargs["nworld"], .002*kwargs["decimation"]
                constructed._source_equalities = legacy._bank_equalities
                constructed.source_admission = []
                constructed.observation_size, constructed.observation_layout = 500, {"qpos": [0, 32]}
            with patch.object(fixtures.GpuClimbingEnv, "__init__", base), \
                    patch.object(fixtures.GpuContactTaskEnv, "_prepare_starts", lambda env: None):
                constructed = fixtures.GpuContactTaskEnv(nworld=2, bank=env.bank,
                    tasks=[harness.task("prepare")], controller=stance.MODE)
            self.assertEqual(constructed.contracts["abi"], stance.ABI)
            self.assertEqual(constructed.action_size, 10)
            self.assertEqual(constructed.contracts["observation"]["size"], 636)
            descriptor = constructed.contracts["controller"]
            self.assertEqual(descriptor["id"], "contact_task_controller_stance_v2")
            self.assertEqual(descriptor, stance.controller_contract(descriptor))
            self.assertEqual(descriptor["integrator_rate_limit_rad_s"], .5)
            self.assertEqual(descriptor["acceleration_limit_rad_s2"], 2.)


if __name__ == "__main__":
    unittest.main()
