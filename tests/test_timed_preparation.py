"""Synthetic geometry and TEST_ONLY clocks, never native hand/support evidence."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, dataclass, replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco

# Install public/private step and rollout guards BEFORE any application import.
_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards() before importing this test module")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import single_hand as hand, whole_body_motion as motion
from boulder_v1.contact_geometry import ContactMode, Frame
from boulder_v1.foot_planning import FootReferenceROMError, foot_reference_goal
from boulder_v1.grasp import HandGraspState
from boulder_v1.schema import Limb
from boulder_v1.static_state import ReadinessEvidence, StaticReference, _integration_state
from boulder_v1.support import FootContact, FootStatus, FootSupportState


IDENTITY = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


def toy_model(dt=.002, *, free=True, names=("a", "b")):
    bodies = "".join(
        f'<body><joint name="{name}" axis="0 0 1" range="-1 1"/>'
        '<geom size=".05" mass=".1"/>'
        + ('<site name="left_foot_site" pos="1 0 0"/>' if i == 0 else "") + '</body>'
        for i, name in enumerate(names))
    sites = "".join(f'<site name="{limb.value.lower()}_site"/>' for limb in Limb if limb != Limb.LEFT_FOOT)
    motors = "".join(f'<motor joint="{name}" ctrllimited="true" ctrlrange="-100 100"/>' for name in names)
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><option timestep="{dt}"/>'
        '<default><geom contype="0" conaffinity="0"/></default>'
        '<worldbody><body name="climber_root">' + ('<freejoint name="root"/>' if free else '')
        + '<geom size=".1" mass="1"/>' + sites + bodies
        + '</body></worldbody><actuator>' + motors + '</actuator></mujoco>')


def toy_path(model, count=81, angle=.2, *, rotate_root=True):
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    path = []
    for s in np.linspace(0., 1., count):
        b = s ** 3 * (10. - 15. * s + 6. * s ** 2)
        pose = model.qpos0.copy()
        pose[qi[0]] = -angle * b
        if rotate_root and model.nq != model.nv:
            mujoco.mju_quatIntegrate(pose[3:7], np.array((0., 0., angle * b)), 1.)
        path.append(pose)
    return tuple(path)


class TimedPreparationTests(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def test_mode_is_explicit_and_old_constructor_is_unchanged(self):
        root = Frame((0., 0., 0.), IDENTITY)
        old = motion.WholeBodyMotion(root, {"waist_pitch": .1}, 2.)
        self.assertEqual((old.prepare_s, old.reference_mode), (2., "legacy"))
        self.assertEqual(replace(old, reference_mode="timed").reference_mode, "timed")
        for invalid in (None, True, [], "smooth", "TIMED"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "reference_mode"):
                replace(old, reference_mode=invalid)

    def test_legacy_preparation_reference_is_byte_equal(self):
        model = toy_model()
        path = toy_path(model)
        for time in (-1., 0., .002, .104, 1.975, 2., 3.999, 4., 5.):
            fraction = min(1., max(0., time / 4.)) * (len(path) - 1)
            index = min(len(path) - 2, int(fraction))
            tangent = np.zeros(model.nv)
            mujoco.mj_differentiatePos(model, tangent, 1., path[index], path[index + 1])
            expected = path[index].copy()
            mujoco.mj_integratePos(model, expected, tangent, fraction - index)
            self.assertEqual(motion.preparation_reference(model, path, time, 4.).tobytes(), expected.tobytes())

    def test_all_nodes_native_rates_and_final_stop_are_preserved(self):
        for dt in (.001, .002):
            model = toy_model(dt)
            path = toy_path(model)
            plan = motion.plan_timed_preparation(model, path, 4., dt, path[0], np.zeros(model.nv))
            self.assertTrue(plan.feasible, (plan.reason, plan.failure))
            self.assertEqual(len(plan.qpos), round(4. / dt) + 1)
            for node, pose in enumerate(path):
                np.testing.assert_array_equal(plan.qpos[round(node * .05 / dt)], pose)
            qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
            vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
            previous, velocity = np.array(path[0]), np.zeros(model.nv)
            for pose, rate in zip(plan.qpos, plan.qd_ref):
                _, shaped, shaped_rate = foot_reference_goal(model, pose, previous, velocity, dt)
                np.testing.assert_allclose(shaped[qi], np.asarray(pose)[qi], atol=1e-10, rtol=0)
                np.testing.assert_allclose(shaped_rate, rate, atol=1e-10, rtol=0)
                previous, velocity = shaped, shaped_rate
            foot_reference_goal(model, previous, previous, velocity, dt)
            self.assertLessEqual(np.max(np.abs(np.asarray(plan.qd_ref)[:, vi])), .5 + 1e-10)
            self.assertLessEqual(plan.metadata["max_acceleration_rad_s2"], 2. + 1e-7)
            self.assertEqual(len(plan.root_frames), len(plan.qpos))
            self.assertFalse(plan.metadata["root_actuated"] or plan.metadata["root_adopted"])

    def test_local_quintics_are_c2_at_joins_and_stopped_at_endpoints(self):
        dt, h = .001, 1.
        model = toy_model(dt, free=False)
        path = tuple(np.array((a, .25 * a)) for a in (0., .04, .11, .13, .18))
        plan = motion.plan_timed_preparation(model, path, 4., dt)
        self.assertTrue(plan.feasible, plan.reason)
        q = np.asarray(plan.qpos)

        def derivatives(indices, at):
            # Six points recover each local quintic, independently of planner internals.
            t = (indices * dt - at) / h
            coefficients = np.polynomial.polynomial.polyfit(t, q[indices], 5)
            return coefficients[1] / h, 2. * coefficients[2] / h ** 2

        for node in (1, 2, 3):
            tick = round(node / dt)
            left = derivatives(tick - np.arange(6) * 100, node)
            right = derivatives(tick + np.arange(6) * 100, node)
            expected_v = (path[node + 1] - path[node - 1]) / (2. * h)
            expected_a = (path[node + 1] - 2. * path[node] + path[node - 1]) / h ** 2
            np.testing.assert_allclose(left, right, atol=1e-10, rtol=0)
            np.testing.assert_allclose(left, (expected_v, expected_a), atol=1e-10, rtol=0)
        np.testing.assert_allclose(derivatives(np.arange(6) * 100, 0.), 0., atol=1e-10, rtol=0)
        np.testing.assert_allclose(derivatives(len(q) - 1 - np.arange(6) * 100, 4.), 0., atol=1e-10, rtol=0)

    def test_common_clock_geometry_and_midpoints_avoid_old_independent_clip(self):
        model = toy_model()
        path = toy_path(model)
        plan = motion.plan_timed_preparation(model, path, 4., .002)
        self.assertTrue(plan.feasible, plan.reason)
        scratch = mujoco.MjData(model)

        def geometry_check(pose):
            scratch.qpos[:] = pose
            mujoco.mj_kinematics(model, scratch)
            return float(np.linalg.norm(scratch.site("left_foot_site").xpos - (1., 0., 0.)))

        previous, velocity, old_error = path[0].copy(), np.zeros(model.nv), 0.
        tangent = np.zeros(model.nv)
        for index, pose in enumerate(plan.qpos):
            self.assertLess(geometry_check(pose), 1e-12)
            if index:
                before = np.asarray(plan.qpos[index - 1])
                mujoco.mj_differentiatePos(model, tangent, 1., before, np.asarray(pose))
                midpoint = before.copy()
                mujoco.mj_integratePos(model, midpoint, tangent, .5)
                self.assertLess(geometry_check(midpoint), 1e-12)
                goal = motion.preparation_reference(model, path, index * .002, 4.)
                previous, velocity = hand._shape_reference(model, goal, previous, velocity, .002)
                old_error = max(old_error, geometry_check(previous))
        self.assertGreater(old_error, .001)
        self.assertFalse(plan.metadata["geometry_checked"] or plan.metadata["continuous_certified"])

    def test_too_fast_and_underresolved_final_hold_reject_without_stretching(self):
        model = toy_model(free=False)
        fast = motion.plan_timed_preparation(model, toy_path(model, angle=.3), .1, .002)
        self.assertFalse(fast.feasible)
        self.assertEqual(fast.classification, "PREPARATION_REFERENCE_INFEASIBLE")
        self.assertEqual(fast.failure["joint"], "a")
        self.assertIn(fast.failure["rate_kind"], ("speed", "acceleration"))
        self.assertEqual(fast.metadata["duration_s"], .1)
        stop = motion.plan_timed_preparation(model, ((0., 0.), (.000004, 0.), (.000016, 0.)), .004, .002)
        self.assertFalse(stop.feasible)
        self.assertEqual((stop.failure["origin"], stop.failure["joint"]), ("endpoint_stop", "a"))
        self.assertEqual((stop.qpos, stop.qd_ref, stop.root_frames), ((), (), ()))

    def test_seeds_must_match_without_reference_or_rate_adoption(self):
        model = toy_model()
        path = toy_path(model)
        for field, value, origin in (
                ("initial_qref", path[0] + np.r_[.01, np.zeros(model.nq - 1)], "initial_qref"),
                ("initial_qref", path[0][:-1], "initial_qref"),
                ("initial_qdref", np.r_[np.zeros(model.nv - 1), .001], "initial_qdref"),
                ("initial_qdref", np.full(model.nv, math.nan), "initial_qdref")):
            with self.subTest(field=field):
                plan = motion.plan_timed_preparation(model, path, 4., .002, **{field: value})
                self.assertFalse(plan.feasible)
                self.assertEqual(plan.failure["origin"], origin)
                self.assertEqual(plan.qpos, ())

    def test_rom_failures_retain_desired_and_braking_origins(self):
        model = toy_model(free=False)
        invalid = motion.plan_timed_preparation(model, ((0., 0.), (1.01, 0.)), 4., .002)
        self.assertEqual(invalid.failure["origin"], "source_node")
        self.assertEqual(invalid.failure["joint"], "a")
        braking = motion.plan_timed_preparation(model, ((.8, 0.), (.999, 0.), (.999, 0.)), 4., .002)
        self.assertFalse(braking.feasible)
        self.assertEqual((braking.failure["origin"], braking.failure["joint"]), ("braking_goal", "a"))
        self.assertLess(braking.failure["desired_rad"], 1.)
        self.assertGreater(braking.failure["stopping_goal_rad"], 1.)
        error = FootReferenceROMError("TEST_ONLY braking ROM", {"origin": "braking_goal", "joint": "b",
                                      "incoming_rate_rad_s": .1, "bounds_rad": (-1., 1.)})
        with patch("boulder_v1.foot_planning.foot_reference_goal", side_effect=error):
            plan = motion.plan_timed_preparation(model, toy_path(model), 4., .002)
        self.assertFalse(plan.feasible)
        self.assertEqual((plan.failure["origin"], plan.failure["joint"]), ("braking_goal", "b"))
        self.assertEqual(plan.qpos, ())

    def test_invalid_clock_path_quaternion_and_motor_inputs_fail_closed(self):
        model = toy_model()
        path = toy_path(model)
        for duration, dt, nodes in ((True, .002, path), (4., 0., path), (4., .001, path),
                                    (.003, .002, path), (math.inf, .002, path),
                                    (4., .002, path[:1]), (4., .002, np.zeros((2, model.nq)))):
            with self.subTest(duration=duration, dt=dt):
                self.assertFalse(motion.plan_timed_preparation(model, nodes, duration, dt).feasible)
        model.actuator_trnid[0, 0] = 0  # TEST_ONLY compiled root actuator counterexample.
        rejected = motion.plan_timed_preparation(model, path, 4., .002)
        self.assertFalse(rejected.feasible)
        self.assertIn("hinge motors", rejected.reason)

    def test_immutable_pure_values_no_data_allocation_or_fk_and_all_step_guards(self):
        model = toy_model()
        path = toy_path(model)
        live = mujoco.MjData(model)
        before = _integration_state(model, live)
        inputs = tuple(pose.tobytes() for pose in path)
        compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=compiled)
        with patch.object(mujoco, "MjData", side_effect=AssertionError("planner allocated native data")), \
                patch.object(mujoco, "mj_forward", side_effect=AssertionError("planner used FK")):
            plan = motion.plan_timed_preparation(model, path, 4., .002)
        self.assertTrue(plan.feasible, plan.reason)
        self.assertEqual(inputs, tuple(pose.tobytes() for pose in path))
        np.testing.assert_array_equal(_integration_state(model, live), before)
        after = np.empty_like(compiled)
        mujoco.mj_saveModel(model, buffer=after)
        np.testing.assert_array_equal(compiled, after)
        self.assertEqual(len(plan.metadata["source_hash"]), 64)
        self.assertEqual(plan, motion.plan_timed_preparation(model, path, 4., .002))
        with self.assertRaises(FrozenInstanceError):
            plan.feasible = False
        with self.assertRaises(TypeError):
            plan.metadata["limits"]["speed_rad_s"] = 10.
        with self.assertRaises(TypeError):
            plan.qpos[0][0] = 10.
        for name in ("mj_step", "mj_step1", "mj_step2"):
            self.assertIn("mujoco." + name, GUARDS.coverage)
            self.assertIn("mujoco._functions." + name, GUARDS.coverage)


@dataclass(frozen=True)
class ToyScene:
    start_configuration: dict

    def region(self, name):
        return SimpleNamespace(id=name, friction=1.)


class TimedHandDispatchTests(unittest.TestCase):
    """TEST_ONLY sensor owner and clock: no native SingleHand test classes/jobs."""

    def setUp(self):
        self.names = tuple("right_" + name for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist"))
        self.model = toy_model(.002, names=self.names)
        self.data = mujoco.MjData(self.model)
        self.qi = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.vi = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        self.path = toy_path(self.model, angle=.01)
        self.contacts = {limb: limb.value.lower() for limb in Limb}
        self.scene, self.profile = ToyScene(self.contacts), object()
        self.reference = StaticReference(tuple(self.path[0]), dict(zip(self.names, self.path[0][self.qi])), self.contacts, ())
        self.motion = motion.WholeBodyMotion(Frame((0., 0., 0.), IDENTITY), {}, 1., "timed")
        self.request = hand.SingleHandRequest(Limb.RIGHT_HAND, "right_hand", "target")
        self.tick, self.estimates, self.guards, self.controls = 0, [], [], []
        self.manager = SimpleNamespace(profile=self.profile, mode=ContactMode.PHYSICAL, fatigue_enabled=False,
            require_session=lambda *a: None, contact_configuration=lambda: dict(self.contacts),
            registered_attachment=lambda *a: None, _capacity_kwargs=lambda *a: {},
            grip_capacity=lambda *a: 850.,
            _capture_measurement=lambda *a: {"orientation": 1., "gap_m": 0.},
            contact_snapshot=self.snapshot, evaluate_and_update=self.guard,
            completed_native_step=lambda *a, **k: None, synchronize_from_live=lambda: None,
            capture_events=[], releases=[])

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def snapshot(self):
        hands = {limb: HandGraspState(True, self.contacts[limb], (0., 0., 0.), 0., 850., 850., True, False)
                 for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND)}
        feet = {}
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            name = limb.value.lower()
            contact = FootContact(name, name + "_geom", "geom_" + name, (0., 0., 0.), (0., 0., 1.),
                                  (0., 0., 10.), 10., 0., 0., .9, 0., 1., 1., True)
            feet[limb] = FootSupportState(FootStatus.SUPPORTING, True, True, normal_force=10.,
                contacts=(contact,), support_regions=(name,), support_surfaces=("geom_" + name,))
        return SimpleNamespace(hands=hands, feet=feet, configuration=dict(self.contacts))

    def guard(self, **kwargs):
        self.guards.append((self.tick, bool(kwargs)))
        return {}

    def clock(self, model, data):
        self.tick += 1
        data.time += model.opt.timestep  # TEST_ONLY clock; no qpos/qvel evolution.

    def estimate(self, model, scene, profile, pose, contacts, **kwargs):
        self.estimates.append((self.tick, len(contacts), tuple(pose)))
        return {"torques_Nm": dict.fromkeys(self.names, 0.), "forces_world_N": [(0., 0., 10.)] * 3,
                "root_balance_residual": 0.}

    def patches(self, stack, *, clock=False):
        class Tracker:
            evidence = ReadinessEvidence(ready=True, duration=.5, reason="TEST_ONLY readiness")
            def __init__(self, *args):
                pass
            def check(self):
                return True, "TEST_ONLY ready"
            def sample_after_step(self, *args):
                return self.evidence

        endpoint = SimpleNamespace(converged=True, qpos=tuple(self.path[-1]))
        stack.enter_context(patch.object(motion, "prepare_whole_body", return_value=({}, self.path, endpoint)))
        stack.enter_context(patch.object(hand, "get_state_summary", return_value=SimpleNamespace(finite=True)))
        stack.enter_context(patch.object(hand, "initialize_static_reference", return_value=None))
        stack.enter_context(patch.object(hand, "ReadinessTracker", Tracker))
        stack.enter_context(patch.object(hand, "canonical_geometry", return_value=SimpleNamespace(
            hand_frame=self.motion.root_target, foot_surface_frame=self.motion.root_target)))
        stack.enter_context(patch.object(hand, "_unexpected_loaded_contacts", return_value=()))
        stack.enter_context(patch.object(hand, "estimate_support_torques", new=self.estimate))
        stack.enter_context(patch.object(hand, "solve_hand_reference", return_value=SimpleNamespace(
            converged=False, reason="TEST_ONLY stop at release clearance; not a physical success")))
        if clock:
            stack.enter_context(patch.object(mujoco, "mj_step", new=self.clock))
        native_control = hand.compute_pose_control

        def control(*args, **kwargs):
            self.controls.append((self.tick, dict(args[2]), dict(kwargs["target_velocity"])))
            return native_control(*args, **kwargs)

        stack.enter_context(patch.object(hand, "compute_pose_control", new=control))

    def execute(self, **kwargs):
        return hand.execute_single_hand(self.model, self.data, self.scene, self.profile, self.reference,
                                        self.manager, self.request, whole_body=self.motion, **kwargs)

    def test_infeasible_preflight_has_no_source_commands_or_native_steps(self):
        self.motion = replace(self.motion, prepare_s=.01)
        before = _integration_state(self.model, self.data)
        with ExitStack() as stack:
            self.patches(stack)
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE")
        self.assertEqual((result["steps"], result["phases"], self.controls), (0, [], []))
        self.assertEqual(result["guard_failure"]["joint"], self.names[0])
        self.assertFalse(result["whole_body"]["timed_preparation"]["feasible"])
        np.testing.assert_array_equal(_integration_state(self.model, self.data), before)

    def test_dispatch_reproduces_knots_keeps_root_virtual_and_refreshes_both_estimates(self):
        expected = motion.plan_timed_preparation(self.model, self.path, 1., .002)
        before = self.data.qpos.copy()
        observed = []

        def observer(row, display_model, display_data):
            observed.append(row["time_s"])
            row["q_ref"][:] = [999.] * self.model.nq
            display_data.qpos[:] = 999.
            display_model.body_mass[:] = 999.

        with ExitStack() as stack:
            self.patches(stack, clock=True)
            result = self.execute(observer=observer)
        self.assertFalse(result["success"] or result["released"])
        self.assertEqual(result["status"], "REACH_INFEASIBLE", result["reason"])
        rows = [row for row in result["samples"] if row["phase"] == "LOAD_TRANSFER"]
        self.assertEqual(len(rows), 500)
        np.testing.assert_allclose([row["q_ref"] for row in rows], expected.qpos[1:], atol=1e-10, rtol=0)
        np.testing.assert_allclose([row["qd_ref"] for row in rows], expected.qd_ref[1:], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(self.data.qpos, before)
        self.assertGreater(np.max(np.abs(np.asarray(expected.qpos)[:, :7] - before[:7])), .001)
        self.assertEqual(len(self.guards), 2 * result["steps"])
        self.assertTrue(all(set(targets) == set(self.names) for _, targets, _ in self.controls))
        for tick in range(1, 501):
            calls = [call for call in self.estimates if call[0] == tick]
            self.assertEqual([call[1] for call in calls], [4, 3])
            self.assertEqual(calls[0][2], calls[1][2])
        self.assertFalse(np.any(self.data.xfrc_applied) or np.any(self.data.qfrc_applied))
        self.assertGreater(len(observed), 1)
        self.assertLess(self.model.body_mass.max(), 999.)

    def test_post_source_history_mismatch_rejects_without_reset_or_preparation(self):
        original = hand._shape_reference

        def changed_history(*args):
            pose, velocity = original(*args)
            if self.tick == 0:
                pose[self.qi[0]] += .000001
                velocity[self.vi[0]] = .0005
            return pose, velocity

        with ExitStack() as stack:
            self.patches(stack, clock=True)
            stack.enter_context(patch.object(hand, "_shape_reference", new=changed_history))
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE", result["reason"])
        self.assertEqual(result["steps"], 1)
        self.assertNotIn("LOAD_TRANSFER", result["phases"])
        self.assertAlmostEqual(result["terminal_observation"]["q_ref"][self.qi[0]], .000001)
        self.assertAlmostEqual(result["terminal_observation"]["qd_ref"][self.vi[0]], .0005)

    def test_runtime_distortion_rejects_before_next_command_and_integration(self):
        original = hand._shape_reference

        def distort(*args):
            pose, velocity = original(*args)
            if self.tick >= 1:
                pose[self.qi[0]] += .000001
            return pose, velocity

        with ExitStack() as stack:
            self.patches(stack, clock=True)
            stack.enter_context(patch.object(hand, "_shape_reference", new=distort))
            result = self.execute()
        self.assertEqual(result["status"], "PREPARATION_REFERENCE_INFEASIBLE", result["reason"])
        self.assertEqual(result["guard_failure"]["stage"], "runtime_reference")
        self.assertEqual((result["steps"], len(self.controls)), (1, 1))

    def test_timed_step_keeps_the_existing_grip_guard(self):
        self.manager.evaluate_and_update = lambda **kwargs: (
            {Limb.LEFT_HAND: SimpleNamespace(maintain=False)} if self.tick >= 1 else {})
        with ExitStack() as stack:
            self.patches(stack, clock=True)
            result = self.execute()
        self.assertEqual(result["status"], "GRIP_FAILURE", result["reason"])
        self.assertEqual(result["steps"], 1)
        self.assertFalse(result["released"])

    def test_legacy_dispatch_does_not_plan_and_retains_captured_ff4(self):
        self.motion = replace(self.motion, reference_mode="legacy", prepare_s=.01)
        with ExitStack() as stack:
            self.patches(stack, clock=True)
            stack.enter_context(patch.object(motion, "plan_timed_preparation", side_effect=AssertionError("legacy planned")))
            result = self.execute()
        self.assertEqual(result["status"], "REACH_INFEASIBLE", result["reason"])
        self.assertNotIn("timed_preparation", result["whole_body"])
        self.assertEqual(sum(count == 4 for tick, count, _ in self.estimates if tick >= 1), 1)
        self.assertEqual(sum(count == 3 for tick, count, _ in self.estimates if tick >= 1), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
