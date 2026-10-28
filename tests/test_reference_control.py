"""Guarded compiled-model FK/Jacobians only. No episodes or integration."""
from dataclasses import FrozenInstanceError, replace
import math
import unittest
from unittest.mock import patch

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries:
    raise RuntimeError("Install reliability guards, IO fence and child guards BEFORE test/app imports")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1.contact_geometry import Frame
from boulder_v1.foot_planning import foot_reference_goal
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.reference_control import (
    ProjectionWorkspace, ReferenceTask, next_motor_bounds, project_reference, validate_motor_knot,
)
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile, Limb


def frames(model, pose):
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    scratch.qpos[:] = pose
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    return {limb: Frame(tuple(scratch.site(f"{limb.value.lower()}_site").xpos),
                        tuple(map(tuple, (scratch.site(f"{limb.value.lower()}_site").xmat if limb.is_hand else
                                          scratch.geom(f"{limb.value.lower()}_geom").xmat).reshape(3, 3))))
            for limb in Limb}


def twist(frame, angle):
    c, s = math.cos(angle), math.sin(angle)
    return replace(frame, rotation=tuple(map(tuple, np.asarray(frame.rotation) @
                                            np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.))))))


class ReferenceControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the production builder, but no fixture that forwards/captures
        # active equalities or constructs a native episode owner.
        cls.xml = build_mjcf(make_synthetic_scene(), ClimberProfile("reference_kernel_static"))
        cls.model = mujoco.MjModel.from_xml_string(cls.xml)
        cls.seed = cls.model.qpos0.copy()
        for side in ("left", "right"):
            for name, value in (("hip_pitch", .15), ("knee", .3), ("ankle_pitch", .15),
                                ("shoulder_pitch", .3), ("elbow", math.pi / 2), ("wrist", -.3)):
                cls.seed[int(cls.model.joint(f"{side}_{name}").qposadr[0])] = value
        cls.qi = cls.model.jnt_qposadr[cls.model.actuator_trnid[:, 0]]
        cls.vi = cls.model.jnt_dofadr[cls.model.actuator_trnid[:, 0]]

    def setUp(self):
        self.assertFalse(GUARDS.violations)
        self.rates = np.zeros(self.model.nv)

    def project(self, *, measured=None, previous=None, velocity=None, nominal=None, tasks=(), **kwargs):
        return project_reference(self.model, self.seed if measured is None else measured,
                                 self.seed if previous is None else previous,
                                 self.rates if velocity is None else velocity,
                                 self.seed if nominal is None else nominal, tasks,
                                 dt=kwargs.pop("dt", .002), **kwargs)

    def assert_emitted(self, result, previous=None, incoming=None, dt=.002):
        self.assertTrue(result.feasible, (result.reason, result.residuals, result.metadata))
        previous = self.seed if previous is None else previous
        incoming = self.rates if incoming is None else incoming
        pose, rates = np.asarray(result.q_ref), np.asarray(result.qd_ref)
        exact = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, exact, dt, previous, pose)
        np.testing.assert_array_equal(rates[self.vi], exact[self.vi])
        nonmotor = np.ones(self.model.nv, dtype=bool)
        nonmotor[self.vi] = False
        np.testing.assert_array_equal(rates[nonmotor], np.zeros(np.count_nonzero(nonmotor)))
        self.assertLessEqual(np.max(np.abs(rates[self.vi])), .5 + 1e-10)
        self.assertLessEqual(np.max(np.abs(rates[self.vi] - incoming[self.vi])), 2 * dt + 1e-10)
        mask = np.ones(self.model.nq, dtype=bool)
        mask[self.qi] = False
        np.testing.assert_array_equal(pose[mask], previous[mask])
        _, shaped, legacy_rates = foot_reference_goal(self.model, pose, previous, incoming, dt)
        np.testing.assert_allclose(shaped, pose, rtol=0, atol=1e-10)
        np.testing.assert_allclose(legacy_rates, rates, rtol=0, atol=1e-10)
        self.assertTrue(all(r.feasible for r in result.residuals))

    def test_motor_adapter_is_bitexact_legacy_for_nonzero_rates_and_braking(self):
        for dt in (.001, .002, .02):
            incoming = self.rates.copy()
            incoming[self.vi] = np.linspace(-.31, .31, self.model.nu)
            wanted = self.seed.copy()
            wanted[self.qi] += incoming[self.vi] * dt
            actual = validate_motor_knot(self.model, wanted, self.seed, incoming, dt)
            expected = foot_reference_goal(self.model, wanted, self.seed, incoming, dt)
            for a, b in zip(actual, expected):
                self.assertEqual(a.tobytes(), b.tobytes())
            lo, hi = next_motor_bounds(self.model, self.seed, incoming, dt)
            np.testing.assert_allclose(lo, self.seed[self.qi] + dt * (incoming[self.vi] - 2 * dt), atol=1e-15)
            np.testing.assert_allclose(hi, self.seed[self.qi] + dt * (incoming[self.vi] + 2 * dt), atol=1e-15)
            self.assert_emitted(self.project(velocity=incoming, nominal=wanted, dt=dt), incoming=incoming, dt=dt)

    def test_discrete_braking_rom_near_both_limits_all_motors(self):
        joints = self.model.actuator_trnid[:, 0]
        dt = .002
        for direction in (-1, 1):
            previous = self.seed.copy()
            limit = self.model.jnt_range[joints, 0 if direction < 0 else 1]
            previous[self.qi] = limit - direction * .0006
            incoming = self.rates.copy()
            incoming[self.vi] = direction * .04
            lo, hi = next_motor_bounds(self.model, previous, incoming, dt)
            wanted = previous.copy()
            wanted[self.qi] = hi if direction > 0 else lo
            stop, _, _ = validate_motor_knot(self.model, wanted, previous, incoming, dt)
            self.assertTrue(np.all(stop[self.qi] >= self.model.jnt_range[joints, 0]))
            self.assertTrue(np.all(stop[self.qi] <= self.model.jnt_range[joints, 1]))
            # An outward rate with continuous v^2/(2a) room is still illegal
            # when the additional discrete first tick does not fit.
            rate = .04
            previous[self.qi] = limit - direction * (rate * rate / 4 + .00001)
            wanted[self.qi] = previous[self.qi] + direction * dt * rate
            with self.assertRaisesRegex(ValueError, "ROM"):
                validate_motor_knot(self.model, wanted, previous, incoming, dt)
            incoming[self.vi] = direction * .5
            with self.assertRaises(ValueError):
                next_motor_bounds(self.model, previous, incoming, dt)

    def test_nominal_is_only_a_guide_and_speed_acceleration_boxes_saturate(self):
        for direction in (-1, 1):
            guide = self.seed.copy()
            guide[self.qi] = direction * 20.  # Deliberately outside compiled ROM.
            stationary = self.project(nominal=guide)
            self.assert_emitted(stationary)
            np.testing.assert_allclose(np.asarray(stationary.qd_ref)[self.vi], direction * .004, rtol=0, atol=1e-12)
            incoming = self.rates.copy()
            incoming[self.vi] = direction * .5
            saturated = self.project(nominal=guide, velocity=incoming)
            self.assert_emitted(saturated, incoming=incoming)
            np.testing.assert_allclose(np.asarray(saturated.qd_ref)[self.vi], direction * .5, rtol=0, atol=1e-12)

    def test_exact_stop_and_fixed_remaining_interval_count(self):
        incoming = self.rates.copy()
        incoming[self.vi] = .004
        lo, hi = next_motor_bounds(self.model, self.seed, incoming, .002, stop=True)
        np.testing.assert_array_equal(lo, self.seed[self.qi])
        np.testing.assert_array_equal(hi, lo)
        nominal = self.seed.copy()
        nominal[self.qi] += .01
        result = self.project(velocity=incoming, nominal=nominal, stop=True, remaining_s=.002)
        self.assert_emitted(result, incoming=incoming)
        np.testing.assert_array_equal(result.q_ref, self.seed)
        np.testing.assert_array_equal(result.qd_ref, self.rates)
        incoming[self.vi] = .00401
        self.assertFalse(self.project(velocity=incoming, stop=True).feasible)
        incoming[self.vi] = .012
        state = self.seed.copy()
        # Three remaining intervals are .008, .004, 0, not a fresh 3-tick
        # horizon on every call. Only the caller owns the absolute deadline.
        for count in (3, 2, 1):
            result = self.project(previous=state, velocity=incoming, nominal=nominal, remaining_s=count * .002)
            self.assert_emitted(result, state, incoming)
            self.assertLessEqual(np.max(np.abs(np.asarray(result.qd_ref)[self.vi])), .004 * (count - 1) + 1e-10)
            state, incoming = np.array(result.q_ref), np.array(result.qd_ref)
        np.testing.assert_array_equal(incoming, self.rates)
        self.assertFalse(self.project(velocity=np.full(self.model.nv, .02), remaining_s=.004).feasible)
        for remaining in (0., -.002, .003, math.nan):
            self.assertFalse(self.project(remaining_s=remaining).feasible)

    def test_dense_quaternion_metadata_never_becomes_an_unactuated_reference_rate(self):
        previous = self.seed.copy()
        quaternion = np.array((1., .0021, -.00012, .00007))
        previous[3:7] = quaternion / np.linalg.norm(quaternion)
        result = project_reference(self.model, previous, previous, self.rates, previous, (), dt=.001, stop=True)
        self.assertTrue(result.feasible, result.reason)
        np.testing.assert_array_equal(result.q_ref, previous)
        np.testing.assert_array_equal(result.qd_ref, np.zeros(self.model.nv))
        wanted = previous.copy()
        wanted[self.qi[0]] += 1e-6
        result = project_reference(self.model, previous, previous, self.rates, wanted, (), dt=.001)
        self.assertTrue(result.feasible, result.reason)
        nonmotor = np.ones(self.model.nv, dtype=bool)
        nonmotor[self.vi] = False
        np.testing.assert_array_equal(np.asarray(result.qd_ref)[nonmotor], np.zeros(np.count_nonzero(nonmotor)))
        invalid = self.rates.copy()
        invalid[0] = .001
        rejected = project_reference(self.model, previous, previous, invalid, wanted, (), dt=.001)
        self.assertFalse(rejected.feasible)
        self.assertEqual((rejected.q_ref, rejected.qd_ref), ((), ()))

    def test_nonmotor_metadata_and_raw_measured_joints_are_never_adopted(self):
        previous = self.seed.copy()
        previous[:3] += (.08, .02, -.03)
        measured = self.seed.copy()
        measured[self.qi] += .05
        nominal = self.seed.copy()
        nominal[:3] += .2
        tasks = tuple(ReferenceTask(limb, frame, 1e-10, 1e-10)
                      for limb, frame in frames(self.model, self.seed).items())
        result = self.project(previous=previous, measured=measured, nominal=nominal, tasks=tasks)
        self.assert_emitted(result, previous)
        np.testing.assert_array_equal(result.q_ref, previous)
        self.assertTrue(result.metadata["nominal_fast_path"])
        wanted = nominal.copy()
        _, shaped, rate = validate_motor_knot(self.model, wanted, previous, self.rates, .002)
        np.testing.assert_array_equal(shaped, previous)
        np.testing.assert_array_equal(rate, self.rates)

    def test_simultaneous_raw_root_translation_rotation_both_feet_and_support_hands(self):
        target_frames = frames(self.model, self.seed)
        for dt in (.001, .002, .02):
            # Scale the synthetic root disturbance with the a*dt^2 motor box.
            # Both feet need simultaneous translation AND full orientation repair.
            scale = (dt / .02) ** 2
            measured = self.seed.copy()
            measured[:3] += scale * np.array((1e-5, -1.5e-5, 1e-5))
            mujoco.mju_quatIntegrate(measured[3:7], scale * np.array((1e-5, -2e-5, 1.5e-5)), 1.)
            tasks = tuple(ReferenceTask(limb, frame, scale * 2e-7, scale * 2e-7,
                                        normal_limit_m=scale * 2e-7, tangential_limit_m=scale * 2e-7)
                          for limb, frame in target_frames.items())
            raw_frames = frames(self.model, measured)
            for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
                self.assertGreater(np.linalg.norm(np.array(raw_frames[limb].position) - target_frames[limb].position), scale * 1e-6)
                self.assertGreater(np.linalg.norm(np.array(raw_frames[limb].rotation) - target_frames[limb].rotation), scale * 1e-6)
            result = self.project(measured=measured, tasks=tasks, dt=dt)
            self.assert_emitted(result, dt=dt)
            self.assertGreater(result.metadata["iterations"], 0)
            for side in ("left", "right"):
                ids = [self.model.joint(f"{side}_{name}").qposadr[0] for name in
                       ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
                self.assertGreater(np.linalg.norm(np.asarray(result.q_ref)[ids] - self.seed[ids]), scale * 1e-6)

    def test_each_moving_limb_with_other_limbs_supporting(self):
        dt = .02
        start = frames(self.model, self.seed)
        for moving in Limb:
            target_pose = self.seed.copy()
            side = moving.value.lower().split("_")[0]
            for name, delta in ((("hip_pitch", .0003), ("ankle_roll", -.0002)) if moving.is_foot else
                                (("shoulder_pitch", .0003), ("shoulder_yaw", -.0002))):
                target_pose[int(self.model.joint(f"{side}_{name}").qposadr[0])] += delta
            target = frames(self.model, target_pose)[moving]
            tasks = tuple(ReferenceTask(limb, target if limb == moving else start[limb], 3e-7, 3e-7)
                          for limb in Limb)
            result = self.project(tasks=tasks, dt=dt)
            self.assert_emitted(result, dt=dt)
            self.assertGreater(result.metadata["iterations"], 0)

    def test_conflicting_centers_have_a_valid_tube_intersection_not_exact_ik(self):
        dt = .02
        anchors = frames(self.model, self.seed)
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            anchor = anchors[limb]
            shifted = replace(twist(anchor, .00003), position=tuple(np.asarray(anchor.position) + (0., 0., .00004)))
            guide = self.seed.copy()
            side = limb.value.lower().split("_")[0]
            guide[int(self.model.joint(f"{side}_knee").qposadr[0])] += .003
            # Exact centers disagree, but the two 30um balls overlap in a lens.
            tasks = [ReferenceTask(limb, anchor, .00003, .00002),
                     ReferenceTask(limb, shifted, .00003, .00002)]
            tasks += [ReferenceTask(other, frame, 2e-7, 2e-7)
                      for other, frame in anchors.items() if other != limb]
            result = self.project(nominal=guide, tasks=tasks, dt=dt)
            self.assert_emitted(result, dt=dt)
            self.assertGreater(result.metadata["iterations"], 0)
            self.assertEqual([r.task_index for r in result.residuals], list(range(5)))
            self.assertTrue(all(1e-6 < r.position_m < .00003 for r in result.residuals[:2]))
            self.assertTrue(all(1e-6 < r.rotation_rad < .00002 for r in result.residuals[:2]))

    def test_hand_normal_allows_twist_but_feet_keep_full_rotation(self):
        start = frames(self.model, self.seed)
        for limb in Limb:
            task = ReferenceTask(limb, twist(start[limb], .2), 1e-10, 1e-10)
            result = self.project(tasks=(task,), max_iterations=0)
            self.assertEqual(result.feasible, limb.is_hand, result.reason)
            self.assertAlmostEqual(result.residuals[0].rotation_rad, 0. if limb.is_hand else .2, delta=1e-12)
            if not result.feasible:
                self.assertEqual((result.q_ref, result.qd_ref), ((), ()))

    def test_prospective_waist_ancestors_used_in_hand_fk_and_jacobian(self):
        target_pose = self.seed.copy()
        waist = [int(self.model.joint(f"waist_{axis}").qposadr[0]) for axis in ("yaw", "pitch", "roll")]
        target_pose[waist] += (.0003, -.0002, .0001)
        target = frames(self.model, target_pose)
        tasks = tuple(ReferenceTask(limb, frame, 1e-7, 1e-7) for limb, frame in target.items())
        fast = self.project(nominal=target_pose, tasks=tasks, dt=.02)
        self.assert_emitted(fast, dt=.02)
        self.assertTrue(fast.metadata["nominal_fast_path"])
        repaired = self.project(tasks=tasks, dt=.02)
        self.assert_emitted(repaired, dt=.02)
        self.assertGreater(np.linalg.norm(np.asarray(repaired.q_ref)[waist] - self.seed[waist]), 1e-6)

    def test_normal_minimum_and_tangent_are_additional_hard_constraints(self):
        anchor = frames(self.model, self.seed)[Limb.LEFT_FOOT]
        normal = np.asarray(anchor.rotation)[:, 2]
        shifted = replace(anchor, position=tuple(np.asarray(anchor.position) - .00002 * normal))
        valid = ReferenceTask(Limb.LEFT_FOOT, shifted, .001, .001, normal_limit_m=.00003,
                              normal_min_m=.00001, tangential_limit_m=1e-8)
        self.assert_emitted(self.project(tasks=(valid,)))
        for task in (replace(valid, normal_limit_m=.000015), replace(valid, normal_min_m=.000025),
                     replace(valid, frame=replace(shifted, position=tuple(np.asarray(shifted.position) +
                                                                          .00002 * np.asarray(anchor.rotation)[:, 0])))):
            result = self.project(tasks=(task,), max_iterations=0)
            self.assertFalse(result.feasible)
            self.assertFalse(result.residuals[0].feasible)
            self.assertEqual((result.q_ref, result.qd_ref), ((), ()))
            self.assert_emitted(self.project(tasks=(task,), dt=.02), dt=.02)

    def test_infeasible_tasks_are_atomic_and_stop_is_not_a_contact_certificate(self):
        anchor = frames(self.model, self.seed)[Limb.RIGHT_FOOT]
        impossible = replace(anchor, position=tuple(np.asarray(anchor.position) + (0., 0., .1)))
        task = ReferenceTask(Limb.RIGHT_FOOT, impossible, 1e-6, 1e-6)
        workspace = ProjectionWorkspace(self.model)
        for stop in (False, True):
            failed = self.project(tasks=(task,), stop=stop, workspace=workspace)
            self.assertFalse(failed.feasible)
            self.assertEqual((failed.q_ref, failed.qd_ref), ((), ()))
            self.assertIn("UNRESOLVED", failed.reason)
            self.assertIn("not a global", failed.reason)
            self.assertLessEqual(failed.metadata["iterations"], 12)
            self.assertLessEqual(failed.metadata["convex_sweeps"], 12 * 256)
        self.assert_emitted(self.project(workspace=workspace))

    def test_workspace_binding_sequential_use_ownership_and_immutable_evidence(self):
        workspace = ProjectionWorkspace(self.model)
        live = mujoco.MjData(self.model)
        live.qpos[:] = self.seed
        live.qvel[:] = .1
        live.ctrl[:] = .2
        live.time = .75
        state = live.qpos.tobytes(), live.qvel.tobytes(), live.ctrl.tobytes(), live.eq_active.tobytes(), live.time
        compiled = np.empty(mujoco.mj_sizeModel(self.model), dtype=np.uint8)
        mujoco.mj_saveModel(self.model, buffer=compiled)
        inputs = self.seed.tobytes(), self.rates.tobytes()
        original, buffers, nested = mujoco.mj_kinematics, [], []

        def inspect(model, scratch):
            self.assertIsNot(scratch, live)
            self.assertFalse(np.any(scratch.eq_active))
            buffers.append(id(scratch))
            if not nested:
                nested.append(self.project(workspace=workspace))
            original(model, scratch)

        with patch.object(mujoco, "mj_kinematics", side_effect=inspect):
            first = self.project(workspace=workspace)
            second = self.project(workspace=workspace, stop=True)
        self.assert_emitted(first)
        self.assert_emitted(second)
        self.assertFalse(nested[0].feasible)
        self.assertIn("sequential", nested[0].reason)
        self.assertEqual(len(set(buffers)), 1)
        other = mujoco.MjModel.from_xml_string(self.xml)
        failed = project_reference(other, self.seed, self.seed, self.rates, self.seed, (), dt=.002, workspace=workspace)
        self.assertFalse(failed.feasible)
        self.assertIn("different model", failed.reason)
        self.assertFalse(self.project(workspace=live).feasible)
        with self.assertRaises(ValueError):
            ProjectionWorkspace(live)
        after = np.empty_like(compiled)
        mujoco.mj_saveModel(self.model, buffer=after)
        np.testing.assert_array_equal(after, compiled)
        self.assertEqual(state, (live.qpos.tobytes(), live.qvel.tobytes(), live.ctrl.tobytes(), live.eq_active.tobytes(), live.time))
        self.assertEqual(inputs, (self.seed.tobytes(), self.rates.tobytes()))
        with self.assertRaises(FrozenInstanceError):
            first.feasible = False
        with self.assertRaises(TypeError):
            first.metadata["iterations"] = 123

    def test_malformed_nonfinite_inputs_and_task_value_validation(self):
        anchor = frames(self.model, self.seed)[Limb.LEFT_FOOT]
        task = ReferenceTask(Limb.LEFT_FOOT, anchor, .001, .01)
        mutable = Frame(list(anchor.position), np.array(anchor.rotation))
        copied = replace(task, frame=mutable)
        mutable.position[0] += 1.
        mutable.rotation[:] = 0.
        self.assertEqual(copied.frame, anchor)
        for kwargs in ({"limb": "LEFT_FOOT"}, {"position_limit_m": -1.}, {"rotation_limit_rad": math.inf},
                       {"rotation_limit_rad": math.pi + .1}, {"normal_limit_m": True},
                       {"normal_min_m": math.nan}, {"tangential_limit_m": math.inf},
                       {"normal_only": True}, {"normal_min_m": .002},
                       {"frame": Frame(anchor.position, np.zeros((3, 3)))},
                       {"frame": Frame(anchor.position, np.eye(3, dtype=complex))},
                       {"frame": Frame((math.nan, 0., 0.), anchor.rotation)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(task, **kwargs)
        bad_rate = self.rates.copy()
        bad_rate[self.vi[0]] = .501
        bad_quat = self.seed.copy()
        bad_quat[3:7] = 0.
        bad_rom = self.seed.copy()
        bad_rom[self.qi[0]] = 20.
        invalid = ({"dt": 0.}, {"dt": True}, {"dt": math.nan}, {"dt": 1e-300}, {"dt": 1e-160},
                   {"dt": 1e300}, {"velocity": bad_rate}, {"velocity": np.zeros(self.model.nv - 1)},
                   {"velocity": np.full(self.model.nv, math.nan)}, {"previous": self.seed.astype(complex)},
                   {"previous": bad_quat}, {"previous": bad_rom}, {"nominal": [math.nan] * self.model.nq},
                   {"measured": bad_quat}, {"measured": self.seed[:, None]}, {"nominal": object()},
                   {"stop": "yes"}, {"max_iterations": True}, {"max_iterations": 101},
                   {"tasks": (object(),)})
        with patch.object(mujoco, "mj_kinematics", side_effect=AssertionError("invalid input reached FK")):
            for kwargs in invalid:
                with self.subTest(kwargs=kwargs):
                    failed = self.project(**kwargs)
                    self.assertFalse(failed.feasible)
                    self.assertEqual((failed.q_ref, failed.qd_ref), ((), ()))
        for wanted in ([], self.seed[:, None], np.full(self.model.nq, math.inf), [10 ** 1000] * self.model.nq):
            with self.assertRaises(ValueError):
                validate_motor_knot(self.model, wanted, self.seed, self.rates, .002)
        with self.assertRaises(ValueError):
            next_motor_bounds(self.model, self.seed, self.rates, 1e-160)
        with self.assertRaises(ValueError):
            validate_motor_knot(self.model, self.seed, self.seed, self.rates, 1e-160)
        with self.assertRaises(FrozenInstanceError):
            task.position_limit_m = 1.
