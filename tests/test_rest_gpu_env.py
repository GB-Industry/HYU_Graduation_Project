"""CPU-JAX/fake owners only; all Native/MJX physics and plugin discovery blocked.

Run with JAX_PLATFORMS=cpu and PYTHONDONTWRITEBYTECODE=1. No fixture is compiled,
no optimizer is called, and natural_stance is replaced by a six-tuple fake.
"""
import copy
import hashlib
import math
import os
import sys
from collections import namedtuple
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Resting fake tests require JAX_PLATFORMS=cpu")

import jax
from jax._src import xla_bridge
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from boulder_v1 import gpu_model
from boulder_v1.gpu_env import GpuClimbingEnv, motor_reference
from boulder_v1.gpu_stance_env import (BANK_SCHEMA, EFFORT_SCALE_FLOOR, GpuStanceEnv, LIMBS,
    MEASURED_CONTROLLER_VERSION, MEASURED_REST_ABI, MEASURED_REST_OBSERVATION_VERSION,
    POSTURE2_ABI, POSTURE2_OBSERVATION_VERSION,
    REST_ABI, REST_HOLD_ORDER, REST_OBSERVATION_VERSION, REST_REWARD_COMPONENTS,
    _rest_specs, validate_pose_bank)
from boulder_v1.resting_layouts import layout_design, resting_scene
from boulder_v1.rest_posture import POSTURE2_VERSION, posture2_requests
from boulder_v1.schema import ClimberProfile
from tests import test_gpu_stance_env as legacy_math


class RestData(namedtuple("RestDataTuple", (*legacy_math.MathData._fields, "geom_xpos"))):
    replace = legacy_math.MathData.replace
    where = legacy_math.MathData.where


class MeasuredData(namedtuple("MeasuredDataTuple", (*RestData._fields, "site_xpos", "site_xmat",
        "cdof", "subtree_com", "xipos", "qfrc_applied", "xfrc_applied"))):
    replace = RestData.replace
    where = RestData.where


MOTOR_NAMES = (["waist_yaw", "waist_pitch", "waist_roll"]
    + [side+"_"+name for side in ("left", "right") for name in
       ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")]
    + [side+"_"+name for side in ("left", "right") for name in
       ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")])


class RestGpuTests(unittest.TestCase):
    measurements = legacy_math.StanceMathTests.measurements
    advance = legacy_math.StanceMathTests.advance
    same_tree = legacy_math.StanceMathTests.same_tree

    @classmethod
    def setUpClass(cls):
        cls.plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
        cls.plugins.start()
        cls.addClassCleanup(cls.plugins.stop)
        if jax.default_backend() != "cpu":
            raise RuntimeError("No GPU backend is allowed")

    def setUp(self):
        for module in (mujoco, mujoco._functions):
            for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_forwardSkip", "mj_inverse", "mj_inverseSkip"):
                self.enterContext(patch.object(module, name, side_effect=AssertionError("No real Native physics")))
        for name in ("step", "forward", "put_model", "make_data"):
            self.enterContext(patch.object(mjx, name, side_effect=AssertionError("No real MJX physics")))
        self.enterContext(patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No compilation")))
        self.enterContext(patch.object(mujoco, "MjData", side_effect=AssertionError("No real Native owner")))
        self.enterContext(patch("boulder_v1.gpu_env.climbing_model", side_effect=AssertionError("No real source construction")))
        for owner in ("boulder_v1.gpu_support", "boulder_v1.gpu_stance_env"):
            self.enterContext(patch(owner+".allocate", side_effect=AssertionError("No real allocation solver")))

    def fixture(self):
        e, original = legacy_math.StanceMathTests.fixture(self, n=2, starts=3)
        e.resting, e.fixture = True, "symmetric"
        e.horizon_s, e.horizon_ticks = 10., 5000
        e.holds, e.source_holds = REST_HOLD_ORDER, jp.array([0, 2, 1, 3])
        e.target_holds = e.source_holds
        e.quality = jp.ones(4)
        e.affordances = jp.asarray([[1, 0, 1, 0]]*2+[[0, 1, 0, 1]]*2, bool)
        e.motor_names = MOTOR_NAMES
        e.upper_mask = jp.asarray([any(k in name for k in ("shoulder", "elbow", "wrist")) for name in MOTOR_NAMES])
        e.leg_mask, e.waist_mask = jp.arange(25) >= 13, jp.arange(25) < 3
        e.foot_surface_rotations = jp.tile(jp.eye(3), (4, 1, 1))
        e._bank_contacts = jp.tile(e.source_holds, (3, 1))
        e._bank_qpos = e._bank_qpos.at[:, 2].set(.8)
        data = RestData(*original.data, jp.zeros((2, 4, 3)))
        data = data.replace(qpos=data.qpos.at[:, 2].set(.8), xpos=data.xpos.at[:, 0, 2].set(.8))
        e.initial_data = e._blank_data = data
        e._prepared = dict(qpos=e._bank_qpos, qvel=jp.zeros((3, 31)),
            eq_active=e._bank_equalities, stamina=jp.ones((3, 2))*.9)
        contacts = {l: l.lower() for l in LIMBS}
        e.starts = [dict(id=f"rest{i}", family="synthetic", split="heldout" if i == 2 else "train",
            contacts=contacts.copy(), qpos=np.asarray(e._bank_qpos[i]).tolist(),
            preload=[.2]*25, stance_feedforward=[.3]*25, role="unoptimized_ppo_start",
            admission=dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0))
            for i in range(3)]
        e.bank = dict(schema=BANK_SCHEMA, fixture="symmetric", model_xml_sha256="a"*64,
            physical_parameters={"grip_capacity": 850.}, starts=copy.deepcopy(e.starts), candidates=[],
            controller=dict(reference_velocity_scale=0, action_scale=.25),
            reward=dict(id="rest_v1", upper_scale=2., all_scale=5., pelvis_goal_z=.8, reach_s=4.))
        e.controller_spec, e.reward_spec = _rest_specs(e.bank)
        e.prep_report = [dict(id=s["id"], prep_valid=True) for s in e.starts]
        e.prep_valid = np.ones(3, bool)
        state = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(7), 2),
            jp.zeros(2, jp.int32), prepared=True)
        return e, state

    def validation_args(self, e):
        return dict(model_xml_sha256="a"*64, ranges=e.ranges, hold_ids=list(e.holds),
            affordances=np.asarray([[1, 0, 1, 0]]*2+[[0, 1, 0, 1]]*2, bool),
            physical_parameters=e.bank["physical_parameters"], gear=e.gear, fixture="symmetric")

    def measured_fixture(self):
        e, initial = self.fixture()
        e.controller_spec.update(feedforward_mode="measured", allocation_period_intervals=50, nominal_feet_fraction=.8)
        e.measured_feedforward = True
        e.effectors, e.effector_bodies = jp.arange(4), jp.arange(4)
        e.body_mass, e.body_root_ids = jp.array([4., 3., 2., 1.]), jp.zeros(4, jp.int32)
        e.mass = 10.
        e.native = S(opt=S(gravity=np.array([0., 0., -10.])), neq=2)
        e.dof_ancestors = jp.ones((4, 31))
        e.hold_friction = jp.array([.8, .7, .6, .5])
        e.quality = jp.array([1., .9, .8, .7])
        cdof = jp.zeros((2, 31, 6)).at[:, :3, 3:].set(jp.eye(3))
        cdof = cdof.at[:, 3:6, :3].set(jp.eye(3)).at[:, 6:, 5].set(.01)
        data = MeasuredData(*initial.data, jp.arange(24, dtype=jp.float32).reshape(2, 4, 3)/10.,
            jp.tile(jp.eye(3), (2, 4, 1, 1)), cdof, jp.zeros((2, 4, 3)),
            jp.arange(24, dtype=jp.float32).reshape(2, 4, 3)/20., jp.zeros((2, 31)), jp.zeros((2, 4, 6)))
        e.initial_data = e._blank_data = data
        measurement = self.measurements(e, jp.tile(e.source_holds, (2, 1)))
        measurement = measurement._replace(foot_points=jp.arange(48, dtype=jp.float32).reshape(2, 2, 4, 3)/10.)
        e.measure = lambda d, assigned, goals, moving: measurement
        # Pure stand-ins for the base interval owner, never MJX or Native calls.
        e.eq_lookup = jp.array([[0, -1, -1, -1], [-1, -1, 1, -1]])
        e.eq_hands = jp.array([0, 1])
        e.hold_sites = jp.tile(jp.arange(4), (4, 1))
        e._point_velocity = lambda *args: jp.zeros((2, 4, 3))
        e._gap = lambda d, holds: jp.zeros((2, 4))
        e._masked_physics = lambda d, frozen: d.replace(qfrc_actuator=d.qfrc_actuator.at[:, 6:].set(d.ctrl*e.gear))
        e.fatigue, e.recovery, e.progress_reward = .01, .05, False
        e._initial_q = e._bank_qpos[0]
        e.geom_types, e.sizes, e.visible_actor = jp.full(4, 6), jp.full((4, 3), .02), jp.zeros(4, bool)
        state = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(8), 2),
            jp.zeros(2, jp.int32), prepared=True)
        return e, state, measurement

    def fake_allocator(self, records, *, valid=True, torque=.6):
        def record(*values):
            records.append(tuple(np.asarray(v) for v in values))
        def solve(*args):
            jax.debug.callback(record, *args, ordered=True)
            return (jp.full(25, torque, jp.float32), jp.asarray(valid), jp.zeros(12, jp.float32),
                    jp.asarray(1e-10, jp.float32), jp.asarray(3, jp.int32))
        return patch("boulder_v1.gpu_stance_env.allocate", side_effect=solve)

    def posture_geometry(self, *, dz=.04, yaw=.025, slope=15., asymmetric=False):
        """Independent arithmetic source and FK, never engine construction/IK."""
        design = layout_design("asymmetric" if asymmetric else "symmetric")
        psi = math.radians(design["posture_degrees"]["pelvis_yaw"])+yaw
        theta = math.radians(slope)
        root = np.array(design["root_position"])+[0., 0., dz-1e-6]
        hands = np.array([design["analytic_points"]["hands"][side] for side in ("left", "right")])
        hands[:, 2] -= 1e-6
        wrist = np.mean(hands, axis=0)-[0., .04, 0.]
        dy, height = wrist[1]-root[1], wrist[2]-root[2]-.4145
        elbow = math.acos((dy*dy+height*height-.31**2-.27**2)/(2.*.31*.27))
        pitch = math.atan2(dy, -height)-math.atan2(.27*math.sin(elbow), .31+.27*math.cos(elbow))
        joints = dict(waist_yaw=-psi, waist_pitch=0., waist_roll=0.)
        for side in ("left", "right"):
            joints.update({side+"_"+name: value for name, value in (
                ("shoulder_pitch", pitch), ("shoulder_roll", 0.), ("shoulder_yaw", 0.),
                ("elbow", elbow), ("wrist", math.pi/2.-pitch-elbow))})
        feet, rotations = [], []
        for side, sign in (("left", -1.), ("right", 1.)):
            hold = next(h for h in design["holds"] if h["id"] == side+"_foot")
            c, s = math.cos(theta), math.sin(theta)
            top, hy, hz = hold["center"][2]+hold["size"][2], hold["size"][1], hold["size"][2]
            rotation = self.rotation("x", theta)
            center = np.array([sign*.1275*math.cos(psi), -(hy*c+hz*s), top-hz*c])
            foot = center+rotation@np.array([0., .01, hz])-[0., 0., 1e-6]
            ankle = foot-rotation@np.array([0., .09, -.025])
            hip = root+self.rotation("z", psi)@np.array([sign*.1275, 0., -.049])
            ly, lz = ankle[1]-hip[1], ankle[2]-hip[2]
            shin = math.hypot(.02, .4)
            gamma = math.acos((ly*ly+lz*lz-.42**2-shin*shin)/(2.*.42*shin))
            knee = gamma+math.atan2(.02, .4)
            h = math.atan2(ly, -lz)+math.atan2(shin*math.sin(gamma), .42+shin*math.cos(gamma))
            joints.update({side+"_"+name: value for name, value in (
                ("hip_pitch", math.atan2(math.cos(psi)*math.sin(h), math.cos(h))),
                ("hip_roll", math.asin(-math.sin(psi)*math.sin(h))),
                ("hip_yaw", math.atan2(-math.sin(psi)*math.cos(h), math.cos(psi))),
                ("knee", knee), ("ankle_pitch", knee-h+theta), ("ankle_roll", 0.))})
            feet.append(foot); rotations.append(rotation)
        q = np.r_[root, [math.cos(psi/2.), 0., 0., math.sin(psi/2.)], [joints[name] for name in MOTOR_NAMES]]
        bounds = dict(waist_yaw=(-35, 35), waist_pitch=(-25, 45), waist_roll=(-25, 25))
        for side in ("left", "right"):
            bounds.update({side+"_"+name: value for name, value in (
                ("shoulder_pitch", (-120, 160)), ("shoulder_roll", (-80, 80)), ("shoulder_yaw", (-80, 80)),
                ("elbow", (0, 145)), ("wrist", (-60, 60)), ("hip_pitch", (-110, 120)),
                ("hip_roll", (-50, 60) if side == "left" else (-60, 50)), ("hip_yaw", (-45, 45)),
                ("knee", (0, 150)), ("ankle_pitch", (-45, 35)), ("ankle_roll", (-25, 25)))})
        ranges = np.radians([bounds[name] for name in MOTOR_NAMES])
        return q, hands, np.asarray(feet), np.asarray(rotations), ranges, design["root_position"][2]

    @staticmethod
    def rotation(axis, angle):
        c, s = math.cos(angle), math.sin(angle)
        if axis == "x":return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
        if axis == "y":return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    def posture_fk(self, root, psi, reference):
        q = dict(zip(MOTOR_NAMES, reference))
        rz = self.rotation("z", psi)
        torso = rz@self.rotation("z", q["waist_yaw"])@self.rotation("x", q["waist_pitch"])@self.rotation("y", q["waist_roll"])
        hands, hand_rotations, feet, foot_rotations = [], [], [], []
        for side, sign in (("left", -1.), ("right", 1.)):
            arm = torso@self.rotation("x", q[side+"_shoulder_pitch"])@self.rotation("y", q[side+"_shoulder_roll"])@self.rotation("z", q[side+"_shoulder_yaw"])
            shoulder = root+np.array([sign*.21, 0., .4145])
            elbow = shoulder+arm@np.array([0., 0., -.31])
            forearm = arm@self.rotation("x", q[side+"_elbow"])
            wrist = elbow+forearm@np.array([0., 0., -.27])
            hand_rotation = forearm@self.rotation("x", q[side+"_wrist"])
            hands.append(wrist+hand_rotation@np.array([0., 0., -.04]));hand_rotations.append(hand_rotation)
            hip = root+rz@np.array([sign*.1275, 0., -.049])
            leg = rz@self.rotation("x", q[side+"_hip_pitch"])@self.rotation("y", q[side+"_hip_roll"])@self.rotation("z", q[side+"_hip_yaw"])
            knee = hip+leg@np.array([0., 0., -.42])
            shin = leg@self.rotation("x", -q[side+"_knee"])
            ankle = knee+shin@np.array([0., .02, -.4])
            foot_rotation = shin@self.rotation("x", q[side+"_ankle_pitch"])@self.rotation("y", q[side+"_ankle_roll"])
            feet.append(ankle+foot_rotation@np.array([0., .09, -.025]));foot_rotations.append(foot_rotation)
        return np.asarray(hands), np.asarray(hand_rotations), np.asarray(feet), np.asarray(foot_rotations)

    def posture_fixture(self):
        e, _, _ = self.measured_fixture()
        e.posture2, e.active_actions, e.measured_feedforward = True, 2, False
        e.controller_spec.update(action_mode="posture2", feedforward_mode="fixed")
        sources = [self.posture_geometry(dz=dz, yaw=yaw) for dz, yaw in ((0., 0.), (.04, .025), (.06, .025))]
        e._bank_qpos = jp.asarray(np.stack([source[0] for source in sources]), jp.float32)
        e.posture_hand_points = jp.asarray(np.stack([source[1] for source in sources]), jp.float32)
        e.posture_foot_points = jp.asarray(np.stack([source[2] for source in sources]), jp.float32)
        e.posture_foot_rotations = jp.asarray(np.stack([source[3] for source in sources]), jp.float32)
        e.ranges, e.reward_spec["pelvis_goal_z"] = jp.asarray(sources[0][4], jp.float32), sources[0][5]
        e._prepared["qpos"] = e._bank_qpos
        e._initial_q = e._bank_qpos[0]
        state = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(10), 2),
            jp.zeros(2, jp.int32), prepared=True)
        return e, state

    def test_posture2_parameters_are_explicit_bounded_and_opt_in(self):
        e, _ = self.fixture()
        for key, value in (("action_mode", "posture3"), ("posture_height_range_m", .2),
                ("posture_height_range_m", float("nan")), ("posture_elbow_range_rad", 0.),
                ("posture_elbow_range_rad", True), ("posture_reference_tau_s", .01)):
            bank = copy.deepcopy(e.bank)
            bank["controller"][key] = value
            with self.assertRaises(ValueError):_rest_specs(bank)
        e.bank["controller"].update(action_mode="posture2", posture_height_range_m=.06,
            posture_elbow_range_rad=.2, posture_reference_tau_s=.5)
        controller, _ = _rest_specs(e.bank)
        self.assertEqual(controller["action_mode"], "posture2")
        validate_pose_bank(e.bank, **self.validation_args(e))

    def test_posture2_nonzero_numpy_and_jax_match_contact_frame_fk(self):
        for options in (dict(dz=0., yaw=0., slope=0.), dict(dz=.04, yaw=.025, slope=15.),
                        dict(dz=.04, yaw=.025, slope=25., asymmetric=True)):
            q, hands, feet, rotations, ranges, goal = self.posture_geometry(**options)
            action = np.array([-.3, -.1])
            result = posture2_requests(q, q[7:], action, hands, feet, rotations, ranges, MOTOR_NAMES, goal)
            self.assertEqual(float(result.valid_fraction), 1.)
            self.assertTrue(result.valid)
            psi = 2.*math.atan2(q[6], q[3])
            actual_hands, hand_r, actual_feet, foot_r = self.posture_fk(result.virtual_root_position, psi, result.target_reference)
            np.testing.assert_allclose(actual_hands, hands, atol=2e-13)
            np.testing.assert_allclose(hand_r, np.tile(self.rotation("x", math.pi/2.), (2, 1, 1)), atol=2e-13)
            np.testing.assert_allclose(actual_feet, feet, atol=2e-13)
            np.testing.assert_allclose(foot_r, rotations, atol=2e-13)
            decoded = jax.jit(lambda initial, ref, a: posture2_requests(initial, ref, a, hands, feet,
                rotations, ranges, MOTOR_NAMES, goal, xp=jp))(jp.asarray(q), jp.asarray(q[7:]), jp.asarray(action))
            np.testing.assert_allclose(decoded.target_reference, result.target_reference, atol=2e-6)
            np.testing.assert_allclose(decoded.motor_requests, result.motor_requests, atol=2e-5)
            permutation = np.arange(25)[::-1]
            reordered = posture2_requests(np.r_[q[:7], q[7:][permutation]], q[7:][permutation], action,
                hands, feet, rotations, ranges[permutation], [MOTOR_NAMES[i] for i in permutation], goal)
            np.testing.assert_allclose(reordered.target_reference[::-1], result.target_reference)

    def test_posture2_whole_goal_line_search_and_bank_fallback(self):
        q, hands, feet, rotations, ranges, goal = self.posture_geometry()
        elbows = [MOTOR_NAMES.index(side+"_elbow") for side in ("left", "right")]
        tight = ranges.copy()
        tight[elbows, 1] = q[7+elbows[0]]+.11
        result = posture2_requests(q, q[7:], [0., 1.], hands, feet, rotations, tight, MOTOR_NAMES, goal)
        self.assertEqual(float(result.valid_fraction), .5)
        self.assertTrue(result.projected)
        self.assertLess(result.target_reference[elbows[0]], tight[elbows[0], 1])
        tight[elbows, 1] = q[7+elbows[0]]+1e-4
        result = posture2_requests(q, q[7:]+.001, [0., 1.], hands, feet, rotations, tight, MOTOR_NAMES, goal)
        self.assertEqual(float(result.valid_fraction), 0.)
        np.testing.assert_array_equal(result.target_reference, q[7:])
        self.assertTrue(np.any(result.motor_requests != 0.))
        impossible_feet = feet.copy(); impossible_feet[:, 1] += 100.
        impossible = posture2_requests(q, q[7:], [1., 1.], hands, impossible_feet, rotations, ranges, MOTOR_NAMES, goal)
        self.assertEqual(float(impossible.valid_fraction), 0.)
        self.assertTrue(np.all(np.isfinite(impossible.motor_requests)))
        impossible_hands = hands.copy(); impossible_hands[:, 2] += 10.
        impossible = posture2_requests(q, q[7:], [1., 1.], impossible_hands, feet, rotations, ranges, MOTOR_NAMES, goal)
        self.assertEqual(float(impossible.valid_fraction), 0.)
        np.testing.assert_array_equal(impossible.target_reference, q[7:])

    def test_posture2_rate_authority_still_uses_original_braking_and_rom(self):
        q, hands, feet, rotations, ranges, goal = self.posture_geometry()
        reference, rate = jp.asarray(q[7:][None], jp.float32), jp.zeros((1, 25))
        def advance(ref, velocity):
            result = posture2_requests(q, ref, jp.array([[-1., -1.]]), hands, feet, rotations,
                ranges, MOTOR_NAMES, goal, xp=jp)
            return motor_reference(ref, velocity, result.motor_requests*.25, jp.asarray(ranges), .002)
        advance = jax.jit(advance)
        for _ in range(100):
            new, new_rate, bad = advance(reference, rate)
            self.assertFalse(np.any(bad))
            self.assertLessEqual(float(jp.max(jp.abs(new_rate))), .125001)
            self.assertLessEqual(float(jp.max(jp.abs(new_rate-rate))), .004001)
            self.assertTrue(np.all(np.asarray(new) >= ranges[:, 0]-1e-7))
            self.assertTrue(np.all(np.asarray(new) <= ranges[:, 1]+1e-7))
            reference, rate = new, new_rate

    def test_posture2_zero_is_exact_baseline_and_unused24_have_no_effect(self):
        e, state = self.posture_fixture()
        zero = jp.zeros((2, 26))
        e.posture2 = False
        baseline = e._native(state, zero)
        e.posture2 = True
        decoded = e._native(state, zero)
        self.same_tree(baseline, decoded)
        shifted = state._replace(reference=state.reference+.001)
        _, command = e._map_posture_action(shifted, zero.at[:, 2:].set(jp.nan))
        np.testing.assert_array_equal(command, 0.)
        action = zero.at[:, :2].set(jp.array([-.5, -.2]))
        mapped, request = e._map_posture_action(state, action)
        unused, other_request = e._map_posture_action(state, action.at[:, 2:].set(jp.inf))
        self.same_tree(mapped, unused)
        np.testing.assert_array_equal(request, other_request)
        self.assertIs(mapped.data, state.data)
        np.testing.assert_array_equal(mapped.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(mapped.data.xfrc_applied, 0.)

    def test_posture2_preparation_never_decodes_and_freezes_terminal_metrics(self):
        e, state = self.posture_fixture()
        e._preparing = True
        with patch("boulder_v1.gpu_stance_env.posture2_requests", side_effect=AssertionError("No preparation decode")), \
                patch.object(GpuClimbingEnv, "_native", lambda env, s, action: s._replace(previous_action=action)):
            prepared = e._native(state, jp.ones((2, 26)))
            np.testing.assert_array_equal(prepared.previous_action, 0.)
            np.testing.assert_array_equal(prepared.reference, state.reference)
        e._preparing = False
        action = jp.zeros((2, 26)).at[:, :2].set(jp.array([-.5, -.2]))
        after = jax.jit(e._step)(state._replace(done=jp.array([True, False])), action)
        for name, value in state.stance.metrics.items():
            np.testing.assert_array_equal(after.stance.metrics[name][0], value[0])
        np.testing.assert_array_equal(after.data.qpos[:, :7], state.data.qpos[:, :7])
        np.testing.assert_array_equal(after.data.qfrc_actuator[:, :6], 0.)
        np.testing.assert_array_equal(after.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(after.data.xfrc_applied, 0.)

    def test_posture2_issued_history_and_reference_keep_original_motor_authority(self):
        e, state = self.posture_fixture()
        action = jp.zeros((2, 26)).at[:, :2].set(jp.array([-.5, -.2]))
        mapped, command = e._map_posture_action(state, action)
        expected, rate, bad = motor_reference(state.reference, state.rate, command[:, :25]*.25, e.ranges, e.dt)
        self.assertFalse(np.any(bad))
        after = jax.jit(e._native)(state, action)
        np.testing.assert_allclose(after.previous_action, command, atol=3e-6, rtol=2e-5)
        np.testing.assert_allclose(after.reference, expected, atol=1e-7)
        np.testing.assert_allclose(after.rate, rate, atol=1e-7)
        self.assertTrue(np.any(np.asarray(after.previous_action[:, 2:25]) != 0.))
        np.testing.assert_array_equal(after.previous_action[:, 25], 0.)
        invalid = jax.jit(e._native)(state, action.at[:, 0].set(jp.nan))
        np.testing.assert_array_equal(invalid.failure, 1)
        self.assertFalse(np.any(invalid.stance.metrics["posture_mapper_valid"]))

    def test_bank_fixed_contacts_and_disjoint_pose_split(self):
        e, _ = self.fixture()
        bank, selected = validate_pose_bank(e.bank, **self.validation_args(e))
        self.assertEqual(len(selected), 2)
        self.assertEqual(bank, e.bank)
        self.assertEqual(e.validate_preparation(), e.prep_report)
        for change in (
                lambda b: b.update(fixture="asymmetric"),
                lambda b: b.update(model_xml_sha256="b"*64),
                lambda b: b["controller"].update(action_scale=.01),
                lambda b: b["controller"].update(reference_velocity_scale=.5),
                lambda b: b["reward"].update(upper_scale=0.),
                lambda b: b["reward"].update(all_scale=float("nan")),
                lambda b: b["reward"].update(optimized_joint_target=[0.]*25),
                lambda b: b["starts"][0]["admission"].update(capture_admitted=False),
                lambda b: b["starts"][0].update(role="efficient_candidate_not_ppo_start_or_imitation"),
                lambda b: b["starts"][0]["contacts"].update(LEFT_HAND="right_hand"),
                lambda b: b["starts"][2].update(qpos=b["starts"][0]["qpos"])):
            bad = copy.deepcopy(e.bank)
            change(bad)
            with self.assertRaises(ValueError):
                validate_pose_bank(bad, **self.validation_args(e))
        with self.assertRaises(ValueError):
            validate_pose_bank(e.bank, **(self.validation_args(e) | dict(fixture=None)))
        e.bank["starts"][1]["qpos"] = e.bank["starts"][0]["qpos"]
        with self.assertRaisesRegex(ValueError, "fixed_contacts_pose_split"):
            e.validate_preparation()

    def test_measured_controller_options_are_opt_in_and_validated(self):
        e, _ = self.fixture()
        controller, _ = _rest_specs(e.bank)
        self.assertEqual(controller, dict(reference_velocity_scale=0, action_scale=.25))
        for options in (dict(feedforward_mode="fixed"), dict(feedforward_mode="measured"),
                dict(feedforward_mode="measured", allocation_period_intervals=50, nominal_feet_fraction=.8)):
            bank = copy.deepcopy(e.bank)
            bank["controller"].update(options)
            self.assertEqual(_rest_specs(bank)[0], bank["controller"])
            validate_pose_bank(bank, **self.validation_args(e))
        for options in (dict(feedforward_mode="adaptive"), dict(allocation_period_intervals=0),
                dict(allocation_period_intervals=True), dict(allocation_period_intervals=50.),
                dict(nominal_feet_fraction=0.), dict(nominal_feet_fraction=1.),
                dict(nominal_feet_fraction=float("nan")), dict(nominal_feet_fraction=True)):
            bank = copy.deepcopy(e.bank)
            bank["controller"].update(options)
            with self.assertRaises(ValueError):
                _rest_specs(bank)

    def test_measured_points_gravity_capacities_and_four_contact_order(self):
        e, state, measurement = self.measured_fixture()
        records = []
        with self.fake_allocator(records):
            after = jax.jit(e._refresh_feedforward)(state)
            jax.block_until_ready(after)
            jax.effects_barrier()
        self.assertEqual(len(records), 2)
        for world, args in enumerate(records):
            root, bias, nominal, rotations, friction, caps, motor_rows, motor_bias, limits, active, enabled = args
            np.testing.assert_array_equal(active, [True]*4)
            self.assertTrue(enabled)
            np.testing.assert_allclose(nominal.reshape(4, 3)[:, 2], [40., 40., 10., 10.])
            np.testing.assert_allclose(friction, [.7, .5])
            np.testing.assert_allclose(caps, 850.*np.array([1., .8])*.9, rtol=1e-6)
            np.testing.assert_array_equal(limits, e.gear)
            points = jp.concatenate((measurement.foot_points[world, jp.arange(2), e.source_holds[2:]],
                                     state.data.site_xpos[world, :2]))
            bodies = jp.array([2, 3, 0, 1])
            from boulder_v1.gpu_support import point_jacobians
            jac = point_jacobians(e.dof_ancestors[None, bodies], state.data.cdof[world:world+1],
                points[None], state.data.subtree_com[world:world+1, e.body_root_ids[bodies]])
            rows = jp.transpose(jac, (0, 3, 1, 2)).reshape(31, 12)
            np.testing.assert_allclose(np.concatenate((root, motor_rows)), rows, rtol=1e-6)
            body_jac = point_jacobians(e.dof_ancestors[None], state.data.cdof[world:world+1],
                state.data.xipos[world:world+1], state.data.subtree_com[world:world+1, e.body_root_ids])
            expected_bias = -jp.einsum("nbid,b,i->nd", body_jac, e.body_mass, jp.asarray(e.native.opt.gravity))[0]
            np.testing.assert_allclose(np.r_[bias, motor_bias], expected_bias, rtol=1e-6)
        np.testing.assert_allclose(after.stance.metrics["controller_cached_feedforward_Nm"], .6)
        np.testing.assert_array_equal(after.stance.metrics["controller_allocation_calls"], 1)
        np.testing.assert_array_equal(after.stance.metrics["controller_allocation_iterations"], 3)

    def test_measured_cadence_and_terminal_worlds_never_enter_allocator(self):
        e, state, _ = self.measured_fixture()
        records = []
        refresh = jax.jit(e._refresh_feedforward)
        with self.fake_allocator(records):
            state = refresh(state._replace(done=jp.array([True, False])))
            jax.block_until_ready(state)
            jax.effects_barrier()
            self.assertEqual(len(records), 1)
            np.testing.assert_array_equal(state.stance.metrics["controller_allocation_calls"], [0, 1])
            np.testing.assert_array_equal(state.stance.metrics["controller_allocation_iterations"], [0, 3])
            previous = state
            state = refresh(state._replace(ticks=jp.full(2, 49)))
            self.same_tree(previous.stance, state.stance)
            state = refresh(state._replace(ticks=jp.full(2, 50)))
            jax.block_until_ready(state)
            jax.effects_barrier()
            self.assertEqual(len(records), 2)
            np.testing.assert_array_equal(state.stance.metrics["controller_allocation_calls"], [0, 2])
            frozen = state._replace(done=jp.ones(2, bool), ticks=jp.full(2, 100))
            self.same_tree(frozen, refresh(frozen))
            jax.effects_barrier()
            self.assertEqual(len(records), 2)

    def test_measured_mixed_step_freezes_cache_and_all_frozen_step_does_not_solve(self):
        e, state, _ = self.measured_fixture()
        records = []
        with self.fake_allocator(records):
            step = jax.jit(e._step)
            after = step(state._replace(done=jp.array([True, False])), jp.zeros((2, 26)))
            jax.block_until_ready(after)
            jax.effects_barrier()
            self.assertEqual(len(records), 1)
            for name, value in state.stance.metrics.items():
                np.testing.assert_array_equal(after.stance.metrics[name][0], value[0])
            np.testing.assert_array_equal(after.stance.metrics["controller_allocation_calls"], [0, 1])
            frozen = after._replace(done=jp.ones(2, bool))
            final = step(frozen, jp.zeros((2, 26)))
            jax.block_until_ready(final)
            jax.effects_barrier()
            self.assertEqual(len(records), 1)
            self.same_tree(frozen.stance, final.stance)
            self.same_tree(frozen.data, final.data)
            np.testing.assert_array_equal(final.elapsed, 0.)

    def test_measured_preparation_blend_then_refresh_and_task_reset(self):
        e, state, _ = self.measured_fixture()
        records = []
        e._preparing = True
        with self.fake_allocator(records):
            before = e._refresh_feedforward(state._replace(ticks=jp.full(2, 99)))
            jax.block_until_ready(before)
            jax.effects_barrier()
            self.assertEqual(records, [])
            blend = .99**2*(3.-2.*.99)
            np.testing.assert_allclose(e._feedforward(before), .2*(1.-blend)+.3*blend, rtol=1e-6)
            prepared = e._refresh_feedforward(before._replace(ticks=jp.full(2, 100)))
            np.testing.assert_allclose(e._feedforward(prepared), .6)
            np.testing.assert_array_equal(prepared.stance.metrics["controller_allocation_last_tick"], 100)
            e._preparing = False
            reset = jax.jit(e._reset_done)(prepared._replace(done=jp.array([True, False])))
            np.testing.assert_allclose(reset.stance.metrics["controller_cached_feedforward_Nm"][0], .3)
            np.testing.assert_allclose(reset.stance.metrics["controller_cached_feedforward_Nm"][1], .6)
            np.testing.assert_array_equal(reset.stance.metrics["controller_allocation_last_tick"], [-50, 100])
            refreshed = e._refresh_feedforward(reset)
            np.testing.assert_array_equal(refreshed.stance.metrics["controller_allocation_calls"], [1, 1])
            np.testing.assert_allclose(refreshed.stance.metrics["controller_cached_feedforward_Nm"], .6)

    def test_unavailable_points_or_grips_disable_solver_and_fail_controller(self):
        e, state, measurement = self.measured_fixture()
        records = []
        bad = measurement._replace(foot_point_count=jp.zeros_like(measurement.foot_point_count))
        e.measure = lambda *args: bad
        with self.fake_allocator(records):
            after = e._refresh_feedforward(state)
            jax.block_until_ready(after)
            jax.effects_barrier()
            self.assertEqual(records, [])
            np.testing.assert_array_equal(after.stance.metrics["controller_allocation_geometry_failures"], 1)
            np.testing.assert_array_equal(after.stance.metrics["controller_allocation_calls"], 0)
            self.assertFalse(np.any(e.motor_control(after, after.data, bad,
                after.reference, after.rate, None, after.admitted)[2]))
        for bad in (measurement._replace(hand_active=jp.zeros_like(measurement.hand_active)),
                    measurement._replace(hand_rows=jp.zeros_like(measurement.hand_rows)),
                    measurement._replace(foot_force=jp.zeros_like(measurement.foot_force)),
                    measurement._replace(foot_points=jp.full_like(measurement.foot_points, jp.nan))):
            self.assertFalse(np.any(e._allocation_geometry_valid(state, bad)))

    def test_allocator_rejection_reaches_base_failure12_and_decomposition_uses_cache(self):
        e, state, measurement = self.measured_fixture()
        records = []
        with self.fake_allocator(records, valid=False):
            failed = jax.jit(e._native)(state, jp.zeros((2, 26)))
            np.testing.assert_array_equal(failed.failure, 12)
            np.testing.assert_array_equal(failed.stance.metrics["controller_allocation_failures"], 1)
            np.testing.assert_allclose(failed.stance.metrics["controller_cached_feedforward_Nm"], .3)
            self.assertTrue(np.all(failed.done))
        with self.fake_allocator([], torque=.6):
            after = jax.jit(e._native)(state, jp.zeros((2, 26)))
            self.assertFalse(np.any(after.done))
            np.testing.assert_allclose(after.stance.metrics["motor_fixed_feedforward_Nm"], .6)
            np.testing.assert_allclose(after.stance.metrics["motor_requested_torque_Nm"], .6)
            np.testing.assert_allclose(after.stance.metrics["motor_applied_torque_Nm"], .6, rtol=1e-6)
            observed = after._replace(obs=jp.zeros((2, 459)))
            e.observation_size = 459
            with patch.object(GpuClimbingEnv, "_observe", lambda env, s, d, m: s._replace(obs=jp.zeros((2, 404)))):
                observed = GpuStanceEnv._observe(e, observed, observed.data, measurement)
            np.testing.assert_allclose(observed.obs[:, 429:454]*e.gear, .6)

    def test_invalid_allocator_torques_are_not_adopted_or_injected(self):
        for torque in (3., float("nan")):
            e, state, _ = self.measured_fixture()
            with self.fake_allocator([], torque=torque):
                failed = jax.jit(e._native)(state, jp.zeros((2, 26)))
                np.testing.assert_array_equal(failed.failure, 12)
                np.testing.assert_allclose(failed.stance.metrics["controller_cached_feedforward_Nm"], .3)
                np.testing.assert_allclose(failed.data.qfrc_actuator[:, 6:], .3, rtol=1e-6)
                np.testing.assert_array_equal(failed.data.qfrc_actuator[:, :6], 0.)
                np.testing.assert_array_equal(failed.data.qfrc_applied, 0.)
                np.testing.assert_array_equal(failed.data.xfrc_applied, 0.)

    def test_controller_rate_scale_and_all_25_action_channels(self):
        e, state = self.fixture()
        action = jp.ones((2, 25))
        scaled = e._reference_action(action)
        np.testing.assert_array_equal(scaled, .25)
        _, rate, bad = motor_reference(state.reference, jp.ones((2, 25))*.125,
            scaled, e.ranges, e.dt)
        np.testing.assert_allclose(rate, .125)
        self.assertFalse(np.any(bad))
        ref = state.data.qpos[:, 7:]
        a = e.motor_control(state, state.data, None, ref, rate, None, state.admitted)[0]
        e.controller_spec["reference_velocity_scale"] = 1
        b = e.motor_control(state, state.data, None, ref, rate, None, state.admitted)[0]
        np.testing.assert_allclose((b-a)*e.gear, e.kd*rate, atol=2e-7)
        self.assertTrue(np.all(np.asarray(e._reference_action(action)) > 0.))

    def test_dense_normalized_effort_before_ready_and_floor(self):
        e, state = self.fixture()
        zero = self.advance(e, state)
        effort = self.advance(e, state, torque_fraction=.5)
        expected = e.dt*(4.*(10*.25)/2.+(25*.25)/5.)
        np.testing.assert_allclose(zero.reward-effort.reward, expected, rtol=2e-6)
        np.testing.assert_allclose(effort.stance.metrics["reward_effort"], -expected, rtol=2e-6)
        for name in ("upper_scale", "all_scale"):
            e.reward_spec[name] = 1e-20
        floored = self.advance(e, state, torque_fraction=.5)
        np.testing.assert_allclose(floored.stance.metrics["reward_effort"],
            -e.dt*(4.*10*.25+25*.25)/EFFORT_SCALE_FLOOR, rtol=2e-6)
        self.assertTrue(np.all(np.isfinite(floored.reward)))
        invalid = self.measurements(e, state.source)
        invalid = invalid._replace(foot_force=jp.zeros_like(invalid.foot_force))
        failed = self.advance(e, state, torque_fraction=.5, applied=invalid)
        np.testing.assert_array_equal(failed.stance.metrics["reward_effort"], 0.)
        self.assertTrue(np.all(failed.failure == 13))
        nonfinite = self.advance(e, state, torque_fraction=jp.nan)
        self.assertTrue(np.all(np.isfinite(nonfinite.reward)))
        self.assertFalse(np.any(nonfinite.stance.metrics["torque_measurement_valid"]))
        np.testing.assert_array_equal(nonfinite.stance.metrics["scored_upper_effort_integral_s"], 0.)
        components = sum(nonfinite.stance.metrics["reward_"+name] for name in REST_REWARD_COMPONENTS)
        np.testing.assert_allclose(components, nonfinite.stance.metrics["episode_return"], rtol=1e-6)

    def test_goal_potential_uses_actual_pelvis_and_requires_contacts(self):
        e, state = self.fixture()
        state = state._replace(data=state.data.replace(xpos=state.data.xpos.at[:, 0, 2].set(.5)))
        data = state.data.replace(xpos=state.data.xpos.at[:, 0, 2].set(.6))
        after = self.advance(e, state, data=data)
        np.testing.assert_allclose(after.stance.metrics["reward_goal_progress"], 4., rtol=1e-6)
        bad = self.measurements(e, state.source)._replace(bad_contact=jp.ones(2, bool))
        failed = self.advance(e, state, data=data, end=bad)
        np.testing.assert_array_equal(failed.stance.metrics["reward_goal_progress"], 0.)

    def test_horizon_goal_and_readiness_and_exact_terminal_freeze(self):
        e, state = self.fixture()
        state = state._replace(ticks=jp.full(2, 1000), ready_ticks=jp.full(2, 300), ready_previous=jp.ones(2, bool))
        e._native = lambda current, action: self.advance(e, current)
        step = jax.jit(e._step)
        early = step(state, jp.zeros((2, 26)))
        self.assertFalse(np.any(early.done))
        final = step(state._replace(ticks=jp.full(2, 4997)), jp.zeros((2, 26)))
        self.assertTrue(np.all(final.success))
        np.testing.assert_allclose(final.elapsed, .006)
        again = step(final, jp.zeros((2, 26)))
        self.same_tree(final.stance, again.stance)
        self.same_tree(final.data, again.data)
        np.testing.assert_array_equal(again.reward, 0.)
        np.testing.assert_array_equal(again.elapsed, 0.)
        outside = state._replace(ticks=jp.full(2, 4999),
            data=state.data.replace(xpos=state.data.xpos.at[:, 0, 2].set(.83)))
        self.assertTrue(np.all(self.advance(e, outside).failure == 14))
        unready = state._replace(ticks=jp.full(2, 4999), ready_ticks=jp.zeros(2, jp.int32))
        self.assertTrue(np.all(self.advance(e, unready).failure == 14))

    def test_absolute_metrics_components_and_efficiency_reject_unstable_or_short(self):
        e, state = self.fixture()
        after = self.advance(e, state, torque_fraction=.5)
        row = e.metric_summary(after)[0]
        np.testing.assert_allclose(row["motor_torque_RMS_Nm"], .5*np.asarray(e.gear))
        np.testing.assert_allclose(row["motor_absolute_torque_integral_Nm_s"], .5*np.asarray(e.gear)*e.dt)
        self.assertAlmostEqual(row["leg_motor_normalized_torque_squared_time_mean"], 3.)
        self.assertAlmostEqual(row["waist_motor_normalized_torque_squared_time_mean"], .75)
        self.assertAlmostEqual(sum(row["reward_"+k] for k in REST_REWARD_COMPONENTS), row["episode_return"], places=6)
        self.assertEqual(np.shape(row["initial_hip_angles_rad"]), (2, 3))
        self.assertEqual(np.shape(row["final_foot_rotation"]), (2, 3, 3))
        self.assertIsNone(row["efficient_upper_time_mean"])
        metrics = dict(after.stance.metrics, intervals=jp.full(2, 5000), duration_s=jp.full(2, 10.),
            valid_contact_s=jp.full(2, 10.), stable_s=jp.full(2, 9.))
        full = after._replace(ticks=jp.full(2, 5000), success=jp.ones(2, bool),
            done=jp.ones(2, bool), stance=after.stance._replace(metrics=metrics))
        self.assertTrue(all(e.summarize(full)["physical_valid"]))
        metrics["stable_s"] = jp.full(2, 8.9)
        self.assertEqual(e.summarize(full._replace(stance=full.stance._replace(metrics=metrics)))["efficient_upper_time_mean"], [None, None])

    def test_baseline_ablation_is_exact_legacy_reward(self):
        e, state = self.fixture()
        e.bank["reward"]["id"] = "baseline"
        _, e.reward_spec = _rest_specs(e.bank)
        for ready in (False, True):
            s = state._replace(ready_previous=jp.full(2, ready), ready_ticks=jp.full(2, 300 if ready else 0))
            resting = self.advance(e, s, torque_fraction=.5)
            e.resting = False
            legacy = self.advance(e, s, torque_fraction=.5)
            e.resting = True
            np.testing.assert_array_equal(resting.reward, legacy.reward)

    def test_goal_observation_has_no_joint_target_labels(self):
        e, state = self.fixture()
        e.observation_size = 459
        with patch.object(GpuClimbingEnv, "_observe", lambda env, s, d, m: s._replace(obs=jp.zeros((2, 404)))):
            observed = GpuStanceEnv._observe(e, state, state.data, None)
        self.assertEqual(observed.obs.shape, (2, 459))
        np.testing.assert_allclose(observed.obs[:, -3:], [[.8, 0., 4.]]*2)

    def test_preparation_metrics_are_separate_and_task_clocks_fresh(self):
        e, _ = self.fixture()
        e._preparing = True
        e._native = lambda current, action: self.advance(e, current, torque_fraction=.5)
        with patch("boulder_v1.gpu_stance_env.PREPARATION_INTERVALS", 5):
            e._prepare_starts()
        self.assertEqual(len(e.prep_report), 3)
        for row in e.prep_report:
            self.assertEqual(row["native_intervals"], 5)
            self.assertEqual(row["metrics"]["intervals"], 5)
            self.assertAlmostEqual(row["metrics"]["all_motor_normalized_torque_squared_time_mean"], 6.25, places=5)
            self.assertEqual(row["metrics"]["episode_return"], 0.)
        fresh = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(9), 2),
            jp.zeros(2, jp.int32), prepared=True)
        np.testing.assert_array_equal(fresh.stance.metrics["intervals"], 0)
        np.testing.assert_array_equal(fresh.ready_ticks, 0)
        np.testing.assert_array_equal(fresh.rate, 0.)

    def test_mixed_batch_freezes_every_resting_metric(self):
        e, state = self.fixture()
        e._native = lambda current, action: self.advance(e, current, torque_fraction=.5)
        after = jax.jit(e._step)(state._replace(done=jp.array([True, False])), jp.zeros((2, 26)))
        for name, before in state.stance.metrics.items():
            np.testing.assert_array_equal(after.stance.metrics[name][0], before[0])
        self.assertEqual(int(after.stance.metrics["intervals"][1]), 10)
        self.assertEqual(float(after.elapsed[0]), 0.)

    def fake_model(self):
        scene, physical = resting_scene("symmetric"), ClimberProfile("baseline")
        entities = {}
        def entity(kind, name):
            group = entities.setdefault(kind, {})
            if name not in group:
                group[name] = S(id=len(group))
            return group[name]
        for limb in ("left_hand", "right_hand", "left_foot", "right_foot"):
            entity("geom", limb+"_geom")
        for hold in REST_HOLD_ORDER:
            entity("geom", "geom_"+hold)
        m = S(nq=32, nv=31, nu=25, neq=4, ngeom=8, nbody=2,
            opt=S(timestep=.002, cone=mujoco.mjtCone.mjCONE_PYRAMIDAL, ccd_tolerance=1e-6,
                disableflags=0, integrator=0, solver=2, iterations=100, tolerance=1e-10,
                gravity=np.array([0., 0., -10.])),
            body_mass=np.array([0., 10.]), body_subtreemass=np.array([10., 10.]),
            actuator_dyntype=np.zeros(25, int), eq_type=np.zeros(4, int), geom_condim=np.full(8, 3),
            pair_dim=np.full(1, 3), geom_bodyid=np.array([1]*4+[0]*4), body_rootid=np.array([0, 1]),
            dof_bodyid=np.ones(31, int), body_parentid=np.array([0, 0]), geom_size=np.ones((8, 3))*.02,
            geom_type=np.full(8, 6), jnt_bodyid=np.ones(26, int), geom_rgba=np.ones((8, 4)),
            actuator_trnid=np.column_stack((np.arange(1, 26), np.zeros(25, int))),
            jnt_qposadr=np.r_[0, np.arange(7, 32)], jnt_range=np.tile([-1., 1.], (26, 1)),
            actuator_gear=np.column_stack((np.full(25, 100.), np.zeros((25, 5)))),
            geom=lambda name: entity("geom", name), site=lambda name: entity("site", name),
            equality=lambda name: entity("equality", name), joint=lambda j: S(name=MOTOR_NAMES[j-1]))
        q = np.zeros(32); q[3] = 1.; q[2] = .8
        data = S(qpos=q, qvel=np.zeros(31), eq_active=np.array([1, 0, 0, 1], bool))
        xml = "synthetic-only"
        identity = dict(xml=xml, model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), profile=physical.to_dict())
        return m, data, scene, physical, identity

    def test_shared_model_dispatch_source_override_and_exact_legacy_calls(self):
        m, data, scene, physical, identity = self.fake_model()
        seed = data.qpos.copy()
        bundle = (m, data, scene, physical, seed, dict(mjcf_xml=identity["xml"]))
        module = ModuleType("boulder_v1.natural_stance")
        module.make_fixture = lambda fixture, profile=None: bundle
        captured = []
        def capture(model, live, world, person, q, contacts):
            captured.append(np.array(q))
            live.qpos = np.asarray(q).copy()
            return None, None
        with patch.dict(sys.modules, {module.__name__: module}), \
                patch.object(gpu_model, "case_fixture", return_value=bundle) as legacy, \
                patch.object(gpu_model, "initialize_static_reference", side_effect=capture), \
                patch.object(mujoco, "mj_forward"):
            for fixture in (None, "high_reach"):
                gpu_model.climbing_model(fixture=fixture)
                legacy.assert_called_with("train_baseline")
            self.assertEqual(legacy.call_count, 2)
            for fixture in gpu_model.REST_FIXTURES:
                source = seed.copy(); source[2] = .7
                result = gpu_model.climbing_model(fixture=fixture, source_qpos=source)
                self.assertEqual(result[-1]["fixture"], fixture)
                np.testing.assert_array_equal(captured[-1], source)
            self.assertEqual(legacy.call_count, 2)
            for bad in ([0.]*31, [float("nan")]*32, ["0"]*32, [True]*32):
                with self.assertRaises(ValueError):
                    gpu_model.climbing_model(fixture="symmetric", source_qpos=bad)
            for fixture in ("resting_symmetric", "symmetric_slope20", "", True):
                with self.assertRaises(ValueError):
                    gpu_model.climbing_model(fixture=fixture)
            with self.assertRaises(ValueError):
                gpu_model.climbing_model(source_qpos=seed)

    def test_every_selected_start_is_captured_and_its_declared_preload_checked(self):
        e, _ = self.fixture()
        model, live, scene, physical, identity = self.fake_model()
        e.identity = identity
        e._bank_input = copy.deepcopy(e.bank)
        e._bank_input.update(model_xml_sha256=identity["model_xml_sha256"], physical_parameters=physical.to_dict())
        hands = {l: S(measurement_valid=True, active=True, valid=True, region_id=h, load=10., capacity=850.)
                 for l, h in scene.start_configuration.items() if l.is_hand}
        feet = {l: S(measurement_valid=True, supporting=True, slipping=False, support_regions=(h,),
                     normal_force=20., tangential_speed=0., contacts=())
                for l, h in scene.start_configuration.items() if l.is_foot}
        captured, commands = [], []
        def scratch(m):
            return S(ctrl=np.zeros(25), qacc=np.zeros(31), warning=(), contact=(),
                qfrc_applied=np.zeros(31), xfrc_applied=np.zeros((2, 6)), qfrc_actuator=np.zeros(31),
                site_xpos=np.arange(12, dtype=float).reshape(4, 3), geom_xmat=np.tile(np.eye(3).reshape(9), (4, 1)))
        def capture(m, d, s, p, q, contacts):
            captured.append(list(q))
            return S(qpos=tuple(q)), S(contact_snapshot=lambda: S(hands=hands, feet=feet))
        def forward(m, d):
            d.qfrc_actuator[6:] = d.ctrl*m.actuator_gear[:, 0]
            commands.append(d.qfrc_actuator[6:].copy())
        with patch.object(mujoco, "MjData", side_effect=scratch), patch.object(mujoco, "mj_forward", side_effect=forward), \
                patch("boulder_v1.static_state.initialize_static_reference", side_effect=capture), \
                patch("boulder_v1.static_control.assess_static_startup", side_effect=AssertionError("No recomputed optimizer/prior")):
            startup = e._source_startup(model, live, scene, physical)
            self.assertEqual(captured, [s["qpos"] for s in e._bank_input["starts"][:2]])
            self.assertEqual(len(e.source_admission), 2)
            for command, start in zip(commands, e._bank_input["starts"]):
                np.testing.assert_allclose(command, start["preload"])
            np.testing.assert_allclose(list(startup["feedforward_Nm"].values()), e._bank_input["starts"][0]["preload"])
            e.posture2 = True
            e.effectors = e.effector_geoms = jp.arange(4)
            e._source_startup(model, live, scene, physical)
            self.assertEqual(len(e._posture_frames["hands"]), 2)
            np.testing.assert_array_equal(e._posture_frames["hands"][0], np.arange(6).reshape(2, 3))
            np.testing.assert_array_equal(e._posture_frames["feet"][0], np.arange(6, 12).reshape(2, 3))
            np.testing.assert_array_equal(e._posture_frames["rotations"][0], np.tile(np.eye(3), (2, 1, 1)))
            next(iter(feet.values())).supporting = False
            with self.assertRaisesRegex(ValueError, "declared preload rejects"):
                e._source_startup(model, live, scene, physical)

    def test_base_four_hold_targets_and_constructor_rest_binding(self):
        m, data, scene, physical, identity = self.fake_model()
        e, _ = self.fixture()
        bank = copy.deepcopy(e.bank)
        bank.update(model_xml_sha256=identity["model_xml_sha256"], physical_parameters=physical.to_dict())
        single = RestData(jp.asarray(data.qpos), jp.zeros(31), jp.asarray(data.eq_active), jp.zeros(25),
            jp.zeros(31), jp.array([[0., 0., 0.], [0., 0., .8]]), jp.tile(jp.eye(3), (2, 1, 1)),
            jp.tile(jp.eye(3), (8, 1, 1)), jp.zeros((8, 3)))
        types = ModuleType("mujoco.mjx.warp.types")
        types.GraphMode = S(WARP=0, WARP_STAGED=1)
        def startup(env, model, live, world, person):
            env.bank, env.starts = validate_pose_bank(env._bank_input,
                model_xml_sha256=env.identity["model_xml_sha256"], ranges=model.jnt_range[1:],
                hold_ids=list(env.holds), affordances=env.affordances, gear=env.gear,
                physical_parameters=person.to_dict(), fixture=env.fixture, split=env.split)
            env.source_admission = []
            if env.posture2:
                env._posture_frames = dict(hands=np.zeros((len(env.starts), 2, 3)),
                    feet=np.zeros((len(env.starts), 2, 3)), rotations=np.tile(np.eye(3), (len(env.starts), 2, 1, 1)))
            return dict(admissible=True, feedforward_Nm=dict(zip(MOTOR_NAMES, env.starts[0]["preload"])),
                allocation=dict(torques_Nm=dict(zip(MOTOR_NAMES, env.starts[0]["stance_feedforward"]))), native_forward_solves=0)
        def prepared(env):
            env._prepared = dict(qpos=env._bank_qpos, qvel=jp.zeros((len(env.starts), 31)),
                eq_active=env._bank_equalities, stamina=jp.ones((len(env.starts), 2)))
            env.prep_report = [dict(id=s["id"], prep_valid=True) for s in env.starts]
            env.prep_valid = np.ones(len(env.starts), bool)
        with patch.dict(sys.modules, {types.__name__: types}), patch("jax.default_backend", return_value="gpu"), \
                patch("boulder_v1.gpu_env.climbing_model", return_value=(m, data, scene, physical, identity)) as factory, \
                patch.object(mujoco.MjModel, "from_xml_string", return_value=m), \
                patch.object(mjx, "put_model", return_value=object()), patch.object(mjx, "make_data", return_value=single), \
                patch.object(GpuStanceEnv, "_source_startup", startup), patch.object(GpuStanceEnv, "_prepare_starts", prepared):
            env = GpuStanceEnv(nworld=2, bank=bank, fixture="symmetric", split="heldout")
            factory.assert_called_once_with("baseline", fixture="symmetric", source_qpos=bank["starts"][2]["qpos"])
            np.testing.assert_array_equal(env.source_holds, [0, 2, 1, 3])
            np.testing.assert_array_equal(env.target_holds, env.source_holds)
            self.assertEqual(env.observation_size, 459)
            self.assertEqual(env.contracts["abi"], REST_ABI)
            self.assertEqual(env.contracts["observation_version"], REST_OBSERVATION_VERSION)
            self.assertEqual(env.horizon_s, 10.)
            self.assertEqual(env.active_actions, 26)
            self.assertEqual(env.observation_layout["resting_goal_context"], [456, 459])
            bank["controller"]["feedforward_mode"] = "measured"
            measured = GpuStanceEnv(nworld=2, bank=bank, fixture="symmetric", split="heldout")
            self.assertEqual(measured.contracts["abi"], MEASURED_REST_ABI)
            self.assertEqual(measured.contracts["observation_version"], MEASURED_REST_OBSERVATION_VERSION)
            self.assertEqual(measured.contracts["measured_controller"]["id"], MEASURED_CONTROLLER_VERSION)
            self.assertEqual(measured.contracts["measured_controller"]["allocation_period_intervals"], 50)
            self.assertEqual(measured.observation_size, 459)
            self.assertNotIn("stance_fixed_feedforward", measured.observation_layout)
            self.assertEqual(measured.observation_layout["stance_cached_feedforward"], [429, 454])
            bank["controller"].update(action_mode="posture2", posture_height_range_m=.06)
            posture = GpuStanceEnv(nworld=2, bank=bank, fixture="symmetric", split="heldout")
            self.assertEqual(posture.active_actions, 2)
            self.assertEqual(posture.contracts["abi"], POSTURE2_ABI)
            self.assertEqual(posture.contracts["observation_version"], POSTURE2_OBSERVATION_VERSION)
            self.assertEqual(posture.contracts["posture_mapper"]["id"], POSTURE2_VERSION)
            self.assertEqual(posture.contracts["posture_mapper"]["parameters"]["posture_height_range_m"], .06)
            self.assertEqual(posture.observation_size, 459)
            with self.assertRaisesRegex(ValueError, "real transfer targets"):
                GpuClimbingEnv(nworld=2, fixture="symmetric", task="transfer")


if __name__ == "__main__":
    unittest.main()
