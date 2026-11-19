"""Fenced CPU JAX and fake owners only, including constructor/source boundaries.

JAX_PLATFORMS=cpu PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    .venv/bin/python -m unittest tests.test_gpu_contact_task_env
"""
import copy
from collections import namedtuple
import hashlib
import json
import os
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Contact task tests require explicit JAX_PLATFORMS=cpu")

import jax
from jax._src import xla_bridge
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from boulder_v1.contact_task import LIMBS, OPERATIONS, task_arrays, task_satisfied
from boulder_v1.contact_task_layout import HOLD_ORDER, TARGETS, layout_candidate, _foundation, _scene
from boulder_v1.contact_task_posture import ContactTaskReference
from boulder_v1.contact_task_brake import action_contract, controller_contract
from boulder_v1.contact_task_edge import probe_spec
from boulder_v1.gpu_contact_task_env import (ABI, OBSERVATION_VERSION, ALLOCATION_PERIOD,
    PREPARATION_INTERVALS, ContactTaskState, ContactTaskMeasurements, GpuContactTaskEnv)
from boulder_v1.gpu_env import GpuClimbingEnv, Measurements, State, motor_reference
from boulder_v1.schema import ClimberProfile
from boulder_v1.weight_shift_curriculum import geometry_id
from boulder_v1.weight_shift_posture import _frames, _root_rotation, _shoulders
from tests import test_rest_gpu_env as rest_math

MOTOR_NAMES = rest_math.MOTOR_NAMES


class ContactData(namedtuple("ContactDataTuple", (*rest_math.MeasuredData._fields, "xanchor"))):
    replace = rest_math.MeasuredData.replace
    where = rest_math.MeasuredData.where


class ContactTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
        plugins.start()
        cls.addClassCleanup(plugins.stop)
        if jax.default_backend() != "cpu":
            raise RuntimeError("No GPU backend allowed")
        source, _ = _foundation()  # Pure pinned JSON/XML string validation only.
        cls.document = layout_candidate(source["fixture_metadata"]["scene"])["scene"]

    def setUp(self):
        for module in (mujoco, mujoco._functions):
            for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_forwardSkip",
                    "mj_inverse", "mj_inverseSkip", "mj_kinematics"):
                self.enterContext(patch.object(module, name, side_effect=AssertionError("No Native physics/FK")))
        for name in ("step", "forward", "put_model", "make_data"):
            self.enterContext(patch.object(mjx, name, side_effect=AssertionError("No MJX execution")))
        self.enterContext(patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model compilation")))
        self.enterContext(patch.object(mujoco, "MjData", side_effect=AssertionError("No real Native owner")))
        self.enterContext(patch("boulder_v1.gpu_env.climbing_model", side_effect=AssertionError("No source construction")))
        self.enterContext(patch("boulder_v1.gpu_contact_task_env.initialize_static_reference",
            side_effect=AssertionError("No source solve")))
        for owner in ("gpu_support", "gpu_contact_task_env", "gpu_stance_env", "gpu_weight_shift_env"):
            self.enterContext(patch("boulder_v1."+owner+".allocate", side_effect=AssertionError("No real allocator")))

    def task(self, op="transfer", moving=0):
        limb = None if op == "rest" else LIMBS[moving]
        source = dict(self.document["start_configuration"])
        desired = dict(source)
        if op == "transfer":
            desired[limb] = TARGETS[limb]
        if op == "release":
            del desired[limb]
        return dict(schema="contact_task_v1", id=op+("_"+limb if limb else ""), operation=op,
            moving_limb=limb, target_hold=TARGETS[limb] if limb else None, source_contacts=source,
            required_during=[l for l in LIMBS if op not in ("release", "transfer") or l != limb],
            desired_after=desired, desired_force_ratio=.5 if op == "unload" else 0. if op == "release" else 1.,
            stable_window_s=.5, target_tolerance_m=.01, target_landing_required=op == "transfer")

    def fixture(self, op="transfer", moving=(0, 1), controller="task_space"):
        original, _, sample = rest_math.RestGpuTests().measured_fixture()
        e = object.__new__(GpuContactTaskEnv)
        e.__dict__.update(original.__dict__)
        del e.__dict__["_observe"]
        e._preparing, e._prepared, e.controller = False, dict(original._prepared), controller
        e.reward_scale = 1.
        e.action_size = e.active_actions = action_contract(controller)[1]
        e.train_only, e.split, e.seed = False, "all", 7
        e.reference_tau_s, e.action_scale = 1.5, .25
        e.holds = HOLD_ORDER
        e.source_holds = jp.array([0, 2, 1, 3])
        e.target_holds = jp.array([4, 5, 6, 7])
        e.scene = _scene(self.document)
        e.tasks = [self.task(op, int(i)) for i in moving]
        e.task_ids = ["a"*64, "b"*64]
        e.task_data = task_arrays(e.tasks, self.document, e.holds, xp=jp)
        e.target_rotations = jp.tile(jp.eye(3), (2, 1, 1))
        e.back_geom = 0
        e._reset_pool = jp.arange(3)
        e.observation_size = 636
        e.profile = jp.zeros(13)
        e.quality, e.hold_friction = jp.ones(8), jp.ones(8)*.8
        e.affordances = jp.asarray([[1, 0, 1, 0, 1, 1, 0, 0]]*2+[[0, 1, 0, 1, 0, 0, 1, 1]]*2, bool)
        e.foot_surface_rotations = jp.tile(jp.eye(3), (8, 1, 1))
        q, _, _, shoes, ranges, _ = rest_math.RestGpuTests().posture_geometry()
        hands, normals, feet, _ = _frames(q[:3], _root_rotation(q[3:7], np), q[7:], np)
        e._bank_qpos = jp.tile(jp.asarray(q, jp.float32), (3, 1)).at[1, 2].add(.01).at[2, 2].add(.02)
        e.ranges = jp.asarray(ranges, jp.float32)
        e.cold_frames = {k: jp.tile(jp.asarray(v, jp.float32), (3,)+(1,)*np.asarray(v).ndim)
            for k, v in dict(hand_points=hands, hand_normals=normals, foot_points=feet, foot_rotations=shoes).items()}
        for name in ("hand_points", "foot_points"):
            e.cold_frames[name] += (e._bank_qpos[:, :3]-e._bank_qpos[0, :3])[:, None]
        # Distinct prepared physical state, with the same cold reference.
        e._prepared["qpos"] = e._bank_qpos.at[:, 7:].add(.001)
        e._prepared["qvel"] = jp.zeros((3, 31)).at[:, 6].set(.002)
        e._prepared["stamina"] = jp.ones((3, 2))*.9
        e._prepared["ctrl"] = jp.tile(jp.arange(25, dtype=jp.float32)*.001+.012, (3, 1))
        e.native.actuator_trnid = np.column_stack((np.arange(25), np.zeros(25, int)))
        def joint(key):
            index = MOTOR_NAMES.index(key) if isinstance(key, str) else int(key)
            return S(id=index, name=MOTOR_NAMES[index])
        e.native.joint = joint
        e._reach_joints = jp.asarray([MOTOR_NAMES.index(side+"_"+name)
            for name in ("shoulder_pitch", "hip_pitch") for side in ("left", "right")])
        e.native.geom = lambda name: S(id=0)
        e.native.body_mass = np.asarray(e.body_mass)
        e.native.body_rootid = np.asarray(e.body_root_ids)
        e.native.body_subtreemass = np.array([e.mass])
        e.native.nq, e.native.nv, e.native.nu, e.native.neq = 32, 31, 25, 8
        e.native.opt.timestep = .002
        e.eq_lookup = jp.array([[0, -1, 1, -1, 2, 3, -1, -1], [4, -1, 5, -1, 6, 7, -1, -1]])
        e.eq_hands, e.eq_holds = jp.array([0]*4+[1]*4), jp.array([0, 2, 4, 5]*2)
        e._bank_equalities = jp.zeros((3, 8), bool).at[:, 0].set(True).at[:, 5].set(True)
        e._prepared["eq_active"] = e._bank_equalities
        e.hold_sites = jp.tile(jp.arange(4, 12), (4, 1))
        positions = jp.concatenate((jp.asarray(hands), jp.asarray(feet)))
        sites = jp.zeros((2, 12, 3)).at[:, :4].set(positions)
        sites = sites.at[:, 4+e.source_holds].set(positions)
        sites = sites.at[:, 4+e.target_holds].set(positions+jp.array([.03, 0., .02]))
        selected = jp.maximum(e.task_data["moving_codes"], 0)
        normals = jp.concatenate((jp.asarray(normals), jp.asarray(shoes)[:, :, 2]))
        e.task_data["target_positions"] = jp.where((e.task_data["moving_codes"] >= 0)[:, None],
            sites[jp.arange(2), 4+e.target_holds[selected]], 0.)
        e.task_data["target_normals"] = jp.where((e.task_data["moving_codes"] >= 0)[:, None], normals[selected], 0.)
        e.target_rotations = jp.where((selected >= 2)[:, None, None], jp.asarray(shoes)[jp.maximum(selected-2, 0)], jp.eye(3))
        physical = e._prepared["qpos"][:2]
        rotation = _root_rotation(physical[:, 3:7], jp)
        shoulders, _ = _shoulders(physical[:, :3], rotation, physical[:, 7:], jp)
        hips = physical[:, None, :3]+jp.einsum("nij,fj->nfi", rotation,
            jp.array([[-.1275, 0., -.049], [.1275, 0., -.049]]))
        anchors = jp.zeros((2, 25, 3)).at[:, e._reach_joints].set(jp.concatenate((shoulders, hips), axis=1))
        e._blank_data = ContactData(*e.initial_data, anchors).replace(site_xpos=sites,
            site_xmat=jp.tile(jp.eye(3), (2, 12, 1, 1)), eq_active=e._bank_equalities[:2],
            xmat=e.initial_data.xmat.at[:, e.root_body].set(_root_rotation(e._bank_qpos[:2, 3:7], jp)),
            geom_xpos=e.initial_data.geom_xpos.at[:, :, 1].set(-.6))
        e.initial_data = e._blank_data
        e.visible_actor = jp.ones(4, bool)
        e._initial_q = e._bank_qpos[0]
        e.identity = dict(xml="fake XML", model_xml_sha256=hashlib.sha256(b"fake XML").hexdigest(),
            profile=ClimberProfile("baseline").to_dict())
        e.contracts, e.observation_layout = {}, {"qpos": [0, 32]}
        e.starts = [dict(s, qpos=np.asarray(e._bank_qpos[i]).tolist()) for i, s in enumerate(e.starts)]
        force = jp.zeros((2, 2, 8)).at[:, 0, 1].set(20.).at[:, 1, 3].set(20.)
        counts = jp.zeros((2, 4, 8), jp.int32).at[:, 2, 1].set(1).at[:, 3, 3].set(1)
        points = jp.zeros((2, 2, 8, 3)).at[:, 0, 1].set(feet[0]).at[:, 1, 3].set(feet[1])
        sample = sample._replace(foot_force=force, foot_slip=jp.zeros_like(force), contacts=counts,
            foot_utilization=jp.zeros_like(force), foot_points=points,
            foot_point_count=jp.where(force > 0., 1., 0.),
            foot_patch=sample.foot_patch.at[:, :, 2].set(-1.).at[:, :, 7].set(1.),
            external_world=jp.tile(jp.array([[0., 0., 10.], [0., 0., 10.], [0., 0., 20.], [0., 0., 20.]]), (2, 1, 1)))
        sample = ContactTaskMeasurements(*sample, jp.sum(counts, axis=2), jp.ones((2, 2))*20.)
        e.measure = lambda *args: sample
        e.forward = lambda d: d
        e._gap = lambda d, holds: jp.ones((2, 4))*.001
        e._masked_physics = lambda d, frozen: d.replace(qfrc_actuator=d.qfrc_actuator.at[:, 6:].set(d.ctrl*e.gear))
        s = e._make_state(jp.array([0, 1]), jax.random.split(jax.random.PRNGKey(7), 2), jp.zeros(2, jp.int32), prepared=True)
        return e, s, sample

    def fake_allocator(self, records, valid=True):
        def record(*args):
            records.append(tuple(np.asarray(v) for v in args))
        def solve(*args):
            jax.debug.callback(record, *args, ordered=True)
            return (jp.ones(25, jp.float32)*.2, jp.asarray(valid), jp.zeros(12, jp.float32),
                jp.asarray(0., jp.float32), jp.asarray(1, jp.int32))
        return patch("boulder_v1.gpu_contact_task_env.allocate", side_effect=solve)

    def geometry_fixture(self, shape):
        e, s, sample = self.fixture("rest")
        del e.__dict__["_gap"]
        e.hold_geoms = jp.arange(4, 12)
        e.sizes = jp.full((12, 3), .02)
        e.geom_types = jp.full(12, 6).at[e.hold_geoms[e.source_holds[:2]]].set(shape)
        e.visible_actor = jp.arange(12) < 4
        rotation = jp.asarray(rest_math.RestGpuTests.rotation("z", .3))
        centers = jp.zeros((2, 12, 3)).at[:, :, 1].set(-.6)
        centers = centers.at[:, :4, 0].set(jp.arange(4)*.2)
        centers = centers.at[:, e.hold_geoms[e.source_holds]].set(centers[:, :4]+rotation[:, 0]*.041)
        data = s.data.replace(geom_xpos=centers, geom_xmat=jp.tile(rotation, (2, 12, 1, 1)))
        return e, s._replace(data=data), sample

    def detached(self, s, sample):
        selected = jp.arange(4)[None] == s.moving[:, None]
        hands, feet = selected[:, :2], selected[:, 2:]
        return sample._replace(hand_active=jp.where(hands, 0, sample.hand_active),
            hand_rows=jp.where(hands, 0, sample.hand_rows), hand_hold=jp.where(hands, -1, sample.hand_hold),
            hand_load=jp.where(hands, 0., sample.hand_load),
            foot_force=jp.where(feet[:, :, None], 0., sample.foot_force),
            sole_normal_load=jp.where(feet, 0., sample.sole_normal_load),
            assembled_contacts=jp.where(selected, 0, sample.assembled_contacts),
            contacts=jp.where(selected[:, :, None], 0, sample.contacts),
            external_world=jp.where(selected[:, :, None], 0., sample.external_world),
            foot_point_count=jp.where(feet[:, :, None], 0., sample.foot_point_count),
            foot_points=jp.where(feet[:, :, None, None], jp.nan, sample.foot_points))

    def advance(self, e, s, sample, end=None, failure=0, torque=.2, velocity=0.):
        data = s.data.replace(qfrc_actuator=s.data.qfrc_actuator.at[:, 6:].set(torque),
            qvel=jp.zeros_like(s.data.qvel).at[:, 6].set(velocity))
        current = s._replace(data=data, ticks=s.ticks+1, failure=jp.full(2, failure, jp.int32),
            done=jp.ones(2, bool), success=jp.ones(2, bool), work=s.work+.03)
        return e._native_transition(s, current, s.data, sample, data, sample if end is None else end)

    def run_intervals(self, e, s, sample, count):
        return jax.jit(lambda state: jax.lax.scan(lambda state, _: (self.advance(e, state, sample), None),
            state, None, length=count)[0])(s)

    def landed_foot_fixture(self, *, root_region=False):
        e, s, sample = self.fixture("transfer", moving=(2, 3))
        e._target_endpoint_feasible = lambda *args: jp.zeros(2, bool)
        if root_region:
            center = np.asarray(s.data.qpos[0, :3]).tolist()
            region = dict(center_m3=center, half_size_m3=[.05, .06, .012])
            e.tasks = [dict(t, root_region=region) for t in e.tasks]
            e.task_data["root_region_centers"] = jp.tile(jp.asarray(center), (2, 1))
            e.task_data["root_region_sizes"] = jp.tile(jp.array(region["half_size_m3"]), (2, 1))
            e.task_data["root_region_required"] = jp.ones(2, bool)
            s = e._make_state(s.start_index, s.key, s.episode, prepared=True)
        separated = self.advance(e, s, self.detached(s, sample))
        world, limb = jp.arange(2), s.moving
        target = s.goals[world, limb]
        position = s.data.site_xpos[world, e.hold_sites[limb, target]]
        separated = separated._replace(data=separated.data.replace(
            site_xpos=separated.data.site_xpos.at[world, e.effectors[limb]].set(position)))
        force = sample.foot_force.at[world, limb-2].set(0.).at[world, limb-2, target].set(20.)
        contacts = sample.contacts.at[world, limb].set(0).at[world, limb, target].set(1)
        landed = sample._replace(foot_force=force, contacts=contacts,
            assembled_contacts=jp.sum(contacts, axis=2),
            foot_point_count=sample.foot_point_count.at[world, limb-2].set(0.).at[world, limb-2, target].set(1.),
            foot_points=sample.foot_points.at[world, limb-2, target].set(position))
        return e, separated, landed

    def edge_fixture(self, limb="LEFT_FOOT", side="medial"):
        e, s, sample = self.fixture("rest")
        e.mass = 78.
        e.native.body_subtreemass[e.root_body] = e.mass
        e.starts = e.starts[:1]
        for name in ("_bank_qpos", "_bank_preload", "_bank_feedforward", "_bank_contacts", "_bank_equalities"):
            setattr(e, name, getattr(e, name)[:1])
        e._prepared = {k: v[:1] for k, v in e._prepared.items()}
        e.cold_frames = {k: v[:1] for k, v in e.cold_frames.items()}
        e._reset_pool = jp.array([0])
        e.bank = dict(e.bank, starts=e.starts, edge_probe=probe_spec(limb, side))
        foot = LIMBS.index(limb)-2
        sign = (1. if foot == 0 else -1.)*(1. if side == "medial" else -1.)
        load = .15*e.mass*9.81+1.
        band = 5 if side == "medial" else 6
        patch = sample.foot_patch.at[:, foot, 0].set(sign*.75).at[:, foot, band].set(.8)
        sample = sample._replace(foot_patch=patch, sole_normal_load=sample.sole_normal_load.at[:, foot].set(load),
            foot_force=sample.foot_force.at[jp.arange(2), foot, s.source[:, foot+2]].set(load),
            external_world=sample.external_world.at[:, foot+2, 2].set(load))
        e.measure = lambda *args: sample
        state = e._make_state(jp.zeros(2, jp.int32), s.key, s.episode, prepared=True)
        return e, state, sample

    def test_state_extends_base_and_observation_is_exact_64_500_72(self):
        e, s, sample = self.fixture(moving=(2, 3))
        self.assertEqual(ContactTaskState._fields[:len(State._fields)], State._fields)
        self.assertEqual(ContactTaskMeasurements._fields[:len(Measurements._fields)], Measurements._fields)
        self.assertEqual(s.obs.shape, (2, 636))
        base = GpuClimbingEnv._observe(e, s, s.data, sample)
        np.testing.assert_array_equal(s.obs[:, 64:564], base.obs)
        np.testing.assert_array_equal(s.obs[:, 589:598], s.commands)
        np.testing.assert_array_equal(s.obs[:, 598:623], e._bank_qpos[s.start_index, 7:])
        np.testing.assert_array_equal(s.obs[:, 628:631], s.metrics["root_goal_delta_m"])
        np.testing.assert_array_equal(s.obs[:, 631:634], e.task_data["root_region_sizes"])
        np.testing.assert_array_equal(s.obs[:, 634], s.metrics["target_reference_feasible"])
        np.testing.assert_array_equal(s.obs[:, 635], e.task_data["root_region_required"])
        np.testing.assert_array_equal(s.goals, e.task_data["target_ids"])
        np.testing.assert_array_equal(s.metrics["current_hold_ids"], s.source)
        np.testing.assert_array_equal(s.metrics["active_contacts"], True)
        np.testing.assert_allclose(s.data.qpos[:, 7:]-s.reference, .001, atol=1e-7)
        np.testing.assert_array_equal(s.data.ctrl, e._prepared["ctrl"][s.start_index])
        for field in (s.ticks, s.ready_ticks, s.rate, s.work, s.metrics["task_ticks"]):
            np.testing.assert_array_equal(field, 0.)
        rest, state, _ = self.fixture("rest")
        np.testing.assert_array_equal(state.moving, -1)
        np.testing.assert_array_equal(state.goals, state.source)

    def test_task_decoder_uses_cold_fk_actual_target_and_all_25_requests(self):
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state, grip: state
        seen = []
        def mapper(*args, **kwargs):
            seen.append(args)
            return ContactTaskReference(jp.ones((2, 25))*.7, args[1]+.01, args[0][:, :3],
                jp.tile(jp.eye(3), (2, 1, 1)), jp.ones(2, bool), jp.ones(2), args[8])
        def owner(env, state, decoded):
            return state._replace(previous_action=decoded)
        s = s._replace(data=s.data.replace(qpos=s.data.qpos.at[:, :3].add(.05)))
        with patch("boulder_v1.gpu_contact_task_env.contact_task_requests", side_effect=mapper), \
                patch.object(GpuClimbingEnv, "_native", owner):
            after = e._native(s, jp.ones((2, 9)))
            np.testing.assert_allclose(after.commands[0], [.00005, .00003, .00004, .0002, .0007, .00003, .00003, .999, 1.])
            np.testing.assert_allclose(after.previous_action[:, :25], .7)
            np.testing.assert_array_equal(after.previous_action[:, 25], 1.)
            np.testing.assert_array_equal(seen[0][0], e._bank_qpos[s.start_index])
            np.testing.assert_array_equal(seen[0][4], e.cold_frames["hand_points"][s.start_index])
            np.testing.assert_array_equal(seen[0][6], e.cold_frames["foot_points"][s.start_index])
            np.testing.assert_array_equal(seen[0][8], e.task_data["target_positions"])
            np.testing.assert_array_equal(seen[0][10], e.target_rotations)
            for channel in range(9):
                invalid = e._native(s, jp.zeros((2, 9)).at[:, channel].set(jp.nan))
                self.assertTrue(np.all(np.isnan(invalid.previous_action[:, 0])))
        for a, b in zip(jax.tree.leaves(s.data), jax.tree.leaves(after.data)):
            np.testing.assert_array_equal(a, b)
        reference, rate = s.reference, jp.zeros((2, 25))
        for _ in range(40):
            reference, new_rate, bad = motor_reference(reference, rate, e._reference_action(jp.ones((2, 25))), e.ranges, e.dt)
            self.assertFalse(np.any(bad))
            self.assertLessEqual(float(jp.max(jp.abs(new_rate))), .125001)
            self.assertLessEqual(float(jp.max(jp.abs(new_rate-rate))), .004001)
            rate = new_rate

    def test_real_mapper_zero_rest_and_small_goals_are_cpu_jittable(self):
        for op in ("transfer", "rest", "prepare", "unload"):
            e, s, _ = self.fixture(op)
            e._refresh_feedforward = lambda state, grip: state
            with patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
                zero = jax.jit(e._native)(s, jp.zeros((2, 9)))
                small = jax.jit(e._native)(s, jp.ones((2, 9))*.1)
            self.assertTrue(np.all(zero.metrics["mapper_valid"]))
            self.assertTrue(np.all(small.metrics["mapper_valid"]))
            np.testing.assert_array_equal(zero.previous_action, 0.)
            if op != "transfer":
                np.testing.assert_array_equal(small.previous_action[:, 25], 0.)

    def test_mapper_invalid_reaches_real_base_failure1_and_motor26_is_not_plan_alias(self):
        e, s, _ = self.fixture(controller="motor_rates")
        e._refresh_feedforward = lambda state, grip: state._replace(metrics=dict(state.metrics, high_valid=jp.ones(2, bool)))
        bad = jax.jit(e._native)(s, jp.ones((2, 26)).at[:, 4].set(jp.nan))
        np.testing.assert_array_equal(bad.failure, 1)
        np.testing.assert_array_equal(bad.commands[:, :7], 0.)
        with patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
            hand = e._native(s, jp.ones((2, 26)))
        np.testing.assert_array_equal(hand.previous_action[:, :25], 1.)
        np.testing.assert_array_equal(hand.previous_action[:, 25], 1.)
        np.testing.assert_array_equal(hand.support_fraction, 1.)
        foot, state, _ = self.fixture(controller="motor_rates", moving=(2, 3))
        foot._refresh_feedforward = lambda state, grip: state
        with patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
            result = foot._native(state, jp.ones((2, 26)))
        np.testing.assert_allclose(result.support_fraction, .999)
        np.testing.assert_array_equal(result.previous_action[:, 25], 0.)
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state, grip: state._replace(metrics=dict(state.metrics, high_valid=jp.ones(2, bool)))
        def invalid(*args, **kwargs):
            return ContactTaskReference(jp.zeros((2, 25)), s.reference, s.data.qpos[:, :3],
                jp.tile(jp.eye(3), (2, 1, 1)), jp.zeros(2, bool), jp.zeros(2), jp.zeros((2, 3)))
        with patch("boulder_v1.gpu_contact_task_env.contact_task_requests", side_effect=invalid):
            result = jax.jit(e._native)(s, jp.zeros((2, 9)))
            np.testing.assert_array_equal(result.failure, 1)

    def test_brake_decoder_neutral_legacy_and_freely_selected_hold_with_bounded_rate_decay(self):
        legacy, old, _ = self.fixture()
        env, state, sample = self.fixture(controller="task_space_brake")
        for e in (legacy, env):
            e._refresh_feedforward = lambda state, grip: state
        self.assertEqual(env.action_size, 10)
        np.testing.assert_array_equal(state.metrics["positive_brake_ready"], False)
        self.assertEqual(state.metrics["positive_brake_ready"].dtype.kind, "b")
        np.testing.assert_array_equal(state.obs, old.obs)
        owner = lambda env, state, action: state._replace(previous_action=action)
        with patch.object(GpuClimbingEnv, "_native", owner):
            a = jp.ones((2, 9))*.1
            expected = legacy._native(old, a)
            actual = env._native(state, jp.concatenate((a, jp.zeros((2, 1))), axis=-1))
            for name in ("commands", "previous_action", "support_fraction"):
                np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
            np.testing.assert_array_equal(actual.metrics["mapper_target_reference"], expected.metrics["mapper_target_reference"])
            # No automatic feasibility/stability gate is allowed on actor channel 9.
            state = state._replace(reference=state.reference+.001,
                data=state.data.replace(qvel=state.data.qvel.at[:, 0].set(.2)))
            held = jax.jit(env._native)(state, jp.zeros((2, 10)).at[:, 9].set(1.))
            np.testing.assert_array_equal(held.previous_action[:, :25], 0.)
            np.testing.assert_array_equal(held.metrics["mapper_valid"], True)
            np.testing.assert_array_equal(held.data.qpos, state.data.qpos)
            moving = env._native(state, jp.zeros((2, 10)).at[:, 9].set(1.).at[:, 5].set(1.))
            for world, start in ((0, 3), (1, 8)):
                mask = np.zeros(25, bool)
                mask[start:start+5] = True
                np.testing.assert_array_equal(moving.previous_action[world, :25][~mask], 0.)
                self.assertGreater(np.linalg.norm(moving.previous_action[world, :25][mask]), 0.)
        reference, rate = state.reference, jp.ones((2, 25))*.125
        for _ in range(33):
            previous = rate
            reference, rate, bad = motor_reference(reference, rate, env._reference_action(held.previous_action[:, :25]), env.ranges, env.dt)
            self.assertFalse(np.any(bad))
            self.assertLessEqual(float(jp.max(jp.abs(rate))), .125001)
            self.assertLessEqual(float(jp.max(jp.abs(rate-previous))), 2.*env.dt+1e-7)
        np.testing.assert_array_equal(rate, 0.)
        self.assertLessEqual(float(jp.max(jp.abs(reference-state.reference))), .004)
        np.testing.assert_array_equal(env._observe(state._replace(metrics=dict(state.metrics,
            positive_brake_ready=jp.ones(2, bool))), state.data, sample).obs,
            env._observe(state, state.data, sample).obs)

    def test_positive_brake_metric_latches_only_actual_feasible_stable_source_window_and_resets(self):
        env, state, sample = self.fixture("prepare", controller="task_space_brake")
        env._target_endpoint_feasible = lambda *args: jp.ones(2, bool)
        state = state._replace(metrics=dict(state.metrics, source_ticks=jp.full(2, 249, jp.int32)))
        short = self.advance(env, state, sample)
        np.testing.assert_array_equal(short.metrics["positive_brake_ready"], False)
        ready = self.advance(env, short, sample)
        np.testing.assert_array_equal(ready.metrics["positive_brake_ready"], True)
        env._target_endpoint_feasible = lambda *args: jp.zeros(2, bool)
        np.testing.assert_array_equal(self.advance(env, ready, sample).metrics["positive_brake_ready"], True)
        np.testing.assert_array_equal(self.advance(env, short, sample).metrics["positive_brake_ready"], False)
        env._target_endpoint_feasible = lambda *args: jp.ones(2, bool)
        env._stable = lambda *args: jp.zeros(2, bool)
        np.testing.assert_array_equal(self.advance(env, short, sample).metrics["positive_brake_ready"], False)
        reset = env._make_state(state.start_index, state.key, state.episode+1, prepared=True)
        np.testing.assert_array_equal(reset.metrics["positive_brake_ready"], False)
        self.assertEqual(reset.obs.shape, (2, 636))

    def test_allocator_masks_all_four_and_pending_first_hand_release(self):
        for moving in ((0, 1), (2, 3)):
            e, s, sample = self.fixture(moving=moving)
            records = []
            with self.fake_allocator(records):
                after = jax.jit(e._refresh_feedforward)(s, jp.zeros(2))
                jax.block_until_ready(after)
            self.assertEqual(len(records), 4)
            for world in range(2):
                expected = np.ones(4, bool)
                expected[[2, 3, 0, 1].index(moving[world])] = False
                np.testing.assert_array_equal(records[world][-2], expected)
                np.testing.assert_array_equal(records[world][0][:, np.repeat(~expected, 3)], 0.)
                np.testing.assert_array_equal(records[world+2][-2], True)
            # Disabling hands before first release motor solve must affect HIGH,
            # even though their actual point equalities are still active now.
            if moving == (0, 1):
                records = []
                with self.fake_allocator(records):
                    detached = jax.jit(e._refresh_feedforward)(after._replace(ticks=jp.ones(2, jp.int32)), -jp.ones(2))
                    jax.block_until_ready(detached)
                self.assertEqual(len(records), 4)
                for w in range(2):
                    np.testing.assert_array_equal(records[w][-2], records[w+2][-2])
                    self.assertFalse(records[w+2][-2][moving[w]+2])
                np.testing.assert_array_equal(s.data.eq_active, detached.data.eq_active)

    def test_cache_invalidation_cadence_hold_identity_detach_and_capture(self):
        e, s, sample = self.fixture()
        records = []
        with self.fake_allocator(records):
            first = jax.jit(e._refresh_feedforward)(s, jp.zeros(2))
            jax.block_until_ready(first)
            same = jax.jit(e._refresh_feedforward)(first._replace(ticks=jp.full(2, 49)), jp.zeros(2))
            jax.block_until_ready(same)
            self.assertEqual(len(records), 4)
            periodic = jax.jit(e._refresh_feedforward)(first._replace(ticks=jp.full(2, 50), done=jp.array([True, False])), jp.zeros(2))
            jax.block_until_ready(periodic)
            self.assertEqual(len(records), 6)
            absent = self.detached(s, sample)
            e.measure = lambda *args: absent
            off = jax.jit(e._refresh_feedforward)(first._replace(ticks=jp.ones(2, jp.int32)), jp.zeros(2))
            jax.block_until_ready(off)
            self.assertEqual(len(records), 10)
            for w in range(2):
                np.testing.assert_array_equal(records[-4+w][-2], records[-2+w][-2])
            # Capture *intent* supplies no contact credit.
            again = jax.jit(e._refresh_feedforward)(off._replace(ticks=jp.full(2, 2)), jp.ones(2))
            jax.block_until_ready(again)
            self.assertEqual(len(records), 14)
            for w in range(2):
                self.assertFalse(records[-2+w][-2][int(s.moving[w])+2])
            actual = sample._replace(hand_hold=e.task_data["target_ids"][:, :2])
            e.measure = lambda *args: actual
            captured = jax.jit(e._refresh_feedforward)(again._replace(ticks=jp.full(2, 3)), jp.ones(2))
            jax.block_until_ready(captured)
            self.assertEqual(len(records), 18)
        np.testing.assert_array_equal(captured.metrics["cached_holds"][:, :2], actual.hand_hold)

    def test_owned_base_hand_release_capture_and_next_sample_feedforward_handoff(self):
        e, s, sample = self.fixture()
        def measured(data, *args):
            hand_mask = data.eq_active[:, :, None] & (e.eq_hands[:, None] == jp.arange(2))
            active = jp.sum(hand_mask, axis=1)
            holds = jp.max(jp.where(hand_mask, e.eq_holds[None, :, None], -1), axis=1)
            force = sample.external_world.at[:, :2].set(jp.where((active > 0)[:, :, None], sample.external_world[:, :2], 0.))
            return sample._replace(hand_active=active, hand_rows=3*active, hand_hold=holds,
                hand_load=jp.where(active > 0, sample.hand_load, 0.), external_world=force)
        e.measure = measured
        records = []
        with self.fake_allocator(records):
            released = jax.jit(e._native)(s, jp.zeros((2, 9)).at[:, 8].set(-1.))
            jax.block_until_ready(released)
            self.assertEqual(len(records), 4)
            for w in range(2):
                self.assertFalse(records[w+2][-2][int(s.moving[w])+2])
            self.assertTrue(np.all(released.metrics["source_separated"]))
            world, moving = jp.arange(2), s.moving
            source_eq = e.eq_lookup[moving, s.source[world, moving]]
            np.testing.assert_array_equal(released.data.eq_active[world, source_eq], False)
            target_sites = e.hold_sites[moving, s.goals[world, moving]]
            points = released.data.site_xpos.at[world, e.effectors[moving]].set(
                released.data.site_xpos[world, target_sites])
            reached = released._replace(data=released.data.replace(site_xpos=points))
            captured = jax.jit(e._native)(reached, jp.zeros((2, 9)).at[:, 8].set(1.))
            jax.block_until_ready(captured)
            target_eq = e.eq_lookup[moving, s.goals[world, moving]]
            np.testing.assert_array_equal(captured.data.eq_active[world, target_eq], True)
            np.testing.assert_array_equal(captured.data.eq_active[world, source_eq], False)
            self.assertFalse(np.any(captured.success))
            # The capture scratch solve is admission, not retroactive FF credit.
            for w in range(2):
                self.assertFalse(records[-2+w][-2][int(moving[w])+2])
            following = jax.jit(e._native)(captured, jp.zeros((2, 9)))
            jax.block_until_ready(following)
        np.testing.assert_array_equal(following.metrics["cached_mask"], True)
        np.testing.assert_array_equal(following.metrics["cached_holds"][:, :2], measured(captured.data).hand_hold)
        np.testing.assert_array_equal(following.source, s.source)
        np.testing.assert_array_equal(following.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(following.data.xfrc_applied, 0.)

    def test_sole_cop_not_hold_center_and_disabled_foot_has_zero_block(self):
        e, s, sample = self.fixture(moving=(2, 3))
        e.sizes = e.sizes.at[2:].set(jp.array([.03, .1, .02]))
        local = jp.array([[-.4, .8, -1.], [.3, -.7, -1.]])
        sample = sample._replace(foot_patch=sample.foot_patch.at[:, :, :3].set(local),
            foot_points=sample.foot_points+10.)
        e.measure = lambda *args: sample
        records = []
        with self.fake_allocator(records):
            after = e._refresh_feedforward(s, jp.zeros(2))
            jax.block_until_ready(after)
        # The fake angular CDOFs expose point coordinates through cross products.
        expected = s.data.geom_xpos[:, 2:]+local*e.sizes[2:]
        for w, row in enumerate(records[2:]):
            recover = lambda b: [row[0][5, b+1], -row[0][5, b], -row[0][3, b+1]]
            np.testing.assert_allclose([recover(0), recover(3)], expected[w], atol=1e-7)
        absent = self.detached(s, sample)
        e.measure = lambda *args: absent
        records = []
        with self.fake_allocator(records):
            off = e._refresh_feedforward(after._replace(ticks=jp.ones(2, jp.int32)), jp.zeros(2))
            jax.block_until_ready(off)
        for w, row in enumerate(records[2:]):
            block = 3*(int(s.moving[w])-2)
            np.testing.assert_array_equal(row[0][:, block:block+3], 0.)
            self.assertTrue(np.isfinite(row[0]).all())
        np.testing.assert_array_equal(off.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(off.data.xfrc_applied, 0.)

    def test_invalid_allocation_stays_failure12_not_physical_support(self):
        e, s, sample = self.fixture(controller="motor_rates")
        with self.fake_allocator([], valid=False):
            after = jax.jit(e._native)(s, jp.zeros((2, 26)))
        np.testing.assert_array_equal(after.failure, 12)
        self.assertFalse(np.any(after.success))
        np.testing.assert_array_equal(after.metrics["feedforward_Nm"], 0.)

    def test_bank_velocity_scale_controls_actual_pd_and_saturation_without_changing_gains(self):
        e, s, sample = self.fixture("rest")
        gains = [np.asarray(v).copy() for v in (e.kp, e.kd, e.gear)]
        feedforward = jp.broadcast_to(e.gear-.1, (2, 25))
        rate = jp.full((2, 25), .125)
        data = s.data.replace(qvel=jp.zeros_like(s.data.qvel).at[:, 6:].set(.02))
        s = s._replace(data=data, reference=data.qpos[:, 7:], rate=rate,
            metrics=dict(s.metrics, low_feedforward_Nm=feedforward, high_feedforward_Nm=feedforward,
                feedforward_Nm=feedforward, low_valid=jp.ones(2, bool), high_valid=jp.ones(2, bool)))
        for scale in (0, 1):
            e.bank["controller"]["reference_velocity_scale"] = scale
            control, _, valid = jax.jit(e.motor_control)(s, data, sample, s.reference, rate, None, s.admitted)
            expected = feedforward+e.kd*(scale*rate-.02)
            np.testing.assert_allclose(control*e.gear, jp.clip(expected, -e.gear, e.gear), atol=2e-6)
            self.assertTrue(np.all(valid))
            if scale == 0:
                np.testing.assert_allclose(control*e.gear, feedforward-e.kd*.02, atol=2e-6)
                self.assertFalse(np.any(np.isclose(control, 1.)))
            current = s._replace(ticks=s.ticks+1, data=data.replace(ctrl=control,
                qfrc_actuator=data.qfrc_actuator.at[:, 6:].set(control*e.gear)))
            result = jax.jit(e._native_transition)(s, current, data, sample, data, sample)
            np.testing.assert_allclose(result.metrics["motor_saturation_s"], e.dt*scale)
            np.testing.assert_allclose(result.metrics["phase_saturation_s"].sum(axis=1), e.dt*scale)
            np.testing.assert_allclose(result.metrics["motor_torque_squared_Nm2_s"],
                e.dt*jp.square(control*e.gear))
        for actual, original in zip((e.kp, e.kd, e.gear), gains):
            np.testing.assert_array_equal(actual, original)

    def test_preparation_uses_all4_zero_rates_original_gains_and_real_gate(self):
        e, s, sample = self.fixture()
        e._preparing = True
        cold = e._make_state(jp.array([0, 1]), s.key, s.episode, prepared=False)
        np.testing.assert_array_equal(cold.moving, -1)
        np.testing.assert_array_equal(cold.goals, cold.source)
        np.testing.assert_array_equal(cold.admitted, False)
        np.testing.assert_allclose(cold.data.ctrl, e._bank_preload[:2]/e.gear)
        kp, kd = np.asarray(e.kp).copy(), np.asarray(e.kd).copy()
        records = []
        with self.fake_allocator(records), \
                patch("boulder_v1.gpu_contact_task_env.contact_task_requests", side_effect=AssertionError("No preparation mapper")):
            first = jax.jit(e._native)(cold, jp.ones((2, 26)))
            jax.block_until_ready(first)
        self.assertEqual(len(records), 4)
        for row in records:
            np.testing.assert_array_equal(row[-2], True)
        np.testing.assert_array_equal(first.reference, e._bank_qpos[:2, 7:])
        np.testing.assert_array_equal(first.rate, 0.)
        np.testing.assert_array_equal(first.previous_action[:, 25], 0.)
        np.testing.assert_array_equal(first.ready_ticks, 0.)
        np.testing.assert_array_equal(e.kp, kp)
        np.testing.assert_array_equal(e.kd, kd)
        # Test the preparation loop with an inert interval owner, not physics.
        # It still has to earn all4 validity and all 250 elapsed ready ticks.
        def interval(state, action):
            state = self.advance(e, state, sample)
            return state._replace(data=state.data.replace(ctrl=jp.full((2, 25), .037)))
        e._native = interval
        e._prepare_starts()
        self.assertEqual(len(e.prep_report), 3)
        self.assertTrue(all(r["native_intervals"] == 1250 for r in e.prep_report))
        self.assertTrue(all(r["readiness_s"] >= .5 for r in e.prep_report))
        self.assertTrue(np.all(e.prep_valid))
        e.validate_preparation()
        prepared_q = e._prepared["qpos"].copy()
        np.testing.assert_allclose(e._prepared["ctrl"], .037)
        e._preparing = False
        reset = e._make_state(jp.array([0, 1]), s.key, s.episode, prepared=True)
        np.testing.assert_array_equal(reset.data.qpos, prepared_q[:2])
        np.testing.assert_array_equal(reset.data.ctrl, e._prepared["ctrl"][:2])
        np.testing.assert_array_equal(reset.reference, e._bank_qpos[:2, 7:])
        for value in (reset.ready_ticks, reset.ticks, reset.metrics["task_ticks"], reset.work):
            np.testing.assert_array_equal(value, 0.)
        # A static source receipt or a long run is never fabricated readiness.
        e._preparing = True
        invalid = sample._replace(foot_force=sample.foot_force.at[:, 0].set(0.))
        e._native = lambda state, action: self.advance(e, state, invalid)
        e._prepare_starts()
        self.assertFalse(np.any(e.prep_valid))
        with self.assertRaisesRegex(ValueError, "not filtered"):
            e.validate_preparation()

    def test_required_support_checks_both_epochs_hold_rows_capacity_slip_and_velocity(self):
        e, s, sample = self.fixture("release", moving=(2, 3))
        s = self.advance(e, s, sample)
        absent = self.detached(s, sample)
        cases = (absent._replace(hand_active=absent.hand_active.at[:, 0].set(2)),
            absent._replace(hand_rows=absent.hand_rows.at[:, 0].set(2)),
            absent._replace(hand_hold=absent.hand_hold.at[:, 0].set(4)),
            absent._replace(hand_load=absent.hand_load.at[:, 0].set(1000.)),
            absent._replace(hand_load=absent.hand_load.at[:, 0].set(jp.nan)),
            absent._replace(foot_slip=absent.foot_slip.at[:, :, 0].set(.01001)),
            absent._replace(bad_contact=jp.ones(2, bool)))
        for invalid in cases:
            for a, b in ((invalid, absent), (absent, invalid)):
                result = self.advance(e, s, a, end=b)
                np.testing.assert_array_equal(result.failure, 13)
                np.testing.assert_array_equal(result.ready_ticks, 0)
        first = self.advance(e, s, absent)
        second = self.advance(e, first, absent)
        np.testing.assert_array_equal(first.ready_ticks, 1)
        np.testing.assert_array_equal(second.ready_ticks, 2)
        np.testing.assert_allclose(second.metrics["task_window_s"], .002)
        for axis, speed in ((0, .02001), (3, .05001), (6, .10001)):
            unstable = s._replace(data=s.data.replace(qvel=jp.zeros_like(s.data.qvel).at[:, axis].set(speed)))
            result = self.advance(e, unstable, absent, velocity=speed if axis == 6 else 0.)
            # Applied geometry uses current.data; explicitly exercise the shared
            # stable predicate for both spatial and hinge velocity thresholds.
            self.assertFalse(np.any(e._stable(unstable.data)))
        insufficient = absent._replace(hand_load=absent.hand_load.at[:, 0].set(1.))
        invalid_stamina = s._replace(stamina=s.stamina.at[:, 0].set(jp.nan))
        np.testing.assert_array_equal(self.advance(e, invalid_stamina, insufficient).failure, 13)

    def test_required_hand_actual_shape_gaps_at_both_epochs_reset_support_and_task_window(self):
        for shape in (2, 6):
            e, s, sample = self.geometry_fixture(shape)
            np.testing.assert_allclose(e._gap(s.data, s.source), .001, atol=1e-7)
            ready = self.run_intervals(e, s, sample, 251)
            self.assertTrue(np.all(ready.metrics["task_qualified"]))
            for gap in (-.002, .011, float("nan"), float("inf")):
                hand = jp.arange(2)
                holds = e.hold_geoms[s.source[hand, hand]]
                normal = s.data.geom_xmat[hand, hand, :, 0]
                centers = s.data.geom_xpos.at[hand, hand].set(
                    s.data.geom_xpos[hand, holds]-normal*(.04+gap))
                bad = s.data.replace(geom_xpos=centers)
                for pre, end, a_valid, e_valid in ((bad, s.data, False, True), (s.data, bad, True, False)):
                    with self.subTest(shape=shape, gap=gap, applied_valid=a_valid):
                        current = ready._replace(data=end, ticks=ready.ticks+1)
                        result = jax.jit(e._native_transition)(ready, current, pre, sample, end, sample)
                        np.testing.assert_array_equal(result.failure, 13)
                        np.testing.assert_array_equal(result.metrics["applied_support_valid"], a_valid)
                        np.testing.assert_array_equal(result.metrics["endpoint_support_valid"], e_valid)
                        np.testing.assert_array_equal(result.metrics["applied_source_gap_m"], e._gap(pre, s.source))
                        np.testing.assert_array_equal(result.metrics["endpoint_source_gap_m"], e._gap(end, s.source))
                        for ticks in (result.ready_ticks, result.metrics["source_ticks"], result.metrics["task_ticks"]):
                            np.testing.assert_array_equal(ticks, 0)
                        np.testing.assert_array_equal(result.metrics["task_window_s"], 0.)
                        self.assertFalse(np.any(result.success | result.metrics["task_qualified"]))
            for gap, valid in ((-.001, False), (-.000999, True), (.01, True), (.010001, False)):
                parts = e._support_parts(sample, s.source, s.stamina, jp.full((2, 4), gap))
                np.testing.assert_array_equal(parts[:, :2], valid)

    def test_allocator_hand_geometry_uses_actual_pre_shapes_and_invalidates_cached_high_mask(self):
        for shape in (2, 6):
            e, s, sample = self.geometry_fixture(shape)
            records = []
            with self.fake_allocator(records):
                first = jax.jit(e._refresh_feedforward)(s, jp.zeros(2))
                jax.block_until_ready(first)
            np.testing.assert_array_equal(first.metrics["cached_mask"], True)
            for gap in (-.002, .011, float("nan")):
                hand = jp.arange(2)
                normal = s.data.geom_xmat[hand, hand, :, 0]
                bad = s.data.replace(geom_xpos=s.data.geom_xpos.at[hand, hand].add(normal*(.001-gap)))
                # The forward PRE owner, not stored qpos/sites or previous geometry, decides admission.
                e.forward = lambda data: bad
                records = []
                with self.fake_allocator(records):
                    result = jax.jit(e._refresh_feedforward)(first._replace(ticks=jp.ones(2, jp.int32)), jp.zeros(2))
                    jax.block_until_ready(result)
                expected = np.ones((2, 4), bool)
                expected[np.arange(2), np.arange(2)] = False
                np.testing.assert_array_equal(result.metrics["cached_mask"], expected)
                self.assertEqual(len(records), 4)
                for world, row in enumerate(records[2:]):
                    np.testing.assert_array_equal(row[-2], expected[world, list((2, 3, 0, 1))])
                    block = 3*(world+2)
                    np.testing.assert_array_equal(row[0][:, block:block+3], 0.)

    def test_release_requires_both_epochs_all_assembled_contacts_gap_and_force(self):
        for moving in ((0, 1), (2, 3)):
            e, s, sample = self.fixture("release", moving)
            s = self.advance(e, s, sample)
            absent = self.detached(s, sample)
            world = jp.arange(2)
            good = self.run_intervals(e, s, absent, 251)
            np.testing.assert_allclose(good.metrics["task_window_s"], .5)
            self.assertFalse(np.any(good.success))
            for a_gap, e_gap in ((.0002, .001), (.001, .0002)):
                with patch.object(e, "_gap", side_effect=lambda data, holds: jp.full((2, 4),
                        a_gap if data is s.data else e_gap)):
                    broken = self.advance(e, s, absent)
                np.testing.assert_array_equal(broken.metrics["task_ticks"], 0)
                self.assertFalse(np.any(broken.metrics["source_separated"]))
            for field, value in (("assembled_contacts", absent.assembled_contacts.at[world, s.moving].set(1)),
                    ("external_world", absent.external_world.at[world, s.moving, 0].set(1.01))):
                bad = absent._replace(**{field: value})
                for a, b in ((bad, absent), (absent, bad)):
                    result = self.advance(e, s, a, end=b)
                    np.testing.assert_array_equal(result.metrics["task_ticks"], 0)
                    self.assertFalse(np.any(result.metrics["source_separated"]))
            if moving == (0, 1):
                for field in ("hand_active", "hand_rows"):
                    bad = absent._replace(**{field: jp.ones((2, 2), jp.int32)})
                    np.testing.assert_array_equal(self.advance(e, s, bad).metrics["task_ticks"], 0)
            else:
                bad = absent._replace(foot_force=absent.foot_force.at[world, s.moving-2, s.source[world, s.moving]].set(1.01))
                for a, b in ((bad, absent), (absent, bad)):
                    np.testing.assert_array_equal(self.advance(e, s, a, end=b).metrics["task_ticks"], 0)
            e._gap = lambda *args: jp.full((2, 4), .0002)
            np.testing.assert_array_equal(self.advance(e, s, absent).metrics["task_ticks"], 0)

    def test_release_ratio_matches_pure_and_native_with_zero_baseline_and_small_residual_loads(self):
        from scripts import contact_task_native as native

        with patch.object(native, "_backend", side_effect=AssertionError("No Native owner")), \
                patch.object(native, "_load_bank", side_effect=AssertionError("No account access")):
            for baseline_load in (0., 10.):
                e, s, sample = self.fixture("release")
                e._target_endpoint_feasible = lambda *args: jp.ones(2, bool)
                world, limb = jp.arange(2), s.moving
                attached = sample._replace(hand_load=sample.hand_load.at[world, limb].set(baseline_load),
                    external_world=sample.external_world.at[world, limb, 2].set(baseline_load))
                first = self.advance(e, s, attached)
                np.testing.assert_array_equal(first.failure, 0)
                np.testing.assert_array_equal(first.metrics["active_contacts"], True)
                np.testing.assert_array_equal(attached.hand_active, 1)
                np.testing.assert_array_equal(attached.hand_rows, 3)
                clear = self.detached(s, attached)
                residual = clear._replace(hand_load=clear.hand_load.at[world, limb].set(.5),
                    external_world=clear.external_world.at[world, limb, 2].set(.5))

                def measured(sample, world):
                    ids = jp.concatenate((sample.hand_hold, jp.argmax(sample.foot_force, axis=2)), axis=1)
                    support = e._support_parts(sample, ids, s.stamina, e._gap(s.data, ids))
                    active = [e.holds[int(h)] if valid else None for h, valid in zip(ids[world], support[world])]
                    return dict(support_valid=np.asarray(support[world]), finite=True, unintended_contacts=[],
                        slip_valid=True, loaded_contacts_valid=True, active_hold_ids=active,
                        loads_N=np.r_[np.asarray(sample.hand_load[world]), np.sum(sample.foot_force[world], axis=1)],
                        resultant_N=np.linalg.norm(sample.external_world[world], axis=1),
                        source_gap_m=np.asarray(e._gap(s.data, s.source)[world]),
                        collision_counts=np.asarray(sample.assembled_contacts[world]),
                        assembled_counts=np.asarray(sample.assembled_contacts[world]),
                        hand_active_counts=np.asarray(sample.hand_active[world]), hand_rows=np.asarray(sample.hand_rows[world]),
                        sole_loads_N=np.asarray(sample.sole_normal_load[world]), target_distance_m=0.,
                        target_reference_feasible=True, root_position=np.asarray(s.data.qpos[world, :3]))

                for applied, endpoint in ((clear, clear), (residual, clear), (clear, residual)):
                    expected = baseline_load > 0. and applied is clear and endpoint is clear
                    result = jax.jit(lambda state: jax.lax.scan(lambda state, _: (
                        self.advance(e, state, applied, end=endpoint), None), state, None, length=251)[0])(first)
                    final = self.advance(e, result._replace(ticks=jp.full(2, e.horizon_ticks-1)), applied, end=endpoint)
                    final = e._observe(final, final.data, endpoint)
                    np.testing.assert_array_equal(final.metrics["source_separated"], True)
                    np.testing.assert_array_equal(final.metrics["force_baseline_N"][world, limb], baseline_load)
                    np.testing.assert_array_equal(final.metrics["force_baseline_available"], baseline_load > 0.)
                    np.testing.assert_array_equal(final.metrics["task_qualified"], expected)
                    np.testing.assert_array_equal(final.success, expected)
                    np.testing.assert_array_equal(final.failure, 0 if expected else 14)
                    self.assertTrue(np.all(np.isfinite(final.obs)))
                    if baseline_load == 0.:
                        self.assertTrue(np.all(np.isnan(final.metrics["force_ratios"][world, limb])))
                        np.testing.assert_array_equal(final.metrics["task_window_s"], 0.)
                        self.assertTrue(all(row["force_ratios"][i] is None for i, row in enumerate(e.metric_summary(final))))
                    for w in range(2):
                        initial = measured(attached, w)
                        a, b = measured(applied, w), measured(endpoint, w)
                        evidence = native.update_evidence(e.tasks[w], {}, initial, initial, True)
                        for _ in range(251):
                            evidence = native.update_evidence(e.tasks[w], evidence, a, b, True)
                        self.assertEqual(evidence["task_qualified"], expected)
                        self.assertEqual(evidence["task_ticks"], int(result.metrics["task_ticks"][w]))
                        self.assertEqual(evidence["force_ratio"] is None, baseline_load == 0.)
                        for sample in (a, b):
                            self.assertEqual(task_satisfied(e.tasks[w],
                                active_contacts=dict(zip(LIMBS, sample["active_hold_ids"])),
                                force_ratio=evidence["force_ratio"], stable_window_s=.5,
                                source_released=True, target_reference_feasible=True), expected)

    def test_unload_requires_all4_and_actual_half_force_not_release(self):
        e, s, sample = self.fixture("unload", moving=(2, 3))
        baseline = self.advance(e, s, sample)
        self.assertTrue(np.all(baseline.metrics["force_baseline_N"][:, 2:] == 20.))
        world, foot = jp.arange(2), s.moving-2
        partial = sample._replace(foot_force=sample.foot_force.at[world, foot, s.source[world, s.moving]].set(10.))
        final = self.run_intervals(e, baseline, partial, 251)
        self.assertTrue(np.all(final.metrics["task_qualified"]))
        self.assertFalse(np.any(final.metrics["source_separated"]))
        np.testing.assert_array_equal(final.metrics["active_contacts"], True)
        detached = self.advance(e, baseline, self.detached(s, sample))
        np.testing.assert_array_equal(detached.failure, 13)
        held = baseline._replace(support_fraction=jp.zeros(2), commands=s.commands.at[:, 7].set(0.))
        held = self.run_intervals(e, held, sample, 251)
        self.assertFalse(np.any(held.metrics["task_qualified"]))
        # A first *endpoint* is not an applied force baseline.
        first = self.advance(e, s, partial, end=sample)
        np.testing.assert_array_equal(first.metrics["force_ratios"][world, s.moving], 2.)

    def test_zero_baseline_active_grip_keeps_finite_observation_and_actual_inference_without_unload_credit(self):
        from boulder_v1 import gpu_learning as actual_g

        e, s, sample = self.fixture("unload")
        world = jp.arange(2)
        sample = sample._replace(hand_load=sample.hand_load.at[world, s.moving].set(0.),
            external_world=sample.external_world.at[world, s.moving].set(0.))
        e.measure = lambda *args: sample
        # Exercise the owned motor/grip/failure pipeline, with only physics and
        # allocation replaced by the fenced fake owners installed by this suite.
        with self.fake_allocator([]):
            first = jax.jit(e._native)(s, jp.zeros((2, 9)))
        later = self.run_intervals(e, first, sample, 251)
        later = e._observe(later, later.data, sample)
        final = self.advance(e, later._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
        final = e._observe(final, final.data, sample)
        np.testing.assert_array_equal(final.failure, 14)
        self.assertTrue(all(row["physical_valid"] and not row["task_success"] for row in e.metric_summary(final)))
        for state in (first, later, final):
            np.testing.assert_array_equal(state.failure, 14 if state is final else 0)
            np.testing.assert_array_equal(state.metrics["active_contacts"], True)
            np.testing.assert_array_equal(sample.hand_active, 1)
            np.testing.assert_array_equal(sample.hand_rows, 3)
            np.testing.assert_array_equal(state.metrics["force_baseline_N"][world, s.moving], 0.)
            self.assertTrue(np.all(np.isnan(state.metrics["force_ratios"][world, s.moving])))
            np.testing.assert_array_equal(state.metrics["force_baseline_available"], False)
            np.testing.assert_array_equal(state.metrics["task_ticks"], 0)
            self.assertFalse(np.any(state.metrics["task_qualified"] | state.success))
            self.assertEqual(state.obs.shape, (2, 636))
            self.assertTrue(np.all(np.isfinite(state.obs)))
            np.testing.assert_array_equal(state.obs[:, 28], 0.)
            np.testing.assert_array_equal(state.obs[:, 63], 0.)
        # Real inference math, deterministic synthetic parameters, no optimizer,
        # checkpoint, device environment or account creation.
        params = dict(hidden=[dict(w=jp.full((636, 128), .001), b=jp.zeros(128)),
            dict(w=jp.eye(128), b=jp.zeros(128))],
            actor=dict(w=jp.full((128, 26), .001), b=jp.zeros(26)),
            critic=dict(w=jp.full((128, 1), .001), b=jp.zeros(1)), log_std=jp.full(26, np.log(.05)))
        learner = S(params=params, stats=actual_g.ObsStats(jp.asarray(0.), jp.zeros(636), jp.zeros(636)))
        config = actual_g.PPOConfig(active_actions=9)
        with patch.object(actual_g, "optimizer", side_effect=AssertionError("No training")), \
                patch.object(actual_g, "init_learner", side_effect=AssertionError("No learner initialization")):
            infer = jax.jit(lambda obs: actual_g.infer(learner, obs, config=config))
            for obs in (first.obs, later.obs, final.obs):
                action = infer(obs)
                self.assertEqual(action.shape, (2, 26))
                self.assertTrue(np.all(np.isfinite(action)))
                np.testing.assert_array_equal(action[:, 9:], 0.)

    def test_rest_and_prepare_no_forced_release_and_fixed_final_window(self):
        for op in ("rest", "prepare"):
            e, s, sample = self.fixture(op)
            ready = self.run_intervals(e, s, sample, 251)
            self.assertTrue(np.all(ready.metrics["task_qualified"]))
            self.assertFalse(np.any(ready.done))
            final = self.advance(e, ready._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
            self.assertTrue(np.all(final.success))
            self.assertTrue(np.all(final.reward > 0.))
            unstable = self.advance(e, ready, sample, velocity=.10001)
            np.testing.assert_array_equal(unstable.metrics["task_ticks"], 0)
            end = self.advance(e, unstable._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
            np.testing.assert_array_equal(end.failure, 14)
            if op == "prepare":
                e.task_data["target_positions"] += 5.
                fail = self.run_intervals(e, s, sample, 251)
                self.assertFalse(np.any(fail.metrics["task_qualified"]))
            row = e.metric_summary(final)[0]
            self.assertTrue(row["physical_valid"] and row["task_success"] and row["completed_horizon"])
            twelve_seconds = final._replace(ticks=jp.full(2, 6000))
            self.assertEqual(e.metric_summary(twelve_seconds)[0]["actual_duration_s"], 12.)
            json.dumps(e.metric_summary(end), allow_nan=False)

    def test_event_prepare_terminal_reward_without_living_reward_or_weaker_physics(self):
        e, s, sample = self.fixture("prepare")
        e.task_data["event_completion"] = jp.array([True, False])
        first = self.advance(e, s, sample)
        np.testing.assert_allclose(first.reward, [-.001, .010], atol=1e-7)
        ready = self.run_intervals(e, s, sample, 250)
        self.assertFalse(np.any(ready.done))
        final = self.advance(e, ready, sample)
        np.testing.assert_array_equal(final.success, [True, False])
        np.testing.assert_array_equal(final.done, [True, False])
        np.testing.assert_allclose(final.reward, [19.999, .014], atol=1e-6)
        row = e.metric_summary(final)[0]
        self.assertTrue(row["task_success"] and row["physical_valid"])
        self.assertFalse(row["completed_horizon"])
        self.assertEqual(row["actual_duration_s"], .502)
        invalid = sample._replace(bad_contact=jp.ones(2, bool))
        failed = self.advance(e, ready, invalid)
        np.testing.assert_array_equal(failed.failure, 13)
        np.testing.assert_array_equal(failed.success, False)
        np.testing.assert_array_equal(failed.reward, -100.)
        unstable = self.advance(e, ready, sample, velocity=.10001)
        np.testing.assert_array_equal(unstable.success, False)
        e._target_endpoint_feasible = lambda *args: jp.zeros(2, bool)
        blocked = self.advance(e, ready, sample)
        np.testing.assert_array_equal(blocked.success, False)

    def test_event_foot_transfer_preserves_two_second_loading_window(self):
        e, s, sample = self.landed_foot_fixture()
        e.task_data["event_completion"] = jp.ones(2, bool)
        ready = self.run_intervals(e, s, sample, 1000)
        self.assertFalse(np.any(ready.success))
        final = self.advance(e, ready, sample)
        self.assertTrue(np.all(final.success))
        np.testing.assert_allclose(final.metrics["landing_window_s"], 2., atol=1e-6)
        np.testing.assert_allclose(final.reward, 19.999, atol=1e-6)

    def test_event_unload_retains_measured_force_and_geometry_progress_rewards(self):
        e, s, sample = self.fixture("unload", moving=(2, 3))
        baseline = self.advance(e, s, sample)
        e.task_data["event_completion"] = jp.array([True, False])
        baseline = baseline._replace(metrics=dict(baseline.metrics, reach_excess_m=baseline.metrics["reach_excess_m"]+.01))
        world, foot = jp.arange(2), s.moving-2
        partial = sample._replace(foot_force=sample.foot_force.at[world, foot, s.source[world, s.moving]].set(10.))
        after = self.advance(e, baseline, partial)
        np.testing.assert_allclose(after.reward, [.301, .312], atol=1e-6)
        np.testing.assert_allclose(after.metrics["reward_reach_progress"], .3, atol=1e-6)

    def test_uniform_v3_scaling_changes_only_reward_units_not_physics_or_effort(self):
        for operation in ("rest", "prepare", "unload", "release", "transfer"):
            for failure in (0, 13, 14):
                e, s, sample = self.fixture(operation)
                e.task_data["event_completion"] = jp.array([True, False])
                s = s._replace(metrics=dict(s.metrics, reach_excess_m=s.metrics["reach_excess_m"]+.01))
                raw = self.advance(e, s, sample, failure=failure, torque=.5, velocity=.02)
                e.reward_scale = .01
                scaled_start = s._replace(metrics=dict(s.metrics, raw_episode_return=jp.zeros(2)))
                scaled = self.advance(e, scaled_start, sample, failure=failure, torque=.5, velocity=.02)
                with self.subTest(operation=operation, failure=failure):
                    np.testing.assert_array_equal(scaled.reward, raw.reward*np.float32(.01))
                    np.testing.assert_array_equal(scaled.metrics["raw_episode_return"], raw.metrics["episode_return"])
                    np.testing.assert_array_equal(scaled.metrics["episode_return"], raw.metrics["episode_return"]*np.float32(.01))
                    for name in ContactTaskState._fields:
                        if name in ("reward", "metrics"):
                            continue
                        for a, b in zip(jax.tree.leaves(getattr(raw, name)), jax.tree.leaves(getattr(scaled, name))):
                            np.testing.assert_array_equal(a, b)
                    for name in raw.metrics:
                        if name != "episode_return":
                            np.testing.assert_array_equal(raw.metrics[name], scaled.metrics[name])
        e, s, sample = self.fixture("prepare")
        e.task_data["event_completion"] = jp.ones(2, bool)
        ready = self.run_intervals(e, s, sample, 250)
        raw = self.advance(e, ready, sample)
        e.reward_scale = .01
        scaled = self.advance(e, ready._replace(metrics=dict(ready.metrics, raw_episode_return=ready.metrics["episode_return"],
            episode_return=ready.metrics["episode_return"]*.01)), sample)
        self.assertTrue(np.all(scaled.success))
        np.testing.assert_allclose(scaled.reward, .19999, atol=1e-7)
        np.testing.assert_allclose(scaled.metrics["raw_episode_return"], raw.metrics["episode_return"], atol=1e-6)
        e._preparing = True
        preparing = self.advance(e, scaled, sample)
        np.testing.assert_array_equal(preparing.reward, 0.)

    def test_full_endpoint_at_both_actual_root_SO3_frames_not_cold_or_projected(self):
        e, s, sample = self.fixture("prepare")
        seen = []
        def record(*args):
            seen.append(tuple(np.asarray(v) for v in args))
        def endpoint(root, rotation, reference, moving, *args, **kwargs):
            self.assertIs(kwargs["xp"], jp)
            jax.debug.callback(record, root, rotation, reference, moving, *args[:-1], ordered=True)
            valid = root[:, 0] < .5
            return ContactTaskReference(jp.ones_like(reference), reference+.1, root, rotation,
                valid, valid.astype(jp.float32), args[4])
        pre_rotation = jp.asarray(rest_math.RestGpuTests.rotation("x", .03)
            @ rest_math.RestGpuTests.rotation("y", -.02) @ rest_math.RestGpuTests.rotation("z", .07))
        end_rotation = jp.asarray(rest_math.RestGpuTests.rotation("x", -.04)
            @ rest_math.RestGpuTests.rotation("y", .05) @ rest_math.RestGpuTests.rotation("z", -.08))
        pre = s.data.replace(qpos=s.data.qpos.at[:, 0].set(.6), xmat=s.data.xmat.at[:, e.root_body].set(pre_rotation))
        end = s.data.replace(qpos=s.data.qpos.at[:, 0].set(.1), xmat=s.data.xmat.at[:, e.root_body].set(end_rotation))
        current = s._replace(data=end, ticks=s.ticks+1, reference=s.reference+.001)
        with patch("boulder_v1.gpu_contact_task_env.contact_task_endpoint", side_effect=endpoint):
            result = e._native_transition(s, current, pre, sample, end, sample)
            jax.block_until_ready(result)
        self.assertEqual(len(seen), 2)
        for actual, data, reference in ((seen[0], pre, s.reference), (seen[1], end, current.reference)):
            np.testing.assert_array_equal(actual[0], data.qpos[:, :3])
            np.testing.assert_array_equal(actual[1], data.xmat[:, e.root_body])
            np.testing.assert_array_equal(actual[2], reference)
            np.testing.assert_array_equal(actual[3], s.moving)
            np.testing.assert_array_equal(actual[4], e.cold_frames["hand_points"][s.start_index])
            np.testing.assert_array_equal(actual[8], e.task_data["target_positions"])
            np.testing.assert_array_equal(actual[10], e.target_rotations)
        self.assertFalse(np.any(result.metrics["target_reference_feasible"]))
        np.testing.assert_array_equal(result.metrics["applied_target_reference_feasible"], False)
        np.testing.assert_array_equal(result.metrics["endpoint_target_reference_feasible"], True)
        np.testing.assert_array_equal(result.metrics["task_ticks"], 0)
        np.testing.assert_array_equal(result.reference, current.reference)
        np.testing.assert_array_equal(result.data.qpos, end.qpos)
        # Swapping the bad epoch must reset the same uninterrupted task window.
        with patch("boulder_v1.gpu_contact_task_env.contact_task_endpoint", side_effect=endpoint):
            swapped = e._native_transition(s, current._replace(data=pre), end, sample, pre, sample)
        np.testing.assert_array_equal(swapped.metrics["task_ticks"], 0)

    def test_reach_excess_uses_actual_joint_anchors_wrist_normal_and_baseline_lengths(self):
        for moving in ((0, 1), (2, 3)):
            e, s, sample = self.fixture("prepare", moving=moving)
            hand = moving == (0, 1)
            outer = .58 if hand else .42+np.hypot(.4, .02)+np.hypot(.09, .025)
            distances = jp.array([outer+.2, .02 if hand else outer-.1])
            target = e.task_data["target_positions"]+(.04*e.task_data["target_normals"] if hand else 0.)
            ids = e._reach_joints[s.moving]
            anchors = s.data.xanchor.at[jp.arange(2), ids].set(target-distances[:, None]*jp.array([1., 0., 0.]))
            e._blank_data = e._blank_data.replace(xanchor=anchors)
            initial = e._make_state(s.start_index, s.key, s.episode, prepared=True)
            expected = [.2, .02 if hand else 0.]
            np.testing.assert_allclose(initial.metrics["reach_excess_m"], expected, atol=2e-7)
            for operation in ("prepare", "unload", "release", "transfer"):
                e.task_data["operation_codes"] = jp.full(2, OPERATIONS.index(operation))
                outside, excess = jax.jit(e._geometry_distances)(initial.data, initial.moving)
                np.testing.assert_allclose(excess, expected, atol=2e-7)
                np.testing.assert_array_equal(outside, 0.)
            # Actual anchors, not cold FK, actor commands, or a guessed root-to-END radius.
            shifted = initial.data.replace(qpos=initial.data.qpos.at[:, :3].add(.3))
            np.testing.assert_allclose(e._geometry_distances(shifted, s.moving)[1], expected, atol=2e-7)
            for operation in ("rest", "recovery"):
                e.task_data["operation_codes"] = jp.full(2, OPERATIONS.index(operation))
                np.testing.assert_array_equal(e._geometry_distances(initial.data, s.moving)[1], 0.)
            with self.assertRaises(AttributeError):
                e._geometry_distances(S(qpos=initial.data.qpos), s.moving)

    def test_reach_progress_is_signed_measured_change_not_ongoing_wrong_goal_or_success(self):
        for moving in ((0, 1), (2, 3)):
            e, s, sample = self.fixture("prepare", moving=moving)
            hand = moving == (0, 1)
            outer = .58 if hand else .42+np.hypot(.4, .02)+np.hypot(.09, .025)
            e.task_data["target_positions"] = e._bank_qpos[:2, :3]+jp.array([2., 0., .2])
            target = e.task_data["target_positions"]+(.04*e.task_data["target_normals"] if hand else 0.)
            ids = e._reach_joints[s.moving]
            anchors = s.data.xanchor.at[jp.arange(2), ids].set(target-jp.array([outer+.2, 0., 0.]))
            e._blank_data = e._blank_data.replace(xanchor=anchors)
            initial = e._make_state(s.start_index, s.key, s.episode, prepared=True)
            np.testing.assert_allclose(initial.metrics["reach_excess_m"], .2, atol=2e-7)
            static = self.advance(e, initial, sample)
            np.testing.assert_array_equal(static.metrics["reward_reach_progress"], 0.)
            # A torso/hip can close a preparation deficit while END supports stay fixed.
            for operation in ("prepare", "unload", "release", "transfer"):
                e.task_data["operation_codes"] = jp.full(2, OPERATIONS.index(operation))
                data = initial.data.replace(xanchor=anchors.at[jp.arange(2), ids, 0].add(.05))
                current = initial._replace(data=data, ticks=initial.ticks+1)
                closer = e._native_transition(initial, current, initial.data, sample, data, sample)
                np.testing.assert_allclose(closer.metrics["reach_excess_m"], .15, atol=2e-7)
                np.testing.assert_allclose(closer.metrics["reward_reach_progress"], 1.5, atol=5e-6)
                self.assertFalse(np.any(closer.success | closer.metrics["task_qualified"]))
            e.task_data["operation_codes"] = jp.full(2, OPERATIONS.index("prepare"))
            held = self.advance(e, closer, sample)
            np.testing.assert_array_equal(held.metrics["reward_reach_progress"], 0.)
            np.testing.assert_allclose(held.reward, e.dt)
            current = held._replace(data=initial.data, ticks=held.ticks+1)
            away = e._native_transition(held, current, held.data, sample, initial.data, sample)
            np.testing.assert_allclose(away.metrics["reward_reach_progress"], -1.5, atol=5e-6)
            np.testing.assert_allclose(closer.metrics["reward_reach_progress"]+away.metrics["reward_reach_progress"], 0.)
            # A zero length margin still does not certify full-END ROM at the actual root.
            data = initial.data.replace(xanchor=anchors.at[jp.arange(2), ids].set(target-jp.array([outer-.1, 0., 0.])))
            current = initial._replace(data=data, ticks=initial.ticks+1)
            within = e._native_transition(initial, current, initial.data, sample, data, sample)
            np.testing.assert_array_equal(within.metrics["reach_excess_m"], 0.)
            self.assertFalse(np.any(within.metrics["target_reference_feasible"] | within.success))
            final = self.advance(e, within._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
            np.testing.assert_array_equal(final.failure, 14)

    def test_hand_inner_reach_margin_can_improve_by_increasing_wrist_distance(self):
        e, s, sample = self.fixture("prepare")
        target = e.task_data["target_positions"]+.04*e.task_data["target_normals"]
        ids = e._reach_joints[s.moving]
        anchors = s.data.xanchor.at[jp.arange(2), ids].set(target-jp.array([.02, 0., 0.]))
        e._blank_data = e._blank_data.replace(xanchor=anchors)
        initial = e._make_state(s.start_index, s.key, s.episode, prepared=True)
        data = initial.data.replace(xanchor=anchors.at[jp.arange(2), ids, 0].add(-.01))
        current = initial._replace(data=data, ticks=initial.ticks+1)
        result = e._native_transition(initial, current, initial.data, sample, data, sample)
        np.testing.assert_allclose(result.metrics["reach_excess_m"], .01, atol=2e-7)
        np.testing.assert_allclose(result.metrics["reward_reach_progress"], .3, atol=5e-6)
        np.testing.assert_array_equal(result.commands, initial.commands)
        np.testing.assert_array_equal(result.reference, initial.reference)

    def test_declared_rest_root_region_progress_is_initialized_actual_3D_distance(self):
        e, s, sample = self.fixture("rest")
        center = e._bank_qpos[0, :3]-jp.array([.08, .10, .05])
        sizes = jp.array([.05, .06, .012])
        e.task_data["root_region_centers"] = jp.tile(center, (2, 1))
        e.task_data["root_region_sizes"] = jp.tile(sizes, (2, 1))
        e.task_data["root_region_required"] = jp.ones(2, bool)
        initial = e._make_state(s.start_index, s.key, s.episode, prepared=True)
        expected = jp.linalg.norm(jp.maximum(jp.abs(initial.data.qpos[:, :3]-center)-sizes, 0.), axis=1)
        np.testing.assert_array_equal(initial.metrics["root_region_outside_distance_m"], expected)
        self.assertTrue(np.all(expected > 0.))
        static = self.advance(e, initial, sample)
        np.testing.assert_array_equal(static.metrics["reward_root_region_progress"], 0.)
        data = initial.data.replace(qpos=initial.data.qpos.at[:, :3].add(jp.array([-.01, -.01, -.01])))
        current = initial._replace(data=data, ticks=initial.ticks+1)
        closer = e._native_transition(initial, current, initial.data, sample, data, sample)
        distance = jp.linalg.norm(jp.maximum(jp.abs(data.qpos[:, :3]-center)-sizes, 0.), axis=1)
        np.testing.assert_allclose(closer.metrics["reward_root_region_progress"], 10.*(expected-distance))
        np.testing.assert_allclose(closer.reward-static.reward, 10.*(expected-distance))
        self.assertFalse(np.any(closer.success))
        np.testing.assert_array_equal(closer.data.eq_active, initial.data.eq_active)
        np.testing.assert_array_equal(closer.data.qpos[:, 3:], initial.data.qpos[:, 3:])
        np.testing.assert_array_equal(closer.reference, initial.reference)
        np.testing.assert_array_equal(closer.commands, initial.commands)
        held = self.advance(e, closer, sample)
        np.testing.assert_array_equal(held.metrics["reward_root_region_progress"], 0.)
        current = held._replace(data=initial.data, ticks=held.ticks+1)
        away = e._native_transition(held, current, held.data, sample, initial.data, sample)
        np.testing.assert_allclose(away.metrics["reward_root_region_progress"], -10.*(expected-distance))
        # Reset remeasures the prepared physical state, not a zero potential or a bonus.
        e._reset_pool = jp.array([0])
        reset = jax.jit(e._reset_done)(closer._replace(done=jp.ones(2, bool)))
        outside, excess = e._geometry_distances(e.forward(reset.data), reset.moving)
        np.testing.assert_array_equal(reset.metrics["root_region_outside_distance_m"], outside)
        np.testing.assert_array_equal(reset.metrics["reach_excess_m"], excess)
        np.testing.assert_array_equal(reset.metrics["episode_return"], 0.)
        np.testing.assert_array_equal(self.advance(e, reset, sample).metrics["reward_root_region_progress"], 0.)
        e.task_data["root_region_required"] = jp.zeros(2, bool)
        free = e._make_state(s.start_index, s.key, s.episode, prepared=True)
        data = free.data.replace(qpos=free.data.qpos.at[:, :3].add(.3))
        current = free._replace(data=data, ticks=free.ticks+1)
        unconstrained = e._native_transition(free, current, free.data, sample, data, sample)
        np.testing.assert_array_equal(unconstrained.metrics["root_region_outside_distance_m"], 0.)
        np.testing.assert_array_equal(unconstrained.metrics["reward_root_region_progress"], 0.)

    def test_hard_failure_overwrites_closing_geometry_potentials_and_resets_do_not_farm_reach(self):
        e, s, sample = self.fixture("prepare")
        e.task_data["root_region_centers"] = e._bank_qpos[:2, :3]-jp.array([.1, 0., 0.])
        e.task_data["root_region_sizes"] = jp.ones((2, 3))*.01
        e.task_data["root_region_required"] = jp.ones(2, bool)
        target = e.task_data["target_positions"]+.04*e.task_data["target_normals"]
        ids = e._reach_joints[s.moving]
        anchors = s.data.xanchor.at[jp.arange(2), ids].set(target-jp.array([.8, 0., 0.]))
        e._blank_data = e._blank_data.replace(xanchor=anchors)
        initial = e._make_state(s.start_index, s.key, s.episode, prepared=True)
        data = initial.data.replace(qpos=initial.data.qpos.at[:, 0].add(-.02),
            xanchor=anchors.at[jp.arange(2), ids, 0].add(.05))
        for code in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13):
            current = initial._replace(data=data, ticks=initial.ticks+1, failure=jp.full(2, code))
            failed = e._native_transition(initial, current, initial.data, sample, data, sample)
            np.testing.assert_array_equal(failed.reward, -100.)
            np.testing.assert_array_equal(failed.failure, code)
            np.testing.assert_array_equal(failed.metrics["reward_root_region_progress"], 0.)
            np.testing.assert_array_equal(failed.metrics["reward_reach_progress"], 0.)
            self.assertTrue(np.all(failed.metrics["reach_excess_m"] < initial.metrics["reach_excess_m"]))
        e._reset_pool = jp.array([0])
        reset = jax.jit(e._reset_done)(failed)
        np.testing.assert_array_equal(reset.metrics["reward_reach_progress"], 0.)
        self.assertTrue(np.all(reset.metrics["reach_excess_m"] > 0.))
        np.testing.assert_array_equal(self.advance(e, reset, sample).metrics["reward_reach_progress"], 0.)

    def test_necessary_sphere_and_backtracked_mapper_cannot_qualify_full_destination(self):
        for operation in ("prepare", "unload", "release"):
            e, s, sample = self.fixture(operation)
            # Inside the former 1.1m sphere, but beyond either arm's full reach.
            target = e._bank_qpos[:2, :3]+jp.array([.9, 0., .2])
            e.task_data["target_positions"] = target
            np.testing.assert_array_equal(e._target_endpoint_feasible(s.data, s.reference, s.start_index, s.moving), False)
            state = s
            if operation == "unload":
                state = self.advance(e, state, sample)
                sample = sample._replace(hand_load=sample.hand_load*.5)
            elif operation == "release":
                sample = self.detached(s, sample)
            result = self.run_intervals(e, state, sample, 251)
            self.assertTrue(np.all(result.metrics["target_necessary_feasible"]))
            self.assertFalse(np.any(result.metrics["target_reference_feasible"] | result.metrics["task_qualified"]))
            np.testing.assert_array_equal(result.metrics["task_ticks"], 0)
            np.testing.assert_array_equal(result.failure, 0)
            final = self.advance(e, result._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
            np.testing.assert_array_equal(final.failure, 14)
            self.assertTrue(all(row["physical_valid"] and not row["task_success"] for row in e.metric_summary(final)))
            if operation == "prepare":
                e._refresh_feedforward = lambda state, grip: state
                command = s._replace(commands=s.commands.at[:, 4].set(1.))
                with patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
                    mapped = jax.jit(e._native)(command, jp.zeros((2, 9)))
                self.assertTrue(np.all(mapped.metrics["mapper_valid"]))
                self.assertTrue(np.all(mapped.metrics["mapper_valid_fraction"] < 1.))
                bad_rotation = s.data.replace(xmat=s.data.xmat.at[:, e.root_body, 0, 0].set(1.1))
                np.testing.assert_array_equal(e._target_endpoint_feasible(bad_rotation, s.reference, s.start_index, s.moving), False)

    def test_rest_root_region_offset_start_must_acquire_and_both_epochs_must_remain_inside(self):
        e, s, sample = self.fixture("rest")
        center = np.asarray(e._bank_qpos[0, :3]).tolist()
        region = dict(center_m3=center, half_size_m3=[.05, .06, .012])
        e.tasks = [self.task("rest") | dict(root_region=region)]*2
        e.task_data = task_arrays(e.tasks, self.document, e.holds, xp=jp)
        offset = e._make_state(jp.array([0, 2]), s.key, s.episode, prepared=True)
        ready = self.run_intervals(e, offset, sample, 251)
        np.testing.assert_array_equal(ready.ready_ticks, 250)
        np.testing.assert_array_equal(ready.metrics["task_qualified"], [True, False])
        np.testing.assert_allclose(offset.obs[:, 628:631], [[0., 0., 0.], [0., 0., -.02]], atol=1e-7)
        np.testing.assert_allclose(offset.obs[:, 631:634], [[.05, .06, .012]]*2)
        np.testing.assert_array_equal(offset.obs[:, 635], 1.)
        inside = ready.data.replace(qpos=ready.data.qpos.at[:, :3].set(jp.asarray(center)))
        acquired = ready._replace(data=inside)
        qualified = self.run_intervals(e, acquired, sample, 251)
        self.assertTrue(np.all(qualified.metrics["task_qualified"]))
        outside = inside.replace(qpos=inside.qpos.at[:, 2].add(.013))
        for pre, end in ((outside, inside), (inside, outside)):
            current = qualified._replace(data=end, ticks=qualified.ticks+1)
            broken = e._native_transition(qualified, current, pre, sample, end, sample)
            np.testing.assert_array_equal(broken.metrics["task_ticks"], 0)
        # Root-region-free rest is not secretly tied to the cold/root height.
        free, state, measured = self.fixture("rest")
        shifted = state._replace(data=state.data.replace(qpos=state.data.qpos.at[:, 2].add(.1)))
        self.assertTrue(np.all(self.run_intervals(free, shifted, measured, 251).metrics["task_qualified"]))

    def test_recovery_uses_explicit_root_region_not_prospective_target_reachability(self):
        e, s, sample = self.fixture("recovery")
        center = e._bank_qpos[:2, :3]
        e.task_data["root_region_centers"] = center
        e.task_data["root_region_sizes"] = jp.tile(jp.array([.05, .06, .012]), (2, 1))
        e.task_data["root_region_required"] = jp.ones(2, bool)
        e.task_data["target_positions"] += 5.
        ready = self.run_intervals(e, s, sample, 251)
        self.assertTrue(np.all(ready.metrics["task_qualified"]))
        self.assertFalse(np.any(ready.metrics["target_reference_feasible"]))
        outside = ready._replace(data=ready.data.replace(qpos=ready.data.qpos.at[:, 2].add(.013)))
        np.testing.assert_array_equal(self.advance(e, outside, sample).metrics["task_ticks"], 0)

    def test_edge_requires_representative_filtered_load_outer_band_and_correct_side_without_yaw_gate(self):
        for limb, side in (("LEFT_FOOT", "medial"), ("RIGHT_FOOT", "medial"),
                           ("LEFT_FOOT", "lateral"), ("RIGHT_FOOT", "lateral")):
            e, s, sample = self.edge_fixture(limb, side)
            foot = LIMBS.index(limb)-2
            first = self.advance(e, s, sample)
            np.testing.assert_array_equal(first.metrics["edge_window_s"], 0.)
            short = self.run_intervals(e, first, sample, 249)
            np.testing.assert_allclose(short.metrics["edge_window_s"], .498)
            self.assertFalse(np.any(short.metrics["edge_qualified"]))
            ready = self.advance(e, short, sample)
            np.testing.assert_allclose(ready.metrics["edge_window_s"], .5)
            self.assertTrue(np.all(ready.metrics["edge_qualified"]))
            np.testing.assert_allclose(ready.metrics["edge_min_sole_load_N"], .15*e.mass*9.81+1.)
            np.testing.assert_allclose(ready.metrics["edge_fraction_min"], .8)
            np.testing.assert_allclose(ready.metrics["edge_centroid_min"], .75)
            low = sample._replace(sole_normal_load=sample.sole_normal_load.at[:, foot].set(5.01))
            # The same >5N support gate is valid rest, but not representative edging.
            low = low._replace(foot_force=low.foot_force.at[jp.arange(2), foot, s.source[:, foot+2]].set(5.01))
            result = self.advance(e, ready, low)
            self.assertTrue(np.all(result.metrics["task_qualified"]))
            self.assertFalse(np.any(result.metrics["edge_qualified"]))
            sign = (1. if foot == 0 else -1.)*(1. if side == "medial" else -1.)
            band = 5 if side == "medial" else 6
            inner_half = sample._replace(foot_patch=sample.foot_patch.at[:, foot, 0].set(sign*.55).at[:, foot, band].set(0.))
            self.assertFalse(np.any(self.advance(e, ready, inner_half).metrics["edge_qualified"]))
            wrong_side = sample._replace(foot_patch=sample.foot_patch.at[:, foot, 0].multiply(-1.))
            self.assertFalse(np.any(self.advance(e, ready, wrong_side).metrics["edge_qualified"]))
            yaw = jp.asarray(rest_math.RestGpuTests.rotation("z", 1.2))
            turned = ready._replace(data=ready.data.replace(geom_xmat=ready.data.geom_xmat.at[:, e.effector_geoms[foot+2]].set(yaw)))
            self.assertTrue(np.all(self.advance(e, turned, sample).metrics["edge_qualified"]))
            json.dumps(e.metric_summary(ready), allow_nan=False)

    def test_edge_both_samples_continuous_window_minima_and_separate_final_report(self):
        e, s, sample = self.edge_fixture()
        ready = self.run_intervals(e, s, sample, 251)
        cases = (sample._replace(sole_normal_load=sample.sole_normal_load.at[:, 0].set(5.01)),
            sample._replace(foot_patch=sample.foot_patch.at[:, 0, 7].set(0.)),
            sample._replace(foot_patch=sample.foot_patch.at[:, 0, 5].set(.699)),
            sample._replace(foot_patch=sample.foot_patch.at[:, 0, 0].set(.499)),
            sample._replace(foot_patch=sample.foot_patch.at[:, 0, 0].set(jp.nan)),
            sample._replace(foot_slip=sample.foot_slip.at[:, 1, 3].set(.01001)),
            sample._replace(hand_rows=sample.hand_rows.at[:, 0].set(0)),
            sample._replace(bad_contact=jp.ones(2, bool)))
        for bad in cases:
            for a, b in ((bad, sample), (sample, bad)):
                result = self.advance(e, ready, a, end=b)
                self.assertFalse(np.any(result.metrics["edge_qualified"]))
                np.testing.assert_array_equal(result.metrics["edge_window_s"], 0.)
                np.testing.assert_allclose(result.metrics["edge_window_max_s"], .5)
                np.testing.assert_array_equal(result.metrics["edge_min_sole_load_N"], 0.)
        lower = sample._replace(sole_normal_load=sample.sole_normal_load.at[:, 0].add(-.5),
            foot_patch=sample.foot_patch.at[:, 0, 5].set(.75).at[:, 0, 0].set(.6))
        result = self.advance(e, ready, sample, end=lower)
        np.testing.assert_allclose(result.metrics["edge_min_sole_load_N"], .15*e.mass*9.81+.5)
        np.testing.assert_allclose(result.metrics["edge_fraction_min"], .75)
        np.testing.assert_allclose(result.metrics["edge_centroid_min"], .6)
        final = self.advance(e, ready._replace(ticks=jp.full(2, e.horizon_ticks-1)), cases[0])
        row = e.metric_summary(final)[0]
        self.assertTrue(row["task_success"] and row["physical_valid"])
        self.assertFalse(row["edge_qualified"])
        # Conversely, a missed root region does not erase measured edge evidence.
        e.task_data["root_region_required"] = jp.ones(2, bool)
        e.task_data["root_region_centers"] = jp.zeros((2, 3))
        e.task_data["root_region_sizes"] = jp.ones((2, 3))*.001
        outside = self.advance(e, ready._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
        np.testing.assert_array_equal(outside.failure, 14)
        self.assertTrue(np.all(outside.metrics["edge_qualified"]))
        self.assertFalse(np.any(outside.success))

    def test_transfer_requires_measured_separation_correct_hold_distance_and_clocks(self):
        for moving, count in (((0, 1), 251), ((2, 3), 1001)):
            e, s, sample = self.fixture(moving=moving)
            target = e.task_data["target_ids"]
            separated = self.advance(e, s, self.detached(s, sample))
            self.assertTrue(np.all(separated.metrics["source_separated"]))
            world, limb = jp.arange(2), s.moving
            points = separated.data.site_xpos.at[world, e.effectors[limb]].set(
                separated.data.site_xpos[world, e.hold_sites[limb, target[world, limb]]])
            separated = separated._replace(data=separated.data.replace(site_xpos=points))
            # Neither a positive nor a negative kinematic label is landing evidence.
            e._target_endpoint_feasible = lambda *args: jp.zeros(2, bool)
            if moving == (0, 1):
                landed = sample._replace(hand_hold=sample.hand_hold.at[world, limb].set(target[world, limb]))
            else:
                force = sample.foot_force.at[world, limb-2].set(0.).at[world, limb-2, target[world, limb]].set(20.)
                landed = sample._replace(foot_force=force)
            # Correct coordinates/commands without actual target contact fail.
            fake = self.run_intervals(e, separated, sample, count)
            self.assertFalse(np.any(fake.success))
            short = self.run_intervals(e, separated, landed, count-1)
            self.assertFalse(np.any(short.success))
            final = self.advance(e, short, landed)
            self.assertTrue(np.all(final.success))
            self.assertTrue(np.all(final.ticks < e.horizon_ticks))
            np.testing.assert_array_equal(final.source, s.source)
            np.testing.assert_array_equal(final.commands, s.commands)
            np.testing.assert_array_equal(final.moving, s.moving)
            self.assertFalse(e.metric_summary(final)[0]["completed_horizon"])
            # Actual target equality/load alone does not manufacture release.
            no_release = self.run_intervals(e, s._replace(data=separated.data), landed, count)
            self.assertFalse(np.any(no_release.success))
            too_far = separated._replace(data=separated.data.replace(site_xpos=points.at[world, e.effectors[limb], 0].add(.0101)))
            self.assertFalse(np.any(self.run_intervals(e, too_far, landed, count).success))

    def test_foot_loading_and_stable_goal_clocks_match_native_concurrently_at_frozen_boundaries(self):
        from scripts import contact_task_native as native

        with patch.object(native, "_backend", side_effect=AssertionError("No Native owner")), \
                patch.object(native, "_load_bank", side_effect=AssertionError("No account access")):
            for pattern in ("stable", "initially_unstable", "initially_outside_region"):
                e, initial, sample = self.landed_foot_fixture(root_region=pattern == "initially_outside_region")
                root = initial.data.qpos[:, :3]
                def interval(state, index):
                    early = index < 750
                    velocity = jp.where(early & (pattern == "initially_unstable"), .2, 0.)
                    offset = jp.where(early & (pattern == "initially_outside_region"), .02, 0.)
                    data = state.data.replace(qvel=jp.zeros_like(state.data.qvel).at[:, 6].set(velocity),
                        qpos=state.data.qpos.at[:, :3].set(root.at[:, 2].add(offset)))
                    current = state._replace(data=data, ticks=state.ticks+1)
                    after = e._native_transition(state, current, data, sample, data, sample)
                    values = {key: after.metrics[key] for key in ("landing_samples", "landing_window_s",
                        "task_ticks", "task_window_s", "target_acquired", "task_qualified")}
                    return after, values
                # Pure evidence updates continue after qualification to compare
                # all boundary predicates; actual terminal step freezing is tested separately.
                _, history = jax.jit(lambda s: jax.lax.scan(interval, s, jp.arange(1251)))(initial)
                history = {key: np.asarray(value) for key, value in history.items()}
                all_ids = jp.concatenate((sample.hand_hold, jp.argmax(sample.foot_force, axis=2)), axis=1)
                all_supports = np.asarray(e._support_parts(sample, all_ids, initial.stamina, e._gap(initial.data, all_ids)))
                for world in range(2):
                    ids = np.asarray(all_ids[world])
                    measured = dict(support_valid=all_supports[world], finite=True, unintended_contacts=[], slip_valid=True,
                        loaded_contacts_valid=bool(e._sample_valid(sample)[world]),
                        active_hold_ids=[e.holds[int(h)] for h in ids],
                        loads_N=np.r_[np.asarray(sample.hand_load[world]), np.sum(sample.foot_force[world], axis=1)],
                        resultant_N=np.linalg.norm(sample.external_world[world], axis=1),
                        source_gap_m=np.full(4, .001), collision_counts=np.asarray(sample.assembled_contacts[world]),
                        assembled_counts=np.asarray(sample.assembled_contacts[world]),
                        hand_active_counts=np.asarray(sample.hand_active[world]), hand_rows=np.asarray(sample.hand_rows[world]),
                        sole_loads_N=np.asarray(sample.sole_normal_load[world]), target_distance_m=0.,
                        target_reference_feasible=False)
                    evidence = dict(released=True, baseline_N=0., landing_ticks=0, task_ticks=0)
                    for count in range(1, 1252):
                        early = count <= 750
                        measured["root_position"] = np.asarray(root[world])+[0., 0., .02 if early and pattern == "initially_outside_region" else 0.]
                        stable = not (early and pattern == "initially_unstable")
                        evidence = native.update_evidence(e.tasks[world], evidence, measured, measured, stable)
                        if count not in (50, 51, 1000, 1001, 1250, 1251):
                            continue
                        self.assertEqual(history["landing_samples"][count-1, world], evidence["landing_ticks"])
                        self.assertAlmostEqual(history["landing_window_s"][count-1, world], evidence["landing_window_s"], places=6)
                        self.assertEqual(history["task_ticks"][count-1, world], evidence["task_ticks"])
                        self.assertAlmostEqual(history["task_window_s"][count-1, world], evidence["task_window_s"], places=6)
                        self.assertEqual(bool(history["target_acquired"][count-1, world]), evidence["acquired"])
                        self.assertEqual(bool(history["task_qualified"][count-1, world]), evidence["task_qualified"])
                    for count in (1000, 1001, 1250, 1251):
                        self.assertEqual(bool(history["task_qualified"][count-1, world]), count >= 1001)
                    self.assertFalse(history["target_acquired"][49, world])
                    self.assertTrue(history["target_acquired"][50, world])

    def test_foot_contact_break_restarts_loading_but_instability_only_restarts_final_stable_window(self):
        e, initial, sample = self.landed_foot_fixture()
        loaded = self.run_intervals(e, initial, sample, 1000)
        np.testing.assert_array_equal(loaded.metrics["landing_samples"], 1000)
        self.assertFalse(np.any(loaded.success))
        unstable = self.advance(e, loaded, sample, velocity=.2)
        np.testing.assert_array_equal(unstable.metrics["landing_samples"], 1001)
        np.testing.assert_allclose(unstable.metrics["landing_window_s"], 2.)
        np.testing.assert_array_equal(unstable.metrics["task_ticks"], 0)
        np.testing.assert_array_equal(unstable.ready_ticks, 0)
        self.assertFalse(np.any(unstable.success))
        short = self.run_intervals(e, unstable, sample, 250)
        np.testing.assert_allclose(short.metrics["task_window_s"], .498)
        self.assertFalse(np.any(short.success))
        recovered = self.advance(e, short, sample)
        np.testing.assert_allclose(recovered.metrics["task_window_s"], .5)
        self.assertTrue(np.all(recovered.success))
        world, foot = jp.arange(2), initial.moving-2
        broken = sample._replace(foot_force=sample.foot_force.at[world, foot].set(0.))
        for applied, endpoint in ((broken, sample), (sample, broken)):
            lost = self.advance(e, loaded, applied, end=endpoint)
            np.testing.assert_array_equal(lost.metrics["landing_samples"], 0)
            np.testing.assert_array_equal(lost.metrics["landing_window_s"], 0.)
            np.testing.assert_array_equal(lost.metrics["task_ticks"], 0)
            np.testing.assert_array_equal(lost.metrics["target_acquired"], False)
            self.assertFalse(np.any(lost.success))
        restarted = self.run_intervals(e, lost, sample, 1000)
        self.assertFalse(np.any(restarted.success))
        self.assertTrue(np.all(self.advance(e, restarted, sample).success))
        missing_required = sample._replace(hand_active=sample.hand_active.at[:, 0].set(0),
            hand_rows=sample.hand_rows.at[:, 0].set(0), hand_hold=sample.hand_hold.at[:, 0].set(-1))
        failed = self.advance(e, loaded, sample, end=missing_required)
        np.testing.assert_array_equal(failed.failure, 13)
        np.testing.assert_array_equal(failed.metrics["landing_samples"], 0)
        self.assertFalse(np.any(failed.success))

    def test_original_failures_never_cleared_metrics_include_failed_motion(self):
        e, s, sample = self.fixture("rest")
        for code in range(1, 14):
            result = self.advance(e, s, sample, failure=code, torque=.5, velocity=.02)
            np.testing.assert_array_equal(result.failure, 0 if code == 9 else code)
            if code != 9:
                np.testing.assert_array_equal(result.reward, -100.)
                self.assertFalse(np.any(result.success))
            self.assertTrue(np.all(result.metrics["phase_work_J"].sum(axis=1) > 0.))
            np.testing.assert_allclose(result.metrics["phase_group_torque_squared_Nm2_s"].sum(axis=1),
                jp.tile(jp.array([10., 12., 3., 25.])*.25*e.dt, (2, 1)))
        lost = sample._replace(hand_rows=sample.hand_rows.at[:, 0].set(2))
        np.testing.assert_array_equal(self.advance(e, s, lost).failure, 13)
        broken = self.advance(e, s, sample, failure=11)._replace(operational_abort=jp.ones(2, bool))
        result = self.advance(e, broken, sample, failure=11)
        np.testing.assert_array_equal(result.failure, 11)
        json.dumps(e.metric_summary(result), allow_nan=False)

    def test_select_freezes_extra_trees_data_and_camera_no_rerender(self):
        e, s, sample = self.fixture("rest")
        candidate = self.advance(e, s, sample)
        candidate = candidate._replace(commands=candidate.commands+1., episode=candidate.episode+1)
        selected = jax.jit(e._select)(jp.array([True, False]), candidate, s)
        for before, after in zip(jax.tree.leaves(s), jax.tree.leaves(selected)):
            np.testing.assert_array_equal(before[0], after[0])
        e._native = lambda state, action: self.advance(e, state, sample)
        stepped = jax.jit(e._step)(s._replace(done=jp.array([True, False])), jp.zeros((2, 9)))
        np.testing.assert_array_equal(stepped.metrics["intervals"], [0, e.decimation])
        for name in ("actor_bounds_min_world_m", "actor_bounds_max_world_m", "landmarks_world_m"):
            np.testing.assert_array_equal(stepped.metrics[name][0], s.metrics[name][0])
        points = stepped.metrics["landmarks_world_m"]
        self.assertTrue(np.all(points >= stepped.metrics["actor_bounds_min_world_m"][:, None]))
        self.assertTrue(np.all(points <= stepped.metrics["actor_bounds_max_world_m"][:, None]))

    def test_train_only_reset_pool_and_only_reset_keys_advance(self):
        e, s, _ = self.fixture()
        e.train_only, e._reset_pool = True, jp.array([0, 1])
        s = s._replace(metrics=dict(s.metrics, terminal_failure_counts=jp.zeros((2, 15), jp.int32)))
        s = s._replace(done=jp.array([True, False]))
        result = jax.jit(e._reset_done)(s)
        self.assertIn(int(result.start_index[0]), (0, 1))
        np.testing.assert_array_equal(result.key[1], s.key[1])
        np.testing.assert_array_equal(result.episode, [1, 0])
        np.testing.assert_array_equal(result.commands[0], [0., 0., 0., 0., 0., 0., 0., 1., 0.])
        np.testing.assert_array_equal(result.reference, e._bank_qpos[result.start_index, 7:])
        aborted = s._replace(operational_abort=jp.ones(2, bool))
        unchanged = jax.jit(e._reset_done)(aborted)
        np.testing.assert_array_equal(unchanged.key, s.key)

    def test_training_terminal_failures_count_before_reset_without_counting_frozen_or_aborted_rows(self):
        e, _, _ = self.fixture()
        e.train_only = True
        s = e._make_state(jp.array([0, 1]), jax.random.split(jax.random.PRNGKey(7), 2), jp.zeros(2, jp.int32), prepared=True)
        s = s._replace(done=jp.ones(2, bool), failure=jp.array([13, 14]))
        reset = jax.jit(e._reset_done)
        after = reset(s)
        self.assertFalse(np.any(after.done))
        np.testing.assert_array_equal(after.metrics["terminal_failure_counts"][:, 13:15], [[1, 0], [0, 1]])
        again = reset(after)
        np.testing.assert_array_equal(after.metrics["terminal_failure_counts"], again.metrics["terminal_failure_counts"])
        terminal = after._replace(done=jp.ones(2, bool), failure=jp.array([0, 13]), operational_abort=jp.array([False, True]))
        result = reset(terminal)
        np.testing.assert_array_equal(result.metrics["terminal_failure_counts"], after.metrics["terminal_failure_counts"])

    def test_measure_counts_zero_force_nonhold_contacts_and_sole_bottom_load(self):
        e, s, sample = self.fixture()
        del e.__dict__["measure"]
        e.hold_geoms = jp.arange(10, 18)
        e.foot_normals = jp.tile(jp.array([0., 0., 1.]), (8, 1))
        # Bottom, side/top, zero-force actor collision, padded inactive contact.
        pool = S(contact__geom=jp.array([[2, 11], [3, 13], [0, 99], [1, 12]]),
            contact__worldid=jp.array([0, 0, 1, 1]), nacon=jp.array([3]),
            contact__efc_address=jp.array([[0], [4], [-1], [8]]), nefc=jp.array([8, 0]),
            efc__force=jp.array([[2., 2., 2., 2., 5., 5., 5., 5., 0., 0., 0., 0.], [0.]*12]),
            contact__dim=jp.ones(4, jp.int32)*3, contact__friction=jp.ones((4, 5)),
            contact__frame=jp.tile(jp.eye(3), (4, 1, 1)).at[:, 0].set(jp.array([0., 0., -1.])),
            contact__pos=jp.array([[0., 0., -.02], [0., 0., .02], [0., 0., 0.], [0., 0., 0.]]))
        data = S(_impl=pool, geom_xpos=jp.zeros((2, 4, 3)), geom_xmat=jp.tile(jp.eye(3), (2, 4, 1, 1)))
        with patch.object(GpuClimbingEnv, "measure", return_value=Measurements(*sample[:len(Measurements._fields)])):
            result = e.measure(data, s.assigned, s.goals, s.moving)
        np.testing.assert_array_equal(result.assembled_contacts, [[0, 0, 1, 1], [1, 0, 0, 0]])
        np.testing.assert_array_equal(result.sole_normal_load, [[8., 0.], [0., 0.]])

    def test_constructor_contract_and_arguments_with_fake_base_and_preparation(self):
        original, _, _ = self.fixture()
        bank = dict(original.bank)
        calls = []
        def base(env, **kwargs):
            calls.append(kwargs)
            preserved = dict(env.__dict__)
            env.__dict__.update(original.__dict__)
            env.__dict__.update(preserved)
            env.contracts, env.identity = {}, copy.deepcopy(original.identity)
            env.nworld, env.decimation, env.decision_dt = kwargs["nworld"], kwargs["decimation"], .002*kwargs["decimation"]
            env.starts = original.starts
            env._source_equalities = original._bank_equalities
            env.source_admission = []
            env.observation_size = 500
            env.observation_layout = {"qpos": [0, 32]}
            env.tasks = [self.task()]
            env.task_ids = ["a"*64]
            env.task_data = task_arrays(env.tasks*2, self.document, HOLD_ORDER, xp=jp)
        def prepare(env):
            env.prep_report = [dict(id=s["id"], prep_valid=True) for s in env.starts]
        with patch.object(GpuClimbingEnv, "__init__", base), patch.object(GpuContactTaskEnv, "_prepare_starts", prepare):
            env = GpuContactTaskEnv(nworld=2, bank=bank, tasks=[self.task()], train_only=True)
            braked = GpuContactTaskEnv(nworld=2, bank=bank, tasks=[self.task()], train_only=True, controller="task_space_brake")
        self.assertEqual(braked.contracts["abi"], "contact_task_brake_motor_v1")
        self.assertEqual(braked.action_size, 10)
        self.assertEqual(braked.contracts["controller"], controller_contract(env.contracts["controller"]))
        self.assertEqual(braked.contracts["observation"], env.contracts["observation"])
        self.assertEqual(env.contracts["abi"], ABI)
        self.assertEqual(env.contracts["observation"]["id"], OBSERVATION_VERSION)
        self.assertEqual(env.contracts["observation"]["size"], 636)
        self.assertEqual(env.observation_layout["root_goal_delta"], [628, 631])
        self.assertEqual(env.observation_layout["root_half_size"], [631, 634])
        self.assertEqual(env.observation_layout["target_reference_feasible"], [634, 635])
        self.assertEqual(env.observation_layout["root_region_required"], [635, 636])
        self.assertEqual(env.action_size, 9)
        self.assertEqual(env.contracts["preparation_intervals_per_start"], PREPARATION_INTERVALS)
        self.assertIn("ctrl", env.contracts["prepared_state_fields"])
        self.assertEqual(env.contracts["controller"]["gain_scale"], 1.)
        self.assertEqual(env.contracts["controller"]["reference_velocity_scale"], 0)
        self.assertEqual(env.contracts["controller"]["effective_hinge_authority_rad_s"], .125)
        np.testing.assert_array_equal(env._reach_joints, [MOTOR_NAMES.index(side+"_"+name)
            for name in ("shoulder_pitch", "hip_pitch") for side in ("left", "right")])
        self.assertEqual(env.contracts["reward_spec"]["root_region_progress_per_m"], 10.)
        from scripts.contact_task_policy import reward_descriptor
        self.assertEqual(env.contracts["reward_spec"], reward_descriptor())
        self.assertEqual(env.contracts["reward_spec"]["reach_progress_per_m"], 30.)
        self.assertEqual(env.contracts["reward_spec"]["hand_reach_interval_m"], [.04, .58])
        self.assertAlmostEqual(env.contracts["reward_spec"]["foot_outer_reach_m"],
            .42+np.hypot(.4, .02)+np.hypot(.09, .025))
        self.assertEqual(env.contracts["transfer_clocks"]["foot_loading_s"], 2.)
        self.assertEqual(env.contracts["transfer_clocks"]["foot_acquisition_s"], .1)
        self.assertEqual(env.contracts["transfer_clocks"]["minimum_stable_task_window_s"], .5)
        self.assertIs(env.contracts["transfer_clocks"]["concurrent"], True)
        self.assertNotIn("model_xml_sha256", env.contracts["network_contract"])
        self.assertEqual(env.contracts["effort_reward"], "none_no_universal_effort_or_arm_penalty")
        self.assertEqual(env.identity["source_preload_scope"], env.contracts["source_preload_scope"])
        np.testing.assert_array_equal(env.contracts["target_frames"]["position_m"], env.task_data["target_positions"])
        self.assertEqual(calls[0]["task"], "command")
        self.assertEqual(calls[0]["collision_mode"], "native")
        self.assertIs(calls[0]["warm_start"], False)
        self.assertEqual(calls[0]["fixture"], "symmetric_slope15")
        self.assertEqual(calls[0]["factory"].func.__name__, "make_fixture")
        np.testing.assert_array_equal(env._reset_pool, [0, 1])
        for kwargs in (dict(horizon_s=60.), dict(tasks=[]), dict(controller="stance"), dict(train_only=1), dict(nworld=True)):
            options = dict(nworld=2, bank=bank, tasks=[self.task()]) | kwargs
            with self.assertRaises(ValueError):
                GpuContactTaskEnv(**options)

    def test_source_startup_original_columns_forward_only_once_per_start(self):
        e, _, _ = self.fixture()
        physical = ClimberProfile("baseline")
        e.bank = dict(schema="contact_task_bank_v1", fixture="symmetric_slope15",
            model_xml_sha256=e.identity["model_xml_sha256"], physical_parameters=physical.to_dict(),
            fixture_metadata=dict(scene=self.document, profile_sha256=hashlib.sha256(json.dumps(
                physical.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()),
            layout=dict(geometry_id=geometry_id(self.document)), starts=copy.deepcopy(e.starts))
        e.tasks = [self.task("rest")]
        model = e.native
        model.actuator_gear = np.ones((25, 6))*100.
        snapshots = S(hands={}, feet={})
        for limb, hold in e.scene.start_configuration.items():
            c = S(measurement_valid=True, active=True, valid=True, region_id=hold, load=10., capacity=850.,
                supporting=True, slipping=False, support_regions=(hold,), normal_force=20.,
                tangential_speed=0., contacts=[])
            (snapshots.hands if limb.is_hand else snapshots.feet)[limb] = c
        owners, references = [], []
        def data(model):
            d = S(ctrl=np.zeros(25), qpos=np.zeros(32), eq_active=np.ones(8, bool),
                warning=[], qacc=np.zeros(31), qfrc_applied=np.zeros(31), xfrc_applied=np.zeros((4, 6)),
                qfrc_actuator=np.zeros(31), site_xpos=np.arange(12.).reshape(4, 3),
                site_xmat=np.tile(np.eye(3), (4, 1, 1)), geom_xmat=np.tile(np.eye(3), (4, 1, 1)))
            owners.append(d)
            return d
        def capture(model, d, scene, physical, qpos, contacts):
            references.append(np.array(qpos))
            d.qpos[:] = qpos
            return S(qpos=np.array(qpos)), S(contact_snapshot=lambda: snapshots)
        def forward(model, d):
            d.qfrc_actuator[6:] = d.ctrl*100.
        kp, kd = np.asarray(e.kp).copy(), np.asarray(e.kd).copy()
        with patch.object(mujoco, "MjData", side_effect=data), patch.object(mujoco, "mj_forward", side_effect=forward) as native, \
                patch("boulder_v1.gpu_contact_task_env.initialize_static_reference", side_effect=capture) as initialize, \
                patch("boulder_v1.gpu_contact_task_env._unexpected_loaded_contacts", return_value=False):
            result = e._source_startup(model, None, e.scene, physical)
        self.assertEqual(native.call_count, 3)
        self.assertEqual(initialize.call_count, 3)
        self.assertEqual(result["native_forward_solves"], 3)
        for i, d in enumerate(owners):
            np.testing.assert_array_equal(d.qpos, e.starts[i]["qpos"])
            np.testing.assert_array_equal(references[i], e.starts[i]["qpos"])
            np.testing.assert_allclose(d.qfrc_actuator[6:], e.starts[i]["preload"])
            self.assertFalse(e.source_admission[i]["dynamic_qualified"])
        np.testing.assert_array_equal(e.kp, kp)
        np.testing.assert_array_equal(e.kd, kd)
        e.bank["starts"][0]["contacts"]["LEFT_HAND"] = "reach_target"
        with self.assertRaises(ValueError):
            e._source_startup(model, None, e.scene, physical)


if __name__ == "__main__":
    unittest.main()
