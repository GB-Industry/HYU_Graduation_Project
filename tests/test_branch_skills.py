"""Guarded CPU construction/FK/algebra only, never Native source qualification.

Source IK/admission and the factory's guide loader are explicitly synthetic.
Compiled geometry, target sites and the teacher's one-step Jacobian are real.
Install reliability guards BEFORE importing this module. No reset/step is run.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

if "mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before importing branch tests")

import mujoco
import numpy as np

from boulder_v1 import branch_skills as branches, motor_cases, motor_env
from boulder_v1.motor_env import MotorEnv, ROUTE
from boulder_v1.motor_teacher import CommandGuide
from boulder_v1.natural_climbing import make_natural_fixture
from boulder_v1.native_skill_evidence import CAPABILITIES
from boulder_v1.schema import Affordance, ClimberProfile, Limb, SourceType
from boulder_v1.static_state import _integration_state


def fake_solve(model, scene, profile, seed, contacts):
    return S(qpos=tuple(seed), admitted=True, converged=True, iterations=0, reason="SYNTHETIC source IK")


class Budget:
    native_guard_installed = True

    def __init__(self):
        self.calls = []

    def charge(self, *args):
        self.calls.append(args)
        raise AssertionError("Construction must not charge execution")


class FakeGuide:
    def __init__(self, directory, **kwargs):
        self.directory = directory
        self.__dict__.update(kwargs)

    def feedforward(self, *args):
        raise AssertionError("Construction must not execute the controller")


class BranchSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("boulder_v1.contact_ik.solve_contact_pose", side_effect=fake_solve):
            cls.bundle = make_natural_fixture()

    def library(self, profile_key="train_baseline", **changes):
        profile = motor_cases.case_profile(profile_key)
        tree = ET.fromstring(branches.build_mjcf(self.bundle[2], profile))
        tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
        digest = hashlib.sha256(ET.tostring(tree, encoding="unicode").encode()).hexdigest()
        config = dict(profile=profile_key, world="train_nominal", dt=.002, episode_s=60.,
            support_feedback=True, cartesian_feedback=True, landing_load=True, event_guidance=False,
            refine_hand=False, refine_tail=False, tempo=1., source_clearance=0.,
            guide="SYNTHETIC guide, not physical evidence", guide_sha256="a" * 64,
            guide_files={"model.xml": "b" * 64})
        config.update(changes)
        return S(witnesses={"test": dict(config=config, model_sha256=digest, source_pins={},
            capabilities=tuple(getattr(profile, k) for k in CAPABILITIES))})

    def build(self, *, library=None, guide_factory=FakeGuide, **kwargs):
        geometry = S(feasible=True, classification="SYNTHETIC", to_dict=lambda: {"classification": "SYNTHETIC"})
        with patch.object(motor_cases, "make_natural_fixture", return_value=self.bundle), \
                patch.object(motor_cases, "solve_contact_pose", side_effect=fake_solve), \
                patch.object(motor_cases, "inspect_pose_geometry", return_value=geometry), \
                patch.object(branches, "CommandGuide", guide_factory):
            return branches.build_branch_owner(self.library() if library is None else library, "test", Budget(), **kwargs)

    def owner(self, route=None, mode="first_foot", scene=None):
        model, _, original_scene, profile, seed, inputs = self.bundle
        return MotorEnv(budget=Budget(), mode=mode, route=route,
            fixture_factory=lambda *a, **kw: (model, mujoco.MjData(model),
                original_scene if scene is None else scene, profile, seed.copy(), inputs))

    def transit_guide(self, *, clearance=.005, limit=.04):
        """Invent a tilted-shoe corridor using root reference metadata, not IK."""
        model, _, _, _, seed, _ = self.bundle
        data = mujoco.MjData(model)
        data.qpos[:] = seed
        mujoco.mj_kinematics(model, data)
        delta = data.site("site_step_foot_target").xpos - data.site("left_foot_site").xpos
        poses = np.tile(seed, (7, 1))
        poses[1:6, 2] += .085
        poses[3, 0] += -.05
        poses[4:6, 0] += delta[0]
        poses[2:4, int(model.joint("left_ankle_pitch").qposadr[0])] += .12
        poses[-1, :3] += delta
        guide = CommandGuide.__new__(CommandGuide)
        guide.foot_transit_clearance_m, guide.foot_transit_lift_limit_m = clearance, limit
        guide._foot_transit = None
        guide.base_model, guide.base_data = model, mujoco.MjData(model)
        guide.nominal_target_ids = branches.NOMINAL_TARGET_IDS
        guide.times = np.array([0., 1., 2., 3., 4., 5.6, 6.])
        guide.full_pose = poses
        guide.positions = poses[:, model.jnt_qposadr[model.actuator_trnid[:, 0]]]
        guide.events = [[dict(phase=p, time_s=t) for p, t in
            (("LIFT", 0.), ("THREE_POINT", 1.), ("LANDING", 5.6), ("LOAD", 6.))]]
        guide.source_clearance = 0.
        guide.tempo = 1.
        guide.event_guidance = guide.refine_hand = guide.refine_tail = False
        guide.cartesian_feedback = guide.support_feedback = guide.landing_load = True
        guide._index, guide._source_offset = 0, None
        guide.time = lambda env, future=0.: float(env.data.time) + future
        return guide

    def measured_foot(self, env, center, *, yaw=0.):
        """Explicit fake observation, not a live source or physically reached pose."""
        env.data.qpos[:] = env._seed
        env.data.qpos[int(env.model.joint("left_hip_yaw").qposadr[0])] += yaw
        scratch = mujoco.MjData(env.model)
        scratch.qpos[:] = env.data.qpos
        mujoco.mj_kinematics(env.model, scratch)
        env.data.qpos[:3] += np.asarray(center) - scratch.geom("left_foot_geom").xpos

    def test_both_choices_share_exact_world_model_source_and_never_reset_or_charge(self):
        with patch.object(MotorEnv, "reset", side_effect=AssertionError("reset forbidden")):
            original, guide, first = self.build(target_choice="original")
            alternative, other, second = self.build(target_choice="alternative")
        self.assertEqual(original.fixture_inputs["mjcf_xml"], alternative.fixture_inputs["mjcf_xml"])
        self.assertEqual(original._model_identity, alternative._model_identity)
        self.assertEqual(original.scene, alternative.scene)
        np.testing.assert_array_equal(original._seed, alternative._seed)
        self.assertEqual(first["source_sha256"], second["source_sha256"])
        self.assertEqual(first["world_sha256"], second["world_sha256"])
        self.assertEqual(first["model_xml_sha256"], second["model_xml_sha256"])
        self.assertNotEqual(first["recipe_sha256"], second["recipe_sha256"])
        self.assertEqual(original.goal, (Limb.LEFT_FOOT, "foot_target"))
        self.assertEqual(alternative.goal, (Limb.LEFT_FOOT, branches.ALTERNATIVE_TARGET))
        for env, g, manifest in ((original, guide, first), (alternative, other, second)):
            self.assertIs(env.feedforward_provider.__self__, g)
            self.assertTrue(g.support_feedback and g.cartesian_feedback and g.landing_load)
            self.assertEqual(g.nominal_target_ids, branches.NOMINAL_TARGET_IDS)
            self.assertIsNone(env.manager)
            self.assertIsNone(env.reference)
            self.assertIsNone(env.q_ref)
            self.assertTrue(env._done)
            self.assertEqual(env.data.time, 0.)
            np.testing.assert_array_equal(env.data.qpos, env.model.qpos0)
            self.assertEqual(env.budget.calls, [])
            self.assertEqual(manifest["schema"], branches.SCHEMA)
            self.assertEqual(manifest["native_steps"], 0)
            self.assertEqual(manifest["episodes"], 0)
            self.assertFalse(manifest["controller_qualified"] or manifest["physical_success"])
            self.assertGreater(min(manifest["extra_hold_seed_clearance_m"].values()), .001)
            self.assertIn("left_foot_geom", manifest["extra_hold_seed_clearance_m"])
            json.dumps(manifest, allow_nan=False)

    def test_layouts_keep_every_original_hold_and_source_and_separate_target_boxes(self):
        scene = self.bundle[2]
        for layout, delta in branches.LAYOUT_DELTAS_M.items():
            result = branches.branch_scene(scene, layout)
            self.assertEqual(result.contact_regions[:-1], scene.contact_regions)
            self.assertEqual(result.start_configuration, scene.start_configuration)
            self.assertEqual(result.walls, scene.walls)
            alt = result.region(branches.ALTERNATIVE_TARGET)
            original = scene.region("foot_target")
            np.testing.assert_allclose(np.subtract(alt.position, original.position), delta, atol=1e-15)
            self.assertEqual(alt.affordances, frozenset((Affordance.STEP,)))
            self.assertEqual(alt.half_size, original.half_size)
            self.assertEqual(alt.friction, original.friction)
            self.assertTrue(np.any(np.abs(np.subtract(alt.position, original.position)) >
                np.add(alt.half_size, original.half_size)))
            env, _, manifest = self.build(layout=layout)
            self.assertEqual(manifest["targets"][alt.id]["center_xyz_m"], alt.position)
            scratch = mujoco.MjData(env.model)
            scratch.qpos[:] = env._seed
            mujoco.mj_kinematics(env.model, scratch)
            np.testing.assert_allclose(scratch.site("site_step_" + alt.id).xpos,
                manifest["targets"][alt.id]["foot_site_xyz_m"], atol=1e-15)

    def test_capability_profiles_do_not_move_sources_or_either_target(self):
        manifests = [self.build(library=self.library(key))[2] for key in
            ("train_baseline", "train_lower_capacity", "train_compact")]
        for manifest in manifests[1:]:
            self.assertEqual(manifest["world"], manifests[0]["world"])
            self.assertEqual(manifest["world_sha256"], manifests[0]["world_sha256"])
            self.assertEqual(manifest["targets"], manifests[0]["targets"])
            self.assertEqual(manifest["source"]["contacts"], manifests[0]["source"]["contacts"])
            self.assertNotEqual(manifest["profile_sha256"], manifests[0]["profile_sha256"])
            self.assertNotEqual(manifest["model_xml_sha256"], manifests[0]["model_xml_sha256"])

    def test_extra_hold_has_real_shoe_pairs_unchanged_friction_and_no_foot_equalities(self):
        env, _, _ = self.build()
        model = env.model
        extra = model.geom("geom_" + branches.ALTERNATIVE_TARGET).id
        for shoe_name in ("left_foot_geom", "right_foot_geom"):
            shoe = model.geom(shoe_name).id
            pairs = [i for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2)) if {a, b} == {shoe, extra}]
            self.assertEqual(len(pairs), 1)
            np.testing.assert_array_equal(model.pair_friction[pairs[0]], [.9, .9, 0., 0., 0.])
        base = self.bundle[0]
        np.testing.assert_array_equal(model.actuator_gear, base.actuator_gear)
        np.testing.assert_array_equal(model.actuator_ctrlrange, base.actuator_ctrlrange)
        np.testing.assert_array_equal(model.jnt_range, base.jnt_range)
        self.assertEqual(model.neq, base.neq)
        self.assertFalse(any("foot" in model.equality(i).name for i in range(model.neq)))

    def test_invalid_factory_requests_stop_before_construction_and_never_change_library(self):
        library = self.library()
        before = deepcopy(library.witnesses)
        with patch.object(branches, "case_fixture") as fixture:
            with self.assertRaises(PermissionError):
                branches.build_branch_owner(None, None, S(native_guard_installed=False))
            for kwargs in (dict(target_choice="third"), dict(target_choice=None), dict(layout="unknown"), dict(layout=[])):
                with self.assertRaises(ValueError):
                    branches.build_branch_owner(library, "test", Budget(), **kwargs)
            for flag in ("support_feedback", "cartesian_feedback"):
                with self.assertRaisesRegex(ValueError, "maintained"):
                    branches.build_branch_owner(self.library(**{flag: False}), "test", Budget())
            fixture.assert_not_called()
        self.build(library=library)
        self.assertEqual(library.witnesses, before)
        bad = self.library()
        bad.witnesses["test"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "profile/model"):
            self.build(library=bad)
        with patch.object(mujoco, "mj_geomDistance", return_value=0.):
            with self.assertRaisesRegex(ValueError, "clearance"):
                self.build()

    def test_explicit_route_validation_checks_sources_affordances_and_sequential_occupancy(self):
        for route, mode in (((), "first_foot"), ((("LEFT_FOOT", "foot_target"),), "first_foot"),
                (((Limb.LEFT_HAND, "reach_target"),), "first_foot"), (ROUTE, "hold"), (ROUTE[:1], "route"),
                ((ROUTE[0],) * 4, "route")):
            with self.assertRaises(ValueError):
                self.owner(route, mode)
        for target in ("missing", "left_foot", "right_foot", "reach_target"):
            with self.assertRaises((ValueError, KeyError)):
                self.owner(((Limb.LEFT_FOOT, target),))
        scene = self.bundle[2]
        for bad in (replace(scene, start_configuration={}),
                replace(scene, start_configuration={**scene.start_configuration, Limb.RIGHT_FOOT: "left_foot"}),
                replace(scene, contact_regions=tuple(replace(r, source_type=SourceType.WALL)
                    if r.id == "foot_target" else r for r in scene.contact_regions))):
            with self.assertRaises(ValueError):
                self.owner(((Limb.LEFT_FOOT, "foot_target"),), scene=bad)
        custom = (ROUTE[0], (Limb.RIGHT_HAND, "reach_target"),
            (Limb.RIGHT_FOOT, "foot_target"), ROUTE[3])
        with self.assertRaisesRegex(ValueError, "occupied"):
            self.owner(custom, "route")
        self.assertEqual(self.owner(ROUTE, "route").route, ROUTE)

    def test_default_route_is_exact_legacy_and_distance_uses_actual_chosen_limb_target(self):
        default = self.owner()
        self.assertIs(default.route, ROUTE)
        chosen = self.owner(((Limb.RIGHT_FOOT, "foot_target"),))
        scratch = mujoco.MjData(chosen.model)
        scratch.qpos[:] = chosen._seed
        mujoco.mj_kinematics(chosen.model, scratch)
        expected = np.linalg.norm(scratch.site("right_foot_site").xpos - scratch.site("site_step_foot_target").xpos)
        self.assertAlmostEqual(chosen._task_distance(scratch), expected)
        self.assertNotAlmostEqual(chosen._task_distance(scratch), default._task_distance(scratch))
        alt, _, _ = self.build(target_choice="alternative")
        endpoint = mujoco.MjData(alt.model)
        endpoint.qpos[:] = alt._seed
        mujoco.mj_kinematics(alt.model, endpoint)
        self.assertAlmostEqual(alt._task_distance(endpoint), np.linalg.norm(endpoint.site("left_foot_site").xpos -
            endpoint.site("site_step_" + branches.ALTERNATIVE_TARGET).xpos))

    def test_teacher_new_id_uses_pinned_nominal_site_and_preserves_native_state_history(self):
        env, _, _ = self.build(target_choice="alternative")
        guide = CommandGuide.__new__(CommandGuide)
        guide.event_guidance = guide.refine_hand = guide.refine_tail = guide.landing_load = False
        guide.source_clearance = 0.
        guide.nominal_target_ids = branches.NOMINAL_TARGET_IDS
        guide.base_model = self.bundle[0]
        guide.base_data = mujoco.MjData(guide.base_model)
        guide.times = np.array([0., 1.])
        guide.full_pose = np.tile(env._seed, (2, 1))
        guide._index = 0
        guide.events = [[dict(phase="LIFT", time_s=0.), dict(phase="LOAD", time_s=1.)]]
        with self.assertRaises(KeyError):
            guide.base_model.site("site_step_" + branches.ALTERNATIVE_TARGET)
        env.data.qpos[:] = env._seed  # Explicit test scratch state, NOT a live source adoption.
        env.q_ref, env.qd_ref = tuple(env._seed), tuple(np.zeros(env.model.nv))
        env._separated = True  # Synthetic phase only, not measured source separation.
        before = _integration_state(env.model, env.data).tobytes()
        history = env.q_ref, env.qd_ref
        target = env._seed[env._qi].copy()
        corrected = guide.correct_world_targets(env, target, 1.)
        delta = corrected - target
        left_leg = np.array([name.startswith("left_") and any(p in name for p in ("hip", "knee", "ankle"))
            for name in env._names])
        self.assertGreater(np.max(np.abs(delta[left_leg])), 0.)
        self.assertLessEqual(np.max(np.abs(delta)), .1000000001)
        np.testing.assert_array_equal(delta[~left_leg], 0.)
        endpoint = mujoco.MjData(env.model)
        endpoint.qpos[:] = env._seed
        mujoco.mj_kinematics(env.model, endpoint)
        shift = endpoint.site("site_step_" + branches.ALTERNATIVE_TARGET).xpos - guide.base_data.site("site_step_foot_target").xpos
        desired = guide.base_data.site("left_foot_site").xpos + shift
        before_error = np.linalg.norm(endpoint.site("left_foot_site").xpos - desired)
        endpoint.qpos[env._qi] = corrected
        mujoco.mj_kinematics(env.model, endpoint)
        self.assertLess(np.linalg.norm(endpoint.site("left_foot_site").xpos - desired), before_error)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)
        self.assertEqual((env.q_ref, env.qd_ref), history)
        # At LIFT the world shift is zero; same-ID/default behaviour is identical.
        np.testing.assert_allclose(guide.correct_world_targets(env, target, 0.), target, atol=1e-14)
        nominal = self.owner()
        nominal.data.qpos[:] = nominal._seed
        nominal._separated = True
        explicit = guide.correct_world_targets(nominal, target, 1.)
        guide.nominal_target_ids = None
        np.testing.assert_array_equal(guide.correct_world_targets(nominal, target, 1.), explicit)

    def test_teacher_rejects_malformed_nominal_mapping_before_loading_bundle(self):
        for value in ((), ("foot_target",), ["foot_target"] * 3 + [None], "foot_target"):
            with self.assertRaisesRegex(ValueError, "nominal_target_ids"):
                CommandGuide("never opened", expected_sha256="", cartesian_feedback=True, nominal_target_ids=value)
        with self.assertRaisesRegex(ValueError, "nominal_target_ids"):
            CommandGuide("never opened", expected_sha256="", nominal_target_ids=branches.NOMINAL_TARGET_IDS)

    def test_teacher_constructor_checks_nominal_sites_in_the_pinned_bundle_model(self):
        content = b"SYNTHETIC pinned guide bytes, not physical evidence"
        digest = hashlib.sha256(content).hexdigest()
        moves = [dict(initial_integration_state=[0.], final_integration_state=[1.], events=[]) for _ in range(4)]
        times = np.array([0., 1.])
        positions = np.tile(self.bundle[4][self.bundle[0].jnt_qposadr[self.bundle[0].actuator_trnid[:, 0]]], (2, 1))
        for ids in (branches.NOMINAL_TARGET_IDS, (branches.ALTERNATIVE_TARGET, *branches.NOMINAL_TARGET_IDS[1:])):
            with patch("boulder_v1.motor_teacher.Path.open", side_effect=lambda *a, **kw: io.BytesIO(content)), \
                    patch("boulder_v1.motor_teacher.Path.read_text", return_value=json.dumps(dict(physical_success=True, moves=moves))), \
                    patch.object(mujoco.MjModel, "from_xml_path", return_value=self.bundle[0]), \
                    patch("boulder_v1.motor_teacher.np.load") as arrays:
                arrays.return_value.__enter__.side_effect = [dict(time_s=times, target_position=positions,
                    feedforward_Nm=np.zeros_like(positions)), dict(time_s=times, reference=np.tile(self.bundle[4], (2, 1)))]
                kwargs = dict(expected_sha256=digest, cartesian_feedback=True, nominal_target_ids=ids,
                    expected_bundle={name: digest for name in
                        ("model.xml", "dense_command_guide.npz", "legacy_command_guide.npz", "result.json")})
                if ids == branches.NOMINAL_TARGET_IDS:
                    guide = CommandGuide("synthetic", **kwargs)
                    self.assertEqual(guide.nominal_target_ids, branches.NOMINAL_TARGET_IDS)
                    self.assertIs(guide.base_model, self.bundle[0])
                else:
                    with self.assertRaises(KeyError):
                        CommandGuide("synthetic", **kwargs)

    def test_transit_validation_is_opt_in_bounded_and_precedes_any_fixture_or_guide_io(self):
        import inspect
        self.assertIsNone(inspect.signature(CommandGuide).parameters["foot_transit_clearance_m"].default)
        self.assertIsNone(inspect.signature(branches.build_branch_owner).parameters["foot_transit_clearance_m"].default)
        for kwargs in (dict(foot_transit_clearance_m=v) for v in
                (True, "0.005", 0., -.005, float("nan"), float("inf"), .04)):
            with self.assertRaises(ValueError):
                CommandGuide("never opened", expected_sha256="", cartesian_feedback=True, **kwargs)
            with patch.object(branches, "case_fixture") as fixture:
                with self.assertRaises(ValueError):
                    branches.build_branch_owner(self.library(), "test", Budget(), **kwargs)
                fixture.assert_not_called()
        for cap in (True, None, float("nan"), float("inf"), .040001, 0., .005):
            with self.assertRaises(ValueError):
                CommandGuide("never opened", expected_sha256="", cartesian_feedback=True,
                    foot_transit_clearance_m=.005, foot_transit_lift_limit_m=cap)
        with self.assertRaisesRegex(ValueError, "Cartesian"):
            CommandGuide("never opened", expected_sha256="", foot_transit_clearance_m=.005)

    def test_transit_precomputation_uses_full_rotated_shoe_and_preserves_native_state(self):
        env, _, _ = self.build(target_choice="alternative")
        guide = self.transit_guide()
        state, model = _integration_state(env.model, env.data).tobytes(), env._model_bytes()
        base_state = _integration_state(guide.base_model, guide.base_data).tobytes()
        diagnostics = guide.prepare_foot_transit(env)
        self.assertEqual([o["id"] for o in diagnostics["obstacles"]], ["foot_target"])
        self.assertGreater(diagnostics["peak_lift_m"], 0.)
        self.assertLessEqual(diagnostics["peak_lift_m"], .04)
        self.assertGreaterEqual(diagnostics["obstacles"][0]["minimum_planned_clearance_m"], .005 - 1e-12)
        self.assertFalse(diagnostics["continuous_certified"])
        self.assertLessEqual(diagnostics["sample_count"], 4096)
        self.assertLess(diagnostics["fade_not_before_s"], diagnostics["latest_fade_start_s"])
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual(env._model_bytes(), model)
        self.assertEqual(_integration_state(guide.base_model, guide.base_data).tobytes(), base_state)
        self.assertIsNone(env.q_ref)
        self.assertEqual(env.budget.calls, [])
        diagnostics["obstacles"].clear()
        self.assertEqual(len(guide.foot_transit_diagnostics["obstacles"]), 1)

    def test_original_nonintersecting_corridor_has_zero_lift_and_identical_cartesian_result(self):
        env, _, _ = self.build(target_choice="original")
        guide = self.transit_guide()
        diagnostics = guide.prepare_foot_transit(env)
        self.assertEqual(diagnostics["peak_lift_m"], 0.)
        self.assertEqual(diagnostics["obstacles"], [])
        env.data.qpos[:] = env._seed
        env._separated = True
        target = env._seed[env._qi].copy()
        for time in (.5, 2., 4., 5.6, 6.):
            env.data.time = time
            corrected = guide.correct_world_targets(env, target, time)
            guide.foot_transit_clearance_m = None
            legacy = guide.correct_world_targets(env, target, time)
            np.testing.assert_array_equal(corrected, legacy)
            guide.foot_transit_clearance_m = .005

    def test_measured_entire_foot_must_pass_before_smooth_descent_not_reference_or_center(self):
        env, _, _ = self.build(target_choice="alternative")
        guide = self.transit_guide()
        diagnostics = guide.prepare_foot_transit(env)
        earliest = diagnostics["fade_not_before_s"]
        peak = diagnostics["peak_lift_m"]
        env.q_ref = tuple(env._seed + np.r_[-.3, np.zeros(env.model.nq - 1)])
        self.measured_foot(env, (-.32, -.4, .39))  # Center passed x=-.3075, but heel/whole sole did not.
        env.data.time = earliest + .01
        self.assertAlmostEqual(guide._foot_transit_lift(env, env.data.time), peak)
        self.assertIsNone(guide.foot_transit_diagnostics["fade_start_s"])
        self.assertFalse(guide.foot_transit_diagnostics["measured_passed"])
        self.measured_foot(env, (-.36, -.4, .39), yaw=.6)  # Rotated long sole still extends across the far edge.
        env.data.time += .01
        self.assertAlmostEqual(guide._foot_transit_lift(env, env.data.time), peak)
        self.assertIsNone(guide.foot_transit_diagnostics["fade_start_s"])
        self.measured_foot(env, (-.39, -.4, .39))
        env.data.time += .02
        start = env.data.time
        self.assertAlmostEqual(guide._foot_transit_lift(env, start), peak)
        self.assertEqual(guide.foot_transit_diagnostics["fade_start_s"], start)
        end = diagnostics["phase_times_s"]["landing"]
        heights = []
        for time in np.linspace(start, end, 21):
            env.data.time = time
            heights.append(guide._foot_transit_lift(env, time))
        self.assertTrue(np.all(np.diff(heights) <= 1e-14))
        self.assertEqual(heights[-1], 0.)
        env.data.time = diagnostics["phase_times_s"]["load"]
        self.assertEqual(guide._foot_transit_lift(env, env.data.time), 0.)

    def test_transit_rejects_excess_lift_missing_fade_window_and_unsupported_box(self):
        env, _, _ = self.build(target_choice="alternative")
        guide = self.transit_guide(limit=.0051)
        with self.assertRaisesRegex(ValueError, "required lift"):
            guide.prepare_foot_transit(env)
        guide = self.transit_guide()
        guide.events[0][2]["time_s"] = 3.2
        with self.assertRaisesRegex(ValueError, "fade window"):
            guide.prepare_foot_transit(env)
        env.model.geom("geom_foot_target").type[:] = mujoco.mjtGeom.mjGEOM_SPHERE
        with self.assertRaisesRegex(ValueError, "fixed STEP boxes"):
            self.transit_guide().prepare_foot_transit(env)

    def test_positive_transit_correction_only_changes_leg_requests_not_state_or_control_history(self):
        env, _, _ = self.build(target_choice="alternative")
        guide = self.transit_guide()
        guide.prepare_foot_transit(env)
        env.data.qpos[:] = env._seed
        env.data.time = 2.5
        env._separated = True
        env.reference = S(qpos=tuple(env._seed))
        env.q_ref, env.qd_ref = tuple(env._seed), tuple(np.zeros(env.model.nv))
        state = _integration_state(env.model, env.data).tobytes()
        history = env.q_ref, env.qd_ref
        target = guide.sample(guide.positions, 2.5)
        corrected = guide.correct_world_targets(env, target, 2.5)
        action = guide.action(env)
        guide.foot_transit_clearance_m = None
        legacy = guide.correct_world_targets(env, target, 2.5)
        leg = np.array([n.startswith("left_") and any(p in n for p in ("hip", "knee", "ankle")) for n in env._names])
        self.assertGreater(np.max(np.abs(corrected[leg] - legacy[leg])), 1e-6)
        np.testing.assert_array_equal(corrected[~leg], legacy[~leg])
        self.assertLessEqual(np.max(np.abs(corrected - target)), .1000000001)
        self.assertEqual(action.shape, (26,))
        self.assertTrue(np.isfinite(action).all())
        self.assertLessEqual(np.max(np.abs(action)), 1.)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), state)
        self.assertEqual((env.q_ref, env.qd_ref), history)
        self.assertEqual(env.budget.calls, [])

    def test_transit_precompute_rejects_unbounded_phases_and_bad_reference_quaternion(self):
        env, _, _ = self.build(target_choice="alternative")
        for phase, time in (("LOAD", 100.), ("LANDING", float("nan")), ("THREE_POINT", 0.)):
            guide = self.transit_guide()
            next(e for e in guide.events[0] if e["phase"] == phase)["time_s"] = time
            with self.assertRaises(ValueError):
                guide.prepare_foot_transit(env)
        guide = self.transit_guide()
        guide.full_pose[:, 3:7] = 0.
        with self.assertRaisesRegex(ValueError, "quaternion"):
            guide.prepare_foot_transit(env)

    def test_runtime_exit_deadline_and_reentry_abort_without_state_or_reference_adoption(self):
        env, _, _ = self.build(target_choice="alternative")
        guide = self.transit_guide()
        diagnostics = guide.prepare_foot_transit(env)
        self.measured_foot(env, (-.32, -.4, .39))
        env.data.time = diagnostics["latest_fade_start_s"] + .001
        before = _integration_state(env.model, env.data).tobytes()
        with self.assertRaisesRegex(ValueError, "fade deadline"):
            guide._foot_transit_lift(env, env.data.time)
        self.assertEqual(_integration_state(env.model, env.data).tobytes(), before)
        guide.prepare_foot_transit(env)
        self.measured_foot(env, (-.39, -.4, .39))
        env.data.time = diagnostics["fade_not_before_s"]
        guide._foot_transit_lift(env, env.data.time)
        self.measured_foot(env, (-.32, -.4, .39))
        env.data.time += .02
        with self.assertRaisesRegex(ValueError, "reentered"):
            guide._foot_transit_lift(env, env.data.time)
        self.assertIsNone(env.q_ref)
        self.assertEqual(env.budget.calls, [])

    def test_transit_factory_records_geometry_recipe_and_diagnostics_without_reset(self):
        factory = lambda *args, **kwargs: self.transit_guide(clearance=kwargs["foot_transit_clearance_m"],
            limit=kwargs["foot_transit_lift_limit_m"])
        manifests = []
        for choice in ("original", "alternative"):
            env, guide, manifest = self.build(target_choice=choice, guide_factory=factory,
                foot_transit_clearance_m=.005, foot_transit_lift_limit_m=.04)
            self.assertEqual(manifest["recipe"]["foot_transit_clearance_m"], .005)
            self.assertEqual(manifest["recipe"]["foot_transit_lift_limit_m"], .04)
            self.assertEqual(manifest["recipe"]["foot_transit_source_version"], "sole_overflight_v1")
            self.assertEqual(manifest["foot_transit"], guide.foot_transit_diagnostics)
            self.assertEqual(manifest["foot_transit"]["peak_lift_m"] > 0., choice == "alternative")
            self.assertIsNone(env.reference)
            self.assertEqual(env.data.time, 0.)
            self.assertFalse(manifest["controller_qualified"])
            json.dumps(manifest, allow_nan=False)
            manifests.append(manifest)
        for key in ("model_xml_sha256", "compiled_model_sha256", "world_sha256", "source_sha256"):
            self.assertEqual(manifests[0][key], manifests[1][key])
        _, _, legacy = self.build()
        self.assertNotIn("foot_transit", legacy)
        self.assertNotIn("foot_transit_clearance_m", legacy["recipe"])
        self.assertNotEqual(manifests[0]["recipe_sha256"], legacy["recipe_sha256"])

    def test_no_execution_or_actor_imports_in_branch_factory(self):
        import ast
        tree = ast.parse(Path(branches.__file__).read_text())
        called = {node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Name))}
        self.assertFalse(called & {"mj_step", "mj_step1", "mj_step2", "reset", "execute_static_hold", "learn", "rollout"})
        self.assertFalse(set(sys.modules) & {"torch", "stable_baselines3", "sb3_contrib", "jax", "tensorflow"})
        self.assertEqual(mujoco._nonphysical_entries["mj_step"][1].violations, [])
