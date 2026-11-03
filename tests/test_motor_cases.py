"""Guarded construction tests, NOT native starts or physical qualification.

Install scripts.run_reliability_tests guards before importing this module, as for
the other motor tests. All source IK below is synthetic, including the one call
used to obtain the real nominal source geometry. Model compilation, canonical
geometry, FK, friction pairs and grip-capacity arithmetic are real and bounded.
No actor, episode initialization, native integration, training or rendering runs.
"""
import ast
from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if "mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before importing motor-case tests")

import mujoco
import numpy as np

from boulder_v1 import motor_cases as cases
from boulder_v1.contact import effective_grip_capacity
from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.natural_climbing import make_natural_fixture
from boulder_v1.schema import Affordance, ClimberProfile, Limb


def synthetic_solve(model, scene, profile, seed, contacts):
    """An intentionally invented admission flag, never a support measurement."""
    return SimpleNamespace(qpos=tuple(seed), admitted=True, converged=True,
        iterations=0, reason="SYNTHETIC source IK; no physical admission tested")


def synthetic_geometry(*args):
    return SimpleNamespace(feasible=True, classification="SYNTHETIC_CLEAR",
        to_dict=lambda: dict(feasible=True, classification="SYNTHETIC_CLEAR"))


class MotorCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(cases.PROTOCOL_PATH.read_bytes())
        # Exercise the original source-geometry construction but not its IK.
        with patch("boulder_v1.contact_ik.solve_contact_pose", side_effect=synthetic_solve) as solve:
            cls.bundle = make_natural_fixture(ClimberProfile("baseline"), .002)
            solve.assert_called_once()
        cls.scene = cls.bundle[2]
        cls.worlds = cls.protocol[cases.WORLD_BANK]
        cls.scales = cls.protocol[cases.PROFILE_BANK]

    def test_protocol_bytes_are_pinned_and_only_declared_banks_are_exposed(self):
        self.assertEqual(hashlib.sha256(cases.PROTOCOL_PATH.read_bytes()).hexdigest(), cases.PROTOCOL_SHA256)
        self.assertEqual(set(self.scales), {"train_baseline", "train_compact", "train_long_leg",
            "train_lower_capacity", "validation_proportion", "test_arm_ratio", "test_leg_ratio",
            "test_capacity", "known_longer_regression"})
        self.assertEqual(set(self.worlds), {"train_nominal", "train_bias", "train_lower",
            "validation_offset", "test_high", "test_side", "test_contact"})
        for bank, index in (("profile_only", 0), ("world_only", 1), ("joint", 0)):
            for cell in self.protocol["heldout_banks"][bank]:
                self.assertIn(cell[index], self.scales if index == 0 else self.worlds)

    def test_all_profile_values_are_relative_to_defaults_and_other_fields_are_untouched(self):
        base = ClimberProfile("baseline")
        for key, scales in self.scales.items():
            with self.subTest(profile=key):
                actual = cases.case_profile(key)
                self.assertIsInstance(actual, ClimberProfile)
                self.assertEqual(actual.name, "baseline" if key == "train_baseline" else key)
                for field in fields(base):
                    if field.name != "name":
                        self.assertEqual(getattr(actual, field.name),
                            getattr(base, field.name) * scales.get(field.name, 1.))
        self.assertEqual(cases.case_profile(), base)
        self.assertEqual(base, ClimberProfile("baseline"))

    def test_declared_train_test_and_known_regression_ratios(self):
        expected = {
            "train_compact": (.98, .98, .98, .98, 1., 1., 1.),
            "train_long_leg": (1., 1., 1.02, 1.02, 1., 1., 1.),
            "train_lower_capacity": (1., 1., 1., 1., 1., .9, .85),
            "validation_proportion": (1.01, .99, .99, 1.01, 1., .95, .9),
            "test_arm_ratio": (1.04, .97, 1., 1., 1., 1., 1.),
            "test_leg_ratio": (1., 1., .97, 1.04, 1., 1., 1.),
            "test_capacity": (1., 1., 1., 1., 1.05, .8, .65),
            "known_longer_regression": (1.05, 1.05, 1.05, 1.05, 1., 1., 1.)}
        names = ("upper_arm_length", "forearm_length", "thigh_length", "shin_length",
            "mass_scale", "strength_scale", "grip_capacity")
        base = ClimberProfile("baseline")
        for key, values in expected.items():
            actual = cases.case_profile(key)
            np.testing.assert_allclose([getattr(actual, n) / getattr(base, n) for n in names], values,
                rtol=0, atol=1e-15)

    def test_names_are_not_physical_variations_and_pure_transforms_never_construct_fixtures(self):
        with patch.object(cases, "make_natural_fixture") as fixture, \
                patch.object(cases, "solve_contact_pose") as solve, patch.object(cases, "build_mjcf") as build:
            renamed = cases.scaled_profile("label_only", {})
            self.assertEqual(replace(renamed, name="baseline"), ClimberProfile("baseline"))
            for key in self.scales:
                cases.case_profile(key)
            for world in self.worlds.values():
                cases.transform_world(self.scene, world)
            fixture.assert_not_called()
            solve.assert_not_called()
            build.assert_not_called()

    def test_invalid_profile_fields_values_and_containers_fail_closed(self):
        for scales in (None, [], (), "train_compact", {"name": 1.}, {"unknown": 1.},
                {"power_scale": 1.}, {"rom_scale": 1.}, {"torso_length": 1.},
                {"grip_fatigue_rate": 1.}, {"grip_recovery_rate": 1.}):
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                cases.scaled_profile("test", scales)
        for field in cases.PROFILE_FIELDS:
            for value in (True, False, None, "1", 1j, float("nan"), float("inf"), -float("inf"),
                    0., -.1, .4999, 1.5001, 10**1000):
                with self.subTest(field=field, value=str(value)), self.assertRaises(ValueError):
                    cases.scaled_profile("test", {field: value})
            for value in (.5, 1.5):
                cases.scaled_profile("boundary", {field: value})
        for key in (None, True, 4, [], "", " "):
            with self.assertRaises(ValueError):
                cases.scaled_profile(key, {})

    def test_all_world_positions_and_physical_parameters_match_the_protocol(self):
        for key, world in self.worlds.items():
            actual = cases.transform_world(self.scene, world)
            with self.subTest(world=key):
                self.assertEqual(actual.walls, self.scene.walls)
                self.assertEqual(actual.start_configuration, self.scene.start_configuration)
                self.assertEqual(actual.goal_regions, self.scene.goal_regions)
                self.assertEqual(actual.metadata, self.scene.metadata)
                self.assertEqual(actual.scale, self.scene.scale)
                self.assertEqual(actual.coordinate_system, self.scene.coordinate_system)
                for before, after in zip(self.scene.contact_regions, actual.contact_regions):
                    changes = {}
                    if before.id in cases.HAND_TARGETS | cases.FOOT_TARGETS:
                        delta = world["hand_target_delta_xyz_m" if before.id in cases.HAND_TARGETS
                            else "foot_target_delta_xyz_m"]
                        changes["position"] = tuple(p + d for p, d in zip(before.position, delta))
                    if Affordance.GRASP in before.affordances:
                        changes["grip_quality"] = world["hand_quality"]
                    if before.affordances & {Affordance.STEP, Affordance.SMEAR}:
                        changes["friction"] = world["foot_friction"]
                    self.assertEqual(after, replace(before, **changes))
                    if before.id in self.scene.start_configuration.values():
                        self.assertEqual(after.position, before.position)
                        self.assertEqual(canonical_geometry(after), canonical_geometry(before))

    def test_world_values_and_target_ratios_are_not_profile_scaled(self):
        side = cases.transform_world(self.scene, self.worlds["test_side"])
        high = cases.transform_world(self.scene, self.worlds["test_high"])
        for name in cases.HAND_TARGETS | cases.FOOT_TARGETS:
            np.testing.assert_allclose(np.subtract(side.region(name).position, self.scene.region(name).position),
                (.025, 0., 0.) if name in cases.HAND_TARGETS else (-.02, 0., 0.), atol=1e-15)
            np.testing.assert_allclose(np.subtract(high.region(name).position, self.scene.region(name).position),
                (0., 0., .02) if name in cases.HAND_TARGETS else (0., 0., .01), atol=1e-15)
        self.assertEqual(cases.transform_world(self.scene, self.worlds["train_nominal"]), self.scene)
        # A morphology is deliberately not an argument to transform_world.
        for key in self.scales:
            profile = cases.case_profile(key)
            self.assertEqual(cases.transform_world(self.scene, self.worlds["test_high"]), high)
            self.assertEqual(profile, cases.case_profile(key))

    def test_quality_and_friction_cover_all_eligible_regions_not_just_targets(self):
        hand = replace(self.scene.region("left_hand"), id="extra_grasp", grip_quality=.3)
        foot = replace(self.scene.region("left_foot"), id="extra_step", friction=.2)
        press = replace(hand, id="unrelated_press", affordances=frozenset((Affordance.PRESS,)))
        scene = replace(self.scene, contact_regions=(*self.scene.contact_regions, hand, foot, press))
        actual = cases.transform_world(scene, self.worlds["test_contact"])
        self.assertEqual(actual.region(hand.id).grip_quality, .7)
        self.assertEqual(actual.region(foot.id).friction, .65)
        self.assertEqual(actual.region(press.id), press)
        self.assertEqual(scene.region(hand.id).grip_quality, .3)

    def test_invalid_world_fields_vectors_and_numbers_are_never_ignored(self):
        nominal = deepcopy(self.worlds["train_nominal"])
        for bad in (None, [], (), "train_nominal", {}, {**nominal, "unknown": 0.},
                {**nominal, "source_delta_xyz_m": [0., 0., 0.]}, {**nominal, "name": "holdout"},
                {**nominal, "profile_scale": 1.01}):
            with self.subTest(world=bad), self.assertRaises(ValueError):
                cases.transform_world(self.scene, bad)
        for name in cases.WORLD_FIELDS:
            bad = dict(nominal)
            del bad[name]
            with self.assertRaises(ValueError):
                cases.transform_world(self.scene, bad)
        for name in ("hand_target_delta_xyz_m", "foot_target_delta_xyz_m"):
            for value in (None, "000", {0, 1, 2}, {"x": 0, "y": 0, "z": 0}, [], [0, 0], [0] * 4,
                    [0, True, 0], [0, "0", 0], [0, float("nan"), 0], [0, float("inf"), 0],
                    [0, 0, .10001], [-.10001, 0, 0]):
                with self.subTest(field=name, value=value), self.assertRaises(ValueError):
                    cases.transform_world(self.scene, {**nominal, name: value})
        for name, bad_bound in (("foot_friction", 10.001), ("hand_quality", 1.001)):
            for value in (True, None, "1", 0., -.1, float("nan"), float("inf"), bad_bound, 10**1000):
                with self.subTest(field=name, value=str(value)), self.assertRaises(ValueError):
                    cases.transform_world(self.scene, {**nominal, name: value})

    def test_invalid_scenes_cannot_alias_targets_to_sources_or_drop_contacts(self):
        bad_scenes = (None, replace(self.scene, start_configuration={}),
            replace(self.scene, start_configuration={**self.scene.start_configuration, Limb.LEFT_HAND: "reach_target"}),
            replace(self.scene, contact_regions=tuple(r for r in self.scene.contact_regions
                if r.id != "right_foot_target"), goal_regions=tuple(g for g in self.scene.goal_regions
                if g != "right_foot_target")),
            replace(self.scene, contact_regions=tuple(replace(r, affordances=frozenset((Affordance.PRESS,)))
                if r.id == "reach_target" else r for r in self.scene.contact_regions)))
        for scene in bad_scenes:
            with self.assertRaises(ValueError):
                cases.transform_world(scene, self.worlds["train_bias"])

    def test_real_compiled_profiles_change_lengths_mass_motor_limits_and_grip(self):
        base_model, _, scene, base, _, _ = self.bundle
        root = base_model.body("climber_root").id
        base_mass = base_model.body_subtreemass[root]
        for key in self.scales:
            profile = cases.case_profile(key)
            model = mujoco.MjModel.from_xml_string(cases.build_mjcf(scene, profile))
            with self.subTest(profile=key):
                self.assertEqual((model.nq, model.nv, model.nu), (32, 31, 25))
                for side in ("left", "right"):
                    for segment, field in (("upper_arm", "upper_arm_length"), ("forearm", "forearm_length"),
                            ("thigh", "thigh_length"), ("shin", "shin_length")):
                        self.assertAlmostEqual(2 * model.geom(f"{side}_{segment}_geom").size[1], getattr(profile, field))
                self.assertAlmostEqual(model.body_subtreemass[root] / base_mass, profile.mass_scale)
                np.testing.assert_allclose(model.actuator_gear[:, 0] / base_model.actuator_gear[:, 0],
                    profile.strength_scale, rtol=0, atol=1e-15)
                np.testing.assert_array_equal(model.jnt_range, base_model.jnt_range)
                np.testing.assert_array_equal(model.actuator_ctrlrange, base_model.actuator_ctrlrange)
                self.assertTrue(np.all(model.jnt_dofadr[model.actuator_trnid[:, 0]] >= 6))
                for name in ("left_hand", "right_hand", *cases.HAND_TARGETS):
                    region = scene.region(name)
                    ratio = effective_grip_capacity(profile, region, (0., 0., 1.)) / effective_grip_capacity(
                        base, region, (0., 0., 1.))
                    self.assertAlmostEqual(ratio, profile.grip_capacity / base.grip_capacity)
                scratch = mujoco.MjData(model)
                mujoco.mj_kinematics(model, scratch)
                for region in scene.contact_regions:
                    np.testing.assert_allclose(scratch.body("contact_" + region.id).xpos, region.position,
                        rtol=0, atol=1e-14)
                    np.testing.assert_array_equal(model.geom("geom_" + region.id).friction,
                        base_model.geom("geom_" + region.id).friction)

    def test_real_world_model_uses_hold_and_explicit_shoe_pair_friction(self):
        scene = cases.transform_world(self.scene, self.worlds["test_contact"])
        profile = cases.case_profile()
        model = mujoco.MjModel.from_xml_string(cases.build_mjcf(scene, profile))
        foot_ids = {model.geom("geom_" + r.id).id for r in scene.contact_regions
            if Affordance.STEP in r.affordances}
        checked = 0
        for index, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2)):
            if int(a) in foot_ids or int(b) in foot_ids:
                np.testing.assert_array_equal(model.pair_friction[index], [.65, .65, 0., 0., 0.])
                checked += 1
        self.assertEqual(checked, 2 * len(foot_ids))
        for region in scene.contact_regions:
            if Affordance.STEP in region.affordances:
                self.assertEqual(model.geom("geom_" + region.id).friction[0], .65)
            if Affordance.GRASP in region.affordances:
                self.assertEqual(region.grip_quality, .7)
                self.assertEqual(region.friction, self.scene.region(region.id).friction)
                self.assertEqual(effective_grip_capacity(profile, region, (0., 0., 1.)), profile.grip_capacity * .7)
        self.assertEqual(profile.grip_capacity, ClimberProfile("baseline").grip_capacity)

    def test_default_case_is_the_exact_original_nominal_bundle_except_added_metadata(self):
        with patch.object(cases, "make_natural_fixture", return_value=self.bundle) as fixture, \
                patch.object(cases, "solve_contact_pose") as solve, patch.object(cases, "build_mjcf") as build:
            actual = cases.case_fixture()
        fixture.assert_called_once_with(ClimberProfile("baseline"), .002)
        solve.assert_not_called()
        build.assert_not_called()
        for original, returned in zip(self.bundle[:5], actual[:5]):
            self.assertIs(returned, original)
        self.assertEqual(actual[5]["mjcf_xml"], self.bundle[5]["mjcf_xml"])
        self.assertEqual(actual[5]["model_xml_sha256"], self.bundle[5]["model_xml_sha256"])
        self.assertEqual(actual[5]["source_geometry_classification"], "CLEAR")
        self.assertNotIn("physical_success", self.bundle[5])
        self.assertFalse(actual[5]["physical_success"])

    def test_factory_applies_world_before_compile_then_solves_once_using_baseline_seed(self):
        events = []
        expected_scene = cases.transform_world(self.scene, self.worlds["test_side"])
        real_build = cases.build_mjcf

        def build(scene, profile):
            self.assertEqual(scene, expected_scene)
            self.assertEqual(profile, cases.case_profile("test_arm_ratio"))
            events.append("build")
            return real_build(scene, profile)

        def solve(model, scene, profile, initial, contacts):
            self.assertEqual(events, ["build"])
            events.append("solve")
            self.assertEqual(scene, expected_scene)
            self.assertEqual(dict(contacts), dict(self.scene.start_configuration))
            self.assertEqual((model.opt.timestep, model.opt.iterations, model.opt.tolerance), (.002, 100, 1e-10))
            expected = self.bundle[4].copy()
            expected[2] += 1e-6
            np.testing.assert_array_equal(initial, expected)
            self.assertEqual(model.geom("geom_left_foot").friction[0], .9)
            return synthetic_solve(model, scene, profile, initial, contacts)

        before = deepcopy(self.bundle[5])
        with patch.object(cases, "make_natural_fixture", return_value=self.bundle) as fixture, \
                patch.object(cases, "build_mjcf", side_effect=build), \
                patch.object(cases, "solve_contact_pose", side_effect=solve) as solver, \
                patch.object(cases, "inspect_pose_geometry", side_effect=synthetic_geometry):
            model, data, scene, profile, seed, metadata = cases.case_fixture("test_arm_ratio", "test_side", .002)
        fixture.assert_called_once_with(ClimberProfile("baseline"), .002)
        solver.assert_called_once()
        np.testing.assert_array_equal(seed, self.bundle[4])  # Compression applied once, not accumulated.
        np.testing.assert_array_equal(data.qpos, model.qpos0)
        np.testing.assert_array_equal(data.qvel, np.zeros(model.nv))
        np.testing.assert_array_equal(data.ctrl, np.zeros(model.nu))
        self.assertEqual(data.time, 0.)
        self.assertEqual(self.bundle[5], before)
        self.assertEqual(metadata["profile"], profile.to_dict())
        self.assertEqual(metadata["scene"], scene.to_dict())
        self.assertEqual(metadata["seed_qpos"], tuple(seed))
        self.assertEqual(metadata["world_design_profile"], self.bundle[5]["world_design_profile"])
        self.assertEqual(metadata["protocol_sha256"], cases.PROTOCOL_SHA256)
        self.assertEqual(metadata["case"], dict(profile_key="test_arm_ratio", world_key="test_side"))
        self.assertEqual(metadata["source_geometry_classification"], "SYNTHETIC_CLEAR")
        self.assertEqual(metadata["model_xml_sha256"], hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest())
        self.assertNotEqual(metadata["model_xml_sha256"], before["model_xml_sha256"])
        self.assertEqual(metadata["route"], before["route"])
        self.assertEqual(metadata["native_steps"], 0)
        self.assertFalse(metadata["physical_success"])
        json.dumps(metadata, allow_nan=False)

    def test_changed_world_has_identical_scene_and_initial_seed_for_different_profiles(self):
        calls = []

        def solve(model, scene, profile, seed, contacts):
            calls.append((scene, seed.copy()))
            return synthetic_solve(model, scene, profile, seed, contacts)

        with patch.object(cases, "make_natural_fixture", return_value=self.bundle) as fixture, \
                patch.object(cases, "solve_contact_pose", side_effect=solve) as solver, \
                patch.object(cases, "inspect_pose_geometry", side_effect=synthetic_geometry):
            for key in ("train_baseline", "train_compact", "known_longer_regression"):
                cases.case_fixture(key, "train_bias")
        self.assertEqual(fixture.call_count, 3)
        self.assertEqual(solver.call_count, 3)
        for call in fixture.call_args_list:
            self.assertEqual(call.args, (ClimberProfile("baseline"), .002))
        for scene, seed in calls:
            self.assertEqual(scene, calls[0][0])
            np.testing.assert_array_equal(seed, calls[0][1])

    def test_changed_world_physical_values_are_present_at_the_source_solve(self):
        def solve(model, scene, profile, seed, contacts):
            for region in scene.contact_regions:
                if Affordance.GRASP in region.affordances:
                    self.assertEqual(region.grip_quality, .7)
                if Affordance.STEP in region.affordances:
                    self.assertEqual(region.friction, .65)
                    self.assertEqual(model.geom("geom_" + region.id).friction[0], .65)
            self.assertEqual(profile, ClimberProfile("baseline"))
            return synthetic_solve(model, scene, profile, seed, contacts)

        with patch.object(cases, "make_natural_fixture", return_value=self.bundle), \
                patch.object(cases, "solve_contact_pose", side_effect=solve) as solver, \
                patch.object(cases, "inspect_pose_geometry", side_effect=synthetic_geometry):
            cases.case_fixture("train_baseline", "test_contact")
        solver.assert_called_once()

    def test_one_ms_nominal_xml_is_preserved_without_an_extra_source_solve(self):
        with patch("boulder_v1.contact_ik.solve_contact_pose", side_effect=synthetic_solve):
            original = make_natural_fixture(ClimberProfile("baseline"), .001)
        with patch.object(cases, "make_natural_fixture", return_value=original) as fixture, \
                patch.object(cases, "solve_contact_pose") as solve:
            result = cases.case_fixture(dt=.001)
        fixture.assert_called_once_with(ClimberProfile("baseline"), .001)
        solve.assert_not_called()
        self.assertEqual(result[0].opt.timestep, .001)
        self.assertEqual(result[5]["mjcf_xml"], original[5]["mjcf_xml"])
        np.testing.assert_array_equal(result[4], original[4])

    def test_unknown_keys_and_invalid_clocks_reject_before_any_fixture(self):
        with patch.object(cases, "make_natural_fixture") as fixture:
            for key in (None, True, [], {}, "baseline", "normal", "nominal", "test_new_name"):
                with self.assertRaises(ValueError):
                    cases.case_profile(key)
                with self.assertRaises(ValueError):
                    cases.case_fixture(key)
                with self.assertRaises(ValueError):
                    cases.case_fixture(world_key=key)
            for dt in (None, True, ".002", float("nan"), float("inf"), .0015, 0., .003):
                with self.assertRaises(ValueError):
                    cases.case_fixture(dt=dt)
            fixture.assert_not_called()

    def test_protocol_edit_is_not_silently_used_or_rehashed_as_a_new_design(self):
        changed = json.dumps(self.protocol).encode()
        with patch.object(Path, "read_bytes", return_value=changed), \
                patch.object(cases, "make_natural_fixture") as fixture:
            with self.assertRaisesRegex(ValueError, "pinned design"):
                cases.case_profile()
            with self.assertRaisesRegex(ValueError, "pinned design"):
                cases.case_fixture()
            fixture.assert_not_called()

    def test_failed_source_is_explicit_with_metadata_and_no_retry_or_pose_adoption(self):
        rejected = SimpleNamespace(qpos=tuple(self.bundle[4]), admitted=False, converged=True,
            iterations=2, reason="SYNTHETIC rejection")
        before = self.bundle[1].qpos.copy(), self.bundle[4].copy()
        with patch.object(cases, "make_natural_fixture", return_value=self.bundle) as fixture, \
                patch.object(cases, "solve_contact_pose", return_value=rejected) as solve, \
                patch.object(cases, "inspect_pose_geometry") as inspect:
            with self.assertRaisesRegex(ValueError, "source unresolved") as caught:
                cases.case_fixture("test_capacity", "test_contact")
        fixture.assert_called_once()
        solve.assert_called_once()
        inspect.assert_not_called()
        metadata = caught.exception.metadata
        self.assertEqual(metadata["source_geometry_classification"], "SOURCE_IK_UNRESOLVED")
        self.assertEqual(metadata["case"], dict(profile_key="test_capacity", world_key="test_contact"))
        self.assertIsNone(metadata["seed_qpos"])
        self.assertFalse(metadata["physical_success"])
        np.testing.assert_array_equal(self.bundle[1].qpos, before[0])
        np.testing.assert_array_equal(self.bundle[4], before[1])

    def test_solver_valueerror_and_source_geometry_rejection_remain_visible(self):
        failure = ValueError("SYNTHETIC malformed source")
        with patch.object(cases, "make_natural_fixture", return_value=self.bundle), \
                patch.object(cases, "solve_contact_pose", side_effect=failure) as solve:
            with self.assertRaises(ValueError) as caught:
                cases.case_fixture("train_compact")
        self.assertIs(caught.exception, failure)
        self.assertFalse(caught.exception.metadata["physical_success"])
        solve.assert_called_once()
        rejected = SimpleNamespace(feasible=False, classification="SYNTHETIC_COLLISION", reason="test collision",
            to_dict=lambda: dict(feasible=False, classification="SYNTHETIC_COLLISION"))
        with patch.object(cases, "make_natural_fixture", return_value=self.bundle), \
                patch.object(cases, "solve_contact_pose", side_effect=synthetic_solve), \
                patch.object(cases, "inspect_pose_geometry", return_value=rejected):
            with self.assertRaisesRegex(ValueError, "source geometry unresolved") as caught:
                cases.case_fixture("train_compact")
        self.assertEqual(caught.exception.metadata["source_geometry_classification"], "SYNTHETIC_COLLISION")

    def test_no_native_step_reset_actor_or_render_entry_in_case_construction(self):
        tree = ast.parse(Path(cases.__file__).read_text())
        called = {node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, (ast.Attribute, ast.Name))}
        self.assertFalse(called & {"mj_step", "mj_step1", "mj_step2", "rollout", "mj_resetData", "reset",
            "initialize_static_reference", "execute_static_hold", "Renderer", "launch_passive"})
        self.assertFalse(set(sys.modules) & {"torch", "stable_baselines3", "sb3_contrib", "tensorflow", "jax"})
        self.assertEqual(mujoco._nonphysical_entries["mj_step"][1].violations, [])
