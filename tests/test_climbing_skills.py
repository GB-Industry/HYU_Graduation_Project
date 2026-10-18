"""Construction and mocked continuation contracts, not native climb certification."""
from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
import sys
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from boulder_v1 import climbing_skills as skills
from boulder_v1.contact_geometry import ContactMode, canonical_geometry
from boulder_v1.fatigue import HandFatigueState
from boulder_v1.grasp import ContactSnapshot, GraspManager, HandGraspState
from boulder_v1.locomotion import get_state_summary
from boulder_v1.rl_fixture import TaskConfig
from boulder_v1.schema import Affordance, ClimberProfile, Limb, SourceType
from boulder_v1.static_state import StaticReference, _integration_state
from boulder_v1.support import FootContact, FootSupportState, FootStatus


MOVES = ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
         (Limb.LEFT_HAND, "left_reach_target"), (Limb.RIGHT_FOOT, "right_foot_target"),
         (Limb.RIGHT_HAND, "reach_target_2"), (Limb.LEFT_FOOT, "foot_target_2"),
         (Limb.LEFT_HAND, "left_reach_target_2"), (Limb.RIGHT_FOOT, "right_foot_target_2"))


class ConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("mujoco.mj_step", side_effect=AssertionError("Construction must not integrate")):
            cls.baseline = skills.make_rl_fixture()
            with patch.object(skills, "make_rl_fixture", return_value=cls.baseline) as derive:
                cls.fixture = skills.build_skill_fixture()
            derive.assert_called_once_with(None, .002, task=None)

    def test_original_nine_holds_and_native_body_are_unchanged(self):
        old, _, source, _, seed, _ = self.baseline
        model, data, scene, profile, new_seed, inputs = self.fixture
        self.assertEqual(len(source.contact_regions), 9)
        self.assertEqual(scene.contact_regions[:9], source.contact_regions)
        self.assertEqual(len(scene.contact_regions), 13)
        self.assertEqual(4 * len(scene.contact_regions) + 1, 53)
        self.assertEqual(4 * len(source.contact_regions) + 1, 37)
        self.assertEqual(dict(scene.start_configuration), dict(source.start_configuration))
        self.assertEqual(scene.walls, source.walls)
        np.testing.assert_array_equal(new_seed, seed)
        for body in range(old.nbody):
            old_body = old.body(body)
            if old_body.name:
                new_body = model.body(old_body.name)
                np.testing.assert_array_equal(new_body.mass, old_body.mass)
                np.testing.assert_array_equal(new_body.inertia, old_body.inertia)
        for name in ("jnt_axis", "jnt_range", "dof_damping", "dof_armature",
                     "actuator_gear", "actuator_ctrlrange", "actuator_trnid", "actuator_trntype"):
            np.testing.assert_array_equal(getattr(model, name), getattr(old, name), err_msg=name)
        for index in range(old.ngeom):
            original = old.geom(index)
            if original.name:
                current = model.geom(original.name)
                for name in ("size", "pos", "quat", "friction", "contype", "conaffinity", "condim",
                             "solref", "solimp", "margin", "gap"):
                    np.testing.assert_array_equal(getattr(current, name), getattr(original, name),
                                                  err_msg=f"{original.name}.{name}")
        np.testing.assert_array_equal(model.opt.gravity, old.opt.gravity)
        self.assertEqual(model.nu, 25)
        self.assertTrue(np.all(model.jnt_type[model.actuator_trnid[:, 0]] == mujoco.mjtJoint.mjJNT_HINGE))
        self.assertEqual(model.opt.iterations, 100)
        self.assertEqual(model.opt.tolerance, 1e-10)
        self.assertEqual(data.time, 0.)
        self.assertFalse(np.any(data.eq_active))
        self.assertFalse(np.any(data.qfrc_applied) or np.any(data.xfrc_applied))
        self.assertEqual(hashlib.sha256(inputs["mjcf_xml"].encode()).hexdigest(), inputs["model_xml_sha256"])
        self.assertEqual(inputs["scene"], scene.to_dict())
        self.assertEqual(inputs["profile"], profile.to_dict())
        self.assertEqual(inputs["model_binary_sha256"], skills._model_hash(model))
        xml = ET.fromstring(inputs["mjcf_xml"])
        for hold in skills.LEVEL_TWO_TARGETS.values():
            self.assertIsNotNone(xml.find(f".//geom[@name='geom_{hold}']"))
        with self.assertRaises(FrozenInstanceError):
            scene.contact_regions = ()
        with self.assertRaises(TypeError):
            scene.start_configuration[Limb.LEFT_FOOT] = "foot_target_2"

    def test_second_tier_v2_uses_common_fixed_pitch_and_original_foot_columns(self):
        model, _, scene, _, _, inputs = self.fixture
        self.assertEqual(inputs["geometry_version"], 2)
        self.assertEqual(inputs["hand_pitch_m"], .18)
        self.assertEqual(inputs["foot_pitch_m"], .18)
        self.assertNotIn("foot_tier_forward_clearance_m", inputs)
        for limb, first in ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_HAND, "left_reach_target")):
            a, b = scene.region(first), scene.region(skills.LEVEL_TWO_TARGETS[limb])
            self.assertEqual(b.position[:2], a.position[:2])
            self.assertAlmostEqual(b.position[2] - a.position[2], .18)
            self.assertEqual(replace(b, id=a.id, position=a.position), a)
        for limb, first in ((Limb.LEFT_FOOT, "foot_target"), (Limb.RIGHT_FOOT, "right_foot_target")):
            source = scene.region(scene.start_configuration[limb])
            tier1, tier2 = scene.region(first), scene.region(skills.LEVEL_TWO_TARGETS[limb])
            self.assertEqual(tier2.position[:2], source.position[:2])
            self.assertEqual(tier2.position[1], -.36)
            self.assertAlmostEqual(abs(tier2.position[0]), .1275)
            self.assertAlmostEqual(tier2.position[2] - tier1.position[2], .18)
            self.assertAlmostEqual(tier2.position[2] - source.position[2], .262)
            self.assertEqual(tier2.half_size, (.06, .05, .03))
            self.assertEqual(replace(tier2, id=source.id, position=source.position), source)
            # No horizontal overlap above the first-tier stance box or its shoe.
            separation = abs(tier1.position[0] - tier2.position[0])
            self.assertGreater(separation, tier1.half_size[0] + tier2.half_size[0])
            self.assertGreater(separation, tier2.half_size[0] + model.geom(f"{limb.value.lower()}_geom").size[0])
            body = model.body(int(model.geom("geom_" + tier2.id).bodyid[0]))
            np.testing.assert_allclose(body.pos, canonical_geometry(tier2).body_frame.position)

    def test_actual_site_offsets_and_full_pitched_box_bound_the_ideal_lift(self):
        _, _, scene, _, _, inputs = self.fixture
        baseline_model = self.baseline[0]
        preflight = inputs["foot_tier_geometry_preflight"]
        self.assertFalse(preflight["whole_body_wall_clearance_certified"])
        self.assertFalse(preflight["native_success_certified"])
        self.assertIn("not native feasibility", preflight["scope"])
        self.assertIn("Actual native shoe paths", preflight["unassessed"])
        self.assertIn("full-body/wall collisions remain unassessed", preflight["unassessed"])
        self.assertEqual(preflight["pitch_interval_rad"], (-.25, 0.))
        pitches = np.linspace(-.25, 0., 4097)
        rotations = np.zeros((len(pitches), 3, 3))
        rotations[:, 0, 0] = 1.
        rotations[:, 1, 1] = rotations[:, 2, 2] = np.cos(pitches)
        rotations[:, 2, 1] = np.sin(pitches)
        rotations[:, 1, 2] = -np.sin(pitches)
        for limb, first in ((Limb.LEFT_FOOT, "foot_target"), (Limb.RIGHT_FOOT, "right_foot_target")):
            source = canonical_geometry(scene.region(scene.start_configuration[limb]))
            target = canonical_geometry(scene.region(skills.LEVEL_TWO_TARGETS[limb]))
            shoe = baseline_model.geom(f"{limb.value.lower()}_geom")
            site = baseline_model.site(f"{limb.value.lower()}_site")
            np.testing.assert_array_equal(shoe.size, [.04, .095, .018])
            np.testing.assert_array_equal(shoe.pos, [0., .035, -.018])
            np.testing.assert_array_equal(shoe.quat, [1., 0., 0., 0.])
            np.testing.assert_array_equal(site.pos, [0., .09, -.025])
            evidence = preflight["feet"][limb.value]
            self.assertEqual(evidence["shoe_half_extents_m"], tuple(shoe.size))
            self.assertEqual(evidence["shoe_collider_center_local_m"], tuple(shoe.pos))
            self.assertEqual(evidence["shoe_site_local_m"], tuple(site.pos))
            corners = shoe.pos - site.pos + np.array([(x, y, z) for x in (-1, 1)
                                                     for y in (-1, 1) for z in (-1, 1)]) * shoe.size
            swept = np.einsum("pij,cj->pci", rotations, corners)
            roof = evidence["shoe_roof_above_site_m"]
            self.assertAlmostEqual(roof, .06133340443094456, places=14)
            self.assertAlmostEqual(roof, swept[:, :, 2].max(), places=14)
            self.assertTrue(np.all(swept[:, :, 2] <= roof + 1e-14))
            self.assertAlmostEqual(swept[-1, :, 2].max(), .025)
            self.assertGreater(roof, swept[-1, :, 2].max())
            lift = canonical_geometry(scene.region(first)).foot_frame.position[2] - source.foot_frame.position[2] + .02
            self.assertAlmostEqual(lift, .102)
            target_bottom = target.body_frame.position[2] - target.size[2]
            gap = target_bottom - (source.foot_frame.position[2] + lift + roof)
            self.assertAlmostEqual(evidence["source_to_first_tier_lift_m"], lift)
            self.assertAlmostEqual(evidence["ideal_source_lift_vertical_gap_m"], .027666595569055437, places=14)
            self.assertAlmostEqual(evidence["ideal_source_lift_vertical_gap_m"], gap, places=14)
            self.assertTrue(np.all(source.foot_frame.position[2] + lift + swept[:, :, 2] < target_bottom))

    def test_old_v1_forward_aabb_misses_overhang_after_72mm_site_drift(self):
        model, _, scene, _, _, _ = self.fixture
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            region = scene.region(scene.start_configuration[limb])
            source = canonical_geometry(region)
            old = canonical_geometry(replace(region, position=(region.position[0], region.position[1] + .1614,
                                                              region.position[2] + .164)))
            old_min = np.array(old.body_frame.position) - old.size
            old_max = np.array(old.body_frame.position) + old.size
            shoe = model.geom(f"{limb.value.lower()}_geom")
            site = model.site(f"{limb.value.lower()}_site")
            flat_max_y = source.foot_surface_frame.position[1] + shoe.size[1]
            self.assertAlmostEqual(old_min[1] - flat_max_y, .0164)
            c, s = np.cos(-.25), np.sin(-.25)
            rotation = np.array(((1., 0., 0.), (0., c, -s), (0., s, c)))
            corners = shoe.pos - site.pos + np.array([(x, y, z) for x in (-1, 1)
                                                     for y in (-1, 1) for z in (-1, 1)]) * shoe.size
            # Geometric counterexample only, not a reconstruction of a native path.
            lifted_site = np.array(source.foot_frame.position) + [0., .072, .102]
            actual_box = lifted_site + corners @ rotation.T
            self.assertTrue(np.any(np.all((actual_box > old_min) & (actual_box < old_max), axis=1)))
            # At the original y, the old 0.164 m height also undercuts the roof.
            self.assertLess(old_min[2] - (lifted_site[2] + (corners @ rotation.T)[:, 2].max()), 0.)

    def test_second_tier_compiled_wall_clearance_and_collision_flags_remain_intact(self):
        model, _, scene, _, _, inputs = self.fixture
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            target = canonical_geometry(scene.region(skills.LEVEL_TWO_TARGETS[limb]))
            target_half = np.abs(np.array(target.body_frame.rotation)) @ target.size
            target_min = np.array(target.body_frame.position) - target_half
            target_max = np.array(target.body_frame.position) + target_half
            evidence = inputs["foot_tier_geometry_preflight"]["feet"][limb.value]
            for wall in scene.walls:
                wall_geom = model.geom(f"{wall.id}_geom")
                wall_center = model.body(int(wall_geom.bodyid[0])).pos + wall_geom.pos
                wall_min, wall_max = wall_center - wall_geom.size, wall_center + wall_geom.size
                wall_gaps = np.maximum(target_min - wall_max, wall_min - target_max)
                self.assertAlmostEqual(wall_gaps[1], .31)
                self.assertAlmostEqual(evidence["wall_face_gaps_m"][wall.id], wall_gaps[1])
            source = model.geom("geom_" + scene.start_configuration[limb])
            added = model.geom("geom_" + skills.LEVEL_TWO_TARGETS[limb])
            for geom in (source, added, model.geom(f"{limb.value.lower()}_geom")):
                self.assertEqual(geom.contype[0], 1)
                self.assertEqual(geom.conaffinity[0], 1)
            np.testing.assert_array_equal(added.friction, source.friction)

    def test_complete_hand_registration_matrix_includes_targets_without_starts(self):
        model, data, scene, profile, _, _ = self.fixture
        manager = GraspManager(model, data, scene, profile=profile)
        count = 0
        for region in scene.contact_regions:
            if region.source_type == SourceType.HOLD and Affordance.GRASP in region.affordances:
                for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
                    attachment = manager.registered_attachment(limb, region)
                    self.assertFalse(data.eq_active[attachment.eq_id])
                    count += 1
        self.assertEqual(model.neq, count)
        self.assertEqual(len(manager._constraints), count)
        self.assertFalse(manager.initialized)
        self.assertFalse(any("foot" in model.equality(i).name for i in range(model.neq)))

    def test_world_geometry_is_identical_for_g475_length_profiles_and_1ms(self):
        baseline_scene = self.fixture[2]
        base = ClimberProfile("G475", grip_capacity=475.)
        with patch("mujoco.mj_step", side_effect=AssertionError("Profile construction must not integrate")):
            for scale in (.95, 1., 1.05):
                profile = replace(base, name=f"G475_lengths_{scale}",
                                  upper_arm_length=base.upper_arm_length * scale,
                                  forearm_length=base.forearm_length * scale,
                                  thigh_length=base.thigh_length * scale, shin_length=base.shin_length * scale)
                model, data, scene, returned, seed, inputs = skills.build_skill_fixture(profile, .001)
                self.assertEqual(scene, baseline_scene)
                self.assertIs(returned, profile)
                self.assertEqual(data.time, 0.)
                self.assertEqual(model.opt.timestep, .001)
                self.assertEqual(len(seed), model.nq)
                self.assertEqual(inputs["scene"], baseline_scene.to_dict())
                for name in ("geometry_version", "hand_pitch_m", "foot_pitch_m", "foot_tier_geometry_preflight"):
                    self.assertEqual(inputs[name], self.fixture[-1][name])
                for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
                    np.testing.assert_array_equal(model.geom(f"{limb.value.lower()}_geom").size,
                                                  self.baseline[0].geom(f"{limb.value.lower()}_geom").size)

    def test_short_and_bad_construction_options(self):
        with patch.object(skills, "make_rl_fixture", return_value=self.baseline):
            model, data, scene, _, seed, inputs = skills.build_skill_fixture(levels=1)
            explicit = skills.build_skill_fixture(levels=1, task=None)
        self.assertEqual(scene, self.baseline[2])
        self.assertEqual(model.neq, self.baseline[0].neq)
        self.assertEqual(data.time, 0.)
        self.assertEqual(inputs["model_xml_sha256"], self.baseline[-1]["model_xml_sha256"])
        self.assertEqual(inputs["model_binary_sha256"], skills._model_hash(self.baseline[0]))
        self.assertEqual(inputs["task"], {"left_quality": 1., "right_quality": 1.})
        self.assertEqual(inputs, explicit[-1])
        self.assertEqual(scene, explicit[2])
        np.testing.assert_array_equal(seed, explicit[4])
        np.testing.assert_array_equal(_integration_state(model, data), _integration_state(explicit[0], explicit[1]))
        with patch.object(skills, "make_rl_fixture", side_effect=AssertionError("Invalid options built a fixture")):
            for levels in (True, 0, 3, 2., "2"):
                with self.assertRaises(ValueError):
                    skills.build_skill_fixture(levels=levels)
            for dt in (True, .003, 0, float("nan")):
                with self.assertRaises(ValueError):
                    skills.build_skill_fixture(timestep=dt)

    def test_short_xml_and_binary_hashes_are_frozen_at_both_timesteps(self):
        hashes = {
            .002: ("b91d2d76d5580b1d2bccbd7e612bd81a1758264ecd171067b1a2f9ee3642cb3d",
                   "22ed2a132b874c227e55aaf469591da02c58138e47824c2c61972ac0b7d51434"),
            .001: ("10376ec9d2eef591e0508a3ca7afd86ada6e6681153e3f6f734af53ce316f93e",
                   "21c8ba03c7249ccdc8037f846682abb13773c2dea851d0592429658e35a9eb4c"),
        }
        with patch("mujoco.mj_step", side_effect=AssertionError("Hash checks must not integrate")):
            for timestep, (xml_hash, binary_hash) in hashes.items():
                with self.subTest(timestep=timestep):
                    model, _, _, _, _, inputs = skills.build_skill_fixture(timestep=timestep, levels=1)
                    self.assertEqual(inputs["geometry_version"], 1)
                    self.assertEqual(inputs["model_xml_sha256"], xml_hash)
                    self.assertEqual(hashlib.sha256(inputs["mjcf_xml"].encode()).hexdigest(), xml_hash)
                    self.assertEqual(inputs["model_binary_sha256"], binary_hash)
                    self.assertEqual(skills._model_hash(model), binary_hash)

    def test_fixed_task_changes_only_column_quality_across_grip_profiles(self):
        task = TaskConfig(left_quality=1, right_quality=.3)
        self.assertIs(type(task.left_quality), float)
        with self.assertRaises(FrozenInstanceError):
            task.right_quality = .5
        baseline_model, _, baseline_scene, baseline_profile, _, _ = self.fixture
        scenes = []
        with patch("mujoco.mj_step", side_effect=AssertionError("Capability construction must not integrate")):
            for capacity in (850., 425., 382.5):
                profile = replace(baseline_profile, name=f"G{capacity:g}", grip_capacity=capacity)
                model, data, scene, returned, _, inputs = skills.build_skill_fixture(profile, task=task)
                self.assertIs(returned, profile)
                self.assertEqual(inputs["task"], asdict(task))
                self.assertEqual(inputs["scene"], scene.to_dict())
                self.assertEqual(inputs["profile"], profile.to_dict())
                self.assertEqual(dict(scene.start_configuration), dict(baseline_scene.start_configuration))
                self.assertEqual(scene.goal_regions, baseline_scene.goal_regions)
                self.assertEqual(scene.walls, baseline_scene.walls)
                manager = GraspManager(model, data, scene, profile=profile)
                for region, original in zip(scene.contact_regions, baseline_scene.contact_regions, strict=True):
                    self.assertEqual(replace(region, grip_quality=original.grip_quality), original)
                    self.assertEqual(canonical_geometry(region), canonical_geometry(original))
                    quality = .3 if region.id in ("right_hand", "reach_target", "reach_target_2") else 1.
                    self.assertEqual(region.grip_quality, quality)
                    if Affordance.GRASP in region.affordances:
                        for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
                            manager.registered_attachment(limb, region)
                            self.assertEqual(manager.grip_capacity(limb, region), capacity * quality)
                    else:
                        self.assertEqual(region, original)
                for name in ("body_mass", "body_inertia", "jnt_axis", "jnt_range", "geom_size", "geom_pos",
                             "geom_quat", "geom_friction", "actuator_gear", "actuator_ctrlrange", "eq_type",
                             "eq_obj1id", "eq_obj2id", "eq_data", "eq_solref", "eq_solimp"):
                    np.testing.assert_array_equal(getattr(model, name), getattr(baseline_model, name), err_msg=name)
                self.assertEqual(data.time, 0.)
                self.assertFalse(manager.initialized)
                self.assertFalse(np.any(data.eq_active))
                scenes.append(scene)
        self.assertTrue(all(scene == scenes[0] for scene in scenes))
        self.assertEqual(asdict(task), {"left_quality": 1., "right_quality": .3})

    def test_task_validation_is_owned_by_fixture_constructor(self):
        for value in (True, 0., -1., 1.1, float("nan")):
            with self.assertRaises(ValueError):
                TaskConfig(right_quality=value)
        with patch("mujoco.mj_step", side_effect=AssertionError("Validation must not integrate")):
            with self.assertRaises(TypeError):
                skills.build_skill_fixture(task={"left_quality": 1., "right_quality": .3})


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("mujoco.mj_step", side_effect=AssertionError("Tests must not integrate")):
            cls.fixture = skills.build_skill_fixture()

    def setUp(self):
        self.addCleanup(patch.stopall)
        patch("mujoco.mj_step", side_effect=AssertionError("No native experiment in unit tests")).start()
        model, _, scene, profile, seed, inputs = self.fixture
        self.session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
        data = mujoco.MjData(model)
        data.qpos[:] = seed
        self.session._bind(model, data, scene, profile, seed, inputs, foot_reference_mode="stock",
                           execution_mode="training", keep_samples=False)
        self.contacts = dict(scene.start_configuration)
        self.bad_hand = self.bad_foot = False
        self.gm = SimpleNamespace(model=model, data=data, scene=scene, profile=profile, initialized=True,
            mode=ContactMode.PHYSICAL, _attachments={}, capture_events=[], releases=[], last_capture_failure={},
            fatigue_enabled=True, _fatigue_step_count=0, _fatigue_last_time=0.,
            require_session=Mock(), active_attachments=Mock(return_value={}),
            fatigue_snapshot=Mock(return_value=MappingProxyType({l: HandFatigueState() for l in Limb if l.is_hand})),
            completed_native_step=Mock(side_effect=AssertionError("Facade must not count native dose")),
            enable_fatigue=Mock())
        self.gm.contact_snapshot = Mock(side_effect=self.snapshot)
        self.reference = StaticReference(tuple(seed), {}, self.contacts, ())
        self.session.reference, self.session.manager, self.session.initialized = self.reference, self.gm, True
        self.session._initialization_attempted = True
        self.calls = []
        self.fail_at = None
        self.atomic_failure = False
        self.selection = SimpleNamespace(feasible=True, motion=SimpleNamespace(prepare_s=2.),
                                         source_reference=object(), classification="ADMITTED", reason="scratch only")
        self.hand = patch.object(skills, "choose_hand_reference", return_value=self.selection).start()
        self.foot = patch.object(skills, "foot_motion", return_value=SimpleNamespace(prepare_s=4.)).start()
        self.transfer = patch.object(skills, "execute_transfer", side_effect=self.fake_transfer).start()
        patch.object(skills, "initialize_static_reference", side_effect=AssertionError("Continuation reinitialized")).start()

    def snapshot(self):
        hands, feet = {}, {}
        for limb, hold in self.contacts.items():
            if limb.is_hand:
                hands[limb] = HandGraspState(True, hold, (0., 0., 20.), 20., 475., 455.,
                                             not self.bad_hand, True)
            else:
                contact = FootContact(hold, f"{limb.value.lower()}_geom", "geom_" + hold,
                    (0., 0., 0.), (0., 0., 1.), (0., 0., 100.), 100., 0., 0., .9, 0., 1., 1., True)
                feet[limb] = FootSupportState(status=FootStatus.SUPPORTING, contacting=True, supporting=True,
                    slipping=self.bad_foot, normal_force=100., contacts=(contact,), support_regions=(hold,),
                    support_surfaces=("geom_" + hold,))
        return ContactSnapshot(float(self.session.data.time), ContactMode.PHYSICAL, hands, feet,
                               dict(self.contacts), tuple(Limb))

    def fake_transfer(self, model, data, scene, profile, reference, manager, request, **options):
        # Deliberately mocked mechanics: test only state/reference plumbing.
        initial = get_state_summary(model, data, manager)
        integration = tuple(float(v) for v in _integration_state(model, data))
        index = len(self.calls)
        self.calls.append((reference, request, options))
        success = index != self.fail_at
        steps = 0 if not success and self.atomic_failure else 1
        if steps:
            data.time += float(model.opt.timestep)
            data.qpos[2] += .03
            data.ctrl[:] = (index + 1) / 100.
            data.qacc_warmstart[:] = (index + 1) / 1000.
        if success:
            self.contacts[request.limb] = request.target
        final = get_state_summary(model, data, manager)
        final_reference = StaticReference(tuple(data.qpos), {}, self.contacts, ()) if success else None
        return {"success": success, "status": "SUCCESS" if success else "CONTACT_LOSS", "reason": "mock result",
                "request": request, "steps": steps, "duration_s": steps * float(model.opt.timestep),
                "initial_state": initial, "final_state": final, "initial_integration_state": integration,
                "final_integration_state": tuple(float(v) for v in _integration_state(model, data)),
                "final_contacts": dict(final.contact_configuration), "final_reference": final_reference,
                "readiness": {"ready": success, "duration": .5 if success else 0., "time": float(data.time)}}

    def spec(self, count=8, *, goals=None, rise=.15):
        expected = dict(self.session.scene.start_configuration)
        for limb, target in MOVES[:count]:
            expected[limb] = target
        return skills.SequenceSpec(f"declared_{count}", MOVES[:count], expected if goals is None else goals, rise)

    def test_eight_moves_cross_first_bank_without_reset_and_preserve_exact_boundaries(self):
        result = self.session.execute(self.spec())
        self.assertTrue(result["success"], result["reason"])
        self.assertEqual(result["completed_moves"], 8)
        self.assertIsNone(result["failed_index"])
        self.assertEqual(result["steps"], 8)
        self.assertEqual(result["duration_s"], 8 * .002)
        self.assertAlmostEqual(result["pelvis_rise_m"], .24)
        self.assertAlmostEqual(result["climber_com_rise_m"], .24)
        self.assertTrue(all(all(b[k] for k in ("full_state_equal", "integration_state_equal", "reference_identity_equal"))
                            for b in result["sequence_boundaries"]))
        self.assertEqual(len(result["macro_rows"]), 8)
        self.assertIs(self.session.reference, result["moves"][-1]["final_reference"])
        for i, (incoming, request, options) in enumerate(self.calls):
            expected = self.reference if i == 0 else result["moves"][i - 1]["final_reference"]
            self.assertIs(incoming, expected)
            self.assertIsNot(incoming, self.selection.source_reference)
            self.assertEqual(dict(request.source_contacts), result["moves"][i]["initial_state"].contact_configuration)
            self.assertEqual(dict(request.support_contacts), {l: h for l, h in request.source_contacts.items() if l != request.limb})
            self.assertTrue(result["moves"][i]["reference_query_audit"]["unchanged"])
            self.assertFalse(options["keep_samples"])
            self.assertIsNone(options["observer"])
            if request.limb.is_hand:
                self.assertEqual(request.hand_reach_s, 3.)
                self.assertEqual(request.whole_body.prepare_s, 2.)
            else:
                foot = request.foot_request
                source = canonical_geometry(self.session.scene.region(request.source)).foot_frame
                goal = canonical_geometry(self.session.scene.region(request.target)).foot_frame
                self.assertAlmostEqual(foot.lift_m, max(0., goal.position[2] - source.position[2]) + .02)
                self.assertEqual(foot.airborne_pitch_rad, -.25)
                self.assertEqual(foot.unload_s, 2.)
                self.assertEqual(foot.lift_s, 1.5)
                self.assertEqual(foot.support_s, .5)
                self.assertEqual(foot.reach_s, 3.)
                self.assertEqual(foot.contact_timeout_s, 3.)
                self.assertEqual(foot.load_s, 2.)
                self.assertEqual(foot.clearance_m, .02)
                self.assertEqual(foot.settle_timeout_s, 5.)
                self.assertEqual(request.whole_body.prepare_s, 4.)
        self.assertTrue(all(c.kwargs["prepare_s"] == 2. for c in self.hand.call_args_list))
        self.gm.completed_native_step.assert_not_called()

    def test_six_moves_with_required_subset_and_real_endpoint_measurements(self):
        initial = self.session.measure()
        result = self.session.execute(self.spec(6, goals={Limb.RIGHT_HAND: "reach_target_2"}, rise=.12))
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["pelvis_rise_m"], .18)
        self.assertEqual(result["initial_measurement"], initial)
        self.assertEqual(result["final_contacts"], self.snapshot().configuration)
        self.assertEqual(result["final_integration_state"], tuple(_integration_state(self.session.model, self.session.data)))

    def test_first_native_failure_stops_even_if_atomic(self):
        self.fail_at, self.atomic_failure = 2, True
        result = self.session.execute(self.spec())
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "CONTACT_LOSS")
        self.assertEqual(result["failed_index"], 2)
        self.assertEqual(result["completed_moves"], 2)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(result["steps"], 2)
        self.assertIsNone(result["final_reference"])
        with self.assertRaisesRegex(RuntimeError, "nonfailed"):
            self.session.move(*MOVES[3])

    def test_scratch_rejection_does_not_execute_or_adopt_source(self):
        self.selection.feasible = False
        self.selection.motion = None
        self.selection.classification = "BOUNDED_CANDIDATE_SET_EXHAUSTED"
        before = self.session.measure()
        result = self.session.execute(self.spec())
        self.assertEqual(result["status"], self.selection.classification)
        self.assertEqual(result["failed_index"], 0)
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["final_measurement"], before)
        self.transfer.assert_not_called()
        self.assertIs(self.session.reference, self.reference)

    def test_all_moves_are_not_completion_without_measured_goal_and_rise(self):
        result = self.session.execute(self.spec(1, goals={Limb.RIGHT_HAND: "left_reach_target"}, rise=None))
        self.assertEqual(result["completed_moves"], 1)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "GOAL_NOT_REACHED")
        self.assertFalse(result["goal_contacts_match"])
        result = self.session.execute(skills.SequenceSpec("rise_not_met", (MOVES[2],), {Limb.LEFT_HAND: MOVES[2][1]}, .15))
        self.assertTrue(result["goal_contacts_match"])
        self.assertFalse(result["success"])
        self.assertFalse(result["min_pelvis_rise_met"])

    def test_invalid_hand_measurement_cannot_become_success(self):
        native = self.fake_transfer

        def transfer(*args, **kwargs):
            result = native(*args, **kwargs)
            self.bad_hand = True
            result["final_state"] = get_state_summary(self.session.model, self.session.data, self.gm)
            return result

        self.transfer.side_effect = transfer
        result = self.session.execute(self.spec(1, rise=None))
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "CONTROL_FAILURE")

    def test_slipping_foot_cannot_become_goal_completion(self):
        native = self.fake_transfer

        def transfer(*args, **kwargs):
            result = native(*args, **kwargs)
            self.bad_foot = True
            result["final_state"] = get_state_summary(self.session.model, self.session.data, self.gm)
            return result

        self.transfer.side_effect = transfer
        result = self.session.execute(self.spec(1, rise=None))
        self.assertFalse(result["success"])
        self.assertFalse(result["final_measurement"]["contacts_valid"])
        self.assertEqual(result["status"], "CONTROL_FAILURE")

    def test_readiness_requires_current_sustained_native_evidence(self):
        native = self.fake_transfer

        def transfer(*args, **kwargs):
            result = native(*args, **kwargs)
            result["readiness"]["duration"] = .1
            return result

        self.transfer.side_effect = transfer
        result = self.session.execute(self.spec(1, rise=None))
        self.assertFalse(result["success"])
        self.assertEqual(result["completed_moves"], 0)

    def test_reference_queries_are_audited_including_fatigue_and_model(self):
        def mutate(*args, **kwargs):
            self.gm._fatigue_step_count += 1
            return self.selection

        self.hand.side_effect = mutate
        with self.assertRaisesRegex(RuntimeError, "Reference query mutated"):
            self.session.move(*MOVES[0])
        self.transfer.assert_not_called()

    def test_model_query_mutation_is_detected(self):
        old = float(self.session.model.body_mass[1])

        def mutate(*args, **kwargs):
            self.session.model.body_mass[1] += .1
            return self.selection

        self.hand.side_effect = mutate
        try:
            with self.assertRaisesRegex(RuntimeError, "Reference query mutated"):
                self.session.move(*MOVES[0])
        finally:
            self.session.model.body_mass[1] = old
        self.transfer.assert_not_called()

    def test_query_cannot_change_integration_warmstart(self):
        def mutate(*args, **kwargs):
            self.session.data.qacc_warmstart[0] += 1e-12
            return self.selection

        self.hand.side_effect = mutate
        with self.assertRaisesRegex(RuntimeError, "Reference query mutated"):
            self.session.move(*MOVES[0])
        self.transfer.assert_not_called()

    def test_boundary_checks_warmstart_ctrl_and_reference_identity(self):
        self.session.move(*MOVES[0])
        self.session.data.qacc_warmstart[0] += 1e-9
        with self.assertRaisesRegex(RuntimeError, "Climbing boundary changed"):
            self.session.move(*MOVES[1])

    def test_stock_foot_request_retains_exact_constructor_arguments(self):
        limb, target = MOVES[1]
        source = self.contacts[limb]
        start = canonical_geometry(self.session.scene.region(source)).foot_frame
        goal = canonical_geometry(self.session.scene.region(target)).foot_frame
        with patch.object(skills, "FootRequest", wraps=skills.FootRequest) as request:
            self.session.move(limb, target)
        request.assert_called_once_with(limb, source, target,
            lift_m=max(0., goal.position[2] - start.position[2]) + .02, airborne_pitch_rad=-.25)
        self.foot.assert_called_once()

    def test_bounded_foot_import_is_lazy_and_receives_same_explicit_request(self):
        self.session.foot_reference_mode = "bounded"
        selector = Mock(return_value=SimpleNamespace(feasible=True, motion=SimpleNamespace(prepare_s=4.)))
        module = SimpleNamespace(choose_foot_reference=selector)
        with patch.dict(sys.modules, {"boulder_v1.foot_reference_candidates": module}):
            move = self.session.move(*MOVES[1])
        selection_request = selector.call_args.args[6]
        self.assertIs(move["request"].foot_request, selection_request.foot_request)
        foot = selection_request.foot_request
        self.assertEqual((foot.lift_s, foot.separation_m, foot.separation_s), (3., .01, .3))
        stock = skills.FootRequest(foot.limb, foot.source, foot.target,
                                  lift_m=foot.lift_m, airborne_pitch_rad=-.25)
        self.assertEqual(replace(foot, lift_s=stock.lift_s,
                                 separation_m=stock.separation_m, separation_s=stock.separation_s), stock)
        self.assertEqual(selector.call_args.kwargs, {"prepare_s": 4.})
        self.assertIs(self.session.last_selection, selector.return_value)
        self.foot.assert_not_called()

    def test_continuation_function_never_initializes_source_or_fatigue(self):
        session = self.session
        result = skills.execute_skill_sequence(session.model, session.data, session.scene, session.profile,
            session.reference, session.manager, self.spec(1, rise=None))
        self.assertTrue(result["success"])
        self.gm.enable_fatigue.assert_not_called()
        self.gm.completed_native_step.assert_not_called()

    def test_training_observers_reject_before_reference_or_execution(self):
        with self.assertRaisesRegex(ValueError, "does not support observers"):
            self.session.execute(self.spec(), observer=Mock())
        self.hand.assert_not_called()
        self.transfer.assert_not_called()

    def test_audited_observer_tags_rows_without_mutating_them(self):
        self.session.execution_mode = "audited"
        row, display_model, display_data = {"phase": "REACH"}, object(), object()
        native = self.fake_transfer

        def transfer(*args, **kwargs):
            kwargs["observer"](row, display_model, display_data)
            return native(*args, **kwargs)

        self.transfer.side_effect = transfer
        observer = Mock()
        self.session.execute(self.spec(1, rise=None), observer=observer)
        self.assertNotIn("move_index", row)
        self.assertEqual(observer.call_args.args[0]["move_count"], 1)
        self.assertIs(observer.call_args.args[1], display_model)

    def test_initialize_once_exposes_ownership_before_source_hold(self):
        session = self.session
        session.initialized = session._initialization_attempted = False
        session.reference = session.manager = None

        def hold(model, data, scene, profile, reference, manager, **kwargs):
            self.assertIs(session.reference, self.reference)
            self.assertIs(session.manager, self.gm)
            self.assertTrue(session.initialized)
            self.gm.enable_fatigue.assert_called_once_with()
            self.assertEqual(kwargs["duration"], 2.)
            self.assertEqual(kwargs["settle"], 1.)
            self.assertEqual(kwargs["score_window"], .5)
            return {"success": True, "status": "SUCCESS", "reason": "mock source"}

        with patch.object(skills, "initialize_static_reference", return_value=(self.reference, self.gm)) as initialize, \
                patch.object(skills, "execute_static_hold", side_effect=hold) as static:
            self.assertIs(session.unwrapped, session)
            self.assertTrue(session.initialize()["success"])
            with self.assertRaisesRegex(RuntimeError, "only once"):
                session.initialize()
        initialize.assert_called_once()
        static.assert_called_once()

    def test_source_failure_cannot_execute_a_move(self):
        self.session._stopped = True
        self.session.initial_static = {"success": False, "status": "CONTACT_LOSS", "reason": "mock source failure"}
        result = self.session.execute(self.spec())
        self.assertFalse(result["success"])
        self.assertEqual(result["completed_moves"], 0)
        self.assertEqual(result["failed_index"], 0)
        self.transfer.assert_not_called()

    def test_constructor_builds_only_and_run_helper_owns_exactly_one_source(self):
        with patch.object(skills, "build_skill_fixture", return_value=self.fixture) as build:
            session = skills.NativeClimbingSession(fixture="short")
        build.assert_called_once_with(None, .002, levels=1, task=None)
        self.assertFalse(session.initialized)
        self.assertIsNone(session.manager)
        self.assertIsNone(session.reference)
        with patch.object(skills, "NativeClimbingSession", return_value=self.session), \
                patch.object(self.session, "initialize", return_value={"success": True}) as initialize:
            result = skills.run_skill_sequence(self.spec(1, rise=None))
        initialize.assert_called_once_with(observer=None)
        self.assertTrue(result["success"])
        self.assertIs(result["fixture_inputs"], self.fixture[-1])

    def test_task_is_forwarded_unchanged_by_session_and_run_helper(self):
        task = TaskConfig(left_quality=1., right_quality=.3)
        for fixture, levels in (("short", 1), ("two_level", 2)):
            with patch.object(skills, "build_skill_fixture", return_value=self.fixture) as build:
                session = skills.NativeClimbingSession(fixture=fixture, task=task)
            build.assert_called_once_with(None, .002, levels=levels, task=task)
            self.assertFalse(session.initialized)
            self.assertIsNone(session.manager)
        with patch.object(skills, "NativeClimbingSession", return_value=self.session) as create, \
                patch.object(self.session, "initialize", return_value={"success": True}):
            skills.run_skill_sequence(self.spec(1, rise=None), task=task)
        self.assertIs(create.call_args.kwargs["task"], task)

    def test_spec_is_frozen_and_ids_are_validated_before_execution(self):
        spec = self.spec()
        with self.assertRaises(FrozenInstanceError):
            spec.name = "changed"
        with self.assertRaises(TypeError):
            spec.goal_contacts[Limb.RIGHT_HAND] = "reach_target"
        for goals in ({}, {"RIGHT_HAND": "reach_target"}):
            with self.assertRaises(ValueError):
                skills.SequenceSpec("bad", MOVES, goals)
        with self.assertRaises(ValueError):
            skills.SequenceSpec("bad", MOVES, spec.goal_contacts, float("nan"))
        with self.assertRaises(KeyError):
            self.session.execute(skills.SequenceSpec("bad_id", ((Limb.RIGHT_HAND, "missing"),), spec.goal_contacts))
        with self.assertRaises(ValueError):
            self.session.execute(skills.SequenceSpec("bad_affordance", ((Limb.RIGHT_HAND, "foot_target"),), spec.goal_contacts))
        self.transfer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
