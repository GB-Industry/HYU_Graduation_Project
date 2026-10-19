"""Independent geometry tests; no native step, rollout, policy or checkpoint load."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
import json
import math
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1.geometry_preflight import contact_pairs, inspect_path_geometry, inspect_pose_geometry
from boulder_v1.schema import Limb


def forbidden(*args, **kwargs):
    raise AssertionError("Native integration/force solve forbidden in geometry tests")


def setUpModule():
    global guards
    guards = ExitStack()
    for name in ("mj_step", "mj_step1", "mj_step2"):
        guards.enter_context(patch.object(mujoco, name, new=forbidden))


def tearDownModule():
    guards.close()


def compile_scene(*, actor='type="sphere" size=".1"', obstacle='type="box" size=".1 .1 .1"',
                  obstacle_pos="0 0 1", extra="", contact="", option=""):
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><option {option}/><worldbody>'
        '<geom name="floor" type="plane" size="3 3 .1" pos="0 0 -10"/>'
        f'<body name="fixture" pos="{obstacle_pos}"><geom name="obstacle" {obstacle}/></body>'
        f'<body name="actor" pos="0 0 1"><freejoint/><geom name="actor_geom" {actor}/>{extra}</body>'
        f'</worldbody><contact>{contact}</contact></mujoco>')


def model_bytes(model):
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return buffer.tobytes()


class PoseGeometryTests(unittest.TestCase):
    def inspect(self, model, pose=None, pairs=(), **kwargs):
        with ExitStack() as stack:
            for name in ("mj_forward", "mj_resetData", "mj_contactForce", "mj_fwdConstraint"):
                stack.enter_context(patch.object(mujoco, name, new=forbidden))
            return inspect_pose_geometry(model, model.qpos0 if pose is None else pose, pairs, **kwargs)

    def test_world_weld_not_body_zero_and_signed_penetration(self):
        model = compile_scene()
        self.assertGreater(model.geom("obstacle").bodyid[0], 0)
        result = self.inspect(model)
        self.assertFalse(result.feasible)
        violation = next(v for v in result.violations if "obstacle" in v.geoms)
        self.assertEqual(violation.category, "world")
        self.assertEqual(violation.classification, "PENETRATION")
        self.assertAlmostEqual(violation.distance_m, -.2)
        self.assertAlmostEqual(result.minimum_clearance_m, -.2)
        self.assertEqual(result.pair_counts["moving_geoms"], 1)

    def test_unloaded_contacts_without_constraint_addresses_still_block(self):
        model = compile_scene()
        native = mujoco.mj_collision
        addresses = []

        def collision(m, data):
            native(m, data)
            addresses.extend(int(contact.efc_address) for contact in data.contact)

        with patch.object(mujoco, "mj_collision", new=collision):
            result = self.inspect(model)
        self.assertTrue(addresses)
        self.assertTrue(all(address < 0 for address in addresses))
        self.assertFalse(result.feasible)

    def test_positive_clearance_is_measured_outside_native_contact_margin(self):
        model = compile_scene(obstacle_pos=".2001 0 1")
        clear = self.inspect(model)
        self.assertTrue(clear.feasible, clear.reason)
        self.assertAlmostEqual(clear.minimum_clearance_m, .0001)
        tight = self.inspect(model, clearance_m=.0002)
        self.assertEqual(tight.classification, "CLEARANCE_VIOLATION")

    def test_roundoff_tolerance_is_not_a_millimetre_penetration_waiver(self):
        model = compile_scene(obstacle_pos=".1999995 0 1")
        self.assertTrue(self.inspect(model).feasible)
        self.assertFalse(self.inspect(model, penetration_tolerance_m=0.).feasible)
        model = compile_scene(obstacle_pos=".19999 0 1")
        self.assertFalse(self.inspect(model).feasible)

    def test_intended_pair_has_strict_depth_limit_and_does_not_exempt_other_geoms(self):
        model = compile_scene(extra='<geom name="other_geom" type="sphere" size=".1" pos=".01 0 0"/>')
        allowed = (("actor_geom", "obstacle"),)
        result = self.inspect(model, pairs=allowed)
        self.assertTrue(any(v.intended and v.classification == "INTENDED_PENETRATION" for v in result.violations))
        self.assertTrue(any(not v.intended and "other_geom" in v.geoms for v in result.violations))
        model = compile_scene(obstacle_pos=".1995 0 1")
        self.assertTrue(self.inspect(model, pairs=allowed, clearance_m=.02).feasible)
        for distance, valid in ((-.000999, True), (-.001, False), (-.001001, False)):
            with self.subTest(distance=distance), patch.object(mujoco, "mj_geomDistance", new=lambda *args: distance):
                self.assertEqual(self.inspect(model, pairs=(("actor_geom", "floor"), *allowed)).feasible, valid)

    def test_masks_exclusion_and_explicit_pairs_follow_compiled_policy(self):
        excluded = '<exclude body1="actor" body2="fixture"/>'
        explicit = '<pair geom1="actor_geom" geom2="obstacle"/>'
        cases = (
            ({"actor": 'type="sphere" size=".1" contype="0" conaffinity="0"'}, True),
            ({"actor": 'type="sphere" size=".1" contype="2" conaffinity="2"'}, True),
            ({"contact": excluded}, True),
            ({"actor": 'type="sphere" size=".1" contype="0" conaffinity="0"', "contact": excluded + explicit}, False),
        )
        for options, feasible in cases:
            with self.subTest(options=options):
                result = self.inspect(compile_scene(**options))
                self.assertEqual(result.feasible, feasible, result.reason)
                if not feasible:
                    self.assertTrue(any(v.explicit for v in result.violations))

    def test_explicit_fixed_fixed_overlap_blocks_but_unpaired_world_overlaps_are_ignored(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                contact = '<contact><pair geom1="fixed_a" geom2="fixed_b"/></contact>' if explicit else ""
                model = mujoco.MjModel.from_xml_string(
                    '<mujoco><worldbody><geom name="unpaired_world" type="sphere" size=".1"/>'
                    '<body name="fixture_a"><geom name="fixed_a" type="sphere" size=".1"/></body>'
                    '<body name="fixture_b"><geom name="fixed_b" type="sphere" size=".1"/></body>'
                    f'</worldbody>{contact}</mujoco>')
                np.testing.assert_array_equal(model.body_weldid, 0)
                data = mujoco.MjData(model)
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_collision(model, data)
                self.assertEqual(len(data.contact), int(explicit))
                result = self.inspect(model)
                self.assertEqual(result.feasible, not explicit)
                self.assertEqual(result.pair_counts["moving_geoms"], 0)
                for key in ("eligible", "world", "explicit", "checked"):
                    self.assertEqual(result.pair_counts[key], int(explicit))
                if explicit:
                    self.assertAlmostEqual(float(data.contact[0].dist), -.2)
                    self.assertEqual(result.classification, "PENETRATION")
                    self.assertEqual(len(result.violations), 1)
                    violation = result.violations[0]
                    self.assertEqual(set(violation.geoms), {"fixed_a", "fixed_b"})
                    self.assertEqual(violation.category, "world")
                    self.assertTrue(violation.explicit)
                    self.assertAlmostEqual(violation.distance_m, -.2)
                    self.assertAlmostEqual(result.minimum_clearance_m, -.2)
                else:
                    self.assertEqual(result.classification, "CLEAR")
                    self.assertFalse(result.violations)
                    self.assertIsNone(result.minimum_clearance_m)

    def test_welded_parent_and_filterparent_flag_and_explicit_override(self):
        welded = '<body name="child"><geom name="child_geom" type="sphere" size=".1"/></body>'
        jointed = '<body name="child"><joint name="hinge"/><geom name="child_geom" type="sphere" size=".1"/></body>'
        for extra, option, contact, collides in (
            (welded, "", "", False), (jointed, "", "", False),
            (jointed, '<flag filterparent="disable"/>', "", True),
            (jointed, "", '<pair geom1="actor_geom" geom2="child_geom"/>', True),
        ):
            model = compile_scene(extra=extra, obstacle_pos="4 0 1", contact=contact)
            if option:
                model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
            result = self.inspect(model)
            self.assertEqual(any(v.category == "self" for v in result.violations), collides)

    def test_nonadjacent_self_contact_including_welded_descendants(self):
        extra = ('<body name="middle" pos="0 0 .5"><joint name="middle_hinge"/>'
                 '<geom name="middle_geom" size=".01"/>'
                 '<body name="tip" pos="0 0 -.5"><joint name="tip_hinge"/>'
                 '<geom name="tip_geom" size=".1"/></body></body>')
        model = compile_scene(extra=extra, obstacle_pos="4 0 1")
        self.assertTrue(any(set(v.geoms) == {"actor_geom", "tip_geom"} for v in self.inspect(model).violations))

    def test_rotated_plane_box_capsule_and_ellipsoid_distances(self):
        for actor in ('type="box" size=".12 .03 .04" euler="0 .4 .2"',
                      'type="capsule" size=".04 .15" euler="0 .8 .2"',
                      'type="ellipsoid" size=".08 .06 .12"', 'type="cylinder" size=".05 .12"'):
            with self.subTest(actor=actor):
                model = compile_scene(actor=actor, obstacle='type="plane" size="2 2 .1" euler="0 1.5707963267948966 0"')
                self.assertFalse(self.inspect(model).feasible)
                pose = model.qpos0.copy()
                pose[0] = .5
                self.assertTrue(self.inspect(model, pose).feasible)

    def test_unsupported_callback_flags_and_distance_fail_closed(self):
        model = compile_scene(obstacle_pos="4 0 1")
        with patch.object(mujoco, "get_mjcb_contactfilter", new=lambda: forbidden):
            result = self.inspect(model)
        self.assertEqual(result.classification, "UNCERTIFIED")
        for flag in (mujoco.mjtDisableBit.mjDSBL_CONTACT, mujoco.mjtDisableBit.mjDSBL_CONSTRAINT):
            model.opt.disableflags = flag
            self.assertEqual(self.inspect(model).classification, "UNCERTIFIED")
        model.opt.disableflags = 0
        for distance in (math.nan, math.inf, 1e100):
            with patch.object(mujoco, "mj_geomDistance", new=lambda *args: distance):
                result = self.inspect(model)
            self.assertFalse(result.feasible)
            self.assertEqual(result.classification, "UNCERTIFIED")
        # Heightfields have native collision routines, but are not certified by this distance inspector.
        xml = ('<mujoco><asset><hfield name="terrain" nrow="2" ncol="2" size="1 1 .1 .1"/></asset>'
               '<worldbody><geom name="terrain_geom" type="hfield" hfield="terrain"/>'
               '<body pos="0 0 1"><freejoint/><geom name="ball" size=".1"/></body></worldbody></mujoco>')
        result = self.inspect(mujoco.MjModel.from_xml_string(xml))
        self.assertEqual(result.classification, "UNCERTIFIED")
        self.assertGreater(result.pair_counts["unsupported"], 0)

    def test_unsupported_mocap_and_sleep_require_more_than_a_pose(self):
        model = compile_scene(obstacle_pos="4 0 1")
        model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        self.assertEqual(self.inspect(model).classification, "UNCERTIFIED")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body mocap="true"><geom size=".1"/></body>'
            '<body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
        self.assertEqual(self.inspect(model).classification, "UNCERTIFIED")

    def test_coincident_convex_centers_cannot_false_pass_with_zero_distance(self):
        model = compile_scene(actor='type="ellipsoid" size=".135 .095 .0672"',
                              obstacle='type="box" size=".05 .05 .05"')
        for allowed in ((), (("actor_geom", "obstacle"),)):
            result = self.inspect(model, pairs=allowed)
            self.assertFalse(result.feasible)
            self.assertEqual(result.classification, "UNCERTIFIED")
            self.assertTrue(any("CCD tolerance" in v.reason for v in result.violations))

    def test_model_pose_and_unrelated_live_data_unchanged_and_results_are_values(self):
        model = compile_scene()
        live = mujoco.MjData(model)
        live.qvel[:] = .12
        live.ctrl[:] = .3
        live.qacc_warmstart[:] = .4
        live.time = .7
        pose = model.qpos0.copy()
        before_model, before_pose = model_bytes(model), pose.tobytes()
        fields = ("qpos", "qvel", "ctrl", "qacc", "qacc_warmstart", "eq_active", "xfrc_applied", "qfrc_applied")
        before_live = {key: getattr(live, key).tobytes() for key in fields}
        result = self.inspect(model, pose)
        self.assertEqual(model_bytes(model), before_model)
        self.assertEqual(pose.tobytes(), before_pose)
        self.assertEqual(before_live, {key: getattr(live, key).tobytes() for key in fields})
        self.assertEqual(live.time, .7)
        with self.assertRaises(FrozenInstanceError):
            result.feasible = True
        with self.assertRaises(TypeError):
            result.pair_counts["checked"] = 0
        with self.assertRaises(FrozenInstanceError):
            result.violations[0].distance_m = 0.
        json.dumps(result.to_dict(), allow_nan=False)

    def test_invalid_inputs_fail_before_kinematics(self):
        model = compile_scene()
        for options in ({"clearance_m": True}, {"penetration_tolerance_m": -1.},
                        {"intended_penetration_m": 0.}, {"clearance_m": math.inf}):
            with self.assertRaises(ValueError):
                self.inspect(model, **options)
        for pairs in (("actor_geom", "obstacle"), (("actor_geom", "missing"),),
                      (("actor_geom", "actor_geom"),), "*"):
            with self.assertRaises(ValueError):
                self.inspect(model, pairs=pairs)
        bad = model.qpos0.copy()
        bad[3:7] *= 2.
        with patch.object(mujoco, "mj_kinematics", new=forbidden):
            for pose in (bad, np.full(model.nq, math.nan), model.qpos0[:-1], model.qpos0[:, None]):
                with self.assertRaises(ValueError):
                    self.inspect(model, pose)


class FixtureGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from boulder_v1.climbing_skills import build_skill_fixture
        from boulder_v1.mjcf_builder import build_mjcf
        cls.short = build_skill_fixture(levels=1)
        _, _, scene, profile, seed, _ = cls.short
        additions = []
        for limb, first, target in (
            (Limb.LEFT_FOOT, "foot_target", "foot_target_2"),
            (Limb.RIGHT_FOOT, "right_foot_target", "right_foot_target_2"),
        ):
            source = scene.region(scene.start_configuration[limb])
            additions.append(replace(source, id=target,
                position=(*source.position[:2], scene.region(first).position[2] + .18)))
        # Frozen historical counterexample, independent of future two-level placement repairs.
        bad_scene = replace(scene, contact_regions=(*scene.contact_regions, *additions))
        model = mujoco.MjModel.from_xml_string(build_mjcf(bad_scene, profile))
        cls.extended = model, mujoco.MjData(model), bad_scene, profile, seed, {}

    @classmethod
    def tearDownClass(cls):
        del cls.short, cls.extended

    def test_original_short_source_and_all_21_physical_geoms(self):
        model, _, scene, _, seed, _ = self.short
        with patch.object(mujoco, "mj_forward", new=forbidden), patch.object(mujoco, "mj_resetData", new=forbidden):
            result = inspect_pose_geometry(model, seed, contact_pairs(model, scene.start_configuration))
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(result.pair_counts["moving_geoms"], 21)
        self.assertEqual(result.pair_counts["self"], 148)
        self.assertEqual(result.pair_counts["world"], 231)
        self.assertEqual(result.pair_counts["explicit"], 22)
        self.assertEqual(result.pair_counts["checked"], result.pair_counts["eligible"])

    def test_whole_body_wall_and_unused_hold_not_just_effectors(self):
        from boulder_v1.mjcf_builder import build_mjcf
        _, _, scene, profile, seed, _ = self.short
        original_model = self.short[0]
        scratch = mujoco.MjData(original_model)
        scratch.qpos[:] = seed
        mujoco.mj_kinematics(original_model, scratch)
        position = tuple(scratch.geom("pelvis_geom").xpos)
        for kind in ("wall", "unused_hold"):
            if kind == "wall":
                modified = replace(scene, walls=(replace(scene.walls[0], center=position, size=(.05, .05, .05)),))
                obstacle = f"{scene.walls[0].id}_geom"
            else:
                region = replace(scene.region("left_foot"), id="unused_blocker", position=position)
                modified = replace(scene, contact_regions=(*scene.contact_regions, region))
                obstacle = "geom_unused_blocker"
            model = mujoco.MjModel.from_xml_string(build_mjcf(modified, profile))
            result = inspect_pose_geometry(model, seed, contact_pairs(model, modified.start_configuration))
            self.assertFalse(result.feasible)
            self.assertTrue(any(set(v.geoms) == {"pelvis_geom", obstacle} for v in result.violations), result.to_dict())

    def test_known_second_tier_shin_penetrations_before_any_admission(self):
        model, data, scene, _, seed, _ = self.extended
        before = model_bytes(model), data.qpos.tobytes(), seed.tobytes()
        with ExitStack() as stack:
            for name in ("mj_forward", "mj_resetData", "mj_contactForce"):
                stack.enter_context(patch.object(mujoco, name, new=forbidden))
            result = inspect_pose_geometry(model, seed, contact_pairs(model, scene.start_configuration))
        distances = {frozenset(v.geoms): v.distance_m for v in result.violations}
        for side, target in (("left", "foot_target_2"), ("right", "right_foot_target_2")):
            self.assertAlmostEqual(distances[frozenset((f"{side}_shin_collider", f"geom_{target}"))],
                                   -.028208348754011507, places=10)
        self.assertFalse(result.feasible)
        self.assertEqual(before, (model_bytes(model), data.qpos.tobytes(), seed.tobytes()))
        self.assertEqual(data.time, 0.)

    def test_contact_pairs_require_actual_limbs_and_exact_world_holds(self):
        model, _, scene, _, _, _ = self.short
        pairs = contact_pairs(model, scene.start_configuration)
        self.assertEqual(len(pairs), 4)
        self.assertIn(("left_foot_geom", "geom_left_foot"), pairs)
        self.assertEqual(contact_pairs(model, {Limb.LEFT_HAND: "left_hand"}), (("left_hand_geom", "geom_left_hand"),))
        for contacts in ({"LEFT_HAND": "left_hand"}, {Limb.LEFT_FOOT: "floor"}, {Limb.RIGHT_HAND: "missing"}):
            with self.assertRaises(ValueError):
                contact_pairs(model, contacts)


class PathGeometryTests(unittest.TestCase):
    def test_clear_endpoints_but_colliding_midpoint_rejected_without_mutation(self):
        model = compile_scene()
        poses = np.tile(model.qpos0, (2, 1))
        poses[:, 0] = (-.4, .4)
        before = poses.tobytes(), model_bytes(model)
        result = inspect_path_geometry(model, poses)
        self.assertFalse(result.feasible)
        self.assertEqual(result.classification, "PENETRATION")
        self.assertIn(.5, result.sample_parameters)
        self.assertTrue(all(v.path_parameter == .5 for v in result.violations))
        self.assertEqual(before, (poses.tobytes(), model_bytes(model)))

    def test_subdivision_clearance_limits_and_no_continuous_certificate(self):
        model = compile_scene(obstacle_pos="4 0 1")
        poses = np.tile(model.qpos0, (2, 1))
        poses[1, 0] = .1
        poses[1, 3:7] = (math.cos(.2), 0., 0., math.sin(.2))
        result = inspect_path_geometry(model, poses, max_joint_step_rad=.1, max_root_step_m=.025)
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(result.classification, "SAMPLED_CLEAR")
        self.assertFalse(result.continuous_certified)
        self.assertGreater(result.samples_checked, 3)
        self.assertAlmostEqual(result.bounds["largest_joint_delta_rad"], .4)
        self.assertAlmostEqual(result.bounds["largest_root_delta_m"], .1)
        self.assertLessEqual(result.bounds["largest_sample_joint_delta_rad"], .1)
        self.assertLessEqual(result.bounds["largest_sample_root_delta_m"], .025)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_budget_exhaustion_is_uncertified_not_clear(self):
        model = compile_scene(obstacle_pos="4 0 1")
        poses = np.tile(model.qpos0, (2, 1))
        poses[1, 0] = .2
        for budget in (1, 2, 3, 4):
            result = inspect_path_geometry(model, poses, max_samples=budget, max_root_step_m=.001)
            self.assertFalse(result.feasible)
            self.assertEqual(result.classification, "UNCERTIFIED")
            self.assertEqual(result.samples_checked, budget)

    def test_per_pose_policies_do_not_union_source_and_target_exemptions(self):
        model = compile_scene(obstacle_pos=".1995 0 1")
        poses = np.tile(model.qpos0, (2, 1))
        policy = (("actor_geom", "obstacle"),)
        self.assertTrue(inspect_path_geometry(model, poses, policies=(policy, policy)).feasible)
        result = inspect_path_geometry(model, poses, policies=(policy, ()))
        self.assertFalse(result.feasible)
        self.assertEqual(result.violations[0].path_parameter, 1.)
        poses[:, 0] = (0., .4)
        # The first endpoint touches the source; the last is clear. No source permission in between.
        result = inspect_path_geometry(model, poses, policies=(policy, (("floor", "actor_geom"),)))
        self.assertFalse(result.feasible)
        self.assertEqual(result.violations[0].path_parameter, .5)
        self.assertFalse(result.violations[0].intended)

    def test_hinge_delta_not_quaternion_components_and_antipodal_roots(self):
        model = compile_scene(obstacle_pos="4 0 1", extra=(
            '<body pos="0 0 .3"><joint name="hinge"/><geom size=".01"/></body>'))
        poses = np.tile(model.qpos0, (2, 1))
        poses[1, 3:7] *= -1.
        poses[1, -1] = .32
        result = inspect_path_geometry(model, poses, max_joint_step_rad=.1)
        self.assertTrue(result.feasible, result.reason)
        self.assertAlmostEqual(result.bounds["largest_joint_delta_rad"], .32)
        self.assertLessEqual(result.bounds["largest_sample_joint_delta_rad"], .1)

    def test_single_pose_and_invalid_path_options(self):
        model = compile_scene(obstacle_pos="4 0 1")
        poses = np.array([model.qpos0])
        self.assertTrue(inspect_path_geometry(model, poses, max_samples=1).feasible)
        for options in ({"max_samples": True}, {"max_samples": 0}, {"max_joint_step_rad": 0.},
                        {"max_root_step_m": math.nan}, {"policies": ()}):
            with self.assertRaises(ValueError):
                inspect_path_geometry(model, poses, **options)
        for rows in ([], model.qpos0, poses[:, :-1]):
            with self.assertRaises(ValueError):
                inspect_path_geometry(model, rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
