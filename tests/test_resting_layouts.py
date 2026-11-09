"""Pure arithmetic and guarded compile/FK tests, never force solves or admission.

Install run_reliability_tests guards PLUS forward/inverse/Skip alias guards before
application imports. These tests intentionally refuse a stepping-only guard.
"""
import ast
from dataclasses import replace
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

_BLOCKED = ("mj_forward", "mj_forwardSkip", "mj_inverse", "mj_inverseSkip",
            "mj_step", "mj_step1", "mj_step2")
for _module in ("mujoco", "mujoco._functions"):
    if any(name not in getattr(sys.modules.get(_module), "_nonphysical_entries", {}) for name in _BLOCKED):
        raise RuntimeError("Install forward/inverse/step guards on all native aliases before test/application imports")

import mujoco
import numpy as np

from boulder_v1 import resting_layouts as layouts
from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.schema import Affordance, ClimberProfile, Limb, SourceType


class RestingLayoutTests(unittest.TestCase):
    def test_native_alias_guards_are_installed(self):
        for name in _BLOCKED:
            for owner in (mujoco, sys.modules["mujoco._functions"]):
                self.assertIn(name, owner._nonphysical_entries)
                self.assertFalse(inspect.isbuiltin(getattr(owner, name)))
                self.assertIs(getattr(owner, name), vars(owner)[name])

    def test_pure_json_api_is_fresh_finite_and_has_no_saved_inputs(self):
        with patch.object(layouts, "build_mjcf", side_effect=AssertionError("No compilation")), \
                patch.object(mujoco, "MjData", side_effect=AssertionError("No native data")), \
                patch("builtins.open", side_effect=AssertionError("No files")), \
                patch.object(Path, "open", side_effect=AssertionError("No saved files")):
            for layout in ("symmetric", "asymmetric"):
                design = layouts.layout_design(layout)
                self.assertEqual(json.loads(json.dumps(design, allow_nan=False)), design)
                self.assertEqual(design["schema"], "resting_layout_design_v1")
                self.assertEqual(design["id"], f"resting_{layout}_v1")
                self.assertEqual(design["design_profile"], ClimberProfile("baseline").to_dict())
                self.assertEqual(len(design["joints"]), 25)
                self.assertEqual(set(design["contacts"]), {limb.value for limb in Limb})
                self.assertEqual(set(design["analytic_points"]), {"pelvis", "shoulders", "elbows", "wrists",
                    "hands", "hips", "knees", "ankles", "foot_sites", "shoe_centers", "sole_corners"})
                for name, points in design["analytic_points"].items():
                    if name != "pelvis":
                        self.assertEqual(set(points), {"left", "right"})
                self.assertTrue(design["geometry_only"])
                for flag in ("source_admitted", "physical_validated", "mjx_validated"):
                    self.assertFalse(design[flag])
                self.assertEqual(design["force_and_effort"], "UNMEASURED")
                self.assertEqual((design["native_steps"], design["force_solves"], design["source_compression_m"]), (0, 0, 0.))
                self.assertEqual(layouts.resting_scene(layout).metadata["layout_id"], design["id"])
                design["joints"]["waist_pitch"] = 100.
                design["analytic_points"]["hands"]["left"][2] = 100.
                design["holds"].clear()
                fresh = layouts.layout_design(layout)
                self.assertEqual(fresh["joints"]["waist_pitch"], 0.)
                self.assertEqual(len(fresh["holds"]), 4)
                self.assertLess(fresh["analytic_points"]["hands"]["left"][2], 2.)

    def test_exact_anthropometric_construction_and_compactness(self):
        symmetric = layouts.layout_design("symmetric")
        asymmetric = layouts.layout_design("asymmetric")
        top = symmetric["construction"]["source_foothold_top_z_m"]
        self.assertAlmostEqual(top, .26793406538858036, places=14)
        self.assertAlmostEqual(symmetric["root_position"][2], .8039340653885804, places=14)
        self.assertEqual(symmetric["root_position"], asymmetric["root_position"])
        self.assertAlmostEqual(symmetric["root_position"][1],
            -.046 - (.31 * math.sin(1.9) + .27 * math.sin(2.2) + .04), places=14)
        for design in (symmetric, asymmetric):
            points = design["analytic_points"]
            self.assertLess(design["root_position"][2], 1.)
            for side in ("left", "right"):
                self.assertLess(points["hands"][side][2], 1.770098595622092)
                self.assertAlmostEqual(points["hands"][side][1], -.046, places=14)
                self.assertAlmostEqual(points["foot_sites"][side][1], -.065, places=14)
                self.assertAlmostEqual(points["foot_sites"][side][0], points["hips"][side][0], places=14)
                self.assertAlmostEqual(design["posture_degrees"]["joints"][f"{side}_elbow"], math.degrees(.3))
                self.assertTrue(70. < design["posture_degrees"]["joints"][f"{side}_knee"] < 110.)
                self.assertTrue(70. < design["posture_degrees"]["sagittal_hip_pitch"][side] < 110.)
                for segment, length in (("shoulders", .31), ("elbows", .27)):
                    endpoint = "elbows" if segment == "shoulders" else "wrists"
                    self.assertAlmostEqual(math.dist(points[segment][side], points[endpoint][side]), length, places=14)
                self.assertAlmostEqual(math.dist(points["hips"][side], points["knees"][side]), .42, places=14)
                self.assertAlmostEqual(math.dist(points["knees"][side], points["ankles"][side]), math.hypot(.02, .4), places=14)
            self.assertEqual(design["construction"]["foot_half_depth_components_m"], {
                "visual_toe_beyond_end": .053, "site_tangent_offset": .01, "toe_wall_clearance": .012})
        self.assertAlmostEqual(symmetric["analytic_points"]["hips"]["right"][0], .1275)
        self.assertEqual(symmetric["root_quaternion"], [1., 0., 0., 0.])
        psi = math.radians(12.)
        np.testing.assert_allclose(asymmetric["root_quaternion"], [math.cos(psi / 2), 0, 0, math.sin(psi / 2)], atol=1e-15)
        self.assertEqual(asymmetric["joints"]["waist_yaw"], -psi)
        self.assertEqual(symmetric["analytic_points"]["hands"], asymmetric["analytic_points"]["hands"])
        for side, sign in (("left", -1), ("right", 1)):
            hip = asymmetric["analytic_points"]["hips"][side]
            self.assertAlmostEqual(hip[0], sign * .1275 * math.cos(psi))
            self.assertAlmostEqual(hip[1], asymmetric["root_position"][1] + sign * .1275 * math.sin(psi))
        corners = asymmetric["analytic_points"]["sole_corners"]
        self.assertAlmostEqual(corners["left"][0][2] - corners["right"][0][2], .0574, places=14)

    def test_four_support_scene_shapes_frames_and_flush_wall(self):
        for layout in ("symmetric", "asymmetric"):
            design, scene = layouts.layout_design(layout), layouts.resting_scene(layout)
            self.assertEqual(len(scene.walls), 1)
            self.assertEqual(scene.walls[0].center[1] - scene.walls[0].size[1], 0.)
            self.assertEqual(len(scene.contact_regions), 4)
            self.assertEqual(scene.goal_regions, ())
            self.assertEqual({limb.value: hold for limb, hold in scene.start_configuration.items()}, design["contacts"])
            for limb, name in scene.start_configuration.items():
                region = scene.region(name)
                side = "left" if name.startswith("left") else "right"
                self.assertEqual(region.source_type, SourceType.HOLD)
                self.assertEqual(region.normal, (0., -1., 0.))
                self.assertEqual((region.friction, region.grip_quality), (.9, 1.))
                geometry = canonical_geometry(region)
                if limb.is_hand:
                    self.assertEqual(region.affordances, frozenset((Affordance.GRASP,)))
                    self.assertEqual(region.radius, .02)
                    self.assertIsNone(region.half_size)
                    self.assertAlmostEqual(region.position[1] + region.radius, 0., places=14)
                    np.testing.assert_allclose(geometry.hand_frame.position, design["analytic_points"]["hands"][side], atol=1e-14)
                else:
                    self.assertEqual(region.affordances, frozenset((Affordance.STEP,)))
                    np.testing.assert_allclose(region.half_size, (.06, .075, .03), rtol=0, atol=1e-15)
                    self.assertAlmostEqual(region.position[1] + region.half_size[1], 0., places=14)
                    np.testing.assert_allclose(np.subtract(design["analytic_points"]["foot_sites"][side],
                        geometry.foot_frame.position), (0., .01, 0.), rtol=0, atol=1e-14)

    def test_fixture_abi_fresh_data_and_metadata_without_force_evaluation(self):
        for layout in ("symmetric", "asymmetric"):
            for dt in (.001, .002):
                model, data, scene, profile, seed, meta = layouts.make_resting_fixture(timestep=dt, layout=layout)
                self.assertEqual((model.nq, model.nv, model.nu, model.neq), (32, 31, 25, 4))
                self.assertEqual(model.opt.timestep, dt)
                self.assertEqual(model.opt.iterations, 100)
                self.assertEqual(model.opt.tolerance, 1e-10)
                self.assertEqual(float(model.numeric("contact_mode").data[0]), 0.)
                self.assertEqual(profile, ClimberProfile("baseline"))
                self.assertEqual(meta["model_xml_sha256"], hashlib.sha256(meta["mjcf_xml"].encode()).hexdigest())
                self.assertEqual(meta["profile"], profile.to_dict())
                self.assertEqual(meta["design_profile"], ClimberProfile("baseline").to_dict())
                self.assertEqual(meta["scene"], scene.to_dict())
                self.assertEqual(meta["layout_id"], f"resting_{layout}_v1")
                self.assertEqual(meta["layout_design"], layouts.layout_design(layout))
                self.assertEqual(meta["seed_qpos"], tuple(seed))
                self.assertEqual(meta["source_compression_m"], 0.)
                self.assertEqual((meta["native_steps"], meta["force_solves"]), (0, 0))
                for flag in ("source_admitted", "physical_validated", "mjx_validated"):
                    self.assertFalse(meta[flag])
                self.assertEqual(meta["force_and_effort"], "UNMEASURED")
                json.dumps(meta, allow_nan=False)
                self.assertTrue(np.isfinite(seed).all())
                np.testing.assert_array_equal(data.qpos, model.qpos0)
                self.assertFalse(np.array_equal(data.qpos, seed))
                self.assertEqual(data.time, 0.)
                for name in ("qvel", "ctrl", "eq_active", "qacc", "qacc_warmstart", "qfrc_applied",
                             "xfrc_applied", "qfrc_constraint", "qfrc_actuator"):
                    self.assertFalse(np.any(getattr(data, name)), name)
                for eq in range(model.neq):
                    self.assertEqual(model.eq_type[eq], mujoco.mjtEq.mjEQ_CONNECT)
                    for site in (model.eq_obj1id[eq], model.eq_obj2id[eq]):
                        self.assertNotIn(model.body(int(model.site_bodyid[site])).name, ("left_foot", "right_foot"))

    def test_compiled_rom_and_all_analytic_points_match_kinematics_only(self):
        for layout in ("symmetric", "asymmetric"):
            model, data, scene, _, seed, _ = layouts.make_resting_fixture(layout=layout)
            design = layouts.layout_design(layout)
            for name, angle in design["joints"].items():
                joint = model.joint(name)
                self.assertLessEqual(joint.range[0], angle, name)
                self.assertLessEqual(angle, joint.range[1], name)
                self.assertEqual(seed[int(joint.qposadr[0])], angle)
            data.qpos[:] = seed
            mujoco.mj_kinematics(model, data)
            np.testing.assert_allclose(data.body("pelvis").xpos, design["analytic_points"]["pelvis"], rtol=0, atol=1e-13)
            for side in ("left", "right"):
                for group, body in (("shoulders", "upper_arm"), ("elbows", "forearm"), ("wrists", "hand"),
                                    ("hips", "thigh"), ("knees", "shin"), ("ankles", "foot")):
                    np.testing.assert_allclose(data.body(f"{side}_{body}").xpos,
                        design["analytic_points"][group][side], rtol=0, atol=1e-13)
                for kind, group in (("hand", "hands"), ("foot", "foot_sites")):
                    site = data.site(f"{side}_{kind}_site")
                    np.testing.assert_allclose(site.xpos, design["analytic_points"][group][side], rtol=0, atol=1e-13)
                hand_target = canonical_geometry(scene.region(f"{side}_hand")).hand_frame
                np.testing.assert_allclose(data.site(f"{side}_hand_site").xmat.reshape(3, 3), hand_target.rotation, rtol=0, atol=1e-13)
                shoe = data.geom(f"{side}_foot_geom")
                rotation = shoe.xmat.reshape(3, 3)
                np.testing.assert_allclose(rotation, design["foot_rotations"][side], rtol=0, atol=1e-13)
                np.testing.assert_allclose(shoe.xpos, design["analytic_points"]["shoe_centers"][side], rtol=0, atol=1e-13)
                size = model.geom(f"{side}_foot_geom").size
                corners = [shoe.xpos + rotation @ (x * size[0], y * size[1], -size[2])
                           for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                np.testing.assert_allclose(corners, design["analytic_points"]["sole_corners"][side], rtol=0, atol=1e-13)
                region = scene.region(f"{side}_foot")
                self.assertAlmostEqual(min(corner[2] for corner in corners), region.position[2] + region.half_size[2], places=13)
                overlap_x = min(max(c[0] for c in corners), region.position[0] + .06) - max(min(c[0] for c in corners), region.position[0] - .06)
                overlap_y = min(max(c[1] for c in corners), region.position[1] + .075) - max(min(c[1] for c in corners), region.position[1] - .075)
                self.assertAlmostEqual(overlap_x * overlap_y, .010, places=13)
                for name, value in (("visual_toe_wall", .012), ("physical_shoe_wall", .025),
                                    ("palm_wall", .040), ("fingers_wall", .028), ("sole_to_top", 0.)):
                    self.assertAlmostEqual(design["gaps_m"][side][name], value, places=13)
            np.testing.assert_array_equal(data.qpos, seed)
            self.assertEqual(data.time, 0.)
            self.assertFalse(np.any(data.qfrc_constraint))
            self.assertFalse(np.any(data.ctrl))
            self.assertFalse(np.any(data.eq_active))

    def test_actual_visible_rig_wall_extents_and_unchanged_contact_parameters(self):
        for layout in ("symmetric", "asymmetric"):
            model, data, _, _, seed, _ = layouts.make_resting_fixture(layout=layout)
            data.qpos[:] = seed
            mujoco.mj_kinematics(model, data)
            gaps = []
            root = model.body("climber_root").id
            for geom in range(model.ngeom):
                if model.body_rootid[model.geom_bodyid[geom]] != root:
                    continue
                axes = data.geom_xmat[geom].reshape(3, 3)[1]
                size, kind = model.geom_size[geom], model.geom_type[geom]
                if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    extent = size[0]
                elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    extent = size[0] + abs(axes[2]) * size[1]
                elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                    extent = np.linalg.norm(axes * size)
                else:
                    self.assertEqual(kind, mujoco.mjtGeom.mjGEOM_BOX)
                    extent = np.abs(axes) @ size
                gaps.append(-data.geom_xpos[geom, 1] - extent)
            self.assertAlmostEqual(min(gaps), .012, places=13)
            for side in ("left", "right"):
                shoe = model.geom(f"{side}_foot_geom")
                np.testing.assert_array_equal(shoe.size, [.040, .095, .018])
                np.testing.assert_array_equal(shoe.pos, [0., .035, -.018])
                np.testing.assert_array_equal(shoe.friction, [1.8, .05, .005])
                np.testing.assert_array_equal(model.site(f"{side}_foot_site").pos, [0., .09, -.025])
                np.testing.assert_array_equal(model.joint(f"{side}_knee").axis, [-1., 0., 0.])
                for hold in ("left_foot", "right_foot"):
                    pair = next(i for i in range(model.npair) if
                        {int(model.pair_geom1[i]), int(model.pair_geom2[i])} == {shoe.id, model.geom(f"geom_{hold}").id})
                    np.testing.assert_array_equal(model.pair_friction[pair], [.9, .9, 0., 0., 0.])

    def test_changed_profile_never_relocates_world_or_retargets_seed(self):
        baseline = ClimberProfile("baseline")
        changed = replace(baseline, name="different", upper_arm_length=.28, forearm_length=.25,
                          thigh_length=.39, shin_length=.43, hip_width=.32, torso_length=.60,
                          shoulder_width=.46, mass_scale=1.1, strength_scale=.8, grip_capacity=700.)
        for layout in ("symmetric", "asymmetric"):
            base = layouts.make_resting_fixture(layout=layout)
            other = layouts.make_resting_fixture(changed, layout=layout)
            self.assertEqual(base[2], other[2])
            np.testing.assert_array_equal(base[4], other[4])
            self.assertEqual(other[3], changed)
            self.assertEqual(other[5]["profile"], changed.to_dict())
            self.assertEqual(other[5]["design_profile"], baseline.to_dict())
            self.assertEqual(other[5]["layout_design"], base[5]["layout_design"])
            self.assertNotEqual(base[5]["model_xml_sha256"], other[5]["model_xml_sha256"])
            self.assertIn("no profile retarget", other[5]["seed_scope"])
            self.assertFalse(other[5]["source_admitted"])
            other[1].qpos[:] = other[4]
            mujoco.mj_kinematics(other[0], other[1])
            target = canonical_geometry(other[2].region("left_hand")).hand_frame.position
            self.assertGreater(math.dist(other[1].site("left_hand_site").xpos, target), .01)
            reduced = layouts.make_resting_fixture(replace(baseline, rom_scale=.5), layout=layout)
            np.testing.assert_array_equal(base[4], reduced[4])
            self.assertGreater(reduced[4][int(reduced[0].joint("left_hip_pitch").qposadr[0])],
                               reduced[0].joint("left_hip_pitch").range[1])
            self.assertFalse(reduced[5]["source_admitted"])

    def test_invalid_inputs_and_no_execution_or_historical_constructor_calls(self):
        for value in (None, False, 1, [], {}, "", "historical", "high_reach"):
            for function in (layouts.layout_design, layouts.resting_scene):
                with self.assertRaises(ValueError):
                    function(value)
            with self.assertRaises(ValueError):
                layouts.make_resting_fixture(layout=value)
        for value in (None, True, "0.002", 0., .003, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                layouts.make_resting_fixture(timestep=value)
        for value in (False, "baseline", {}, 1):
            with self.assertRaises(ValueError):
                layouts.make_resting_fixture(value)
        tree = ast.parse(inspect.getsource(layouts))
        called = {node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
                  for node in ast.walk(tree) if isinstance(node, ast.Call)
                  and isinstance(node.func, (ast.Attribute, ast.Name))}
        self.assertFalse(called & set(_BLOCKED))
        self.assertFalse(called & {"mj_kinematics", "solve_contact_pose", "initialize_static_reference",
            "make_natural_fixture", "make_transfer_fixture", "minimize", "open", "read_text", "write_text"})
        self.assertEqual(layouts.__all__, ["layout_design", "resting_scene", "make_resting_fixture"])
