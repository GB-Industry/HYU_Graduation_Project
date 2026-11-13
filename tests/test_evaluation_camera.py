"""Pure geometry only: no package __init__, engine, GL or account imports."""
import builtins
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

_spec = importlib.util.spec_from_file_location("_test_evaluation_camera",
    Path(__file__).resolve().parents[1] / "src/boulder_v1/evaluation_camera.py")
camera = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera)


def fixture(name="resting_wall_geom"):
    xml = f'''<mujoco><compiler angle="radian"/><worldbody>
      <body name="arbitrary_surface" pos="0 .05 1.5">
        <geom name="{name}" type="box" size="1.15 .05 1.5" rgba=".6 .6 .7 1"/>
      </body>
      <body name="climber_root" pos="0 -.46 1.25"><freejoint/></body>
      <body name="contact_H1" pos="0 -.04 1.4"><geom name="geom_H1" type="box" size=".1 .04 .08"/></body>
    </worldbody><equality><weld/><weld/></equality></mujoco>'''
    scene = dict(scale=1., walls=[dict(id="unrelated_scene_name", center=[0., .05, 1.5],
        size=[1.15, .05, 1.5], normal=[0., -1., 0.])], contact_regions=[dict(id="H1")])
    return dict(scene=scene), xml


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.bank, self.xml = fixture()
        self.surfaces = camera.wall_surfaces_from_scene(self.bank, self.xml)
        self.bounds = dict(minimum_world_m=[-.5, -.9, .2], maximum_world_m=[.5, 0., 2.])
        self.points = dict(back=[0., -.65, 1.4], pelvis=[0., -.46, 1.1],
            left_hand=[-.3, -.04, 1.8], right_hand=[.3, -.04, 1.8],
            left_foot=[-.2, -.03, .4], right_foot=[.2, -.03, .4])

    def test_accessible_behind_and_oblique_use_actual_eye_forward_convention(self):
        for view, angle in (("behind_climber", 0.), ("rear_oblique", 35.)):
            with self.subTest(view=view):
                result = camera.camera_for_view(self.bounds, self.surfaces, self.points, view=view)
                self.assertTrue(result["ray_checks"]["all_clear"])
                self.assertTrue(result["eye_outside_all_wall_solids"])
                self.assertGreater(result["wallclearance"], 0.)
                np.testing.assert_allclose(result["eye_world_m"], result["reconstructed_eye_world_m"], atol=1e-12)
                eye, look = np.array(result["eye_world_m"]), np.array(result["lookat_world_m"])
                forward = (look-eye)/result["distance_m"]
                np.testing.assert_allclose(forward, result["reconstructed_forward_world"], atol=1e-12)
                normal = np.array(result["outward_normal_world"])
                self.assertAlmostEqual(np.dot((eye-look)/np.linalg.norm(eye-look), normal), math.cos(math.radians(angle)))
                self.assertFalse(result["pixel_visibility_verified"])
                json.dumps(result, allow_nan=False)

    def test_old_315_reproduction_places_eye_across_solid_wall(self):
        look, distance = np.array([0., -.45, 1.1]), 4.
        az, el = math.radians(315.), math.radians(-8.)
        old_eye = look-distance*np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        hit = camera.segment_box_intersection(old_eye, self.points["pelvis"], self.surfaces[0])
        self.assertIsNotNone(hit)
        self.assertLess(hit["enter_fraction"], hit["exit_fraction"])

    def test_exact_half_extents_and_face_not_a_center_plane_or_name_prefix(self):
        for name in ("resting_wall_geom", "opaque-block-42", "unrelated"):
            bank, xml = fixture(name)
            surface, = camera.wall_surfaces_from_scene(bank, xml)
            self.assertEqual(surface["geom_name"], name)
            self.assertEqual(surface["half_size_m"], [1.15, .05, 1.5])
            self.assertEqual(surface["plane_point_world_m"], [0., 0., 1.5])
            self.assertAlmostEqual(surface["source_plane_clearance_m"], .46)
            self.assertEqual(surface["face_axis"], 1)
            self.assertEqual(surface["face_sign"], -1)

    def test_nested_world_transform_rotated_normal_and_translation(self):
        bank, xml = fixture()
        xml = xml.replace("<worldbody>", '<worldbody><body name="parent" pos="2 3 0" euler="0 0 1.5707963267948966">')
        xml = xml.replace("</worldbody>", "</body></worldbody>")
        wall = bank["scene"]["walls"][0]
        wall.update(center=[1.95, 3., 1.5], normal=[1., 0., 0.])
        surfaces = camera.wall_surfaces_from_scene(bank, xml)
        r = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        points = {k: r@np.array(p)+[2., 3., 0.] for k, p in self.points.items()}
        for view in ("behind_climber", "rear_oblique"):
            result = camera.camera_for_view(dict(minimum_world_m=[1.9, 2.5, .2], maximum_world_m=[2.9, 3.5, 2.]), surfaces, points, view)
            self.assertTrue(result["ray_checks"]["all_clear"])
            self.assertGreater(result["eye_world_m"][0], 2.)
            np.testing.assert_allclose(np.array(surfaces[0]["world_transform"])[:3, :3], r, atol=1e-12)
        self.assertIsNotNone(camera.segment_box_intersection([1., 3., 1.], [2.5, 3., 1.], surfaces[0]))

    def test_geom_local_rotation_is_composed_with_body_transform(self):
        bank, xml = fixture()
        xml = xml.replace('type="box" size="1.15 .05 1.5"', 'quat="0.7071067811865476 0 0 0.7071067811865475" type="box" size="1.15 .05 1.5"')
        xml = xml.replace('pos="0 -.46 1.25"', 'pos=".5 .05 1.25"')
        bank["scene"]["walls"][0]["normal"] = [1., 0., 0.]
        surface, = camera.wall_surfaces_from_scene(bank, xml)
        np.testing.assert_allclose(surface["plane_point_world_m"], [.05, .05, 1.5], atol=1e-12)

    def test_positive_y_accessible_side_has_no_coordinate_sign_assumption(self):
        bank, xml = fixture()
        xml = xml.replace('pos="0 .05 1.5"', 'pos="0 -.05 1.5"').replace('pos="0 -.46 1.25"', 'pos="0 .46 1.25"')
        bank["scene"]["walls"][0].update(center=[0., -.05, 1.5], normal=[0., 1., 0.])
        surfaces = camera.wall_surfaces_from_scene(bank, xml)
        points = {k: np.array(p)*[1., -1., 1.] for k, p in self.points.items()}
        bounds = dict(minimum_world_m=[-.5, 0., .2], maximum_world_m=[.5, .9, 2.])
        for view in ("behind_climber", "rear_oblique"):
            result = camera.camera_for_view(bounds, surfaces, points, view)
            self.assertGreater(result["eye_world_m"][1], .9)
            self.assertTrue(result["ray_checks"]["all_clear"])

    def test_tilted_wall_derives_elevation_from_eye_instead_of_fixed_minus_eight(self):
        bank, xml = fixture()
        theta = math.radians(15.)
        r = np.array([[1., 0., 0.], [0., math.cos(theta), -math.sin(theta)], [0., math.sin(theta), math.cos(theta)]])
        xml = xml.replace('<worldbody>', f'<worldbody><body name="slope" axisangle="1 0 0 {theta}">').replace('</worldbody>', '</body></worldbody>')
        bank["scene"]["walls"][0].update(center=(r@[0., .05, 1.5]).tolist(), normal=(r@[0., -1., 0.]).tolist())
        surfaces = camera.wall_surfaces_from_scene(bank, xml)
        points = {k: r@p for k, p in self.points.items()}
        result = camera.camera_for_view(self.bounds, surfaces, points)
        self.assertAlmostEqual(result["elevation_deg"], 15.)
        self.assertTrue(result["ray_checks"]["all_clear"])

    def test_declared_normal_wrong_face_or_character_side_is_rejected(self):
        for normal in ([0., 1., 0.], [1., 1., 0.], [1., 0., 0.], [0., -2., 0.]):
            with self.subTest(normal=normal):
                bank = deepcopy(self.bank)
                bank["scene"]["walls"][0]["normal"] = normal
                with self.assertRaises(ValueError):
                    camera.wall_surfaces_from_scene(bank, self.xml)

    def test_size_center_ambiguity_inheritance_and_moving_wall_fail_closed(self):
        for mutation in (lambda s: s.update(size=[2.3, .1, 3.]), lambda s: s.update(center=[0., 0., 1.5])):
            bank = deepcopy(self.bank)
            mutation(bank["scene"]["walls"][0])
            with self.assertRaisesRegex(ValueError, "exact static"):
                camera.wall_surfaces_from_scene(bank, self.xml)
        bad_xmls = [self.xml.replace('<body name="arbitrary_surface"', '<body name="arbitrary_surface" childclass="other"'),
            self.xml.replace('<geom name="resting_wall_geom"', '<joint/><geom name="resting_wall_geom"'),
            self.xml.replace('<compiler angle="radian"/>', '<default><geom pos="1 0 0"/></default>'),
            self.xml.replace('</worldbody>', '<geom name="duplicate" type="box" pos="0 .05 1.5" size="1.15 .05 1.5"/></worldbody>')]
        # childclass alone has no effect without defaults; that case remains exact.
        camera.wall_surfaces_from_scene(self.bank, bad_xmls.pop(0))
        for xml in bad_xmls:
            with self.assertRaises(ValueError):
                camera.wall_surfaces_from_scene(self.bank, xml)

    def test_segment_not_infinite_ray_and_surface_endpoint_is_not_occlusion(self):
        wall = self.surfaces[0]
        self.assertIsNone(camera.segment_box_intersection([0., -4., 1.], [0., 0., 1.], wall))
        self.assertIsNone(camera.segment_box_intersection([0., -4., 1.], [0., -.1, 1.], wall))
        self.assertIsNotNone(camera.segment_box_intersection([0., -4., 1.], [0., .05, 1.], wall))
        self.assertIsNotNone(camera.segment_box_intersection([0., .2, 1.], [0., -.2, 1.], wall))
        self.assertIsNone(camera.segment_box_intersection([2., .2, 1.], [2., -.2, 1.], wall))
        self.assertIsNotNone(camera.segment_box_intersection([0., .05, 1.], [0., -.2, 1.], wall))

    def test_failed_occluded_landmarks_reported_honestly_across_all_samples(self):
        points = {k: np.repeat([p], 3, axis=0) for k, p in self.points.items()}
        points["left_hand"][2] = [0., .05, 1.]
        result = camera.camera_for_view(self.bounds, self.surfaces, points)
        self.assertFalse(result["ray_checks"]["all_clear"])
        checks = result["ray_checks"]["landmarks"]
        self.assertEqual(checks["left_hand"]["ray_count"], 3)
        self.assertEqual(checks["left_hand"]["intersections"][0]["sample_index"], 2)
        self.assertTrue(checks["back"]["all_clear"])

    def test_serialized_matrix_normal_and_face_cannot_disagree(self):
        for key, value in (("normal_world", [0., 1., 0.]), ("half_size_m", [1.15, .1, 1.5]),
                ("world_transform", np.diag([2., 1., 1., 1.]).tolist()), ("plane_point_world_m", [0., .05, 1.5])):
            surfaces = deepcopy(self.surfaces)
            surfaces[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                camera.camera_for_view(self.bounds, surfaces, self.points)

    def test_source_scene_provenance_and_exact_target_support_bounds(self):
        bank = dict(fixture_metadata=dict(scene=self.bank["scene"]))
        self.assertEqual(camera.wall_surfaces_from_scene(bank, self.xml), self.surfaces)
        bounds = camera.support_bounds_from_scene(bank, self.xml, ["H1"])
        np.testing.assert_allclose(bounds["minimum_world_m"], [-.1, -.08, 1.32])
        np.testing.assert_allclose(bounds["maximum_world_m"], [.1, 0., 1.48])
        bank["scene"] = {}
        with self.assertRaises(ValueError):
            camera.wall_surfaces_from_scene(bank, self.xml)

    def test_import_and_preflight_need_no_engine_or_gpu(self):
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "boulder_v1", "jax", "warp", "torch", "OpenGL"):
                raise AssertionError("Forbidden backend import " + name)
            return original(name, *args, **kwargs)
        with patch.object(builtins, "__import__", side_effect=guarded):
            module = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(module)
            surfaces = module.wall_surfaces_from_scene(self.bank, self.xml)
            module.camera_for_view(self.bounds, surfaces, self.points)


if __name__ == "__main__":
    unittest.main()
