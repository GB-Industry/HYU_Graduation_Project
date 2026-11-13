"""Shoe geometry/point-load tests plus inert static-authoring orchestration only."""
from copy import deepcopy
import math
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_contact_task_native import (Budget, FakeBackend, bank_fixture, edge, fenced_import,
    layout, native, posture, schema, task_fixture)


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.__import__", side_effect=fenced_import))
        self.enterContext(patch.object(edge, "_backend", side_effect=AssertionError("No physical solve")))
        self.enterContext(patch.object(layout, "_backend", side_effect=AssertionError("No model compilation")))

    def test_correct_local_roll_sign_geom_center_height_and_actual_END_offset(self):
        angle = .27
        cold = np.array([[1., 0., 0.], [0., math.cos(angle), -math.sin(angle)], [0., math.sin(angle), math.cos(angle)]])
        center = np.array([.1, -.2, .3])
        for limb in ("LEFT_FOOT", "RIGHT_FOOT"):
            for side in ("medial", "lateral"):
                for degrees in (3, 5, 8):
                    frame = edge.edge_frame(center, cold, limb, side, degrees)
                    rotation = np.asarray(frame.rotation)
                    relative = cold.T @ rotation
                    sign = (1 if limb == "LEFT_FOOT" else -1) * (1 if side == "medial" else -1)
                    theta = sign * math.radians(degrees)
                    self.assertAlmostEqual(relative[0, 2], math.sin(theta))
                    height = .04 * abs(math.sin(theta)) + .018 * math.cos(theta)
                    actual_center = np.asarray(frame.position) - rotation @ [0., .055, -.007]
                    np.testing.assert_allclose(actual_center - center, cold[:, 2] * (height - .018), atol=1e-15)
                    corners = np.array([[x, y, z] for x in (-.04, .04) for y in (-.095, .095) for z in (-.018, .018)])
                    bottom = np.min(((actual_center + corners @ rotation.T - center) @ cold)[:, 2])
                    self.assertAlmostEqual(bottom, -.018)
                    self.assertNotAlmostEqual(frame.position[2], actual_center[2])
                    self.assertAlmostEqual(math.atan2(relative[1, 0], relative[0, 0]), 0.)

    def measure(self, *, limb="LEFT_FOOT", side="medial", points=None, loads=None,
                rotation=None, support=True, friction=True, slip=.01, stable=True, body_weight_N=78.3 * 9.81):
        probe = edge.probe_spec(limb, side)
        return edge.edge_measurement(np.array([[.024, 0., -.018]]) if points is None else points,
            [.15 * body_weight_N] if loads is None else loads, np.zeros(3), np.eye(3) if rotation is None else rotation,
            [.04, .095, .018], probe, body_weight_N=body_weight_N, support_valid=support,
            friction_valid=friction, slip_m_s=slip, stable=stable)

    def test_actual_BW_outer_band_and_bottom_boundary_are_inclusive(self):
        result = self.measure()
        self.assertTrue(result["static_qualified_sample"])
        self.assertAlmostEqual(result["sole_load_N"], .15 * 78.3 * 9.81)
        self.assertEqual(result["signed_centroid"], .6)
        self.assertTrue(self.measure(points=[[.024, 0., -.8 * .018]])["static_qualified_sample"])
        self.assertFalse(self.measure(points=[[.024, 0., -.8 * .018 + 1e-10]])["static_qualified_sample"])
        self.assertFalse(self.measure(loads=[115.])["static_qualified_sample"])
        self.assertFalse(self.measure(points=[[.024 - 1e-10, 0., -.018]])["static_qualified_sample"])
        for key in ("support", "friction", "stable"):
            self.assertFalse(self.measure(**{key: False})["static_qualified_sample"])
        self.assertFalse(self.measure(slip=.010001)["static_qualified_sample"])
        for mass in (40., 78.3, 100.):
            weight = mass * 9.81
            self.assertTrue(self.measure(body_weight_N=weight)["static_qualified_sample"])
            self.assertFalse(self.measure(body_weight_N=weight, loads=[.15 * weight - 1e-7])["static_qualified_sample"])

    def test_70percent_fraction_normal_weighting_signs_and_no_yaw_shortcut(self):
        points = np.array([[.04, 0., -.018], [-.02, 0., -.018]])
        self.assertTrue(self.measure(points=points, loads=[140., 60.])["static_qualified_sample"])
        self.assertFalse(self.measure(points=points, loads=[139.9999, 60.0001])["static_qualified_sample"])
        for limb, side, sign in (("LEFT_FOOT", "medial", 1), ("LEFT_FOOT", "lateral", -1),
                                 ("RIGHT_FOOT", "medial", -1), ("RIGHT_FOOT", "lateral", 1)):
            xyz = np.array([[sign * .024, 0., -.018]])
            self.assertTrue(self.measure(limb=limb, side=side, points=xyz)["static_qualified_sample"])
            self.assertFalse(self.measure(limb=limb, side=side, points=xyz * [-1, 1, 1])["static_qualified_sample"])
        yaw = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        # Large world X under a yawed shoe is local Y, not its physical medial edge.
        result = self.measure(points=[[.03, 0., -.018]], rotation=yaw)
        self.assertFalse(result["static_qualified_sample"])
        self.assertAlmostEqual(result["yaw_rad"], math.pi / 2)
        self.assertTrue(self.measure(points=[[0., .024, -.018]], rotation=yaw)["static_qualified_sample"])

    def test_nonsole_load_cannot_promote_an_edge(self):
        result = self.measure(points=[[.04, 0., 0.], [.02, 0., -.018]], loads=[1000., 114.])
        self.assertFalse(result["static_qualified_sample"])
        self.assertEqual(result["sole_load_N"], 114.)
        for points, loads in (([[np.nan, 0., -.018]], [115.]), ([[.02, 0., -.018]], [-115.])):
            with self.assertRaises(ValueError):
                self.measure(points=points, loads=loads)

    def test_heavy_inner_half_cannot_qualify_despite_positive_centroid(self):
        points = np.array([[.3 * .04, 0., -.018], [.04, 0., -.018]])
        result = self.measure(points=points, loads=[6000., 4000.])
        self.assertGreaterEqual(result["signed_centroid"], .5)
        self.assertEqual(result["dominant_fraction"], .4)
        self.assertFalse(result["static_qualified_sample"])
        inner = self.measure(points=[[.5 * .04, 0., -.018]], loads=[10000.])
        self.assertEqual(inner["signed_centroid"], .5)
        self.assertEqual(inner["dominant_fraction"], 0.)
        self.assertFalse(inner["static_qualified_sample"])

    def test_signed_centroid_halfwidth_boundary_remains_independent_of_outer_fraction(self):
        points = np.array([[.8 * .04, 0., -.018], [-.2 * .04, 0., -.018]])
        result = self.measure(points=points, loads=[700., 300.])
        self.assertAlmostEqual(result["dominant_fraction"], .7)
        self.assertEqual(result["signed_centroid"], .5)
        self.assertTrue(result["static_qualified_sample"])
        points[1, 0] -= 1e-8
        self.assertFalse(self.measure(points=points, loads=[700., 300.])["static_qualified_sample"])

    def fake_author(self, *, reject=False):
        source = bank_fixture()
        budget = S(check=Mock(), actual=dict(optimizer_updates=0))
        events = []
        b = FakeBackend(Budget(), source)
        seed = np.asarray(source["starts"][0]["qpos"])
        root = edge.Frame(tuple(seed[:3]), tuple(map(tuple, np.eye(3))))
        frames = {l: edge.Frame(tuple(b.data.site(l.value.lower() + "_site").xpos),
            tuple(map(tuple, np.eye(3)))) for l in schema.Limb}

        def charge(name):
            self.assertEqual(name, "optimizer_updates")
            budget.actual[name] += 1
            events.append("charge")

        def solve(model, scene, profile, qpos, intent, **options):
            self.assertEqual(events[-1], "charge")
            events.append("solve")
            self.assertEqual(options["root_target"], root)
            for l in schema.Limb:
                if l.value != "LEFT_FOOT":
                    self.assertEqual(options["support_frames"][l], frames[l])
            if reject:
                return S(converged=False, reason="fake ROM failure")
            qpos = qpos.copy()
            qpos[20] += .01
            return S(converged=True, qpos=qpos)

        def admit(model, scene, profile, qpos, *, before_optimizer):
            self.assertEqual(events[-1], "charge")
            events.append("admit")
            for _ in range(4):
                before_optimizer()
                events.append("prior")
            entry = deepcopy(source["starts"][0])
            entry["qpos"] = qpos.tolist()
            return entry

        budget.charge = charge
        backend = S(data=lambda m: deepcopy(b.data), kinematics=lambda m, d: None,
            reference_frames=lambda m, q: (root, frames), solve=solve, admit_pose=admit)
        config = dict(mode="pose_opt", operation="edge_author", probe_limb="LF", edge_side="medial", edge_roll_deg=5)
        fixture = (b.model, b.data, b.scene, schema.ClimberProfile("baseline"), seed, deepcopy(source["fixture_metadata"]))
        with patch.object(layout, "make_fixture", return_value=fixture), patch.object(edge, "_backend", return_value=backend):
            bank = edge.author_bank(config, budget, source)
        return S(bank=bank, source=source, budget=budget, fixture=fixture, events=events)

    def test_author_charges_every_solve_admission_prior_and_keeps_original_scene(self):
        result = self.fake_author()
        bank, source = result.bank, result.source
        self.assertEqual(result.events, ["charge", "solve", "charge", "admit"] + ["charge", "prior"] * 4)
        self.assertEqual(result.budget.actual["optimizer_updates"], 6)
        self.assertEqual(bank["edge_probe"]["limb"], "LEFT_FOOT")
        self.assertEqual(bank["edge_probe"]["roll_deg"], 5)
        self.assertAlmostEqual(bank["edge_probe"]["minimum_load_N"], .15 * 78.3 * 9.81)
        self.assertEqual(bank["layout"], source["layout"])
        self.assertEqual(bank["tasks"], source["tasks"])
        self.assertEqual(bank["tasks"][0]["root_region"]["half_size_m3"], [.05, .06, .012])
        self.assertEqual(bank["model_xml_sha256"], source["model_xml_sha256"])
        self.assertEqual(bank["fixture_metadata"]["scene"], source["fixture_metadata"]["scene"])
        self.assertEqual(bank["fixture_metadata"]["seed_qpos"], bank["starts"][0]["qpos"])
        self.assertNotEqual(bank["fixture_metadata"]["seed_qpos"], source["fixture_metadata"]["seed_qpos"])
        self.assertFalse(bank["physical_qualified"])
        self.assertFalse(bank["starts"][0]["physical_qualified"])
        with patch.object(layout, "make_fixture", return_value=result.fixture) as factory:
            rebuilt = edge.make_fixture(bank)
        factory.assert_called_once_with(source, None)
        np.testing.assert_array_equal(rebuilt[4], bank["fixture_metadata"]["seed_qpos"])

    def test_failed_5degree_probe_has_no_automatic_3_or_8_fallback(self):
        with self.assertRaisesRegex(ValueError, "fake ROM"):
            self.fake_author(reject=True)

    def test_factory_rejects_changed_scene_roll_seed_thresholds_before_source_compile(self):
        result = self.fake_author()
        for mutate in (lambda b: b["fixture_metadata"]["scene"]["contact_regions"][0].update(friction=1.),
                       lambda b: b["edge_probe"].update(side_fraction_min=.6),
                       lambda b: b["fixture_metadata"]["seed_qpos"].__setitem__(2, 99.),
                       lambda b: b["controller"].update(action_scale=1.),
                       lambda b: b.update(physical_qualified=True)):
            bank = deepcopy(result.bank)
            mutate(bank)
            with patch.object(layout, "make_fixture", side_effect=AssertionError("No changed-scene model setup")), \
                    self.assertRaises(ValueError):
                edge.make_fixture(bank)


if __name__ == "__main__":
    unittest.main()
