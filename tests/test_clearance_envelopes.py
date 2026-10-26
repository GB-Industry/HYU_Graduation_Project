"""Static compile/FK/distance checks only; no native episodes, steps or rollout.

Install scripts.run_reliability_tests.install_guards() BEFORE importing tests or
application modules. Historical XML/NPZ fixtures are read-only, never resumed.
"""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError
import itertools
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1.geometry_preflight import (
    assess_pose_clearance_envelope, assess_segment_clearance_envelope,
    contact_pairs, inspect_pose_geometry,
)


def scene(*, actor='type="sphere" size=".1"', obstacle='type="sphere" size=".1"',
          obstacle_pos="2 0 0", extra="", contact=""):
    return mujoco.MjModel.from_xml_string(
        '<mujoco><compiler angle="radian"/><worldbody>'
        f'<body name="fixture" pos="{obstacle_pos}"><geom name="obstacle" {obstacle}/></body>'
        f'<body name="actor"><freejoint name="root"/><geom name="actor_geom" {actor}/>{extra}</body>'
        f'</worldbody><contact>{contact}</contact></mujoco>')


def pair(result, *names):
    return next(p for p in result.pair_inventory if set(p.geoms) == set(names))


def geom(result, name):
    return next(g for g in result.geom_bounds if g.geom == name)


def material_points(model, pose, name, local_points):
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = pose
    mujoco.mj_kinematics(model, scratch)
    g = model.geom(name).id
    return np.asarray(local_points) @ scratch.geom_xmat[g].reshape(3, 3).T + scratch.geom_xpos[g]


class ClearanceEnvelopeTests(unittest.TestCase):
    def setUp(self):
        entries = getattr(mujoco, "_nonphysical_entries", {})
        self.assertIn("mj_step", entries, "Install guards BEFORE test/application imports")
        self.assertIs(mujoco.mj_step, entries["mj_step"][0])
        self.stack = self.enterContext(ExitStack())

        def forbidden(*args, **kwargs):
            self.fail("Envelope assessment must not forward/solve forces or reset live data")

        for name in ("mj_forward", "mj_resetData", "mj_contactForce", "mj_fwdConstraint"):
            self.stack.enter_context(patch.object(mujoco, name, new=forbidden))

    def test_zero_envelope_preserves_nominal_clear_and_collision_results(self):
        for position in (".3 0 0", ".199 0 0"):
            with self.subTest(position=position):
                model = scene(obstacle_pos=position)
                nominal = inspect_pose_geometry(model, model.qpos0)
                result = assess_pose_clearance_envelope(model, model.qpos0, numeric_uncertainty_m=0.)
                self.assertEqual(result.feasible, nominal.feasible)
                self.assertEqual(result.nominal_results[0], nominal)
                self.assertEqual(result.minimum_robust_clearance_m, nominal.minimum_clearance_m)
                self.assertTrue(all(g.tracking_error_m == g.sample_gap_motion_m == 0. for g in result.geom_bounds))
                self.assertFalse(result.continuous_certified)

    def test_larger_envelopes_and_uncertainty_monotonically_reduce_lower_bounds(self):
        model = scene(actor='size=".1" pos=".3 0 0"', extra=(
            '<body pos="0 0 1"><joint name="ankle" axis="0 1 0"/>'
            '<geom name="foot" type="box" pos=".2 0 0" size=".1 .05 .02"/></body>'))
        previous = None
        for scale in (0., .01, .1, 1., 10.):
            result = assess_pose_clearance_envelope(model, model.qpos0,
                root_translation_error_m=scale, root_rotation_error_rad=scale,
                hinge_error_bounds_rad={"ankle": scale}, numeric_uncertainty_m=scale / 100)
            if previous is not None:
                for a, b in zip(previous.pair_inventory, result.pair_inventory):
                    self.assertLessEqual(b.lower_bound_m, a.lower_bound_m)
                for a, b in zip(previous.geom_bounds, result.geom_bounds):
                    self.assertGreaterEqual(b.tracking_error_m, a.tracking_error_m)
            previous = result

    def test_original_clearance_margin_has_no_tolerance_waiver(self):
        model = scene(obstacle_pos=".2049995 0 0")
        self.assertTrue(inspect_pose_geometry(model, model.qpos0, clearance_m=.005).feasible)
        result = assess_pose_clearance_envelope(model, model.qpos0, clearance_m=.005, numeric_uncertainty_m=0.)
        self.assertFalse(result.feasible)
        self.assertEqual(result.classification, "INSUFFICIENT_ROBUST_CLEARANCE")
        self.assertLess(result.minimum_robust_clearance_m, .005)
        self.assertIn("not global infeasibility", result.reason)

    def test_numeric_uncertainty_is_subtracted_once_per_pair(self):
        model = scene(obstacle_pos=".3 0 0")
        result = assess_pose_clearance_envelope(model, model.qpos0,
            root_translation_error_m=.02, numeric_uncertainty_m=.003)
        self.assertAlmostEqual(result.minimum_robust_clearance_m, .1 - .02 - .003)
        self.assertEqual(result.bounds["numeric_uncertainty_m"], .003)

    def test_root_rotation_uses_conservative_chord_including_geom_radius_and_offset(self):
        model = scene(actor='size=".1" pos="1 0 0"', obstacle_pos="4 0 0")
        for angle in (.1, math.pi, 2 * math.pi, 10 * math.pi):
            with self.subTest(angle=angle):
                result = assess_pose_clearance_envelope(model, model.qpos0,
                    root_rotation_error_rad=angle, numeric_uncertainty_m=0.)
                bound = geom(result, "actor_geom")
                self.assertAlmostEqual(bound.root_lever_m, 1.1)
                self.assertAlmostEqual(bound.tracking_error_m, 2.2 * math.sin(min(angle, math.pi) / 2))
                actual = model.qpos0.copy()
                # At >= pi, the declared error set still contains a pi rotation.
                theta = min(angle, math.pi)
                actual[3:7] = (math.cos(theta / 2), 0., 0., math.sin(theta / 2))
                a = material_points(model, model.qpos0, "actor_geom", ((.1, 0., 0.),))
                b = material_points(model, actual, "actor_geom", ((.1, 0., 0.),))
                self.assertLessEqual(float(np.linalg.norm(b - a)), bound.tracking_error_m + 1e-12)

    def test_supported_primitive_radii_enclose_the_entire_geom(self):
        for actor, radius in (
                ('type="sphere" size=".1"', .1),
                ('type="capsule" size=".1 .3"', .4),
                ('type="ellipsoid" size=".1 .2 .3"', .3),
                ('type="cylinder" size=".1 .3"', math.hypot(.1, .3)),
                ('type="box" size=".1 .2 .3"', math.hypot(.1, .2, .3))):
            with self.subTest(actor=actor):
                model = scene(actor=actor + ' pos=".2 .3 .4"', obstacle_pos="10 0 0")
                result = assess_pose_clearance_envelope(model, model.qpos0, root_rotation_error_rad=.2)
                self.assertTrue(result.feasible, result.reason)
                bound = geom(result, "actor_geom")
                self.assertGreaterEqual(bound.bounding_radius_m + 1e-15, radius)
                self.assertAlmostEqual(bound.root_lever_m, math.hypot(.2, .3, .4) + bound.bounding_radius_m)
                self.assertAlmostEqual(bound.tracking_error_m, 2 * bound.root_lever_m * math.sin(.1))

    def test_articulated_global_levers_cover_anchors_ankles_and_ancestor_links(self):
        model = scene(obstacle_pos="20 0 0", extra=(
            '<body pos=".2 .3 .4" quat=".9238795325 0 .3826834324 0">'
            '<joint name="knee" pos=".1 -.2 .3" axis="0 1 0"/>'
            '<geom name="shin" size=".02" pos="0 0 .2"/>'
            '<body pos=".4 -.2 .1"><joint name="ankle_pitch" pos=".2 .1 -.1" axis="1 0 0"/>'
            '<joint name="ankle_roll" pos="-.1 .2 .1" axis="0 1 0"/>'
            '<geom name="foot" type="box" size=".1 .05 .02" pos=".3 .4 .2"/></body></body>'))
        errors = dict(knee=.12, ankle_pitch=.23, ankle_roll=.34)
        result = assess_pose_clearance_envelope(model, model.qpos0, hinge_error_bounds_rad=errors,
            root_translation_error_m=.02, root_rotation_error_rad=.2)
        foot = geom(result, "foot")
        reach = math.hypot(.3, .4, .2) + math.hypot(.1, .05, .02)
        self.assertAlmostEqual(foot.hinge_levers_m["ankle_roll"], reach + math.hypot(-.1, .2, .1))
        reach += 2 * math.hypot(-.1, .2, .1)
        self.assertAlmostEqual(foot.hinge_levers_m["ankle_pitch"], reach + math.hypot(.2, .1, -.1))
        reach += 2 * math.hypot(.2, .1, -.1) + math.hypot(.4, -.2, .1)
        self.assertAlmostEqual(foot.hinge_levers_m["knee"], reach + math.hypot(.1, -.2, .3))
        reach += 2 * math.hypot(.1, -.2, .3) + math.hypot(.2, .3, .4)
        self.assertAlmostEqual(foot.root_lever_m, reach)
        self.assertEqual(set(geom(result, "shin").hinge_levers_m), {"knee"})
        self.assertFalse(geom(result, "actor_geom").hinge_levers_m)
        ankle_only = assess_pose_clearance_envelope(model, model.qpos0,
            hinge_error_bounds_rad=dict(knee=0., ankle_pitch=.23, ankle_roll=.34))
        self.assertEqual(geom(ankle_only, "shin").tracking_error_m, 0.)
        self.assertEqual(geom(ankle_only, "actor_geom").tracking_error_m, 0.)
        corners = tuple(itertools.product((-.1, .1), (-.05, .05), (-.02, .02)))
        rng = np.random.default_rng(917)
        for _ in range(40):
            nominal, actual = model.qpos0.copy(), model.qpos0.copy()
            nominal[7:] = rng.uniform(-8 * math.pi, 8 * math.pi, 3)
            actual[:] = nominal
            for name, error in errors.items():
                actual[int(model.joint(name).qposadr[0])] += rng.uniform(-error, error)
            actual[:3] += (.02, 0., 0.)
            actual[3:7] = (math.cos(.1), 0., 0., math.sin(.1))
            displacement = np.linalg.norm(material_points(model, actual, "foot", corners)
                - material_points(model, nominal, "foot", corners), axis=1)
            self.assertLessEqual(float(max(displacement)), foot.tracking_error_m + 1e-12)

    def test_common_free_root_cancels_for_self_pair_but_not_world_pairs(self):
        model = scene(obstacle_pos="10 0 0", extra=(
            '<body pos="0 0 1"><joint name="ankle"/><geom name="foot" size=".1"/></body>'),
            contact='<pair geom1="actor_geom" geom2="foot"/>')
        base = assess_pose_clearance_envelope(model, model.qpos0, hinge_error_bounds_rad=.1)
        expanded = assess_pose_clearance_envelope(model, model.qpos0, hinge_error_bounds_rad=.1,
            root_translation_error_m=10., root_rotation_error_rad=math.pi)
        a, b = (pair(r, "actor_geom", "foot") for r in (base, expanded))
        self.assertEqual(a.lower_bound_m, b.lower_bound_m)
        self.assertTrue(b.common_root_cancelled)
        self.assertFalse(pair(expanded, "obstacle", "foot").common_root_cancelled)
        self.assertLess(pair(expanded, "obstacle", "foot").lower_bound_m,
                        pair(base, "obstacle", "foot").lower_bound_m)
        endpoint = model.qpos0.copy()
        endpoint[:3] = (100., 0., 0.)
        endpoint[3:7] = (0., 1., 0., 0.)
        segment = assess_segment_clearance_envelope(model, model.qpos0, endpoint, hinge_error_bounds_rad=.1)
        self.assertAlmostEqual(pair(segment, "actor_geom", "foot").lower_bound_m, a.lower_bound_m)

    def test_different_free_roots_do_not_cancel(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint name="a"/><geom name="a" size=".1"/></body>'
            '<body pos="1 0 0"><freejoint name="b"/><geom name="b" size=".1"/></body></worldbody></mujoco>')
        result = assess_pose_clearance_envelope(model, model.qpos0, root_translation_error_m=.2,
                                                numeric_uncertainty_m=0.)
        self.assertFalse(result.pair_inventory[0].common_root_cancelled)
        self.assertAlmostEqual(result.minimum_robust_clearance_m, .8 - .4)

    def test_fixed_world_geometry_has_zero_error_and_motion_bounds(self):
        model = scene(obstacle='type="plane" size="3 3 .1"', obstacle_pos="0 0 -2")
        end = model.qpos0.copy()
        end[0] = .4
        result = assess_segment_clearance_envelope(model, model.qpos0, end,
            root_translation_error_m=.02, root_rotation_error_rad=.4)
        bound = geom(result, "obstacle")
        self.assertIsNone(bound.bounding_radius_m)
        self.assertIsNone(bound.root_joint)
        self.assertEqual(bound.tracking_error_m, 0.)
        self.assertEqual(bound.sample_gap_motion_m, 0.)

    def test_masks_exclusions_and_explicit_overrides_preserve_inventory(self):
        excluded = '<exclude body1="actor" body2="fixture"/>'
        explicit = '<pair geom1="actor_geom" geom2="obstacle"/>'
        for actor, contact, count in (("size='.1'", "", 1),
                ("size='.1' contype='2' conaffinity='2'", "", 0),
                ("size='.1'", excluded, 0),
                ("size='.1' contype='0' conaffinity='0'", excluded + explicit, 1)):
            with self.subTest(actor=actor, contact=contact):
                model = scene(actor=actor, contact=contact)
                result = assess_pose_clearance_envelope(model, model.qpos0)
                self.assertEqual(len(result.pair_inventory), count)
                self.assertEqual(count, result.nominal_results[0].pair_counts["eligible"])
                self.assertTrue(result.feasible)
                if explicit in contact:
                    self.assertTrue(result.pair_inventory[0].explicit)

    def test_intended_pairs_keep_strict_nominal_limit_not_positive_separation(self):
        allowed = (("actor_geom", "obstacle"),)
        for position, accepted in ((".1995 0 0", True), (".1989 0 0", False)):
            model = scene(obstacle_pos=position)
            result = assess_pose_clearance_envelope(model, model.qpos0, allowed,
                clearance_m=.2, root_translation_error_m=1.)
            self.assertEqual(result.feasible, accepted)
            self.assertIsNone(result.minimum_robust_clearance_m)
            self.assertIsNone(result.pair_inventory[0].lower_bound_m)
            self.assertTrue(result.pair_inventory[0].intended)
            self.assertIn("NOT robust penetration/support/capture", " ".join(result.assumptions))
        model = scene(obstacle_pos=".1995 0 0")
        segment = assess_segment_clearance_envelope(model, model.qpos0, model.qpos0, allowed)
        self.assertTrue(segment.feasible)
        self.assertFalse(segment.continuous_certified)
        # Equality remains forbidden, independent of any positive-clearance setting.
        with patch.object(mujoco, "mj_geomDistance", return_value=-.001):
            result = assess_pose_clearance_envelope(model, model.qpos0, allowed)
        self.assertFalse(result.feasible)
        self.assertEqual(result.nominal_results[0].classification, "INTENDED_PENETRATION")

    def test_unknown_geometry_and_joint_types_fail_closed(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><asset><hfield name="h" nrow="2" ncol="2" size="1 1 .1 .1"/></asset>'
            '<worldbody><geom name="terrain" type="hfield" hfield="h"/>'
            '<body pos="0 0 1"><freejoint/><geom name="actor" size=".1"/></body></worldbody></mujoco>')
        result = assess_pose_clearance_envelope(model, model.qpos0)
        self.assertFalse(result.feasible)
        self.assertEqual(result.classification, "UNCERTIFIED")
        self.assertEqual(len(result.pair_inventory), 1)
        self.assertIsNone(result.pair_inventory[0].lower_bound_m)
        self.assertIsNone(result.minimum_robust_clearance_m)
        for kind in ("ball", "slide"):
            model = scene(extra=f'<body pos="0 0 1"><joint type="{kind}"/><geom size=".1"/></body>')
            result = assess_pose_clearance_envelope(model, model.qpos0)
            self.assertFalse(result.feasible)
            self.assertEqual(result.classification, "UNCERTIFIED")
            self.assertIsNone(result.minimum_robust_clearance_m)
            self.assertIsNone(result.pair_inventory[0].lower_bound_m)
            self.assertFalse(result.geom_bounds)
        model = scene()
        with patch.object(mujoco, "get_mjcb_contactfilter", return_value=lambda: None):
            result = assess_pose_clearance_envelope(model, model.qpos0)
        self.assertEqual(result.classification, "UNCERTIFIED")
        self.assertEqual(len(result.pair_inventory), 1)
        self.assertIsNone(result.pair_inventory[0].nominal_distances_m[0])

    def test_endpoint_free_but_interior_collision_is_blocked_without_midpoint_sampling(self):
        model = scene(obstacle_pos="0 0 0", obstacle='type="box" size=".1 .1 .1"')
        a, b = model.qpos0.copy(), model.qpos0.copy()
        a[0], b[0] = -.4, .4
        result = assess_segment_clearance_envelope(model, a, b, numeric_uncertainty_m=0.)
        self.assertTrue(all(r.feasible for r in result.nominal_results))
        self.assertFalse(result.feasible)
        self.assertEqual(result.classification, "INSUFFICIENT_ROBUST_CLEARANCE")
        self.assertAlmostEqual(geom(result, "actor_geom").sample_gap_motion_m, .4)
        self.assertAlmostEqual(result.minimum_robust_clearance_m, -.2)
        self.assertFalse(inspect_pose_geometry(model, (a + b) / 2).feasible)
        self.assertFalse(result.continuous_certified)

    def test_segment_clearance_pass_has_explicit_interpolation_and_actual_gap_metadata(self):
        model = scene()
        end = model.qpos0.copy()
        end[0] = .1
        result = assess_segment_clearance_envelope(model, model.qpos0, end, numeric_uncertainty_m=0.)
        self.assertTrue(result.feasible, result.reason)
        self.assertTrue(result.continuous_certified)
        self.assertEqual(len(result.nominal_results), 2)
        self.assertAlmostEqual(result.minimum_robust_clearance_m, 1.7 - .05)
        self.assertAlmostEqual(result.bounds["root_translation_delta_m/root"], .1)
        self.assertIn("shortest SO(3) geodesic", result.reference_interpolation)
        self.assertIn("raw unwrapped linear qpos", result.reference_interpolation)
        self.assertIn("not arbitrary paths", " ".join(result.assumptions))

    def test_segment_certificate_does_not_cover_arbitrary_node_midpoints(self):
        model = scene(obstacle_pos="0 0 0")
        endpoint = model.qpos0.copy()
        endpoint[0] = -.4
        result = assess_segment_clearance_envelope(model, endpoint, endpoint)
        self.assertTrue(result.feasible)
        self.assertTrue(result.continuous_certified)
        self.assertFalse(inspect_pose_geometry(model, model.qpos0).feasible)
        self.assertIn("not arbitrary paths through samples or node midpoints", " ".join(result.assumptions))

    def test_segment_shortest_quaternion_angle_and_antipodal_equivalence(self):
        model = scene(actor='size=".1" pos="1 0 0"', obstacle_pos="4 0 0")
        end = model.qpos0.copy()
        end[3:7] *= -1
        result = assess_segment_clearance_envelope(model, model.qpos0, end)
        self.assertEqual(result.bounds["root_rotation_delta_rad/root"], 0.)
        self.assertEqual(geom(result, "actor_geom").sample_gap_motion_m, 0.)
        theta = 2 * math.pi - .2
        end[3:7] = (math.cos(theta / 2), 0., 0., math.sin(theta / 2))
        result = assess_segment_clearance_envelope(model, model.qpos0, end)
        self.assertAlmostEqual(result.bounds["root_rotation_delta_rad/root"], .2)
        self.assertAlmostEqual(geom(result, "actor_geom").sample_gap_motion_m, 2.2 * math.sin(.05))

    def test_segment_hinge_revolutions_never_wrap_or_undersweep(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><compiler angle="radian"/><worldbody><geom name="obstacle" size=".1" pos="-1 0 0"/>'
            '<body><joint name="ankle" axis="0 0 1"/><geom name="foot" size=".1" pos="1 0 0"/>'
            '</body></worldbody></mujoco>')
        for revolutions in (1, 2, 4):
            end = model.qpos0.copy()
            end[0] = revolutions * 2 * math.pi
            result = assess_segment_clearance_envelope(model, model.qpos0, end, numeric_uncertainty_m=0.)
            self.assertTrue(all(r.feasible for r in result.nominal_results))
            self.assertFalse(result.feasible)
            self.assertAlmostEqual(result.bounds["hinge_delta_rad/ankle"], revolutions * 2 * math.pi)
            self.assertAlmostEqual(geom(result, "foot").sample_gap_motion_m, 2.2)
            self.assertLess(result.minimum_robust_clearance_m, 0.)
        self.assertFalse(inspect_pose_geometry(model, (math.pi,)).feasible)

    def test_values_are_detached_serializable_and_inputs_unchanged(self):
        model = scene()
        pose = model.qpos0.copy()
        before = (pose.tobytes(), model.body_pos.tobytes(), model.geom_size.tobytes(), model.qpos0.tobytes())
        result = assess_pose_clearance_envelope(model, pose, root_translation_error_m=.01)
        self.assertEqual(before, (pose.tobytes(), model.body_pos.tobytes(), model.geom_size.tobytes(), model.qpos0.tobytes()))
        with self.assertRaises(FrozenInstanceError):
            result.feasible = False
        with self.assertRaises(TypeError):
            result.bounds["root_translation_error_m"] = 100.
        with self.assertRaises(TypeError):
            result.geom_bounds[0].hinge_levers_m["fake"] = 1.
        json.dumps(result.to_dict(), allow_nan=False)

    def test_invalid_declarations_fail_before_kinematics(self):
        model = scene(extra='<body pos="0 0 1"><joint name="ankle"/><geom size=".1"/></body>')
        with patch.object(mujoco, "mj_kinematics", side_effect=AssertionError("invalid input reached FK")):
            for options in ({"root_translation_error_m": -.1}, {"root_rotation_error_rad": math.inf},
                    {"hinge_error_bounds_rad": True}, {"hinge_error_bounds_rad": {}},
                    {"hinge_error_bounds_rad": {"wrong": .1}}, {"hinge_error_bounds_rad": {"ankle": -.1}},
                    {"numeric_uncertainty_m": -.1}, {"clearance_m": True}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    assess_pose_clearance_envelope(model, model.qpos0, **options)
            with self.assertRaises(ValueError):
                assess_segment_clearance_envelope(model, model.qpos0, np.full(model.nq, math.nan))


class RetainedRFEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        entries = getattr(mujoco, "_nonphysical_entries", {})
        if "mj_step" not in entries or mujoco.mj_step is not entries["mj_step"][0]:
            raise AssertionError("Install guards BEFORE test/application imports")
        from scripts.functional_climbing_support import build_exact_fixture
        cls.bundle = build_exact_fixture(dict(fixture="bench_rf", timestep=.002,
            profile=dict(name="nominal", grip_capacity=850.), task=dict(left_quality=1., right_quality=1.)))

    @classmethod
    def tearDownClass(cls):
        del cls.bundle

    def test_exact_retained_source_5mm_gap_rejects_declared_20mm_root_error(self):
        b = self.bundle
        allowed = contact_pairs(b.model, b.scene.start_configuration)
        zero = assess_pose_clearance_envelope(b.model, b.seed, allowed)
        result = assess_pose_clearance_envelope(b.model, b.seed, allowed, root_translation_error_m=.02)
        self.assertTrue(zero.feasible, zero.reason)
        self.assertTrue(result.nominal_results[0].feasible)
        self.assertFalse(result.feasible)
        self.assertEqual(result.classification, "INSUFFICIENT_ROBUST_CLEARANCE")
        retained = pair(result, "left_foot_geom", "geom_foot_target")
        self.assertFalse(retained.intended)
        self.assertTrue(retained.explicit)
        self.assertAlmostEqual(retained.nominal_distances_m[0], .005, places=12)
        self.assertAlmostEqual(retained.lower_bound_m, -.015001, places=12)
        self.assertEqual(set(result.worst_pair), set(retained.geoms))
        self.assertEqual(result.nominal_results[0].pair_counts["moving_geoms"], 21)
        self.assertEqual(result.nominal_results[0].pair_counts["world"], 231)
        self.assertEqual(result.nominal_results[0].pair_counts["self"], 148)
        self.assertEqual(len(result.pair_inventory), 379)
        self.assertEqual(b.data.time, 0.)

    def test_archived_4732ms_actual_stance_collision_stays_negative_without_replay(self):
        folder = (Path(__file__).resolve().parents[1] / "outputs/functional-qualification-plan-v1/"
                  "generations/0001/jobs/RF-bench-2ms")
        if not (folder / "trajectory.npz").is_file():
            self.skipTest("Local read-only archived RF trajectory is not shipped")
        self.assertLess((folder / "trajectory.npz").stat().st_size, 1_000_000)
        with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
            pose = archive["qpos"][-1].copy()
            self.assertAlmostEqual(float(archive["time_s"][-1]), 4.732, places=10)
        model = mujoco.MjModel.from_xml_string((folder / "model.xml").read_text())
        result = assess_pose_clearance_envelope(model, pose,
            contact_pairs(model, self.bundle.scene.start_configuration), numeric_uncertainty_m=0.)
        retained = pair(result, "left_foot_geom", "geom_foot_target")
        self.assertFalse(result.feasible)
        self.assertFalse(retained.intended)
        self.assertLess(retained.nominal_distances_m[0], 0.)
        self.assertAlmostEqual(retained.nominal_distances_m[0], -9.102226276047752e-7, places=12)
        self.assertEqual(retained.classification, "INSUFFICIENT_ROBUST_CLEARANCE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
