"""Static compile/FK/distance only. Install guards BEFORE test/application imports."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
import itertools
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries or mujoco.mj_step is not _entries["mj_step"][0]:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards BEFORE test/application imports")

from boulder_v1.geometry_preflight import (
    assess_interval_clearance, contact_pairs, inspect_pose_geometry,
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


def fk(model, pose):
    data = mujoco.MjData(model)
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    return data


def primitive_extent(model, data, g, direction):
    """Independent support extent, including all box corners rather than its AABB."""
    local = data.geom_xmat[g].reshape(3, 3).T @ direction
    kind, s = int(model.geom_type[g]), model.geom_size[g]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array(tuple(itertools.product(*((-v, v) for v in s))))
        return float(max(corners @ local))
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(s[0] * np.linalg.norm(local))
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(s[0] * np.linalg.norm(local) + s[1] * abs(local[2]))
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(s[0] * np.linalg.norm(local[:2]) + s[1] * abs(local[2]))
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return float(np.linalg.norm(s * local))
    raise AssertionError("Unsupported test primitive")


class IntervalClearanceTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())

        def forbidden(*args, **kwargs):
            self.fail("Interval assessment must not forward, integrate, solve forces or reset data")

        for name in ("mj_forward", "mj_forwardSkip", "mj_inverse", "mj_resetData", "mj_contactForce",
                     "mj_fwdConstraint", "mj_integratePos"):
            stack.enter_context(patch.object(mujoco, name, new=forbidden))

    def assert_numpy_projection(self, result):
        for p in result.pair_inventory:
            if p.projected_lower_bound_m is None:
                continue
            terms = [math.fsum([p.full_vector_motion_m,
                *(-c.full_vector_motion_m for c in p.hinge_contributions)])]
            for c in p.hinge_contributions:
                factor = (min(1., math.hypot(*np.cross(p.normal, c.nominal_axis)) + c.axis_rotation_remainder)
                          if p.normal is not None else 1.)
                self.assertAlmostEqual(c.projection_factor, factor, delta=1e-12)
                terms.append(c.full_vector_motion_m * factor)
            projected = math.fsum(terms)
            self.assertAlmostEqual(p.projected_motion_m, projected, delta=1e-12)
            gap = min(p.nominal_distance_m, p.support_gap_m) if p.normal is not None else p.nominal_distance_m
            self.assertAlmostEqual(p.projected_lower_bound_m,
                gap - projected - result.bounds["numeric_uncertainty_m"], delta=1e-12)

    def test_summary_is_detached_and_does_not_recursively_serialize_records(self):
        model = scene(extra='<body pos="0 0 1"><joint name="ankle"/><geom size=".1"/></body>')
        r = assess_interval_clearance(model, model.qpos0, .001)
        full = r.to_dict()
        with patch("boulder_v1.geometry_preflight.asdict", side_effect=AssertionError("Recursive serialization")), \
                patch.object(type(r), "to_dict", side_effect=AssertionError("Full result serialization")), \
                patch.object(type(r.nominal_result), "to_dict", side_effect=AssertionError("Full nominal serialization")):
            summary = r.to_summary()
        for name in ("feasible", "classification", "reason", "minimum_interval_clearance_m", "worst_pair",
                     "bounds", "assumptions", "conditional_interval_separation", "physical_continuous_certified",
                     "continuous_certified", "intended_support_certified", "guarantee_scope"):
            self.assertEqual(summary[name], full[name])
        self.assertEqual(summary["nominal_result"]["pair_counts"], full["nominal_result"]["pair_counts"])
        self.assertEqual(summary["eligible_pairs"], len(r.pair_inventory))
        self.assertEqual(summary["checked_pairs"], r.nominal_result.pair_counts["checked"])
        self.assertEqual(sum(summary["classification_counts"].values()), len(r.pair_inventory))
        self.assertEqual(summary["failing_pairs"], [])
        self.assertTrue(summary["contributions_retained"])
        self.assertNotIn("pair_inventory", summary)
        self.assertNotIn("geom_bounds", summary)
        json.dumps(summary, allow_nan=False)
        summary["bounds"]["dt_s"] = 10.
        summary["nominal_result"]["pair_counts"]["checked"] = 0
        summary["classification_counts"].clear()
        self.assertEqual(r.bounds["dt_s"], .001)
        self.assertGreater(r.nominal_result.pair_counts["checked"], 0)
        self.assertEqual(r.to_summary()["classification_counts"], {"CONDITIONALLY_CLEAR": len(r.pair_inventory)})

    def test_summary_includes_strict_nominal_intended_failures_and_uncertified_pairs(self):
        model = scene(obstacle_pos=".1989 0 0")
        r = assess_interval_clearance(model, model.qpos0, .001, (("actor_geom", "obstacle"),))
        summary = r.to_summary()
        self.assertFalse(summary["feasible"])
        self.assertEqual(summary["intended_pairs"], 1)
        self.assertEqual(summary["unintended_pairs"], 0)
        self.assertEqual(summary["failing_pairs"], [dict(geoms=r.pair_inventory[0].geoms,
            lower_bound_m=r.pair_inventory[0].projected_lower_bound_m, classification="INTENDED_PENETRATION")])
        with patch.object(mujoco, "get_mjcb_contactfilter", return_value=lambda: None):
            r = assess_interval_clearance(model, model.qpos0, .001)
        summary = r.to_summary()
        self.assertEqual(summary["classification"], "UNCERTIFIED")
        self.assertEqual(summary["eligible_pairs"], 1)
        self.assertEqual(summary["checked_pairs"], 0)
        self.assertEqual(summary["classification_counts"], {"UNCERTIFIED": 1})
        self.assertEqual(summary["failing_pairs"][0]["classification"], "UNCERTIFIED")
        self.assertIsNone(summary["failing_pairs"][0]["lower_bound_m"])
        json.dumps(summary, allow_nan=False)

    def test_scalar_cross_matches_numpy_reference_for_varied_nominal_poses(self):
        model = scene(obstacle_pos="4 2 3", extra=(
            '<body pos=".2 .3 .4" euler=".4 -.6 .2">'
            '<joint name="hip" pos=".1 -.2 .3" axis="0 1 0"/>'
            '<joint name="knee" pos="-.2 .1 .2" axis="1 0 0"/>'
            '<geom name="foot" type="box" size=".1 .05 .02" pos=".3 .4 .2"/></body>'),
            contact='<pair geom1="actor_geom" geom2="foot"/>')
        rng = np.random.default_rng(19735)
        for index in range(64):
            nominal = model.qpos0.copy()
            quat = rng.normal(size=4)
            nominal[3:7] = quat / np.linalg.norm(quat)
            nominal[7:] = rng.uniform(-8 * math.pi, 8 * math.pi, 2)
            r = assess_interval_clearance(model, nominal, (1e-12, .002, .3, 4.)[index % 4])
            self.assert_numpy_projection(r)

    def test_defaults_are_original_actual_caps_and_assumption_is_continuous(self):
        model = scene()
        result = assess_interval_clearance(model, model.qpos0, .002)
        self.assertTrue(result.feasible, result.reason)
        self.assertTrue(result.conditional_interval_separation)
        self.assertFalse(result.physical_continuous_certified)
        self.assertFalse(result.continuous_certified)
        self.assertFalse(result.intended_support_certified)
        self.assertEqual(result.bounds["root_linear_speed_m_s"], .1)
        self.assertEqual(result.bounds["root_angular_speed_rad_s"], .5)
        self.assertEqual(result.bounds["hinge_speed_rad_s"], 1.)
        text = " ".join(result.assumptions)
        for phrase in ("EVERY instant", "NOT proved by endpoint", "runtime speed guards",
                       "Root correction budgets are NOT", "reference speed limits are NOT",
                       "NOT physical continuous certification"):
            self.assertIn(phrase, text)
        self.assertIn("CONDITIONAL one-command-interval", result.guarantee_scope)

    def test_numeric_uncertainty_and_closing_speed_budget_are_explicit(self):
        model = scene(obstacle_pos=".3 0 0")
        result = assess_interval_clearance(model, model.qpos0, .02,
            root_linear_speed_m_s=.1, root_angular_speed_rad_s=0., numeric_uncertainty_m=.003)
        p = result.pair_inventory[0]
        self.assertAlmostEqual(p.support_gap_m, .1)
        self.assertAlmostEqual(p.projected_motion_m, .002)
        self.assertAlmostEqual(p.projected_lower_bound_m, .095)
        self.assertAlmostEqual(p.max_allowed_relative_velocity_m_s, (.1 - .003 - .001) / .02)

    def test_strict_initial_negative_and_zero_cannot_pass_even_with_zero_clearance(self):
        for position in (".1999990897773724 0 0", ".2 0 0"):
            model = scene(obstacle_pos=position)
            r = assess_interval_clearance(model, model.qpos0, .001, root_linear_speed_m_s=0.,
                root_angular_speed_rad_s=0., hinge_speed_rad_s=0., clearance_m=0., numeric_uncertainty_m=0.)
            self.assertFalse(r.feasible)
            self.assertFalse(r.conditional_interval_separation)
            self.assertLessEqual(r.pair_inventory[0].nominal_distance_m, 0.)
            self.assertLessEqual(r.pair_inventory[0].projected_lower_bound_m, 0.)

    def test_initial_ambiguous_convex_overlap_fails_closed(self):
        model = scene(actor='type="ellipsoid" size=".135 .095 .0672"',
                      obstacle='type="box" size=".05 .05 .05"', obstacle_pos="0 0 0")
        r = assess_interval_clearance(model, model.qpos0, .001)
        self.assertEqual(r.classification, "UNCERTIFIED")
        self.assertFalse(r.feasible)
        self.assertIsNone(r.pair_inventory[0].projected_lower_bound_m)

    def test_original_clearance_has_no_roundoff_waiver(self):
        model = scene(obstacle_pos=".2009995 0 0")
        self.assertTrue(inspect_pose_geometry(model, model.qpos0, clearance_m=.001).feasible)
        r = assess_interval_clearance(model, model.qpos0, .001, root_linear_speed_m_s=0.,
            root_angular_speed_rad_s=0., hinge_speed_rad_s=0., numeric_uncertainty_m=0.)
        self.assertFalse(r.feasible)
        self.assertLess(r.minimum_interval_clearance_m, .001)

    def test_witness_normal_is_validated_with_analytic_support_not_assumed(self):
        model = scene(actor='type="box" size=".1 .4 .2"', obstacle_pos=".3 0 0")
        native = mujoco.mj_geomDistance

        def bad_witness(m, data, a, b, cap, witness):
            distance = native(m, data, a, b, cap, witness)
            if witness is not None:
                witness[:] = (0., 0., 0., 0., 1., 0.)
            return distance

        with patch.object(mujoco, "mj_geomDistance", new=bad_witness):
            r = assess_interval_clearance(model, model.qpos0, .001)
        p = r.pair_inventory[0]
        self.assertEqual(p.bound_method, "full_vector_distance")
        self.assertLess(p.support_gap_m, 0.)
        self.assertIsNone(p.normal)
        self.assertEqual(p.projected_lower_bound_m, p.norm_lower_bound_m)

    def test_missing_witness_and_nonfinite_distance_are_conservative(self):
        model = scene()
        native = mujoco.mj_geomDistance

        def no_witness(m, data, a, b, cap, witness):
            return native(m, data, a, b, cap, None)

        with patch.object(mujoco, "mj_geomDistance", new=no_witness):
            result = assess_interval_clearance(model, model.qpos0, .001)
        self.assertEqual(result.pair_inventory[0].bound_method, "full_vector_distance")
        for value in (math.nan, math.inf, 1e100):
            with patch.object(mujoco, "mj_geomDistance", return_value=value):
                r = assess_interval_clearance(model, model.qpos0, .001)
            self.assertEqual(r.classification, "UNCERTIFIED")
            self.assertFalse(r.feasible)

    def test_primitive_support_gaps_include_rotated_full_shapes(self):
        shapes = ('type="sphere" size=".1"', 'type="capsule" size=".07 .2"',
                  'type="box" size=".1 .2 .3"', 'type="cylinder" size=".1 .2"',
                  'type="ellipsoid" size=".1 .2 .3"')
        for actor, obstacle in itertools.product(shapes, repeat=2):
            with self.subTest(actor=actor, obstacle=obstacle):
                model = scene(actor=actor + ' euler=".3 -.7 .2"',
                              obstacle=obstacle + ' euler="-.5 .1 .9"', obstacle_pos="1.2 .7 .9")
                r = assess_interval_clearance(model, model.qpos0, .002)
                self.assertTrue(r.feasible, r.reason)
                p = r.pair_inventory[0]
                self.assertEqual(p.bound_method, "analytic_support_plane")
                data, n = fk(model, model.qpos0), np.array(p.normal)
                a, b = (model.geom(name).id for name in p.geoms)
                gap = np.dot(n, data.geom_xpos[b] - data.geom_xpos[a])
                gap -= primitive_extent(model, data, a, n) + primitive_extent(model, data, b, n)
                self.assertAlmostEqual(p.support_gap_m, gap, places=13)
                self.assertLessEqual(p.support_gap_m, p.nominal_distance_m + 1e-7)

    def test_rotated_fixed_plane_uses_exact_outward_normal_in_either_pair_order(self):
        for shape in ('type="sphere" size=".1"', 'type="capsule" size=".07 .2"',
                      'type="box" size=".1 .2 .3"', 'type="cylinder" size=".1 .2"',
                      'type="ellipsoid" size=".1 .2 .3"'):
            for reverse in (False, True):
                plane = '<geom name="plane" type="plane" size="2 2 .1" pos="-1 0 0" euler="0 1.5707963267948966 0"/>'
                actor = f'<body><freejoint name="root"/><geom name="actor_geom" {shape} euler=".4 -.2 .8"/></body>'
                model = mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody>'
                    + (actor + plane if reverse else plane + actor) + '</worldbody></mujoco>')
                r = assess_interval_clearance(model, model.qpos0, .002)
                self.assertTrue(r.feasible, r.reason)
                p = r.pair_inventory[0]
                self.assertEqual(p.bound_method, "analytic_support_plane")
                self.assertAlmostEqual(abs(p.normal[0]), 1.)
                data = fk(model, model.qpos0)
                g = model.geom("actor_geom").id
                expected = 1. - primitive_extent(model, data, g, np.array((1., 0., 0.)))
                self.assertAlmostEqual(p.support_gap_m, expected, places=12)
                plane_bound = next(g for g in r.geom_bounds if g.geom == "plane")
                self.assertIsNone(plane_bound.bounding_radius_m)
                self.assertEqual(plane_bound.root_lever_m, 0.)

    def test_parallel_nominal_hinge_axis_does_not_erase_ancestor_remainder(self):
        model = scene(obstacle_pos="4 .4 .5", extra=(
            '<body pos="0 0 .3"><joint name="proximal" axis="0 0 1"/>'
            '<joint name="distal" axis="1 0 0" pos=".1 .2 0"/>'
            '<geom name="foot" type="box" size=".1 .05 .02" pos=".3 .4 .2"/></body>'))
        result = assess_interval_clearance(model, model.qpos0, .2)
        p = pair(result, "foot", "obstacle")
        for c in p.hinge_contributions:
            ancestor = .1 + (0. if c.joint == "proximal" else .2)
            self.assertAlmostEqual(c.ancestor_rotation_rad, ancestor)
            remainder = 2 * math.sin(ancestor / 2)
            self.assertAlmostEqual(c.axis_rotation_remainder, remainder)
            expected = min(1., np.linalg.norm(np.cross(p.normal, c.nominal_axis)) + remainder)
            self.assertAlmostEqual(c.projection_factor, expected)
            self.assertAlmostEqual(c.full_vector_motion_m, 2 * c.lever_m * math.sin(.1))
            if c.joint == "distal":
                self.assertLess(np.linalg.norm(np.cross(p.normal, c.nominal_axis)), 1e-12)
                self.assertAlmostEqual(c.projection_factor, remainder)

    def test_axis_parallel_to_plane_normal_can_pass_where_full_vector_fails(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>'
            '<geom name="plane" type="plane" size="2 2 .1"/>'
            '<body pos="0 0 .015"><joint name="yaw" axis="0 0 1"/>'
            '<geom name="foot" type="box" size="1 .05 .01"/></body></worldbody></mujoco>')
        r = assess_interval_clearance(model, model.qpos0, .1)
        p = r.pair_inventory[0]
        self.assertTrue(r.feasible, r.reason)
        self.assertLess(p.norm_lower_bound_m, 0.)
        self.assertEqual(p.projected_motion_m, 0.)
        self.assertAlmostEqual(p.projected_lower_bound_m, .005 - 1e-6)

    def test_dense_primitive_plane_perturbations_respect_directional_lower_bounds(self):
        rng = np.random.default_rng(12309)
        for shape in ('type="sphere" size=".1"', 'type="capsule" size=".07 .2"',
                      'type="box" size=".1 .2 .3"', 'type="cylinder" size=".1 .2"',
                      'type="ellipsoid" size=".1 .2 .3"'):
            model = scene(obstacle='type="plane" size="2 2 .1" euler=".2 .6 -.3"',
                obstacle_pos="0 0 -2", extra=(
                    '<body pos=".2 .3 .4"><joint name="pitch" axis="0 1 0"/>'
                    '<joint name="roll" axis="1 0 0"/>'
                    f'<geom name="foot" {shape} pos=".3 .2 .1" euler=".4 -.7 .2"/></body>'))
            nominal = model.qpos0.copy()
            nominal[7:] = (.4, -.6)
            r = assess_interval_clearance(model, nominal, .2)
            self.assert_numpy_projection(r)
            for _ in range(100):
                actual = nominal.copy()
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle = rng.uniform(0., .1)
                actual[3:7] = (math.cos(angle / 2), *(axis * math.sin(angle / 2)))
                actual[:3] += axis * rng.uniform(-.02, .02)
                actual[7:] += rng.uniform(-.2, .2, 2)
                data = fk(model, actual)
                for p in r.pair_inventory:
                    a, b = (model.geom(name).id for name in p.geoms)
                    distance = mujoco.mj_geomDistance(model, data, a, b, 100., None)
                    self.assertGreaterEqual(distance + 1e-10, p.projected_lower_bound_m)

    def test_common_root_cancels_both_displacement_and_axis_rotation(self):
        model = scene(obstacle_pos="10 0 0", extra=(
            '<body pos="0 0 1"><joint name="ankle" axis="0 1 0"/>'
            '<geom name="foot" size=".1" pos=".2 0 0"/></body>'),
            contact='<pair geom1="actor_geom" geom2="foot"/>')
        base = assess_interval_clearance(model, model.qpos0, .02,
            root_linear_speed_m_s=0., root_angular_speed_rad_s=0.)
        expanded = assess_interval_clearance(model, model.qpos0, .02,
            root_linear_speed_m_s=100., root_angular_speed_rad_s=100.)
        a, b = (pair(r, "actor_geom", "foot") for r in (base, expanded))
        self.assertTrue(b.common_root_cancelled)
        self.assertEqual(a, b)
        self.assertEqual(b.hinge_contributions[0].ancestor_rotation_rad, 0.)
        self.assertLess(pair(expanded, "foot", "obstacle").projected_lower_bound_m,
                        pair(base, "foot", "obstacle").projected_lower_bound_m)

    def test_distinct_free_roots_never_cancel(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>'
            '<body><freejoint/><geom name="a" size=".1"/></body>'
            '<body pos="1 0 0"><freejoint/><geom name="b" size=".1"/></body></worldbody></mujoco>')
        r = assess_interval_clearance(model, model.qpos0, .1, root_angular_speed_rad_s=0.)
        p = r.pair_inventory[0]
        self.assertFalse(p.common_root_cancelled)
        self.assertAlmostEqual(p.projected_motion_m, .02)
        self.assertAlmostEqual(p.projected_lower_bound_m, .8 - .02 - 1e-6)

    def test_dense_adversarial_noncommuting_multijoint_fk_obeys_bounds(self):
        model = scene(obstacle_pos="3 .7 .9", actor='size=".08" pos="-.4 -.2 .1"', extra=(
            '<body pos=".2 .3 .4" euler=".4 -.6 .2">'
            '<joint name="hip" pos=".1 -.2 .3" axis="0 1 0"/>'
            '<joint name="knee" pos="-.2 .1 .2" axis="1 0 0"/>'
            '<geom name="shin" size=".04" pos=".2 -.3 .1"/>'
            '<body pos=".4 -.2 .1" euler=".2 .3 -.5">'
            '<joint name="ankle_pitch" pos=".2 .1 -.1" axis="1 0 0"/>'
            '<joint name="ankle_roll" pos="-.1 .2 .1" axis="0 1 0"/>'
            '<geom name="foot" type="box" size=".1 .05 .02" pos=".3 .4 .2"/></body></body>'),
            contact='<pair geom1="actor_geom" geom2="foot"/>')
        rng = np.random.default_rng(32179)
        for dt in (.002, .3, 4.):
            nominal = model.qpos0.copy()
            nominal[7:] = (.6, -.7, 1.2, -.4)
            result = assess_interval_clearance(model, nominal, dt)
            self.assert_numpy_projection(result)
            original = fk(model, nominal)
            corners = np.array(tuple(itertools.product((-.1, .1), (-.05, .05), (-.02, .02))))
            foot = model.geom("foot").id
            points0 = corners @ original.geom_xmat[foot].reshape(3, 3).T + original.geom_xpos[foot]
            foot_bound = next(g for g in result.geom_bounds if g.geom == "foot")
            for name, lever in foot_bound.hinge_levers_m.items():
                j = model.joint(name).id
                self.assertAlmostEqual(lever, np.linalg.norm(original.geom_xpos[foot] - original.xanchor[j])
                                       + foot_bound.bounding_radius_m)
            # Each pose is an independent static FK query, not time integration or a rollout.
            signs = list(itertools.product((-1., 1.), repeat=4))
            for index in range(240):
                fraction = (index % 20 + 1) / 20
                actual = nominal.copy()
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle = .5 * dt * fraction
                actual[3:7] = (math.cos(angle / 2), *(axis * math.sin(angle / 2)))
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                actual[:3] += direction * .1 * dt * fraction
                delta = np.array(signs[index % len(signs)]) if index < 160 else rng.uniform(-1., 1., 4)
                actual[7:] += delta * dt * fraction
                data = fk(model, actual)
                points = corners @ data.geom_xmat[foot].reshape(3, 3).T + data.geom_xpos[foot]
                p = pair(result, "obstacle", "foot")
                self.assertLessEqual(float(max(np.linalg.norm(points - points0, axis=1))),
                                     p.full_vector_motion_m + 1e-12)
                if p.normal is not None:
                    self.assertLessEqual(float(max(abs((points - points0) @ p.normal))),
                                         p.projected_motion_m + 1e-12)
                for p in result.pair_inventory:
                    a, b = (model.geom(name).id for name in p.geoms)
                    distance = mujoco.mj_geomDistance(model, data, a, b, 100., None)
                    self.assertGreaterEqual(distance + 1e-10, p.projected_lower_bound_m)

    def test_clear_endpoints_but_possible_interior_collision_is_blocked(self):
        model = scene(obstacle_pos="0 0 0", obstacle='type="box" size=".1 .1 .1"')
        start, end = model.qpos0.copy(), model.qpos0.copy()
        start[0], end[0] = -.4, .4
        self.assertTrue(inspect_pose_geometry(model, start).feasible)
        self.assertTrue(inspect_pose_geometry(model, end).feasible)
        self.assertFalse(inspect_pose_geometry(model, model.qpos0).feasible)
        # A speed <= .1 m/s can reach the collision in the interior of this 8 s interval.
        r = assess_interval_clearance(model, start, 8., root_angular_speed_rad_s=0.)
        self.assertFalse(r.feasible)
        self.assertLess(r.minimum_interval_clearance_m, 0.)

    def test_dt_and_all_limits_and_uncertainty_are_monotonic(self):
        model = scene(extra='<body pos="0 0 1"><joint name="ankle"/>'
                            '<geom name="foot" size=".1" pos=".2 .1 0"/></body>')
        previous = None
        for scale in (0., .001, .01, .1, 1., 10., 100.):
            r = assess_interval_clearance(model, model.qpos0, .02,
                root_linear_speed_m_s=.1 * scale, root_angular_speed_rad_s=.5 * scale,
                hinge_speed_rad_s=scale, numeric_uncertainty_m=scale * 1e-6)
            if previous is not None:
                for a, b in zip(previous.pair_inventory, r.pair_inventory):
                    self.assertLessEqual(b.projected_lower_bound_m, a.projected_lower_bound_m)
                    self.assertLessEqual(b.norm_lower_bound_m, a.norm_lower_bound_m)
            previous = r
        previous = None
        for dt in (.0001, .001, .002, .1, 1., 10.):
            r = assess_interval_clearance(model, model.qpos0, dt)
            if previous is not None:
                for a, b in zip(previous.pair_inventory, r.pair_inventory):
                    self.assertLessEqual(b.projected_lower_bound_m, a.projected_lower_bound_m)
            previous = r

    def test_intended_pairs_are_retained_nominal_only_not_robust_support(self):
        allowed = (("actor_geom", "obstacle"),)
        for position, accepted in ((".1995 0 0", True), (".1989 0 0", False)):
            model = scene(obstacle_pos=position)
            r = assess_interval_clearance(model, model.qpos0, 1., allowed)
            self.assertEqual(r.feasible, accepted)
            self.assertEqual(r.conditional_interval_separation, accepted)
            self.assertFalse(r.intended_support_certified)
            self.assertFalse(r.physical_continuous_certified)
            self.assertEqual(len(r.pair_inventory), 1)
            self.assertTrue(r.pair_inventory[0].intended)
            self.assertEqual(r.pair_inventory[0].classification, "INTENDED_NOMINAL_ONLY")
            self.assertLess(r.pair_inventory[0].projected_lower_bound_m, 0.)

    def test_inventory_follows_masks_exclusions_and_explicit_overrides(self):
        exclude = '<exclude body1="actor" body2="fixture"/>'
        explicit = '<pair geom1="actor_geom" geom2="obstacle"/>'
        for actor, contact, count in (("size='.1'", "", 1),
                ("size='.1' contype='2' conaffinity='2'", "", 0),
                ("size='.1'", exclude, 0),
                ("size='.1' contype='0' conaffinity='0'", exclude + explicit, 1)):
            model = scene(actor=actor, contact=contact)
            r = assess_interval_clearance(model, model.qpos0, .002)
            self.assertEqual(len(r.pair_inventory), count)
            self.assertEqual(r.nominal_result.pair_counts["eligible"], count)
            if contact == exclude + explicit:
                self.assertTrue(r.pair_inventory[0].explicit)

    def test_unknown_geometry_joint_and_runtime_filters_fail_closed(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><asset>'
            '<hfield name="h" nrow="2" ncol="2" size="1 1 .1 .1"/></asset><worldbody>'
            '<geom name="terrain" type="hfield" hfield="h"/>'
            '<body pos="0 0 1"><freejoint/><geom name="actor" size=".1"/></body></worldbody></mujoco>')
        models = [model]
        for kind in ("ball", "slide"):
            models.append(scene(extra=f'<body pos="0 0 1"><joint type="{kind}"/><geom size=".1"/></body>'))
        models.append(mujoco.MjModel.from_xml_string('<mujoco><worldbody>'
            '<geom name="a" type="plane" size="2 2 .1"/>'
            '<geom name="b" type="plane" size="2 2 .1" pos="0 0 1"/>'
            '</worldbody><contact><pair geom1="a" geom2="b"/></contact></mujoco>'))
        for model in models:
            r = assess_interval_clearance(model, model.qpos0, .002)
            self.assertFalse(r.feasible)
            self.assertEqual(r.classification, "UNCERTIFIED")
            self.assertIsNone(r.minimum_interval_clearance_m)
            self.assertGreater(len(r.pair_inventory), 0)
        model = scene()
        with patch.object(mujoco, "get_mjcb_contactfilter", return_value=lambda: None):
            r = assess_interval_clearance(model, model.qpos0, .002)
        self.assertEqual(r.classification, "UNCERTIFIED")
        self.assertEqual(len(r.pair_inventory), 1)

    def test_detached_serializable_result_and_no_model_pose_or_live_state_writes(self):
        model = scene(extra='<body pos="0 0 1"><joint name="ankle"/><geom size=".1"/></body>')
        live, pose = mujoco.MjData(model), model.qpos0.copy()
        live.qvel[:] = .7
        live.ctrl[:] = .8
        live.time = .9
        buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=buffer)
        before_model = buffer.tobytes()
        fields = ("qpos", "qvel", "qacc", "ctrl", "eq_active", "qacc_warmstart", "xfrc_applied", "qfrc_applied")
        before_live = {name: getattr(live, name).tobytes() for name in fields}
        before_pose = pose.tobytes()
        r = assess_interval_clearance(model, pose, .002)
        mujoco.mj_saveModel(model, buffer=buffer)
        self.assertEqual(before_model, buffer.tobytes())
        self.assertEqual(before_pose, pose.tobytes())
        self.assertEqual(before_live, {name: getattr(live, name).tobytes() for name in fields})
        self.assertEqual(live.time, .9)
        with self.assertRaises(FrozenInstanceError):
            r.feasible = False
        with self.assertRaises(TypeError):
            r.bounds["dt_s"] = .1
        with self.assertRaises(TypeError):
            r.geom_bounds[-1].hinge_levers_m["ankle"] = 0.
        json.dumps(r.to_dict(), allow_nan=False)

    def test_invalid_declarations_fail_before_fk(self):
        model = scene()
        with patch.object(mujoco, "mj_kinematics", side_effect=AssertionError("Invalid declaration reached FK")):
            for dt in (0., -.001, True, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    assess_interval_clearance(model, model.qpos0, dt)
            for options in ({"root_linear_speed_m_s": -.1}, {"root_angular_speed_rad_s": math.inf},
                    {"hinge_speed_rad_s": True}, {"hinge_speed_rad_s": {}},
                    {"numeric_uncertainty_m": -.1}, {"clearance_m": True},
                    {"retain_contributions": 0}, {"retain_contributions": None}):
                with self.assertRaises(ValueError):
                    assess_interval_clearance(model, model.qpos0, .002, **options)
            with self.assertRaises(ValueError):
                assess_interval_clearance(model, model.qpos0, 1e308, root_angular_speed_rad_s=1e308)
            with self.assertRaises(ValueError):
                assess_interval_clearance(model, np.full(model.nq, math.nan), .002)


class RetainedRFIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.functional_climbing_support import build_exact_fixture
        cls.bundles = {dt: build_exact_fixture(dict(fixture="bench_rf", timestep=dt,
            profile=dict(name="nominal", grip_capacity=850.), task=dict(left_quality=1., right_quality=1.)))
            for dt in (.001, .002)}

    def test_summary_counts_and_failures_preserve_all_379_pairs(self):
        for dt, bundle in self.bundles.items():
            r = assess_interval_clearance(bundle.model, bundle.seed, dt,
                contact_pairs(bundle.model, bundle.scene.start_configuration))
            summary = r.to_summary()
            self.assertEqual(summary["eligible_pairs"], 379)
            self.assertEqual(summary["checked_pairs"], 379)
            self.assertEqual(summary["intended_pairs"], 4)
            self.assertEqual(summary["unintended_pairs"], 375)
            self.assertEqual(summary["classification_counts"]["INTENDED_NOMINAL_ONLY"], 4)
            self.assertEqual(summary["classification_counts"]["CONDITIONALLY_CLEAR"], 375 if dt == .001 else 373)
            failed = [p for p in r.pair_inventory if p.classification == "INSUFFICIENT_INTERVAL_CLEARANCE"]
            self.assertEqual(summary["failing_pairs"], [dict(geoms=p.geoms,
                lower_bound_m=p.projected_lower_bound_m, classification=p.classification) for p in failed])
            self.assertEqual(len(summary["failing_pairs"]), 0 if dt == .001 else 2)
            self.assertFalse(summary["physical_continuous_certified"])
            self.assertFalse(summary["intended_support_certified"])
            self.assertEqual(summary["guarantee_scope"], r.guarantee_scope)
            self.assertLess(len(json.dumps(summary)), len(json.dumps(r.to_dict())) / 100)

    def test_contribution_opt_out_retains_identical_math_and_native_pair_checks(self):
        native_distance = mujoco.mj_geomDistance
        for dt, bundle in self.bundles.items():
            allowed = contact_pairs(bundle.model, bundle.scene.start_configuration)
            with patch.object(mujoco, "mj_geomDistance", wraps=native_distance) as distances:
                full = assess_interval_clearance(bundle.model, bundle.seed, dt, allowed)
                full_calls = distances.call_count
                distances.reset_mock()
                with patch("boulder_v1.geometry_preflight.IntervalHingeContribution",
                           side_effect=AssertionError("Opt-out allocated diagnostic hinge objects")):
                    compact = assess_interval_clearance(bundle.model, bundle.seed, dt, allowed,
                                                        retain_contributions=False)
                self.assertEqual(distances.call_count, full_calls)
            self.assertTrue(full.contributions_retained)
            self.assertFalse(compact.contributions_retained)
            self.assertFalse(compact.to_summary()["contributions_retained"])
            self.assertNotIn("retain_contributions", full.to_dict()["bounds"])
            self.assertIs(compact.to_dict()["bounds"]["retain_contributions"], False)
            self.assertEqual(len(compact.pair_inventory), 379)
            self.assertEqual(compact.nominal_result, full.nominal_result)
            self.assertEqual(compact.geom_bounds, full.geom_bounds)
            self.assertEqual(compact.minimum_interval_clearance_m, full.minimum_interval_clearance_m)
            self.assertEqual(compact.worst_pair, full.worst_pair)
            self.assertEqual(compact.feasible, full.feasible)
            self.assertEqual(compact.conditional_interval_separation, full.conditional_interval_separation)
            for a, b in zip(full.pair_inventory, compact.pair_inventory):
                self.assertEqual(replace(a, hinge_contributions=()), b)
            self.assertGreater(sum(len(p.hinge_contributions) for p in full.pair_inventory), 2000)
            self.assertFalse(any(p.hinge_contributions for p in compact.pair_inventory))
            json.dumps(compact.to_summary(), allow_nan=False)

    def test_canonical_all_379_pairs_at_original_caps_for_1_and_2_ms(self):
        for dt, bundle in self.bundles.items():
            with self.subTest(dt=dt):
                before = bundle.seed.tobytes(), bundle.data.qpos.tobytes(), bundle.model.body_pos.tobytes()
                r = assess_interval_clearance(bundle.model, bundle.seed, dt,
                    contact_pairs(bundle.model, bundle.scene.start_configuration))
                self.assertEqual(len(r.pair_inventory), 379)
                self.assertEqual(r.nominal_result.pair_counts["checked"], 379)
                self.assertEqual(r.nominal_result.pair_counts["world"], 231)
                self.assertEqual(r.nominal_result.pair_counts["self"], 148)
                self.assertEqual(sum(p.intended for p in r.pair_inventory), 4)
                self.assertEqual(sum(p.bound_method == "analytic_support_plane" and not p.intended
                                     for p in r.pair_inventory), 375)
                self.assertEqual(r.feasible, dt == .001)
                self.assertEqual(r.conditional_interval_separation, dt == .001)
                self.assertFalse(r.physical_continuous_certified)
                blocked = [p for p in r.pair_inventory if not p.intended and p.classification != "CONDITIONALLY_CLEAR"]
                self.assertEqual(len(blocked), 0 if dt == .001 else 2)
                expected = .0023769844757253154 if dt == .001 else -.0002509130175529505
                self.assertAlmostEqual(r.minimum_interval_clearance_m, expected, places=12)
                for side, target in (("left", "foot_target"), ("right", "right_foot_target")):
                    p = pair(r, f"{side}_foot_geom", f"geom_{target}")
                    self.assertFalse(p.intended)
                    self.assertTrue(p.explicit)
                    self.assertAlmostEqual(p.nominal_distance_m, .005, places=12)
                    self.assertAlmostEqual(p.projected_lower_bound_m, expected, places=12)
                    self.assertLess(p.projected_motion_m, p.full_vector_motion_m)
                    self.assertLess(p.norm_lower_bound_m, .001)
                palm = pair(r, "right_hand_geom", "geom_reach_target")
                self.assertAlmostEqual(palm.nominal_distance_m, .00973213749463702, places=12)
                self.assertEqual(palm.classification, "CONDITIONALLY_CLEAR")
                self.assertEqual(before, (bundle.seed.tobytes(), bundle.data.qpos.tobytes(), bundle.model.body_pos.tobytes()))
                self.assertEqual(bundle.data.time, 0.)
                json.dumps(r.to_dict(), allow_nan=False)

    def test_archived_terminal_negative_side_contact_is_not_turned_positive(self):
        folder = (Path(__file__).resolve().parents[1] / "outputs/functional-qualification-plan-v1/"
                  "generations/0001/jobs/RF-bench-2ms")
        if not (folder / "trajectory.npz").is_file():
            self.skipTest("Read-only historical RF fixture is not shipped")
        with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
            pose = archive["qpos"][-1].copy()
            self.assertAlmostEqual(float(archive["time_s"][-1]), 4.732, places=10)
        model = mujoco.MjModel.from_xml_string((folder / "model.xml").read_text())
        r = assess_interval_clearance(model, pose, .002,
            contact_pairs(model, self.bundles[.002].scene.start_configuration))
        p = pair(r, "left_foot_geom", "geom_foot_target")
        self.assertFalse(r.feasible)
        self.assertFalse(p.intended)
        self.assertAlmostEqual(p.nominal_distance_m, -9.102226276047752e-7, places=12)
        self.assertLess(p.projected_lower_bound_m, 0.)
        self.assertEqual(p.classification, "INSUFFICIENT_INTERVAL_CLEARANCE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
