"""Research layout and high-level option contract, without dynamics or GPU."""
from dataclasses import replace
import math
import unittest

import numpy as np

from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.diverse_layouts import _foundation_scene
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.runtime import mujoco_available
from boulder_v1.schema import Affordance, BoulderScene, ClimberProfile, Limb, SourceType
from boulder_v1.unified_layouts import UNIFIED_LAYOUT_NAMES, build_layout_mjcf, make_unified_layout
from boulder_v1.unified_option import (
    Capability, ContactTarget, CurrentContacts, OptionEffort, OptionOutcome, OptionStatus, UnifiedOption,
)


LH, RH, LF, RF = Limb


class UnifiedLayoutTests(unittest.TestCase):
    def test_every_destination_is_a_real_hold_with_track_a_geometry(self):
        base = _foundation_scene()
        for name in UNIFIED_LAYOUT_NAMES:
            with self.subTest(name=name):
                layout = make_unified_layout(name)
                self.assertEqual(layout, make_unified_layout(name))
                self.assertIsInstance(layout.scene, BoulderScene)
                self.assertFalse(layout.physical_qualified)
                self.assertEqual(layout.scene.metadata["qualification"], "candidate_only")
                self.assertEqual(tuple(layout.destinations.values()), layout.scene.goal_regions)
                self.assertTrue(set(layout.destinations.values()).isdisjoint(layout.scene.start_configuration.values()))
                self.assertEqual(len({r.position for r in layout.scene.contact_regions}), 8)
                for limb in Limb:
                    template = base.region(base.start_configuration[limb])
                    for region_id in (template.id, layout.destinations[limb]):
                        region = layout.scene.region(region_id)
                        self.assertEqual(region.source_type, SourceType.HOLD)
                        self.assertEqual(region.affordances, template.affordances)
                        self.assertEqual(region.radius, template.radius)
                        self.assertEqual(region.half_size, template.half_size)
                        self.assertEqual(region.friction, template.friction)
                handholds = {r.id for r in layout.scene.contact_regions if Affordance.GRASP in r.affordances}
                self.assertEqual(layout.pull_local.keys(), handholds)
                for hold, (axis, half_angle) in layout.pull_local.items():
                    self.assertIsInstance(axis, tuple)
                    self.assertAlmostEqual(math.hypot(*axis), 1.)
                    self.assertLess(axis[1], 0.)  # Outward, not the hold-on-hand reaction.
                    self.assertEqual(axis[2] > 0., name == "overhang" and hold == layout.destinations[RH])
                    self.assertTrue(0. < half_angle < 90.)
        with self.assertRaisesRegex(ValueError, "Unknown unified layout"):
            make_unified_layout("missing")

    def test_families_differ_in_actual_source_and_destination_geometry(self):
        def source(layout, limb):
            return layout.scene.region(layout.scene.start_configuration[limb]).position

        def target(layout, limb):
            return layout.scene.region(layout.destinations[limb]).position

        anchor = make_unified_layout("compact_anchor")
        base = _foundation_scene()
        self.assertEqual(anchor.scene.start_configuration, base.start_configuration)
        self.assertEqual(anchor.scene.contact_regions[:4], base.contact_regions)
        wide = make_unified_layout("wide")
        for left, right in ((LH, RH), (LF, RF)):
            self.assertGreater(source(wide, right)[0] - source(wide, left)[0],
                               source(anchor, right)[0] - source(anchor, left)[0] + .09)
        high = make_unified_layout("asymmetric_high_step")
        self.assertGreater(source(high, LF)[2] - source(high, RF)[2], .1)
        self.assertGreater(target(high, LF)[2] - source(high, LF)[2], .15)
        cross = make_unified_layout("cross_body")
        for limb in (LH, LF):
            self.assertLess(source(cross, limb)[0], 0.)
            self.assertGreater(target(cross, limb)[0], 0.)
        lateral = make_unified_layout("lateral")
        self.assertNotIn(LF, lateral.scene.start_configuration)
        self.assertEqual(len(lateral.scene.start_configuration), 3)
        self.assertGreater(target(lateral, RH)[0] - source(lateral, RH)[0], .2)
        self.assertLess(abs(target(lateral, RH)[2] - source(lateral, RH)[2]), .03)
        self.assertGreater(make_unified_layout("slab").scene.walls[0].normal[2], 0.)
        self.assertLess(make_unified_layout("overhang").scene.walls[0].normal[2], 0.)

    @unittest.skipUnless(mujoco_available(), "Native MuJoCo not installed")
    def test_compiled_geom_frames_friction_and_inclined_colliders(self):
        import mujoco

        profile = ClimberProfile("test")
        for name in UNIFIED_LAYOUT_NAMES:
            with self.subTest(name=name):
                layout = make_unified_layout(name)
                xml = build_layout_mjcf(layout, lambda scene: build_mjcf(scene, profile))
                model = mujoco.MjModel.from_xml_string(xml)
                data = mujoco.MjData(model)
                mujoco.mj_kinematics(model, data)
                wall, = layout.scene.walls
                wall_id = model.geom(f"{wall.id}_geom").id
                np.testing.assert_allclose(-data.geom_xmat[wall_id].reshape(3, 3)[:, 1], wall.normal, atol=1e-12)
                np.testing.assert_allclose(data.geom_xpos[wall_id], wall.center, atol=1e-12)
                np.testing.assert_allclose(model.geom_size[wall_id], wall.size, atol=1e-12)
                self.assertEqual(model.geom_friction[wall_id, 0], wall.friction)
                for region in layout.scene.contact_regions:
                    geom = model.geom(f"geom_{region.id}").id
                    canonical = canonical_geometry(region)
                    rotation = data.geom_xmat[geom].reshape(3, 3)
                    np.testing.assert_allclose(rotation, canonical.body_frame.rotation, atol=1e-12)
                    np.testing.assert_allclose(data.geom_xpos[geom], region.position, atol=1e-12)
                    np.testing.assert_allclose(model.geom_size[geom, :len(canonical.size)], canonical.size, atol=1e-12)
                    self.assertEqual(model.geom_friction[geom, 0], region.friction)
                    if region.id in layout.pull_local:
                        self.assertEqual(model.geom_type[geom], mujoco.mjtGeom.mjGEOM_SPHERE)
                        axis, _ = layout.pull_local[region.id]
                        pull_world = rotation @ axis
                        self.assertGreater(pull_world @ region.normal, 0.)
                        self.assertEqual(pull_world[2] > 0., name == "overhang" and region.id == layout.destinations[RH])
                        if name == "lateral" and region.id == layout.destinations[RH]:
                            self.assertLess(pull_world[0], -.6)
                    else:
                        self.assertEqual(model.geom_type[geom], mujoco.mjtGeom.mjGEOM_BOX)
                self.assertEqual(data.time, 0.)


class UnifiedOptionTests(unittest.TestCase):
    def test_controller_free_inputs_and_measured_outcome(self):
        layout = make_unified_layout("lateral")
        profile = ClimberProfile("test", strength_scale=.8, grip_capacity=500.)
        capability = Capability.from_profile(profile)
        self.assertEqual(capability.arm_reach_m, profile.arm_reach)
        self.assertEqual(capability.strength_scale, .8)
        self.assertEqual(capability.grip_capacity_n, 500.)

        measured = {LH: layout.scene.start_configuration[LH], RF: layout.scene.start_configuration[RF]}
        source = CurrentContacts(measured)
        measured.clear()
        self.assertEqual(set(source.by_limb), {LH, RF})
        target = ContactTarget(RH, layout.destinations[RH], Affordance.GRASP)
        option = UnifiedOption("reach", source, target, duration_limit_s=1.)
        final = CurrentContacts({**source.by_limb, RH: target.hold_id})
        outcome = OptionOutcome(option.option_id, OptionStatus.SUCCESS, .7, final,
                                OptionEffort(absolute_work_j=12., normalized_effort_s=.5))
        self.assertEqual(outcome.final_contacts.by_limb[RH], target.hold_id)
        self.assertEqual(outcome.effort.absolute_work_j, 12.)
        self.assertIsNone(outcome.failure_time_s)
        self.assertIsNone(UnifiedOption("rest", source).target)
        self.assertEqual(UnifiedOption("release", source, ContactTarget(LH, None)).target.limb, LH)

    def test_failure_time_is_not_inferred_from_end_time_or_timeout(self):
        failure = OptionOutcome("reach", OptionStatus.PHYSICAL_FAILURE, .5, failure_time_s=.42,
                                final_contacts=CurrentContacts({}))
        self.assertEqual(failure.failure_time_s, .42)
        self.assertEqual(failure.final_contacts.by_limb, {})
        immediate = replace(failure, duration_s=0., failure_time_s=0.)
        self.assertEqual(immediate.failure_time_s, 0.)
        for status in (OptionStatus.TIMEOUT, OptionStatus.ABORTED, OptionStatus.NOT_ATTAINED):
            with self.subTest(status=status):
                outcome = OptionOutcome("reach", status, .5)
                self.assertIsNone(outcome.failure_time_s)
                self.assertIsNone(outcome.effort)
                self.assertIsNone(outcome.final_contacts)
                with self.assertRaisesRegex(ValueError, "physical failure"):
                    replace(outcome, failure_time_s=.5)
        for bad in (None, -.01, .51, float("nan")):
            with self.subTest(failure_time_s=bad), self.assertRaises(ValueError):
                replace(failure, failure_time_s=bad)
        for bad in (-1., math.inf, True):
            with self.subTest(effort=bad), self.assertRaises(ValueError):
                OptionEffort(absolute_work_j=bad)
        self.assertEqual(OptionEffort(absolute_work_j=0.).absolute_work_j, 0.)
