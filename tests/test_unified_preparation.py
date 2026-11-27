"""CPU source preparation smoke tests, independent of the contact-model factory."""
from functools import partial
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from boulder_v1.mjcf_builder import END_EFFECTOR_SITES, get_grasp_equality_name
from boulder_v1.runtime import validate_reference_pose
from boulder_v1.schema import Affordance, Limb
from boulder_v1.unified_body import Variant, build_unified_mjcf
from boulder_v1.unified_layouts import build_layout_mjcf, make_unified_layout
from boulder_v1.unified_preparation import prepare_unified_source


def _compile(layout_name, variant):
    layout = make_unified_layout(layout_name)
    xml = build_layout_mjcf(layout, partial(build_unified_mjcf, variant=variant))
    m = mujoco.MjModel.from_xml_string(xml)
    regions = layout.scene.contact_regions
    limb_geoms = [m.geom(f"{limb.value.lower()}_geom").id for limb in Limb]
    return SimpleNamespace(
        native=m, variant=variant, layout=layout,
        hold_ids=tuple(r.id for r in regions), limb_geoms=limb_geoms,
        limb_bodies=m.geom_bodyid[limb_geoms], limb_sites=[m.site(END_EFFECTOR_SITES[l]).id for l in Limb],
        hold_geoms=[m.geom(f"geom_{r.id}").id for r in regions],
        hold_sites=[[m.site(f"site_{r.id}").id if l.is_hand else
                     m.site(f"site_step_{r.id}").id if Affordance.STEP in r.affordances else -1
                     for r in regions] for l in Limb],
        eq_lookup=[[m.equality(get_grasp_equality_name(l, r.id)).id
                    if Affordance.GRASP in r.affordances else -1 for r in regions] for l in Limb if l.is_hand],
    )


class UnifiedPreparationTest(unittest.TestCase):
    def test_matched_layouts(self):
        for layout in ("compact_anchor", "wide", "asymmetric_high_step", "cross_body", "slab", "overhang"):
            for variant in Variant:
                with self.subTest(layout=layout, variant=variant):
                    cm = _compile(layout, variant)
                    m = cm.native
                    before = (m.qpos0.copy(), m.eq_data.copy(), m.eq_active0.copy())
                    result = prepare_unified_source(cm)
                    self.assertIsNone(result.failure_reason)
                    self.assertFalse(result.physical_qualified)
                    self.assertEqual(len(result.qpos), m.nq)
                    self.assertEqual(len(result.torque_ff), m.nu)
                    validate_reference_pose(m, result.qpos)
                    ctrl = np.asarray(result.torque_ff) / m.actuator_gear[:, 0]
                    self.assertTrue(np.isfinite(ctrl).all())
                    self.assertTrue(np.all(np.abs(ctrl) <= .9 * m.actuator_ctrlrange[:, 1]))
                    self.assertLess(result.planned_root_balance_residual, 1e-8)
                    self.assertFalse(result.collisions)
                    self.assertEqual(len(result.geometric_errors), 4)
                    self.assertLess(max(r.position_error for r in result.geometric_errors), 2e-7)
                    for actual, original in zip((m.qpos0, m.eq_data, m.eq_active0), before):
                        np.testing.assert_array_equal(actual, original)
                    if variant is not Variant.DIRECTIONAL:
                        self.assertTrue(result.instantaneous_contacts)
                        self.assertGreater(min(result.foot_normal_forces_n), 5.)
                        self.assertEqual(len(result.hand_loads_n), 2)
                    else:
                        self.assertFalse(result.instantaneous_contacts)
                        self.assertFalse(result.hand_loads_n)
                        data = mujoco.MjData(m)
                        data.qpos[:] = result.qpos
                        mujoco.mj_forward(m, data)
                        self.assertFalse(data.eq_active.any())
                        for index, limb in enumerate(Limb):
                            if not limb.is_hand:
                                continue
                            hold = cm.hold_ids.index(cm.layout.scene.start_configuration[limb])
                            pair = cm.limb_geoms[index], cm.hold_geoms[hold]
                            distance = mujoco.mj_geomDistance(m, data, *pair, 1., None)
                            self.assertTrue(-.001 < distance <= 0.)
                            self.assertTrue(any({c.geom1, c.geom2} == set(pair) and -.001 < c.dist <= 0.
                                                and c.efc_address >= 0 for c in data.contact))

    def test_partial_source_does_not_invent_support(self):
        result = prepare_unified_source(_compile("lateral", Variant.DIRECTIONAL))
        self.assertTrue(result.failure_reason.startswith("four_contact_source_required:"))
        self.assertIsNone(result.qpos)
        self.assertIsNone(result.torque_ff)
        self.assertFalse(result.physical_qualified)

    def test_mismatched_handles_fail_closed(self):
        cm = _compile("compact_anchor", Variant.TRACK_A)
        cm.limb_sites.reverse()
        result = prepare_unified_source(cm)
        self.assertTrue(result.failure_reason.startswith("model_or_layout_mismatch:"))
        self.assertIsNone(result.torque_ff)


if __name__ == "__main__":
    unittest.main()
