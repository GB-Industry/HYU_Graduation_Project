import unittest

import mujoco
import numpy as np

from boulder_v1.toe_shoe import toe_shoe_xml
from boulder_v1.unified_body import BodyProfile, Variant
from boulder_v1.unified_contact import build_contact_model, forefoot_bands
from boulder_v1.unified_layouts import UNIFIED_LAYOUT_NAMES, make_unified_layout


class ContactModelShoeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = make_unified_layout("compact_anchor")
        cls.stock = build_contact_model(cls.layout, Variant.DIRECTIONAL)
        cls.toe = build_contact_model(cls.layout, "directional-v1", shoe="toe-v1")

    def test_shoe_choice_is_explicit_and_c_only(self):
        for shoe in ("box", "TOE-V1", None):
            with self.subTest(shoe=shoe), self.assertRaisesRegex(ValueError, "shoe must be"):
                build_contact_model(self.layout, Variant.DIRECTIONAL, shoe=shoe)
        for variant in (Variant.TRACK_A, Variant.BODY):
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, "requires directional-v1"):
                build_contact_model(self.layout, variant, shoe="toe-v1")

    def test_xml_hashes_pin_stock_and_diagnostic_toe(self):
        hashes = {
            Variant.TRACK_A: "320c764fa6de1003b9392fc0e1fdc6d36df8cad5cc93916491e8b905a09ad623",
            Variant.BODY: "b9e9ab43c891de3cf354ba6901c4300c3fb626687796caff3e1fc43d7caeda3e",
            Variant.DIRECTIONAL: "84e23ec05b479898fd8f5cf5473fd19c4e1329ce3f256a07fbc2878a0f9f074c",
        }
        for variant, digest in hashes.items():
            with self.subTest(variant=variant):
                default = build_contact_model(self.layout, variant)
                explicit = build_contact_model(self.layout, variant, shoe="stock")
                self.assertEqual(default.shoe, "stock")
                self.assertEqual(default.model_sha256, digest)
                self.assertEqual(default.xml, explicit.xml)
                np.testing.assert_array_equal(default.collision_geoms, default.limb_geoms)
                self.assertFalse(np.shares_memory(default.collision_geoms, default.limb_geoms))
        self.assertEqual(self.toe.shoe, "toe-v1")
        self.assertEqual(self.toe.xml, toe_shoe_xml(self.stock.xml))
        self.assertEqual(self.toe.model_sha256, "aa914fc34dc2cf320cbb2c58989e08081e4721f6918837284c1fcafbb42f32a7")

    def test_collider_ids_and_anatomical_normalized_vertices(self):
        cm, old = self.toe, self.stock
        m = cm.native
        self.assertEqual(m.ngeom, old.native.ngeom + 2)
        self.assertEqual(m.nmesh, old.native.nmesh + 2)
        np.testing.assert_array_equal(cm.collision_geoms[:2], cm.limb_geoms[:2])
        np.testing.assert_array_equal(m.geom_bodyid[cm.collision_geoms], cm.limb_bodies)
        self.assertEqual(tuple(m.geom(int(g)).name for g in cm.hold_geoms), tuple(f"geom_{h}" for h in cm.hold_ids))

        corners = old.foot_vertices_normalized
        self.assertEqual(corners.shape, (2, 8, 3))
        self.assertEqual(len(np.unique(corners[0], axis=0)), 8)
        np.testing.assert_array_equal(np.abs(corners), 1.)
        vertices = cm.foot_vertices_normalized
        self.assertEqual(vertices.shape, (2, 16, 3))
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        for i, side in enumerate(("left", "right")):
            box, shoe = map(int, (cm.limb_geoms[i + 2], cm.collision_geoms[i + 2]))
            self.assertEqual(m.geom(box).name, f"{side}_foot_geom")
            self.assertEqual(m.geom(shoe).name, f"{side}_toe_shoe_geom")
            self.assertEqual(m.geom_type[shoe], mujoco.mjtGeom.mjGEOM_MESH)
            self.assertEqual((m.geom_contype[box], m.geom_conaffinity[box]), (0, 0))
            self.assertNotIn(box, m.pair_geom1)
            self.assertNotIn(box, m.pair_geom2)
            mesh = m.geom_dataid[shoe]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            world = m.mesh_vert[start:start + count] @ d.geom_xmat[shoe].reshape(3, 3).T + d.geom_xpos[shoe]
            from_box = (vertices[i] * m.geom_size[box]) @ d.geom_xmat[box].reshape(3, 3).T + d.geom_xpos[box]
            np.testing.assert_allclose(from_box, world, rtol=0., atol=1e-12)
            nose = vertices[i][np.isclose(vertices[i, :, 1], 1.)]
            self.assertEqual(nose.shape, (4, 3))
            np.testing.assert_allclose(np.ptp(nose[:, 0]), .028 / .040, rtol=0., atol=1e-7)
            np.testing.assert_allclose(nose[:, 2].min(), -.006 / .018, rtol=0., atol=1e-7)
        np.testing.assert_allclose(vertices[0], vertices[1] * [-1, 1, 1], rtol=0., atol=3e-7)

    def test_compiled_mass_and_pair_law_survive_custom_profile(self):
        profile = BodyProfile(total_mass=82., self_collision_pairs=(("left_foot_geom", "right_foot_geom"),))
        stock, toe = (build_contact_model(self.layout, Variant.DIRECTIONAL, profile, timestep=.001, shoe=shoe)
                      for shoe in ("stock", "toe-v1"))
        old, new = stock.native, toe.native
        self.assertEqual(new.opt.timestep, .001)
        self.assertEqual(new.opt.disableflags, old.opt.disableflags)
        self.assertEqual(new.opt.enableflags, old.opt.enableflags)
        for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "site_pos", "site_quat",
                      "qpos0", "actuator_trnid", "actuator_gear", "actuator_ctrlrange", "eq_data", "exclude_signature"):
            np.testing.assert_array_equal(getattr(new, field), getattr(old, field), err_msg=field)

        substitutions = {f"{side}_foot_geom": f"{side}_toe_shoe_geom" for side in ("left", "right")}

        def pair_ids(m, rename):
            return {frozenset(rename.get(name, name) for name in (m.geom(int(a)).name, m.geom(int(b)).name)): i
                    for i, (a, b) in enumerate(zip(m.pair_geom1, m.pair_geom2))}

        expected, actual = pair_ids(old, substitutions), pair_ids(new, {})
        self.assertEqual(expected.keys(), actual.keys())
        self.assertEqual(new.npair, old.npair)
        order = [actual[key] for key in expected]
        for field in ("pair_dim", "pair_friction", "pair_solref", "pair_solreffriction", "pair_solimp", "pair_margin", "pair_gap"):
            np.testing.assert_array_equal(getattr(new, field)[order], getattr(old, field), err_msg=field)
        for field in ("geom_contype", "geom_conaffinity", "geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap"):
            np.testing.assert_array_equal(getattr(new, field)[toe.collision_geoms],
                                          getattr(old, field)[stock.collision_geoms], err_msg=field)

    def test_current_layout_margins_need_no_warp_workaround(self):
        for name in UNIFIED_LAYOUT_NAMES:
            for shoe in ("stock", "toe-v1"):
                with self.subTest(layout=name, shoe=shoe):
                    m = build_contact_model(make_unified_layout(name), Variant.DIRECTIONAL, shoe=shoe).native
                    for field in ("geom_margin", "geom_gap", "pair_margin", "pair_gap"):
                        np.testing.assert_array_equal(getattr(m, field), 0., err_msg=field)

    def test_forefoot_sides_are_same_row_intersections(self):
        np.testing.assert_array_equal(
            forefoot_bands(np, np.array([.7, .9, .61, -.8]), np.array([0., .56, -.56, .9])),
            [[True, False, False], [True, True, False], [True, False, True], [False, False, False]],
        )


if __name__ == "__main__":
    unittest.main()
