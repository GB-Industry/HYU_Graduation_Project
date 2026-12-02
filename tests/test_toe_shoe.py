import unittest
import xml.etree.ElementTree as ET

import numpy as np

from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.runtime import mujoco_available
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile
from boulder_v1.toe_shoe import toe_shoe_xml


_BUILDER_XML = build_mjcf(make_synthetic_scene(), ClimberProfile(name="toe_test", mass_scale=1.1))


class ToeShoeXMLTests(unittest.TestCase):
    def test_moves_explicit_pairs_without_changing_law_or_exclusions(self):
        baseline = ET.fromstring(_BUILDER_XML)
        variant = ET.fromstring(toe_shoe_xml(_BUILDER_XML))
        old_pairs = baseline.findall("./contact/pair")
        new_pairs = variant.findall("./contact/pair")
        self.assertEqual(len(old_pairs), len(new_pairs))
        for old, new in zip(old_pairs, new_pairs):
            expected = {key: value.replace("_foot_geom", "_toe_shoe_geom")
                        if key in ("geom1", "geom2") and value in ("left_foot_geom", "right_foot_geom")
                        else value for key, value in old.attrib.items()}
            self.assertEqual(new.attrib, expected)
        self.assertEqual([el.attrib for el in baseline.findall("./contact/exclude")],
                         [el.attrib for el in variant.findall("./contact/exclude")])

    def test_rejects_wrong_box_or_duplicate_application(self):
        with self.assertRaisesRegex(ValueError, "left_foot_geom"):
            toe_shoe_xml(_BUILDER_XML.replace('name="left_foot_geom" type="box"',
                                             'name="left_foot_geom" type="ellipsoid"'))
        with self.assertRaisesRegex(ValueError, "already in use"):
            toe_shoe_xml(toe_shoe_xml(_BUILDER_XML))


@unittest.skipUnless(mujoco_available(), "MuJoCo is not installed")
class NativeToeShoeTests(unittest.TestCase):
    def test_inertia_and_anatomical_frame_unchanged_and_hulls_mirror(self):
        import mujoco

        baseline = mujoco.MjModel.from_xml_string(_BUILDER_XML)
        variant = mujoco.MjModel.from_xml_string(toe_shoe_xml(_BUILDER_XML))
        for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "site_pos", "site_quat"):
            np.testing.assert_array_equal(getattr(variant, field), getattr(baseline, field))
        self.assertEqual(variant.ngeom, baseline.ngeom + 2)
        self.assertEqual(variant.nmesh, baseline.nmesh + 2)

        data = mujoco.MjData(variant)
        mujoco.mj_kinematics(variant, data)
        vertices = []
        for side in ("left", "right"):
            box = variant.geom(f"{side}_foot_geom")
            shoe = variant.geom(f"{side}_toe_shoe_geom")
            self.assertEqual((box.contype[0], box.conaffinity[0]), (0, 0))
            self.assertEqual(shoe.type[0], mujoco.mjtGeom.mjGEOM_MESH)
            self.assertEqual(shoe.bodyid[0], variant.body(f"{side}_foot").id)
            old_box = baseline.geom(box.name)
            for field in ("pos", "quat", "size"):
                np.testing.assert_array_equal(getattr(box, field), getattr(old_box, field))

            mesh = variant.mesh(f"{side}_toe_shoe_mesh")
            start, count = mesh.vertadr[0], mesh.vertnum[0]
            shoe_frame, box_frame = data.geom(shoe.id), data.geom(box.id)
            world = (variant.mesh_vert[start:start + count] @ shoe_frame.xmat.reshape(3, 3).T
                     + shoe_frame.xpos)
            local = (world - box_frame.xpos) @ box_frame.xmat.reshape(3, 3)
            vertices.append(local)
            # Every triangle is an outward supporting plane of the solid.
            start, count = mesh.faceadr[0], mesh.facenum[0]
            a, b, c = local[variant.mesh_face[start:start + count]].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            self.assertLess(np.max(np.einsum("fvi,fi->fv", local[None] - a[:, None], normal)), 1e-8)
            self.assertGreaterEqual(variant.mesh_graphadr[mesh.id], 0)
        np.testing.assert_allclose(vertices[0], vertices[1] * [-1, 1, 1], atol=1e-8)

    def test_native_ledge_contacts_distinguish_flat_bevel_and_mirrored_toe(self):
        import mujoco

        xml = """<mujoco><worldbody>
          <body name="ledge_body" mocap="true"><geom name="ledge" type="box" size=".003 .003 .005"/></body>
          <body name="left_foot"><freejoint/>
            <geom name="left_foot_geom" type="box" size=".040 .095 .018" pos="0 .035 -.018" mass="1.2"/>
          </body>
          <body name="right_foot" pos="1 0 0"><freejoint/>
            <geom name="right_foot_geom" type="box" size=".040 .095 .018" pos="0 .035 -.018" mass="1.2"/>
          </body>
        </worldbody><contact>
          <pair geom1="ledge" geom2="left_foot_geom"/>
          <pair geom1="right_foot_geom" geom2="ledge"/>
        </contact></mujoco>"""
        for use_mesh in (False, True):
            model = mujoco.MjModel.from_xml_string(toe_shoe_xml(xml) if use_mesh else xml)
            ledge = model.geom("ledge").id
            for side, x_origin, medial in (("left", 0, 1), ("right", 1, -1)):
                shoe = model.geom(side + ("_toe_shoe_geom" if use_mesh else "_foot_geom")).id
                for case, x, y, z_top, mesh_hits in (
                        ("flat", 0, .078, -.035, True),
                        ("bevel clearance", 0, .122, -.035, False),
                        ("medial toe", .016, .122, -.026, True),
                        ("lateral clearance", -.016, .122, -.026, False)):
                    with self.subTest(mesh=use_mesh, side=side, case=case):
                        data = mujoco.MjData(model)
                        data.mocap_pos[0] = (x_origin + medial * x, y, z_top - .005)
                        mujoco.mj_forward(model, data)
                        self.assertEqual(data.ncon > 0, mesh_hits or not use_mesh)
                        load = 0.0
                        for i, contact in enumerate(data.contact):
                            self.assertEqual(set(contact.geom), {ledge, shoe})
                            force = np.zeros(6)
                            mujoco.mj_contactForce(model, data, i, force)
                            load += force[0]
                        if data.ncon:
                            self.assertGreater(load, 0.0)


if __name__ == "__main__":
    unittest.main()
