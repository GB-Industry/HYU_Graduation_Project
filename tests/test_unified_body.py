from dataclasses import replace
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from boulder_v1.mjcf_builder import END_EFFECTOR_SITE_NAMES, build_mjcf
from boulder_v1.runtime import compile_model
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.unified_body import (
    BODY_PROFILES,
    DIRECTIONAL_CAPTURE_SITES,
    FOREARM_TWIST_JOINTS,
    BodyProfile,
    Variant,
    build_unified_mjcf,
    map_qpos,
    measure_body,
)


class UnifiedBodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_synthetic_scene()
        cls.models = {v: compile_model(build_unified_mjcf(cls.scene, v)) for v in Variant}

    def test_track_a_is_exact_original_build(self):
        baseline = build_mjcf(self.scene, ClimberProfile("baseline"))
        self.assertEqual(build_unified_mjcf(self.scene), baseline)
        self.assertEqual(build_unified_mjcf(self.scene, "track-a-v1"), baseline)
        custom = ClimberProfile("control", forearm_length=.26, mass_scale=.9)
        self.assertEqual(build_unified_mjcf(self.scene, Variant.TRACK_A, custom), build_mjcf(self.scene, custom))
        model = self.models[Variant.TRACK_A]
        self.assertEqual((model.nq, model.nv, model.nu), (32, 31, 25))
        self.assertAlmostEqual(measure_body(model)["total_mass"], 78.3)

    def test_scene_collision_and_legacy_attachments_come_from_track_a(self):
        # A distinct layout with a box hold and different friction values.
        box = replace(self.scene.contact_regions[0], position=(-.42, -.04, .68),
                      half_size=(.06, .04, .02), friction=.78)
        scene = replace(self.scene, walls=(replace(self.scene.walls[0], friction=.81),),
                        contact_regions=(box, *self.scene.contact_regions[1:]))
        p = BODY_PROFILES["baseline"]
        original = ClimberProfile(p.name, torso_length=p.torso_length, shoulder_width=p.shoulder_width,
                                  hip_width=p.hip_width, upper_arm_length=p.upper_arm_length,
                                  forearm_length=p.forearm_length, thigh_length=p.thigh_length,
                                  shin_length=p.shin_length)
        legacy = ET.fromstring(build_mjcf(scene, original))
        stock = ET.fromstring(build_mjcf(scene, ClimberProfile("baseline")))

        def without_mass(geom):
            return {k: v for k, v in geom.attrib.items() if k != "mass"}

        for variant in (Variant.BODY, Variant.DIRECTIONAL):
            with self.subTest(variant=variant):
                xml = build_unified_mjcf(scene, variant)
                derived = ET.fromstring(xml)
                for section in ("contact", "equality", "custom", "option"):
                    self.assertEqual(ET.tostring(derived.find(section)), ET.tostring(legacy.find(section)))
                for node in legacy.findall("./worldbody/body"):
                    if node.attrib["name"] != "climber_root":
                        copy = derived.find(f"./worldbody/body[@name='{node.attrib['name']}']")
                        self.assertEqual(ET.tostring(copy), ET.tostring(node))

                self.assertEqual([without_mass(g) for g in derived.findall(".//geom")],
                                 [without_mass(g) for g in legacy.findall(".//geom")])
                for name in (*END_EFFECTOR_SITE_NAMES, "left_grasp_site", "right_grasp_site"):
                    self.assertEqual(derived.find(f".//site[@name='{name}']").attrib,
                                     stock.find(f".//site[@name='{name}']").attrib)
                model = compile_model(xml)
                self.assertFalse(model.eq_active0.any())
                self.assertEqual(int(model.geom("geom_H1").type[0]), int(mujoco.mjtGeom.mjGEOM_BOX))

    def test_named_twists_preserve_track_a_actuation_and_limits(self):
        a = self.models[Variant.TRACK_A]
        for variant in (Variant.BODY, Variant.DIRECTIONAL):
            m = self.models[variant]
            self.assertEqual((m.nq, m.nv, m.nu), (34, 33, 27))
            self.assertEqual([m.actuator(i).name for i in range(a.nu)],
                             [a.actuator(i).name for i in range(a.nu)])
            np.testing.assert_array_equal(m.actuator_gear[:a.nu], a.actuator_gear)
            np.testing.assert_array_equal(m.actuator_ctrlrange[:a.nu], a.actuator_ctrlrange)
            for i in range(a.njnt):
                np.testing.assert_array_equal(m.joint(a.joint(i).name).range, a.joint(i).range)
            for side, name in zip(("left", "right"), FOREARM_TWIST_JOINTS):
                twist = m.joint(name)
                self.assertEqual(m.body(f"{side}_forearm").id, int(twist.bodyid[0]))
                self.assertEqual(twist.id, m.joint(f"{side}_elbow").id + 1)
                self.assertEqual(int(twist.type[0]), int(mujoco.mjtJoint.mjJNT_HINGE))
                self.assertTrue(twist.limited[0])
                np.testing.assert_array_equal(twist.axis, (0, 0, 1))
                np.testing.assert_allclose(np.rad2deg(twist.range), [-85, 85])
                motor = m.actuator(f"act_{name}")
                self.assertEqual(int(motor.trnid[0]), twist.id)
                self.assertEqual(motor.gear[0], 20.)
                self.assertTrue(motor.ctrllimited[0])
                np.testing.assert_array_equal(motor.ctrlrange, (-1, 1))

    def test_body_profiles_set_compiled_lengths_and_mass_fractions(self):
        baseline = BODY_PROFILES["baseline"]
        self.assertEqual((baseline.torso_length, baseline.shoulder_width, baseline.hip_width), (.645, .40, .22))
        self.assertEqual((baseline.upper_arm_length, baseline.forearm_length, baseline.thigh_length,
                          baseline.shin_length, baseline.total_mass), (.325, .255, .43, .43, 70.))
        fractions = {"pelvis": .1117, "abdomen": .1633, "chest": .1596, "head": .0694}
        for side in ("left", "right"):
            fractions.update({f"{side}_{seg}": f for seg, f in {
                "upper_arm": .0271, "forearm": .0162, "hand": .0061, "thigh": .1416,
                "shin": .0433, "foot": .0137,
            }.items()})
        stats = {}
        for profile in (*BODY_PROFILES.values(), replace(baseline, name="heavy", total_mass=85.)):
            with self.subTest(profile=profile.name):
                m = compile_model(build_unified_mjcf(self.scene, Variant.BODY, profile))
                s = stats[profile.name] = measure_body(m)
                self.assertAlmostEqual(s["total_mass"], profile.total_mass)
                self.assertGreater(s["mass_matrix_min_eigenvalue"], 0.)
                self.assertAlmostEqual(s["neutral_com_world_m"][0], 0.)
                for name, fraction in fractions.items():
                    self.assertAlmostEqual(m.body(name).mass[0], profile.total_mass * fraction)
                    self.assertTrue((m.body(name).inertia > 0).all())
                for field in ("upper_arm_length", "forearm_length", "thigh_length", "shin_length", "shoulder_width"):
                    self.assertAlmostEqual(s[field], getattr(profile, field))
                self.assertAlmostEqual(s["hip_joint_width"], profile.hip_width * .85)
        self.assertGreater(stats["baseline"]["height"], 1.7)
        for field in ("height", "arm_span", "leg_reach"):
            self.assertLess(stats["short_limbs"][field], stats["baseline"][field])
            self.assertLess(stats["baseline"][field], stats["long_limbs"][field])

    def test_anatomical_frames_and_directional_capture_fit_the_stock_colliders(self):
        b, c = self.models[Variant.BODY], self.models[Variant.DIRECTIONAL]
        self.assertEqual(c.nsite, b.nsite + 2)
        self.assertEqual(measure_body(c), measure_body(b))
        d = mujoco.MjData(c)
        mujoco.mj_kinematics(c, d)
        for side, sign, limb in (("left", 1, Limb.LEFT_HAND), ("right", -1, Limb.RIGHT_HAND)):
            hand, shoe = c.geom(f"{side}_hand_geom"), c.geom(f"{side}_foot_geom")
            palm, sole = c.site(f"{side}_palm"), c.site(f"{side}_sole")
            self.assertEqual(int(palm.bodyid[0]), int(hand.bodyid[0]))
            self.assertEqual(int(sole.bodyid[0]), int(shoe.bodyid[0]))
            np.testing.assert_allclose(palm.pos, hand.pos + hand.size * [sign, 0, 0])
            np.testing.assert_allclose(sole.pos, shoe.pos - shoe.size * [0, 0, 1])
            get_normal = lambda s: d.site(s).xmat.reshape(3, 3)[:, 2].copy()
            np.testing.assert_allclose(get_normal(palm.name), (sign, 0, 0), atol=1e-12)
            np.testing.assert_allclose(get_normal(sole.name), (0, 0, -1), atol=1e-12)

            capture, origin = DIRECTIONAL_CAPTURE_SITES[limb], f"{side}_hand_site"
            d.joint(f"{side}_elbow").qpos[:] = .6
            mujoco.mj_kinematics(c, d)
            wrist = d.body(f"{side}_hand").xpos.copy()
            palm_normal = get_normal(palm.name)
            d.joint(f"{side}_forearm_twist").qpos[:] = .7
            mujoco.mj_kinematics(c, d)
            np.testing.assert_allclose(d.body(f"{side}_hand").xpos, wrist, atol=1e-12)
            self.assertAlmostEqual(float(get_normal(palm.name) @ palm_normal), np.cos(.7))
            d.joint(f"{side}_wrist").qpos[:] = .3
            mujoco.mj_kinematics(c, d)
            np.testing.assert_allclose(d.site(capture).xpos, d.site(origin).xpos)
            np.testing.assert_allclose(get_normal(capture), -get_normal(origin), atol=1e-12)

    def test_compiled_motor_signs_and_capability_scaling(self):
        profile = replace(BODY_PROFILES["baseline"], rom_scale=.8, strength_scale=.65, grip_capacity=500.)
        m = compile_model(build_unified_mjcf(self.scene, Variant.DIRECTIONAL, profile))
        d = mujoco.MjData(m)
        d.ctrl[:] = np.linspace(-1., 1., m.nu)
        mujoco.mj_forward(m, d)
        dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        np.testing.assert_allclose(d.qfrc_actuator[dofs], d.ctrl * m.actuator_gear[:, 0])
        np.testing.assert_allclose(d.qfrc_actuator[:6], 0.)
        np.testing.assert_allclose(m.actuator_gear[-2:, 0], 13.)
        np.testing.assert_allclose(np.rad2deg(m.joint("left_forearm_twist").range), [-68, 68])

    def test_name_based_qpos_round_trip_with_free_root_and_added_twists(self):
        a, b, c = (self.models[v] for v in Variant)
        source = a.qpos0.copy()
        source[:7] = [.05, -.55, 1.4, np.cos(.15), np.sin(.15), 0, 0]
        source[7:] = np.arange(25) * .01
        mapped = map_qpos(a, b, source)
        np.testing.assert_array_equal(mapped[:7], source[:7])
        for i in range(1, a.njnt):
            start = a.joint(i)
            self.assertEqual(mapped[b.joint(start.name).qposadr[0]], source[start.qposadr[0]])
        for name in FOREARM_TWIST_JOINTS:
            idx = b.joint(name).qposadr[0]
            self.assertEqual(mapped[idx], 0.)
            mapped[idx] = .66
        np.testing.assert_array_equal(map_qpos(b, c, mapped), mapped)
        np.testing.assert_array_equal(map_qpos(b, a, mapped), source)
        for bad in (source[1:], source.reshape(1, -1), np.full(a.nq, np.nan)):
            with self.assertRaisesRegex(ValueError, "finite coordinates"):
                map_qpos(a, b, bad)

    def test_explicit_self_contact_pair_is_opt_in_and_nonadjacent(self):
        pair = ("left_hand_geom", "right_forearm_collider")
        base = self.models[Variant.BODY]
        p = replace(BODY_PROFILES["baseline"], self_collision_pairs=(pair,))
        model = compile_model(build_unified_mjcf(self.scene, Variant.BODY, p))
        self.assertEqual(model.npair, base.npair + 1)
        pairs = [{model.geom(g1).name, model.geom(g2).name} for g1, g2 in zip(model.pair_geom1, model.pair_geom2)]
        self.assertIn(set(pair), pairs)
        np.testing.assert_array_equal(model.geom_contype, base.geom_contype)
        np.testing.assert_array_equal(model.geom_conaffinity, base.geom_conaffinity)
        for invalid in (("left_hand_geom", "left_forearm_collider"), ("head_geom", "chest_geom"),
                        ("left_hand_geom", "left_shoe_upper"), ("left_hand_geom", "floor")):
            with self.subTest(pair=invalid), self.assertRaisesRegex(ValueError, "Self-collision pairs"):
                build_unified_mjcf(self.scene, Variant.BODY, replace(p, self_collision_pairs=(invalid,)))
        with self.assertRaises(ValueError):
            replace(p, self_collision_pairs=(pair, pair[::-1]))

    def test_validation_rejects_unsupported_profiles_and_variants(self):
        for invalid in ({"torso_length": float("nan")}, {"shoulder_width": True}, {"hip_width": .01},
                        {"upper_arm_length": "0.3"}, {"forearm_length": float("inf")},
                        {"thigh_length": 2.}, {"shin_length": 0.}, {"total_mass": 121.}, {"name": " "}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                BodyProfile(**invalid)
        with self.assertRaises(ValueError):
            build_unified_mjcf(self.scene, "other")
        with self.assertRaises(TypeError):
            build_unified_mjcf(self.scene, Variant.TRACK_A, BodyProfile())
        with self.assertRaises(TypeError):
            build_unified_mjcf(self.scene, Variant.BODY, ClimberProfile("baseline"))


if __name__ == "__main__":
    unittest.main()
