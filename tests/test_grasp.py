import unittest

from boulder_v1.grasp import (
    STATIC_STANCE_QPOS,
    STATIC_STANCE_TARGETS,
    GraspAttachment,
    GraspManager,
    setup_static_stance,
    simulate_static_stance,
)
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.runtime import compile_model, compute_pose_control, mujoco_available
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import Affordance, ClimberProfile, ContactRegion, Limb


class GraspTests(unittest.TestCase):
    def setUp(self):
        if not mujoco_available():
            self.skipTest("MuJoCo is not available")
        import mujoco

        self.scene = make_synthetic_scene()
        self.base_profile = ClimberProfile(name="base", grip_capacity=550.0)
        self.xml = build_mjcf(self.scene, self.base_profile)
        self.model = compile_model(self.xml)
        self.data = mujoco.MjData(self.model)
        self.h3 = self.scene.region("H3")
        self.h4 = self.scene.region("H4")

    def test_grasp_manager_can_attach_checks_distance(self):
        gm = GraspManager(self.model, self.data, self.scene)

        # In default upright pose, left hand is far from H3
        self.assertFalse(gm.can_attach(Limb.LEFT_HAND, self.h3))

        # Feet cannot attach to GRASP holds
        self.assertFalse(gm.can_attach(Limb.LEFT_FOOT, self.h3))

    def test_grasp_manager_attach_and_detach_without_recompilation(self):
        model_id = id(self.model)
        gm = GraspManager(self.model, self.data, self.scene)

        self.assertFalse(gm.is_attached(Limb.LEFT_HAND))
        self.assertIsNone(gm.active_attachment(Limb.LEFT_HAND))

        # Attach left hand to H3 (force=True to bypass distance check for direct unit testing)
        attached = gm.attach(Limb.LEFT_HAND, self.h3, force=True)
        self.assertTrue(attached)
        self.assertTrue(gm.is_attached(Limb.LEFT_HAND))

        active_region = gm.active_attachment(Limb.LEFT_HAND)
        self.assertIsInstance(active_region, ContactRegion)
        self.assertEqual(active_region.id, "H3")

        eq_id = gm._attachments[Limb.LEFT_HAND].eq_id
        self.assertEqual(self.data.eq_active[eq_id], 1)

        # Model is NOT recompiled
        self.assertEqual(id(self.model), model_id)

        # Detach
        detached = gm.detach(Limb.LEFT_HAND)
        self.assertTrue(detached)
        self.assertFalse(gm.is_attached(Limb.LEFT_HAND))
        self.assertIsNone(gm.active_attachment(Limb.LEFT_HAND))
        self.assertEqual(self.data.eq_active[eq_id], 0)
        self.assertEqual(id(self.model), model_id)

    def test_grasp_manager_detach_all(self):
        gm = GraspManager(self.model, self.data, self.scene)
        gm.attach(Limb.LEFT_HAND, self.h3, force=True)
        gm.attach(Limb.RIGHT_HAND, self.h4, force=True)

        self.assertTrue(gm.is_attached(Limb.LEFT_HAND))
        self.assertTrue(gm.is_attached(Limb.RIGHT_HAND))

        gm.detach_all()
        self.assertFalse(gm.is_attached(Limb.LEFT_HAND))
        self.assertFalse(gm.is_attached(Limb.RIGHT_HAND))

    def test_get_grasp_load_measurement(self):
        import mujoco

        gm = setup_static_stance(self.model, self.data, self.scene)
        self.assertTrue(gm.is_attached(Limb.LEFT_HAND))
        self.assertTrue(gm.is_attached(Limb.RIGHT_HAND))

        # Unattached limb returns 0.0 load
        self.assertEqual(gm.get_grasp_load(Limb.LEFT_FOOT), 0.0)

        # Step a few frames under gravity so constraint forces develop
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        lh_load = gm.get_grasp_load(Limb.LEFT_HAND)
        rh_load = gm.get_grasp_load(Limb.RIGHT_HAND)

        # Physical reaction forces must be positive and non-zero, within realistic physical range
        self.assertGreater(lh_load, 10.0)
        self.assertGreater(rh_load, 10.0)
        self.assertLess(lh_load, 500.0)
        self.assertLess(rh_load, 500.0)

    def test_profile_conditioned_breakable_grip(self):
        """Verify identical real physical load causes weak grip to break and strong grip to hold."""
        import mujoco

        # Settle the static stance under gravity to generate realistic physical holding load
        gm = setup_static_stance(self.model, self.data, self.scene, profile=self.base_profile)
        for _ in range(30):
            compute_pose_control(self.model, self.data, target_pose=STATIC_STANCE_TARGETS, kp=5.0, kd=0.5)
            mujoco.mj_step(self.model, self.data)

        # Measure actual physical constraint load directly from MuJoCo
        actual_lh_load = gm.get_grasp_load(Limb.LEFT_HAND)
        self.assertGreater(actual_lh_load, 15.0, "Expected non-trivial physical grasp load")
        self.assertLess(actual_lh_load, 300.0, "Expected realistic physical grasp load without collision fight")

        from boulder_v1.mjcf_builder import get_grasp_equality_name

        lh_eq_name = get_grasp_equality_name(Limb.LEFT_HAND, "H3")
        lh_eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, lh_eq_name)

        # 1. Weak profile: base capacity below actual physical load (effective capacity ~25 N < actual load)
        weak_profile = ClimberProfile(name="weak", grip_capacity=30.0)
        decisions_weak = gm.evaluate_and_update(weak_profile)
        self.assertIn(Limb.LEFT_HAND, decisions_weak)
        self.assertFalse(decisions_weak[Limb.LEFT_HAND].maintain)
        # Weak profile must physically detach in GraspManager and in MuJoCo equality state
        self.assertFalse(gm.is_attached(Limb.LEFT_HAND))
        self.assertEqual(self.data.eq_active[lh_eq_id], 0)

        # 2. Strong profile: canonical capacity well above actual physical load (effective capacity ~377 N > actual load)
        gm.attach(Limb.LEFT_HAND, self.h3, force=True)
        self.assertEqual(self.data.eq_active[lh_eq_id], 1)

        strong_profile = ClimberProfile(name="strong", grip_capacity=450.0)
        decisions_strong = gm.evaluate_and_update(strong_profile)
        self.assertIn(Limb.LEFT_HAND, decisions_strong)
        self.assertTrue(decisions_strong[Limb.LEFT_HAND].maintain)
        # Strong profile must remain physically attached
        self.assertTrue(gm.is_attached(Limb.LEFT_HAND))
        self.assertEqual(self.data.eq_active[lh_eq_id], 1)

    def test_simulate_static_stance(self):
        """Deterministic static four-point climbing stance remains suspended with check_grip=True."""
        res = simulate_static_stance(
            self.model,
            self.data,
            self.scene,
            self.base_profile,
            steps=500,
            check_grip=True,
        )

        self.assertEqual(res.steps, 500)
        self.assertAlmostEqual(res.time, 1.0, places=2)
        self.assertTrue(res.finite, "Simulation state had NaN or Inf")
        self.assertTrue(res.supported, f"Climber fell! Final root z: {res.final_root_z}")
        self.assertTrue(res.left_hand_attached)
        self.assertTrue(res.right_hand_attached)
        self.assertGreater(res.left_hand_load, 10.0)
        self.assertGreater(res.right_hand_load, 10.0)
        self.assertLess(res.left_hand_load, 500.0)
        self.assertLess(res.right_hand_load, 500.0)
        self.assertGreater(res.min_root_z, 1.2, "Root dipped too low")
        self.assertGreater(res.final_root_z, 1.2, "Root finished too low")


if __name__ == "__main__":
    unittest.main()
