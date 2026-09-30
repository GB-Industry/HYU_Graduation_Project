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
from boulder_v1.runtime import compile_model, mujoco_available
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

        # Physical reaction forces must be positive and non-zero
        self.assertGreater(lh_load, 10.0)
        self.assertGreater(rh_load, 10.0)
        self.assertLess(lh_load, 5000.0)
        self.assertLess(rh_load, 5000.0)

    def test_profile_conditioned_breakable_grip(self):
        """Verify identical physical load causes weak grip to break and strong grip to hold."""
        import mujoco

        # Settle the static stance under gravity to generate realistic holding load
        setup_static_stance(self.model, self.data, self.scene)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        # Re-attach hands to ensure clean test state
        gm_weak = GraspManager(self.model, self.data, self.scene)
        gm_weak.attach(Limb.LEFT_HAND, self.h3, force=True)
        gm_weak.attach(Limb.RIGHT_HAND, self.h4, force=True)
        mujoco.mj_forward(self.model, self.data)

        actual_lh_load = gm_weak.get_grasp_load(Limb.LEFT_HAND)
        self.assertGreater(actual_lh_load, 20.0, "Expected non-trivial grasp load")

        # Weak profile with grip capacity lower than current load
        weak_profile = ClimberProfile(name="weak", grip_capacity=100.0)
        decisions_weak = gm_weak.evaluate_and_update(weak_profile)
        self.assertIn(Limb.LEFT_HAND, decisions_weak)
        self.assertFalse(decisions_weak[Limb.LEFT_HAND].maintain)
        # Weak profile must detach
        self.assertFalse(gm_weak.is_attached(Limb.LEFT_HAND))

        # Reset to identical state and test strong profile with capacity well above load
        setup_static_stance(self.model, self.data, self.scene)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        gm_strong = GraspManager(self.model, self.data, self.scene)
        gm_strong.attach(Limb.LEFT_HAND, self.h3, force=True)
        gm_strong.attach(Limb.RIGHT_HAND, self.h4, force=True)
        mujoco.mj_forward(self.model, self.data)

        strong_profile = ClimberProfile(name="strong", grip_capacity=10000.0)
        decisions_strong = gm_strong.evaluate_and_update(strong_profile)
        self.assertIn(Limb.LEFT_HAND, decisions_strong)
        self.assertTrue(decisions_strong[Limb.LEFT_HAND].maintain)
        # Strong profile must remain attached
        self.assertTrue(gm_strong.is_attached(Limb.LEFT_HAND))

    def test_simulate_static_stance(self):
        """Deterministic static four-point climbing stance remains suspended without root stabilization."""
        res = simulate_static_stance(
            self.model,
            self.data,
            self.scene,
            self.base_profile,
            steps=500,
            check_grip=False,
        )

        self.assertEqual(res.steps, 500)
        self.assertAlmostEqual(res.time, 1.0, places=2)
        self.assertTrue(res.finite, "Simulation state had NaN or Inf")
        self.assertTrue(res.supported, f"Climber fell! Final root z: {res.final_root_z}")
        self.assertTrue(res.left_hand_attached)
        self.assertTrue(res.right_hand_attached)
        self.assertGreater(res.left_hand_load, 10.0)
        self.assertGreater(res.right_hand_load, 10.0)
        self.assertGreater(res.min_root_z, 1.2, "Root dipped too low")
        self.assertGreater(res.final_root_z, 1.2, "Root finished too low")


if __name__ == "__main__":
    unittest.main()
