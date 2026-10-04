import unittest

from boulder_v1.grasp import (
    STATIC_STANCE_QPOS,
    STATIC_STANCE_TARGETS,
    AttachmentStateError,
    GraspAttachment,
    GraspManager,
    initialize_episode,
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
        self.base_profile = ClimberProfile(name="base")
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
        self.assertLess(res.left_hand_load, 600.0)
        self.assertLess(res.right_hand_load, 600.0)
        self.assertGreater(res.min_root_z, 1.05, "Root dipped too low")
        self.assertGreater(res.final_root_z, 1.05, "Root finished too low")

    def test_duplicate_drift_and_wrong_constraint_identity_are_rejected(self):
        import numpy as np

        gm = initialize_episode(self.model, self.data, self.scene, profile=self.base_profile, attach_feet=True)
        source = self.model.equality("grasp_right_hand_H4").id
        target = self.model.equality("grasp_right_hand_H5").id
        self.data.eq_active[target] = True
        flags = self.data.eq_active.copy()
        for action in (gm.active_attachments, gm.synchronize_from_live):
            with self.assertRaisesRegex(AttachmentStateError, "Multiple active"):
                action()
            np.testing.assert_array_equal(self.data.eq_active, flags)
        self.data.eq_active[target] = False
        self.data.eq_active[source] = False
        with self.assertRaisesRegex(AttachmentStateError, "registry disagrees"):
            gm.contact_configuration()
        gm.synchronize_from_live()
        self.assertNotIn(Limb.RIGHT_HAND, gm.contact_configuration())
        self.data.eq_active[source] = True
        self.model.eq_obj2id[source] = self.model.site("site_H5").id
        with self.assertRaisesRegex(AttachmentStateError, "incorrect type or sites"):
            gm.synchronize_from_live()
        with self.assertRaisesRegex(AttachmentStateError, "incorrect type or sites"):
            GraspManager(self.model, self.data, self.scene)

    def test_new_owner_requires_explicit_adoption_or_initialization(self):
        import mujoco
        import numpy as np

        original = initialize_episode(self.model, self.data, self.scene, profile=self.base_profile, attach_feet=True)
        original.attach(Limb.RIGHT_HAND, self.scene.region("H5"), force=True)
        self.data.time = 8.0
        self.data.qvel[:] = 0.1
        self.data.ctrl[:] = 0.2
        self.data.qacc_warmstart[:] = 0.3
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        before = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, before, spec)
        owner = GraspManager(self.model, self.data, self.scene)
        self.assertFalse(owner.initialized)
        with self.assertRaisesRegex(AttachmentStateError, "registry disagrees"):
            owner.contact_configuration()
        owner.synchronize_from_live()
        after = np.empty_like(before)
        mujoco.mj_getState(self.model, self.data, after, spec)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(owner.contact_configuration(), original.contact_configuration())
        self.assertEqual(owner.contact_configuration()[Limb.RIGHT_HAND], "H5")

        # Explicit reset is also able to clear a duplicated/corrupt activation set.
        self.data.eq_active[self.model.equality("grasp_right_hand_H4").id] = True
        reset_owner = initialize_episode(self.model, self.data, self.scene, profile=self.base_profile, attach_feet=True)
        self.assertEqual(reset_owner.contact_configuration(), self.scene.start_configuration)
        self.assertEqual(sum(self.data.eq_active), 4)
        self.assertFalse(self.data.eq_active[self.model.equality("grasp_right_hand_H5").id])
        self.assertEqual(self.data.time, 0)
        np.testing.assert_array_equal(self.data.qvel, 0)
        np.testing.assert_array_equal(self.data.ctrl, 0)
        self.assertAlmostEqual(np.linalg.norm(self.data.qpos[3:7]), 1.0, places=14)
        with self.assertRaises(AttachmentStateError):
            owner.contact_configuration()

    def test_failed_attachment_replacement_preserves_current_constraint(self):
        from dataclasses import replace
        import numpy as np

        gm = initialize_episode(self.model, self.data, self.scene, profile=self.base_profile)
        before = self.data.eq_active.copy()
        registry = dict(gm.active_attachments())
        missing = replace(self.h3, id="missing_equality")
        with self.assertRaises(KeyError):
            gm.attach(Limb.LEFT_HAND, missing, force=True)
        np.testing.assert_array_equal(self.data.eq_active, before)
        self.assertEqual(gm.active_attachments(), registry)

    def test_narrow_rom_initialization_rejects_without_mutating_live_episode(self):
        import mujoco
        import numpy as np
        from boulder_v1.runtime import validate_reference_pose

        for scale in (.5, .8):
            with self.subTest(scale=scale):
                profile = ClimberProfile(name="narrow", rom_scale=scale)
                model = compile_model(build_mjcf(self.scene, profile))
                data = mujoco.MjData(model)
                validate_reference_pose(model, model.qpos0)  # Neutral remains legal.
                data.time = 4
                data.ctrl[:] = .1
                data.qvel[:] = .2
                data.qacc_warmstart[:] = .3
                spec = mujoco.mjtState.mjSTATE_INTEGRATION
                before = np.empty(mujoco.mj_stateSize(model, spec))
                after = np.empty_like(before)
                mujoco.mj_getState(model, data, before, spec)
                manager = GraspManager(model, data, self.scene)
                with self.assertRaisesRegex(ValueError, "violates compiled ROM"):
                    initialize_episode(model, data, self.scene, profile=profile, manager=manager, attach_feet=True)
                mujoco.mj_getState(model, data, after, spec)
                np.testing.assert_array_equal(before, after)
                self.assertFalse(manager.initialized)
                self.assertEqual(manager.active_attachments(), {})


if __name__ == "__main__":
    unittest.main()
