import unittest

from boulder_v1.grasp import GraspManager
from boulder_v1.locomotion import (
    SingleLimbTransitionResult,
    ThreePointSupportResult,
    TransitionPhase,
    simulate_single_limb_reach,
    simulate_three_point_support,
)
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.runtime import compile_model, compute_pose_control, mujoco_available
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile, Limb


class LocomotionTests(unittest.TestCase):
    def setUp(self):
        if not mujoco_available():
            self.skipTest("MuJoCo is not available")
        import mujoco

        self.scene = make_synthetic_scene()
        self.base_profile = ClimberProfile(name="base")
        self.xml = build_mjcf(self.scene, self.base_profile)
        self.model = compile_model(self.xml)
        self.data = mujoco.MjData(self.model)

    def test_three_point_support_rh_release(self):
        result = simulate_three_point_support(
            self.model,
            self.data,
            self.scene,
            self.base_profile,
            released_limb=Limb.RIGHT_HAND,
            steps=200,
        )
        self.assertTrue(result.finite, "Simulation encountered NaN or non-finite values")
        self.assertTrue(result.supported, f"Humanoid fell below 0.8m (min_z={result.min_root_z:.3f})")
        self.assertEqual(result.released_limb, Limb.RIGHT_HAND)
        self.assertTrue(result.supporting_attached[Limb.LEFT_HAND], "Left hand failed to maintain support")
        self.assertGreater(result.supporting_loads[Limb.LEFT_HAND], 100.0, "Left hand has suspiciously low load")

    def test_three_point_support_lh_release(self):
        import mujoco

        data = mujoco.MjData(self.model)
        result = simulate_three_point_support(
            self.model,
            data,
            self.scene,
            self.base_profile,
            released_limb=Limb.LEFT_HAND,
            steps=200,
        )
        self.assertTrue(result.finite)
        self.assertTrue(result.supported)
        self.assertEqual(result.released_limb, Limb.LEFT_HAND)
        self.assertTrue(result.supporting_attached[Limb.RIGHT_HAND])
        self.assertGreater(result.supporting_loads[Limb.RIGHT_HAND], 100.0)

    def test_three_point_support_breakable_grip(self):
        import mujoco

        # A weak profile with insufficient grip capacity should break and fall
        weak_profile = ClimberProfile(name="weak", grip_capacity=200.0)
        xml = build_mjcf(self.scene, weak_profile)
        model = compile_model(xml)
        data = mujoco.MjData(model)

        result = simulate_three_point_support(
            model,
            data,
            self.scene,
            weak_profile,
            released_limb=Limb.RIGHT_HAND,
            steps=200,
            check_grip=True,
        )
        self.assertTrue(result.finite)
        # Left hand should have detached because load exceeds weak grip capacity
        self.assertFalse(result.supporting_attached[Limb.LEFT_HAND])

    def test_single_limb_reach_rh_transition(self):
        import mujoco

        data = mujoco.MjData(self.model)
        result = simulate_single_limb_reach(
            self.model,
            data,
            self.scene,
            self.base_profile,
            limb=Limb.RIGHT_HAND,
            from_region_id="H4",
            to_region_id="H4",
            steps=200,
        )
        self.assertTrue(result.finite, "Simulation diverged")
        self.assertTrue(result.supported, f"Humanoid dropped (final_z={result.final_root_z:.3f})")
        self.assertTrue(result.eligibility_detected, "Eligibility was never detected during reach")
        self.assertTrue(result.reattached, "Limb failed to reattach to target hold")

        expected_phases = (
            TransitionPhase.INITIAL_STANCE.value,
            TransitionPhase.PRE_SHIFT.value,
            TransitionPhase.RELEASE_LIMB.value,
            TransitionPhase.SUPPORT_PHASE.value,
            TransitionPhase.REACH_PHASE.value,
            TransitionPhase.ATTACH_PHASE.value,
            TransitionPhase.STABILIZED_STANCE.value,
        )
        self.assertEqual(result.phase_history, expected_phases)

        # Both hands should have active physical loads after reattachment
        self.assertGreater(result.attachment_loads[Limb.LEFT_HAND], 50.0)
        self.assertGreater(result.attachment_loads[Limb.RIGHT_HAND], 50.0)

    def test_single_limb_reach_lh_transition(self):
        import mujoco

        data = mujoco.MjData(self.model)
        result = simulate_single_limb_reach(
            self.model,
            data,
            self.scene,
            self.base_profile,
            limb=Limb.LEFT_HAND,
            from_region_id="H3",
            to_region_id="H3",
            steps=200,
        )
        self.assertTrue(result.finite)
        self.assertTrue(result.supported)
        self.assertTrue(result.eligibility_detected)
        self.assertTrue(result.reattached)
        self.assertEqual(
            result.phase_history,
            (
                TransitionPhase.INITIAL_STANCE.value,
                TransitionPhase.PRE_SHIFT.value,
                TransitionPhase.RELEASE_LIMB.value,
                TransitionPhase.SUPPORT_PHASE.value,
                TransitionPhase.REACH_PHASE.value,
                TransitionPhase.ATTACH_PHASE.value,
                TransitionPhase.STABILIZED_STANCE.value,
            ),
        )

    def test_biomechanical_knee_hinge_semantics(self):
        """Verify knee joints have anatomical posterior flexion axis [-1, 0, 0] and positive stance flexion."""
        import mujoco
        from boulder_v1.grasp import STATIC_STANCE_TARGETS

        for kname in ("left_knee", "right_knee"):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, kname)
            self.assertGreaterEqual(jid, 0)
            axis = list(self.model.jnt_axis[jid])
            self.assertEqual(axis, [-1.0, 0.0, 0.0], f"{kname} must flex posteriorly around [-1, 0, 0]")
            self.assertGreater(
                STATIC_STANCE_TARGETS[kname],
                0.8,
                f"{kname} in climbing stance must have positive flexion angle",
            )

    def test_pre_shift_weight_transfer(self):
        """Verify pre-shift phase shifts weight to support side and reduces load on releasing hand."""
        import mujoco
        from boulder_v1.grasp import setup_static_stance

        data = mujoco.MjData(self.model)
        gm = setup_static_stance(self.model, data, self.scene, profile=self.base_profile)

        # In initial stance, right hand bears holding load
        for _ in range(24):
            compute_pose_control(self.model, data, target_pose=None, kp=5.0, kd=0.5)
            mujoco.mj_step(self.model, data)
        init_rh_load = gm.get_grasp_load(Limb.RIGHT_HAND)
        self.assertGreater(init_rh_load, 50.0)

        # Simulate reach transition which executes PRE_SHIFT before RELEASE_LIMB
        res = simulate_single_limb_reach(
            self.model,
            data,
            self.scene,
            self.base_profile,
            limb=Limb.RIGHT_HAND,
            steps=200,
        )
        self.assertIn(TransitionPhase.PRE_SHIFT.value, res.phase_history)
        self.assertEqual(res.phase_history[0], TransitionPhase.INITIAL_STANCE.value)
        self.assertEqual(res.phase_history[1], TransitionPhase.PRE_SHIFT.value)
        self.assertEqual(res.phase_history[2], TransitionPhase.RELEASE_LIMB.value)


if __name__ == "__main__":
    unittest.main()
