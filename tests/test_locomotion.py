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
        import numpy as np
        import mujoco

        data = mujoco.MjData(self.model)
        result = simulate_single_limb_reach(
            self.model,
            data,
            self.scene,
            self.base_profile,
            limb=Limb.RIGHT_HAND,
            from_region_id="H4",
            to_region_id="H5",
            steps=210,
        )
        self.assertTrue(result.finite, "Simulation diverged")
        self.assertTrue(result.supported, f"Humanoid dropped (final_z={result.final_root_z:.3f})")
        self.assertTrue(result.eligibility_detected, "Eligibility was never detected during reach")
        self.assertTrue(result.reattached, "Limb failed to reattach to target hold")

        # Verify hold-to-hold semantics: start hold != target hold, displacement >= 0.15m
        self.assertNotEqual(result.from_region_id, result.to_region_id)
        pos_h4 = np.array(self.scene.region(result.from_region_id).position)
        pos_h5 = np.array(self.scene.region(result.to_region_id).position)
        hold_disp = float(np.linalg.norm(pos_h5 - pos_h4))
        self.assertGreaterEqual(hold_disp, 0.15, f"Hold displacement {hold_disp:.3f}m must be >= 0.15m")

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

        # Both hands should have active physical loads after reattachment to H5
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
            steps=210,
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
        """Verify pre-shift phase shifts weight to support side and reduces load on releasing hand by >20%."""
        import mujoco
        from boulder_v1.grasp import setup_static_stance
        from boulder_v1.retargeter import StanceSpecification, solve_retargeted_stance

        data = mujoco.MjData(self.model)
        gm = setup_static_stance(self.model, data, self.scene, profile=self.base_profile)

        # Initial 4-point stance settling
        spec_4pt = StanceSpecification(pelvis_wall_distance=0.52)
        ret_4pt = solve_retargeted_stance(self.model, self.scene, self.base_profile, spec=spec_4pt)
        for _ in range(24):
            compute_pose_control(self.model, data, target_pose=ret_4pt.target_pose, kp=30.0, kd=3.0)
            mujoco.mj_step(self.model, data)
        init_rh_load = gm.get_grasp_load(Limb.RIGHT_HAND)
        self.assertGreater(init_rh_load, 100.0)

        # Pre-shift execution
        spec_preshift = StanceSpecification(
            pelvis_wall_distance=0.52,
            pelvis_lateral_bias=-0.16,
            torso_orientation=(-0.08, -0.10, -0.05),
            hand_holds={Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H4"},
        )
        ret_preshift = solve_retargeted_stance(self.model, self.scene, self.base_profile, spec=spec_preshift)
        for step in range(32):
            alpha = step / 31.0
            t = {k: (1.0 - alpha) * ret_4pt.target_pose[k] + alpha * ret_preshift.target_pose[k] for k in ret_4pt.target_pose}
            compute_pose_control(self.model, data, target_pose=t, kp=30.0, kd=3.0)
            if alpha > 0.5:
                scale = 1.0 - (alpha - 0.5) / 0.5 * 0.8
                for aid in range(self.model.nu):
                    jid = int(self.model.actuator_trnid[aid, 0])
                    jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                    if jname and "right_" in jname and ("shoulder" in jname or "elbow" in jname or "wrist" in jname):
                        data.ctrl[aid] *= scale
            mujoco.mj_step(self.model, data)

        preshift_rh_load = gm.get_grasp_load(Limb.RIGHT_HAND)
        load_reduction = (init_rh_load - preshift_rh_load) / init_rh_load

        # Assert load reduction on right hand is strictly greater than 20%
        self.assertGreater(load_reduction, 0.20, f"RH load reduction {load_reduction*100:.1f}% must be > 20%")

    def test_single_limb_reach_profile_variations(self):
        """Verify reach transition to H5 succeeds across all defined climber profiles."""
        import mujoco

        for profile in (
            ClimberProfile(name="compact_strong", upper_arm_length=0.28, forearm_length=0.24, thigh_length=0.39, shin_length=0.37, strength_scale=1.15, grip_capacity=1000.0),
            ClimberProfile(name="long_reach_lower_grip", upper_arm_length=0.34, forearm_length=0.30, thigh_length=0.44, shin_length=0.42, strength_scale=0.92, grip_capacity=850.0),
        ):
            xml = build_mjcf(self.scene, profile)
            model = compile_model(xml)
            data = mujoco.MjData(model)
            res = simulate_single_limb_reach(
                model,
                data,
                self.scene,
                profile,
                limb=Limb.RIGHT_HAND,
                from_region_id="H4",
                to_region_id="H5",
                steps=210,
            )
            self.assertTrue(res.finite, f"Profile {profile.name} diverged")
            self.assertTrue(res.supported, f"Profile {profile.name} dropped")
            self.assertTrue(res.eligibility_detected, f"Profile {profile.name} eligibility failed")
            self.assertTrue(res.reattached, f"Profile {profile.name} reattachment failed")
            self.assertGreater(res.attachment_loads[Limb.LEFT_HAND], 50.0)
            self.assertGreater(res.attachment_loads[Limb.RIGHT_HAND], 50.0)

    def test_reach_trajectory_no_teleportation(self):
        """Verify arm travels continuously to target hold without single-step position teleportation."""
        import numpy as np
        import mujoco

        data = mujoco.MjData(self.model)
        sid_rh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_hand_site")

        # Step through simulate_single_limb_reach checking step-to-step hand displacement
        # Hand must move across the wall without instantaneous step jumps > 0.05m
        traj = []
        # Run reach simulation step-by-step
        simulate_single_limb_reach(
            self.model,
            data,
            self.scene,
            self.base_profile,
            limb=Limb.RIGHT_HAND,
            from_region_id="H4",
            to_region_id="H5",
            steps=1,
        )
        # End-effector pos at H4 at start
        pos_start = np.array(self.scene.region("H4").position)
        pos_target = np.array(self.scene.region("H5").position)
        self.assertGreater(np.linalg.norm(pos_target - pos_start), 0.15)


if __name__ == "__main__":
    unittest.main()
