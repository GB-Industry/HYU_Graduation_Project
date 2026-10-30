"""Guarded natural-movement geometry/coordination, never native episodes."""
from dataclasses import replace
import unittest

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before natural movement tests")

from boulder_v1.natural_climbing import make_natural_fixture, visible_wall_clearance, NaturalMotionSpec
from boulder_v1.geometry_preflight import inspect_pose_geometry, contact_pairs
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.static_state import initialize_static_reference
from boulder_v1.whole_body_motion import WholeBodyMotion, prepare_whole_body, reference_frames
from boulder_v1.contact_geometry import Frame


class NaturalClimbingTests(unittest.TestCase):
    def test_hanging_source_has_high_hands_bent_knees_and_no_wall_crossing(self):
        model, untouched, scene, profile, seed, inputs = make_natural_fixture()
        data = mujoco.MjData(model)
        data.qpos[:] = seed
        mujoco.mj_kinematics(model, data)
        self.assertGreater(visible_wall_clearance(model, data, scene), .001)
        self.assertTrue(inspect_pose_geometry(model, seed, contact_pairs(model, scene.start_configuration)).feasible)
        self.assertGreater(data.site("left_hand_site").xpos[2], data.body("head").xpos[2] + .05)
        self.assertGreater(seed[int(model.joint("left_knee").qposadr[0])], .6)
        self.assertEqual((model.nq, model.nv, model.nu), (32, 31, 25))
        self.assertEqual((untouched.time, np.max(np.abs(untouched.ctrl))), (0., 0.))
        self.assertEqual(len(inputs["route"]), 4)

    def test_morphology_does_not_relocate_the_fixed_world(self):
        base = ClimberProfile("baseline")
        longer = replace(base, name="longer", upper_arm_length=base.upper_arm_length * 1.05,
            forearm_length=base.forearm_length * 1.05, thigh_length=base.thigh_length * 1.05, shin_length=base.shin_length * 1.05)
        first, second = make_natural_fixture(base), make_natural_fixture(longer)
        self.assertEqual(first[2], second[2])
        self.assertNotEqual(first[5]["model_xml_sha256"], second[5]["model_xml_sha256"])
        self.assertEqual(first[5]["route"], second[5]["route"])

    def test_visual_wall_guard_does_not_ignore_disabled_limb_colliders(self):
        model, _, scene, _, seed, _ = make_natural_fixture()
        data = mujoco.MjData(model)
        data.qpos[:] = seed
        data.qpos[1] += 1.
        mujoco.mj_kinematics(model, data)
        self.assertLess(visible_wall_clearance(model, data, scene), 0.)

    def test_weight_shift_leads_leg_extension_with_exact_endpoints(self):
        model, _, scene, profile, seed, _ = make_natural_fixture()
        reference, _ = initialize_static_reference(model, mujoco.MjData(model), scene, profile, seed, scene.start_configuration)
        root, _ = reference_frames(model, reference.qpos)
        waist = {name: reference.target_pose[name] for name in ("waist_yaw", "waist_pitch", "waist_roll")}
        target = Frame(tuple(np.asarray(root.position) + (.01, 0., .01)), root.rotation)
        motion = WholeBodyMotion(target, waist, 2., "timed", "climber")
        _, path, _ = prepare_whole_body(model, scene, profile, reference, motion)
        midpoint = path[len(path) // 2][:3] - root.position
        self.assertGreater(midpoint[0], midpoint[2])
        np.testing.assert_allclose(path[0][:3], root.position, atol=1e-12)
        np.testing.assert_allclose(path[-1][:3], target.position, atol=1e-12)

    def test_invalid_policy_and_fixture_fail_without_motion(self):
        for kwargs in ({"preparation_s": 0.}, {"preparation_s": True}, {"yaw_rad": float("nan")}, {"stance_shift_fraction": .9}):
            with self.assertRaises(ValueError):
                NaturalMotionSpec(**kwargs)
        with self.assertRaises(ValueError):
            make_natural_fixture(timestep=.01)
        with self.assertRaises(ValueError):
            WholeBodyMotion(Frame((0., 0., 1.), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))), {}, coordination="unknown")

    def test_native_load_clock_roundoff_requires_full_integer_intervals(self):
        import copy
        import json
        from pathlib import Path
        from scripts.functional_climbing_support import _foot_lifecycle
        path = Path(__file__).resolve().parents[1] / "outputs/natural-climbing-v1/baseline-historical-2ms-v1/result.json"
        if not path.exists():
            self.skipTest("Fresh native baseline is not installed")
        result = json.loads(path.read_text())
        foot = next(m for m in result["moves"] if m["moving_limb"] == "LEFT_FOOT")
        self.assertTrue(_foot_lifecycle(foot, foot["moving_limb"], foot["source"], foot["target"]))
        shortened = copy.deepcopy(foot)
        for event in shortened["events"]:
            if event.get("event") == "LOAD_COMPLETE":
                event["step"] -= 1
        self.assertFalse(_foot_lifecycle(shortened, shortened["moving_limb"], shortened["source"], shortened["target"]))

    def test_source_plan_includes_flat_landing_and_preserves_live_state(self):
        from boulder_v1.natural_climbing import plan_natural_transfer
        from boulder_v1.transfers import TransferRequest
        from boulder_v1.static_state import _integration_state
        from boulder_v1.climbing_skills import _model_hash
        model, data, scene, profile, seed, _ = make_natural_fixture()
        reference, manager = initialize_static_reference(model, data, scene, profile, seed, scene.start_configuration)
        before, model_before = _integration_state(model, data).tobytes(), _model_hash(model)
        contacts = dict(reference.contact_intent)
        request = TransferRequest(Limb.LEFT_FOOT, contacts[Limb.LEFT_FOOT], "foot_target", contacts)
        motion, evidence = plan_natural_transfer(model, data, scene, profile, reference, manager, request)
        self.assertIsNotNone(motion, evidence)
        self.assertTrue(evidence["candidates"][-1]["landing_geometry_checked"])
        self.assertLessEqual(evidence["candidates"][-1]["estimated_motor_utilization"], .98 + 1e-8)
        self.assertGreater(motion.root_target.position[2], reference.qpos[2])
        self.assertEqual(_integration_state(model, data).tobytes(), before)
        self.assertEqual(_model_hash(model), model_before)
