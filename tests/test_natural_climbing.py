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

    def test_held_hand_cone_is_nominal_and_moving_hand_stays_strict(self):
        import math
        from boulder_v1.whole_body_reference import solve_whole_body_reference
        from boulder_v1.contact_geometry import canonical_geometry
        model, data, scene, profile, seed, _ = make_natural_fixture()
        reference, _ = initialize_static_reference(model, data, scene, profile, seed, scene.start_configuration)
        root, frames = reference_frames(model, reference.qpos)
        waist = {n: reference.target_pose[n] for n in ("waist_yaw", "waist_pitch", "waist_roll")}
        tilted = np.asarray(reference.qpos).copy()
        tilted[model.joint("left_wrist").qposadr[0]] += .08
        cone = math.radians(15.)
        result = solve_whole_body_reference(model, scene, profile, tilted, reference.contact_intent,
            root_target=root, waist_target=waist, support_frames=frames, hand_normal_cone_rad=cone)
        self.assertTrue(result.converged, result.reason)
        for residual in result.residuals:
            self.assertLessEqual(residual.orientation_error, cone + 1e-6 if residual.limb.is_hand else 1e-6)
            self.assertLessEqual(residual.position_error, 1e-6)
        moving = Limb.LEFT_HAND
        strict = solve_whole_body_reference(model, scene, profile, result.qpos, reference.contact_intent,
            root_target=root, waist_target=waist, support_frames=frames, hand_normal_cone_rad=cone,
            hand_targets={moving: canonical_geometry(scene.region(reference.contact_intent[moving])).hand_frame})
        self.assertTrue(strict.converged, strict.reason)
        self.assertLessEqual(next(r for r in strict.residuals if r.limb == moving).orientation_error, 1e-6)
        for value in (True, float("nan"), -.1, math.radians(16.), "0.1"):
            with self.assertRaises(ValueError):
                WholeBodyMotion(root, waist, hand_normal_cone_rad=value)

    def test_hand_reach_after_recorded_foot_is_coordinated_and_nonphysical(self):
        import json
        from pathlib import Path
        from boulder_v1.natural_climbing import plan_natural_transfer
        from boulder_v1.transfers import TransferRequest
        from boulder_v1.static_state import _integration_state
        path = Path(__file__).resolve().parents[1] / "outputs/natural-climbing-v1/natural-high-reach-2ms-v1/result.json"
        if not path.exists():
            self.skipTest("Native first-foot regression fixture is not installed")
        recorded = json.loads(path.read_text())["moves"][0]["final_reference"]
        model, data, scene, profile, _, _ = make_natural_fixture()
        contacts = {Limb(l): h for l, h in recorded["contact_intent"].items()}
        reference, manager = initialize_static_reference(model, data, replace(scene, start_configuration=contacts),
            profile, recorded["qpos"], contacts)
        before = _integration_state(model, data).tobytes()
        request = TransferRequest(Limb.RIGHT_HAND, contacts[Limb.RIGHT_HAND], "reach_target", contacts)
        motion, evidence = plan_natural_transfer(model, data, scene, profile, reference, manager, request)
        self.assertIsNotNone(motion, evidence)
        self.assertIsNotNone(motion.reach_root_target)
        self.assertGreater(motion.reach_root_target.position[2], motion.root_target.position[2])
        self.assertIsNotNone(evidence["candidates"][-1]["coordinated_reach"])
        self.assertEqual(_integration_state(model, data).tobytes(), before)

    def test_coordinated_palm_path_has_exact_facing_endpoints(self):
        from boulder_v1.whole_body_motion import coordinated_hand_frame
        rotation = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        start, goal = Frame((0., 0., 0.), rotation), Frame((.04, 0., .10), rotation)
        for time, frame in ((0., start), (5., goal), (6., goal)):
            actual = coordinated_hand_frame(start, goal, time, 5., .02)
            np.testing.assert_allclose(actual.position, frame.position, atol=1e-12)
            np.testing.assert_allclose(actual.rotation, frame.rotation, atol=1e-12)
        middle = coordinated_hand_frame(start, goal, 2.5, 5., .02)
        np.testing.assert_allclose(middle.position, (.02, 0., .07), atol=1e-12)
        self.assertGreater(np.linalg.norm(np.asarray(middle.rotation) - rotation), .1)

    def test_reach_waist_cannot_be_orphaned_or_silently_empty(self):
        root = Frame((0., 0., 1.), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
        waist = dict(waist_yaw=0., waist_pitch=0., waist_roll=0.)
        for kwargs in (dict(reach_waist_target=waist),
                       dict(reach_root_target=root, reach_waist_target={}),
                       dict(reach_root_target=root, reach_waist_target={**waist, "waist_pitch": True})):
            with self.assertRaises(ValueError):
                WholeBodyMotion(root, waist, reference_mode="timed", **kwargs)

    def test_timed_body_and_compensated_arm_keep_real_rate_history(self):
        from boulder_v1.single_hand import _shape_reference
        from boulder_v1.foot_planning import foot_reference_goal
        model, _, _, _, seed, _ = make_natural_fixture()
        joints = model.actuator_trnid[:, 0]
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        arm = [model.joint("right_" + n).id for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")]
        arm_q, elbow = model.jnt_qposadr[arm], model.joint("right_elbow")
        body_q = np.array([q for q in qi if q not in arm_q])
        previous, rates = seed.copy(), np.zeros(model.nv)
        rates[elbow.dofadr[0]] = -.063
        for _ in range(20):
            desired = previous.copy()
            desired[model.joint("waist_yaw").qposadr[0]] += 1e-6
            desired[elbow.qposadr[0]] += .2
            shaped, _ = _shape_reference(model, desired, previous, rates, .002)
            desired[arm_q] = shaped[arm_q]
            goal, _, _ = foot_reference_goal(model, desired, previous, rates, .002)
            issued, issued_rates = _shape_reference(model, goal, previous, rates, .002)
            np.testing.assert_allclose(issued[body_q], desired[body_q], atol=1e-10)
            self.assertLessEqual(np.max(np.abs(issued_rates[vi] - rates[vi])), .004 + 1e-10)
            self.assertLessEqual(np.max(np.abs(issued_rates[vi])), .5 + 1e-10)
            previous, rates = issued, issued_rates

    def test_post_capture_keeps_tilted_support_instead_of_reimposing_a_weld(self):
        import json
        import math
        from pathlib import Path
        from boulder_v1.whole_body_reference import solve_whole_body_reference
        from boulder_v1.contact_geometry import canonical_geometry
        path = Path(__file__).resolve().parents[1] / "outputs/natural-climbing-v1/natural-high-reach-2ms-v3/result.json"
        if not path.exists():
            self.skipTest("Native captured-hand regression fixture is not installed")
        move = json.loads(path.read_text())["moves"][1]
        model, _, scene, profile, _, _ = make_natural_fixture()
        incoming = move["incoming_reference"]["qpos"]
        contacts = {Limb(l): h for l, h in move["final_contacts"].items()}
        _, frames = reference_frames(model, incoming)
        seed = np.asarray(move["terminal_observation"]["q_ref"])
        raw = move["terminal_observation"]["qpos"]
        wrist = model.joint("left_wrist")
        solution = solve_whole_body_reference(model, scene, profile, seed, contacts,
            root_target=reference_frames(model, raw)[0],
            waist_target={n: float(seed[model.joint(n).qposadr[0]]) for n in ("waist_yaw", "waist_pitch", "waist_roll")},
            support_frames=frames, hand_targets={Limb.RIGHT_HAND: canonical_geometry(scene.region("reach_target")).hand_frame},
            hand_normal_cone_rad=math.radians(15.),
            hand_wrist_targets={Limb.LEFT_HAND: float(np.clip(incoming[wrist.qposadr[0]], wrist.range[0] + .05, wrist.range[1] - .05))})
        self.assertTrue(solution.converged, solution.reason)
        reference, _ = initialize_static_reference(model, mujoco.MjData(model), replace(scene, start_configuration=contacts),
            profile, solution.qpos, contacts)
        self.assertEqual(dict(reference.contact_intent), contacts)
        self.assertGreater(reference.qpos[wrist.qposadr[0]], wrist.range[0] + .04)

    def test_last_hand_after_three_real_transfers_has_a_coordinated_plan(self):
        import json
        from pathlib import Path
        from boulder_v1.natural_climbing import plan_natural_transfer
        from boulder_v1.transfers import TransferRequest
        path = Path(__file__).resolve().parents[1] / "outputs/natural-climbing-v1/natural-high-reach-2ms-v4/result.json"
        if not path.exists():
            self.skipTest("Native three-transfer regression fixture is not installed")
        recorded = json.loads(path.read_text())["moves"][2]["final_reference"]
        model, data, scene, profile, _, _ = make_natural_fixture()
        contacts = {Limb(l): h for l, h in recorded["contact_intent"].items()}
        reference, manager = initialize_static_reference(model, data, replace(scene, start_configuration=contacts),
            profile, recorded["qpos"], contacts)
        request = TransferRequest(Limb.LEFT_HAND, contacts[Limb.LEFT_HAND], "left_reach_target", contacts)
        motion, evidence = plan_natural_transfer(model, data, scene, profile, reference, manager, request)
        self.assertIsNotNone(motion, evidence)
        self.assertGreater(motion.reach_root_target.position[2], 1.18)

    def test_palm_separation_cannot_be_inferred_from_detach_or_credited_early(self):
        import copy
        from scripts.validate_natural_climbing import valid_hand_peel
        move = dict(moving_limb="LEFT_HAND", source="left_hand", dt_s=.002, events=[
            dict(event="RELEASED", step=10, time_s=1.),
            dict(event="SOURCE_SEPARATED", limb="LEFT_HAND", source="left_hand", step=12, time_s=1.004,
                applied_contact_count=0, endpoint_gap_m=.001),
            dict(phase="THREE_POINT", step=12, time_s=1.004)])
        self.assertTrue(valid_hand_peel(move))
        for key, value in (("applied_contact_count", 1), ("applied_contact_count", False),
                           ("endpoint_gap_m", 0.), ("endpoint_gap_m", float("nan")), ("source", "wrong")):
            bad = copy.deepcopy(move)
            bad["events"][1][key] = value
            self.assertFalse(valid_hand_peel(bad))
        bad = copy.deepcopy(move)
        bad["events"][2]["step"] = 11
        self.assertFalse(valid_hand_peel(bad))
        self.assertFalse(valid_hand_peel({**move, "events": [move["events"][0], move["events"][2]]}))
