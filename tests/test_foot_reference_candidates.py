"""Fast scratch-only contract tests; no stateful C/D trials or native integration."""
from contextlib import ExitStack, contextmanager
from dataclasses import FrozenInstanceError, replace
import math
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1 import ascending_sequence, foot_reference_candidates as candidates
from boulder_v1 import static_state, whole_body_motion
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.contact_ik import HandReferenceResult
from boulder_v1.foot_transfer import FootRequest
from boulder_v1.grasp import GraspManager
from boulder_v1.rl_fixture import make_rl_fixture
from boulder_v1.schema import Limb
from boulder_v1.static_state import _integration_state, initialize_static_reference
from boulder_v1.transfers import TransferRequest
from boulder_v1.whole_body_motion import reference_frames
from boulder_v1.whole_body_reference import solve_whole_body_reference


class FootReferenceCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Original compiled WorldModel/Stage6 fixture; no altered dynamics or reset
        # of a pre-existing episode. Admission owns only freshly allocated data.
        cls.model, _, cls.scene, cls.profile, cls.seed, _ = make_rl_fixture()
        root, frames = reference_frames(cls.model, cls.seed)
        cls.solution = solve_whole_body_reference(
            cls.model, cls.scene, cls.profile, cls.seed, cls.scene.start_configuration,
            root_target=root, support_frames=frames,
            waist_target={n: float(cls.seed[int(cls.model.joint(n).qposadr[0])])
                          for n in ("waist_yaw", "waist_pitch", "waist_roll")})
        if not cls.solution.converged:
            raise AssertionError(cls.solution.reason)

    def setUp(self):
        self.live = mujoco.MjData(self.model)
        self.reference, self.manager = initialize_static_reference(
            self.model, self.live, self.scene, self.profile, self.seed, self.scene.start_configuration)
        self.args = (self.model, self.live, self.scene, self.profile, self.reference, self.manager)
        self.request = TransferRequest(Limb.LEFT_FOOT, "left_foot", "foot_target", self.reference.contact_intent,
                                       foot_request=FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target"))

    @contextmanager
    def no_live_operations(self):
        forward, reset, admit, attach = (mujoco.mj_forward, mujoco.mj_resetData,
                                        initialize_static_reference, GraspManager.attach)

        def scratch_forward(model, data):
            self.assertIsNot(data, self.live)
            return forward(model, data)

        def scratch_reset(model, data):
            self.assertIsNot(data, self.live)
            return reset(model, data)

        def scratch_admit(model, data, *args, **kwargs):
            self.assertIsNot(data, self.live)
            return admit(model, data, *args, **kwargs)

        def scratch_attach(manager, *args, **kwargs):
            self.assertIsNot(manager.data, self.live)
            return attach(manager, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch("mujoco.mj_step", side_effect=AssertionError("native integration forbidden")))
            # Recording these calls retains every large scratch MjData argument.
            stack.enter_context(patch("mujoco.mj_forward", new=scratch_forward))
            stack.enter_context(patch("mujoco.mj_resetData", new=scratch_reset))
            stack.enter_context(patch.object(static_state, "initialize_static_reference", new=scratch_admit))
            stack.enter_context(patch.object(GraspManager, "attach", new=scratch_attach))
            stack.enter_context(patch("boulder_v1.runtime.compute_pose_control",
                                      side_effect=AssertionError("selection commanded control")))
            yield

    @contextmanager
    def synthetic_backend(self, *, reject_above=None, fail_all=False, fail_endpoint=False,
                          support_error=None, admission_error_index=None):
        """Known doubles exercise the REAL prepare loop and selector plumbing.

        Fake poses/results are test-only, not physical evidence. The separate
        real-source test below runs every maintained solve/admission unmocked.
        """
        records = {"solves": [], "admissions": [], "endpoints": [], "supports": [], "primitive_admissions": []}
        base_height = reference_frames(self.model, self.live.qpos)[0].position[2]

        def solve(model, scene, profile, seed, intent, **kwargs):
            self.assertIs(model, self.model)
            self.assertIs(scene, self.scene)
            self.assertIs(profile, self.profile)
            self.assertEqual(dict(intent), dict(self.reference.contact_intent))
            self.assertEqual(set(kwargs["support_frames"]), set(Limb))
            root = kwargs["root_target"]
            pose = np.array(seed)
            pose[:7] = (*root.position, *root.quaternion)
            records["solves"].append((root, tuple(pose)))
            failed = fail_all or (reject_above is not None and root.position[2] - base_height > reject_above)
            residuals = self.solution.residuals
            if failed:
                jid = model.joint("left_knee").id
                pose[int(model.jnt_qposadr[jid])] = model.jnt_range[jid, 1] - 5e-6
                residuals = tuple(replace(r, position_error=.003 if r.limb == Limb.LEFT_FOOT else .001)
                                  for r in residuals)
            return replace(self.solution, qpos=tuple(pose), root_target=root, converged=not failed,
                           residuals=residuals, reason="synthetic bounded knee failure" if failed else "synthetic IK")

        def admit(model, data, scene, profile, pose, intent, **kwargs):
            self.assertIsNot(data, self.live)
            records["admissions"].append((tuple(pose), dict(intent), kwargs))
            if admission_error_index is not None and len(records["admissions"]) == admission_error_index + 2:
                raise ValueError("synthetic remaining capacity failure")
            return self.reference, None

        def primitive_admit(model, data, scene, profile, pose, intent, **kwargs):
            self.assertIsNot(data, self.live)
            records["primitive_admissions"].append((tuple(pose), kwargs))
            return self.reference, None

        def endpoint(model, seed, limb, target):
            self.assertIs(model, self.model)
            self.assertEqual(limb, self.request.limb)
            self.assertEqual(target, canonical_geometry(self.scene.region(self.request.target)).foot_frame)
            self.assertEqual(tuple(seed), records["solves"][-1][1])
            records["endpoints"].append((tuple(seed), limb, target))
            pose = np.array(seed)
            jid = model.joint("left_knee").id
            pose[int(model.jnt_qposadr[jid])] += .001
            if fail_endpoint:
                pose[int(model.jnt_qposadr[jid])] = model.jnt_range[jid, 1]
            return HandReferenceResult(tuple(pose), not fail_endpoint, 1, .004 if fail_endpoint else 0.,
                                       .002 if fail_endpoint else 0., 1., "synthetic leg-only endpoint")

        def support(model, scene, profile, pose, contacts, **kwargs):
            self.assertIs(model, self.model)
            self.assertIs(scene, self.scene)
            self.assertIs(profile, self.profile)
            records["supports"].append((tuple(pose), dict(contacts), kwargs))
            if support_error:
                raise ValueError(support_error)
            return {"torques_Nm": {n: 0. for n in self.reference.target_pose}, "root_balance_residual": 0.,
                    "forces_world_N": [[0., 0., 10.]] * len(contacts), "points_world_m": [[0., 0., 0.]] * len(contacts)}

        with ExitStack() as stack:
            stack.enter_context(patch.object(whole_body_motion, "solve_whole_body_reference", side_effect=solve))
            stack.enter_context(patch.object(static_state, "initialize_static_reference", side_effect=primitive_admit))
            stack.enter_context(patch.object(candidates, "initialize_static_reference", side_effect=admit))
            stack.enter_context(patch.object(candidates, "solve_foot_reference", side_effect=endpoint))
            stack.enter_context(patch.object(candidates, "estimate_support_torques", side_effect=support))
            yield records

    def choose(self, **kwargs):
        before = candidates._session_stamp(*self.args)
        with self.no_live_operations():
            result = candidates.choose_foot_reference(*self.args, self.request, **kwargs)
        self.assertEqual(candidates._session_stamp(*self.args), before)
        return result

    def test_stock_first_exact_and_immediate_with_81_real_prepare_loop_calls(self):
        stock = ascending_sequence.foot_motion(*self.args[:4], self.request, 4.)
        before = _integration_state(self.model, self.live)
        # Outer guard first, doubles second: the real preparation loop is retained.
        with self.no_live_operations(), self.synthetic_backend() as calls:
            result = candidates.choose_foot_reference(*self.args, self.request, prepare_s=6.)
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(result.selected_name, "stock")
        self.assertEqual(len(result.assessments), 1)
        assessment = result.assessments[0][1]
        self.assertEqual(assessment.motion, stock)
        self.assertEqual(result.motion, replace(stock, prepare_s=6.))
        self.assertEqual((len(calls["solves"]), len(calls["primitive_admissions"]), len(calls["admissions"])),
                         (81, 81, 82))
        self.assertEqual(len(calls["endpoints"]), 1)
        self.assertEqual(len(calls["supports"]), 165)
        self.assertEqual(len(assessment.preparation_qpos), 81)
        self.assertIs(assessment.source_reference, self.reference)
        self.assertEqual(assessment.diagnostics["path_admitted_count"], 81)
        self.assertEqual(assessment.diagnostics["backend"], "mujoco_scratch")
        self.assertFalse(assessment.diagnostics["native_execution"])
        self.assertGreaterEqual(assessment.diagnostics["wall_s"], 0.)
        self.assertEqual(len(assessment.diagnostics["prepared_support_frames"]), 3)
        np.testing.assert_array_equal(_integration_state(self.model, self.live), before)
        with self.assertRaises(FrozenInstanceError):
            result.selected_name = "small_down"
        with self.assertRaises(TypeError):
            assessment.diagnostics["native_execution"] = True
        with self.assertRaises(TypeError):
            assessment.diagnostics["candidate_support"][0]["contacts"][Limb.RIGHT_FOOT] = "fake"
        with self.assertRaises(TypeError):
            result.motion.waist_target["waist_pitch"] = 0.

    def test_stock_failure_shrinks_guide_without_recipe_ids(self):
        with self.no_live_operations(), self.synthetic_backend(reject_above=.02):
            result = candidates.choose_foot_reference(*self.args, self.request)
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(result.selected_name, "stock_lateral_half_rise")
        stock, half = [a for _, a in result.assessments]
        root = reference_frames(self.model, self.live.qpos)[0]
        self.assertAlmostEqual(stock.motion.root_target.position[2] - root.position[2], .02952)
        self.assertAlmostEqual(half.motion.root_target.position[2] - root.position[2], .01476)
        self.assertEqual(stock.classification, "ROM_LIMITED_SEARCH")
        diag = stock.diagnostics
        self.assertIn("left_knee", diag["active_rom_limits"])
        self.assertEqual(diag["failed_stage"], "prepare")
        self.assertGreater(diag["failed_sample_index"], 0)
        self.assertEqual(len(diag["failed_limb_residuals"]), 4)
        self.assertEqual(diag["failed_result"]["reason"], "synthetic bounded knee failure")
        self.assertAlmostEqual(diag["rom_margins_rad"]["left_knee"], 5e-6)
        self.assertAlmostEqual(diag["failed_root_height_m"], diag["failed_requested_root_height_m"])
        self.assertIn("not native support proof", half.diagnostics["candidate_support"][1]["point_source"])

    def test_all_six_bounded_names_and_offsets_keep_orientation_waist_and_4s(self):
        with self.no_live_operations(), self.synthetic_backend(fail_all=True) as calls:
            result = candidates.choose_foot_reference(*self.args, self.request)
        self.assertFalse(result.feasible)
        self.assertIsNone(result.motion)
        self.assertIsNone(result.selected_name)
        self.assertEqual(result.classification, "LOCAL_FOOT_REFERENCE_SET_EXHAUSTED")
        self.assertIn("not a global", result.reason)
        self.assertEqual(tuple(n for n, _ in result.assessments), candidates.FOOT_REFERENCE_CANDIDATES)
        self.assertEqual(len(calls["solves"]), 6)
        self.assertFalse(calls["endpoints"])
        root = reference_frames(self.model, self.live.qpos)[0]
        motions = [a.motion for _, a in result.assessments]
        delta = np.asarray(motions[0].root_target.position) - root.position
        rise = np.array((0., 0., .02952))
        lateral = delta - rise
        offsets = (delta, lateral + .5 * rise, lateral, .5 * lateral, np.zeros(3),
                   np.array((0., 0., -.01 * self.profile.leg_reach)))
        for (_, assessment), motion, offset in zip(result.assessments, motions, offsets):
            np.testing.assert_allclose(np.asarray(motion.root_target.position) - root.position, offset, atol=1e-15)
            self.assertEqual(motion.root_target.rotation, root.rotation)
            self.assertEqual(motion.waist_target, motions[0].waist_target)
            self.assertEqual(motion.prepare_s, 4.)
            self.assertFalse(assessment.diagnostics["native_execution"])

    def test_live_root_plus_79mm_is_not_normalized_or_matched_by_profile_name(self):
        root, frames = reference_frames(self.model, self.live.qpos)
        raised = replace(root, position=(*root.position[:2], root.position[2] + .079))
        rejected = candidates.FootCandidateAssessment(False, "LOCAL_SEARCH_UNRESOLVED", "synthetic",
                                                       None, False, None, None, (), None, {})
        # Synthetic geometry only; do NOT move the authoritative native root.
        with patch.object(ascending_sequence, "reference_frames", return_value=(raised, frames)), \
                patch.object(candidates, "reference_frames", return_value=(raised, frames)), \
                patch.object(candidates, "_assess_foot_candidate", return_value=rejected) as assess:
            result = self.choose()
        for call in assess.call_args_list:
            self.assertIs(call.args[4], self.reference)
        motions = [call.args[-1] for call in assess.call_args_list]
        self.assertAlmostEqual(motions[0].root_target.position[2], raised.position[2] + .02952)
        self.assertAlmostEqual(motions[1].root_target.position[2], raised.position[2] + .01476)
        self.assertAlmostEqual(motions[4].root_target.position[2], raised.position[2])
        self.assertEqual(len(result.assessments), 6)

    def test_remaining_capacities_reach_every_source_path_and_support_admission(self):
        self.manager.enable_fatigue()
        self.manager._fatigue = {l: replace(s, stamina=.73) for l, s in self.manager._fatigue.items()}
        before = candidates._session_stamp(*self.args)
        expected = self.manager._capacity_kwargs(self.reference.contact_intent)
        with self.no_live_operations(), self.synthetic_backend() as calls:
            result = candidates.choose_foot_reference(*self.args, self.request)
        self.assertTrue(result.feasible, result.reason)
        for _, _, options in calls["admissions"]:
            self.assertEqual(options, expected)
        for _, _, options in calls["supports"]:
            self.assertEqual(options["grip_capacities"], expected["grip_capacities"])
        self.assertTrue(all(not options for _, options in calls["primitive_admissions"]))
        self.assertEqual(candidates._session_stamp(*self.args), before)
        native = result.assessments[0][1].diagnostics["native_contacts"]
        points = calls["supports"][0][2]["foot_points"]
        self.assertEqual(set(points), {Limb.RIGHT_FOOT})
        own = [c["point"] for c in native["feet"][Limb.RIGHT_FOOT]["contacts"]
               if c["admissible"] and c["surface_geom"] == "geom_right_foot"]
        np.testing.assert_array_equal(points[Limb.RIGHT_FOOT], np.mean(own, axis=0))
        self.assertTrue(all(options["foot_points"] is None for _, _, options in calls["supports"][1:]))

    def test_endpoint_failure_is_leg_only_local_and_retains_numeric_diagnostics(self):
        with self.no_live_operations(), self.synthetic_backend(fail_endpoint=True) as calls:
            result = candidates.choose_foot_reference(*self.args, self.request)
        self.assertEqual(len(calls["endpoints"]), 6)
        self.assertFalse(calls["supports"])
        for _, assessment in result.assessments:
            self.assertFalse(assessment.geometric_feasible)
            self.assertFalse(assessment.endpoint.converged)
            self.assertEqual(assessment.classification, "ROM_LIMITED_SEARCH")
            self.assertEqual(assessment.diagnostics["failed_stage"], "endpoint")
            self.assertEqual(assessment.diagnostics["failed_limb_residuals"][Limb.LEFT_FOOT]["position_error_m"], .004)

    def test_all_path_capacity_failure_retains_converged_ik_and_sample(self):
        with self.no_live_operations(), self.synthetic_backend(admission_error_index=17):
            result = candidates.choose_foot_reference(*self.args, self.request)
        first = result.assessments[0][1]
        self.assertFalse(first.feasible)
        self.assertEqual(first.diagnostics["path_admitted_count"], 17)
        self.assertEqual(first.diagnostics["failed_sample_index"], 17)
        self.assertEqual(first.diagnostics["failed_stage"], "path_admission")
        self.assertTrue(first.diagnostics["failed_result"]["converged"])
        self.assertEqual(len(first.preparation_qpos), 81)

    def test_support_rejections_and_motor_bounds_are_not_dynamics_certificates(self):
        for message in ("remaining-hand capacity", "unilateral compression/friction", "original motor capability"):
            with self.subTest(message=message), self.no_live_operations(), \
                    self.synthetic_backend(support_error=message):
                result = candidates.choose_foot_reference(*self.args, self.request)
            self.assertEqual(len(result.assessments), 6)
            self.assertTrue(all(a.classification == "SUPPORT_INFEASIBLE" for _, a in result.assessments))
            self.assertTrue(all(a.geometric_feasible and not a.support_feasible for _, a in result.assessments))
            self.assertIsNone(result.motion)

    def test_invalid_timing_rejected_before_assessment(self):
        for duration in (False, True, math.nan, math.inf, -math.inf, 0., -1., .003, "4", None):
            with self.subTest(duration=duration), patch.object(candidates, "_assess_foot_candidate") as assess:
                with self.assertRaises(ValueError):
                    self.choose(prepare_s=duration)
                assess.assert_not_called()

    def test_invalid_source_request_and_exact_ownership_are_not_repaired(self):
        cases = (
            (self.args, replace(self.request, source_contacts={l.value: h for l, h in self.request.source_contacts.items()}),
             "INVALID_REQUEST"),
            (self.args, replace(self.request, whole_body=ascending_sequence.foot_motion(
                *self.args[:4], self.request, 4.)), "INVALID_REQUEST"),
            (self.args, replace(self.request, limb=Limb.RIGHT_HAND, source="right_hand", target="reach_target",
                                foot_request=None), "UNSUPPORTED_PRIMITIVE"),
            ((*self.args[:4], None, self.manager), self.request, "SOURCE_INFEASIBLE"),
            ((self.model, mujoco.MjData(self.model), *self.args[2:]), self.request, "SOURCE_INFEASIBLE"),
            ((self.model, self.live, replace(self.scene), *self.args[3:]), self.request, "SOURCE_INFEASIBLE"),
            ((self.model, self.live, self.scene, replace(self.profile), *self.args[4:]), self.request, "SOURCE_INFEASIBLE"),
            ((*self.args[:4], replace(self.reference, target_pose={}), self.manager), self.request, "SOURCE_INFEASIBLE"),
        )
        before = candidates._session_stamp(*self.args)
        with self.no_live_operations(), patch.object(candidates, "prepare_whole_body",
                                                     side_effect=AssertionError("invalid source prepared")):
            for args, request, classification in cases:
                with self.subTest(classification=classification):
                    result = candidates.choose_foot_reference(*args, request)
                    self.assertEqual(len(result.assessments), 1)
                    self.assertEqual(result.assessments[0][1].classification, classification)
                    self.assertIsNone(result.motion)
        self.assertEqual(candidates._session_stamp(*self.args), before)

    def test_unexpected_callback_errors_propagate_without_session_mutation(self):
        for error in (TypeError("bad callback"), RuntimeError("callback failure")):
            with patch.object(candidates, "prepare_whole_body", side_effect=error):
                with self.assertRaises(type(error)) as caught:
                    self.choose()
                self.assertIs(caught.exception, error)

    def test_atomic_guard_detects_control_warmstart_and_lifecycle_mutation(self):
        def mutate(*args):
            self.live.ctrl[0] += .01
            raise ValueError("synthetic callback failure")

        with patch.object(candidates, "prepare_whole_body", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "changed the authoritative"):
                candidates.choose_foot_reference(*self.args, self.request)

    def test_real_four_contact_source_no_steps_or_live_forward(self):
        with self.no_live_operations():
            result = self.choose()
        self.assertGreaterEqual(len(result.assessments), 1)
        self.assertLessEqual(len(result.assessments), 6)
        self.assertEqual(result.assessments[0][0], "stock")
        for name, assessment in result.assessments:
            diag = assessment.diagnostics
            self.assertTrue(diag["source_admitted"], assessment.reason)
            self.assertFalse(diag["native_execution"])
            self.assertEqual(diag["backend"], "mujoco_scratch")
            self.assertEqual(len(diag["actual_qpos"]), self.model.nq)
            self.assertEqual(len(diag["native_contacts"]["configuration"]), 4)
            self.assertTrue(diag["preparation_results"])
            if assessment.feasible:
                self.assertEqual(len(assessment.preparation_qpos), 81)
                self.assertEqual(diag["path_admitted_count"], 81)
                self.assertTrue(assessment.endpoint.converged)
                self.assertEqual(len(diag["prepared_support_frames"]), 3)
            else:
                self.assertIn(assessment.classification,
                              ("ROM_LIMITED_SEARCH", "LOCAL_SEARCH_UNRESOLVED", "SUPPORT_INFEASIBLE"))
            print(f"real source foot candidate {name}: {assessment.classification} "
                  f"wall_s={diag['wall_s']:.4f} prep_IK={len(diag['preparation_results'])} "
                  f"path_admitted={diag['path_admitted_count']} native_execution=False", flush=True)
        if not result.feasible:
            self.assertEqual(result.classification, "LOCAL_FOOT_REFERENCE_SET_EXHAUSTED")
        self.assertFalse(any("foot" in self.model.equality(i).name for i in range(self.model.neq)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
