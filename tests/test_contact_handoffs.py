"""NONPHYSICAL FK and mocked dispatch. Synthetic clocks are NOT native evidence.

Hand/foot/static native owners are never invoked. Phase-owner ordering is also
checked structurally; these tests do not certify execution, capture or readiness.
"""
import ast
import copy
from contextlib import ExitStack
from dataclasses import replace
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries:
    raise RuntimeError("Install reliability guards, IO fence and child guards before test/app imports")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import climbing_skills as skills, contact_motion as motion, single_hand as hand, transfers
from boulder_v1.contact_geometry import ContactMode, Frame, canonical_geometry
from boulder_v1.contact_reference import ContactContinuationSpec
from boulder_v1.foot_planning import FootPathSpec
from boulder_v1.foot_transfer import FootRequest
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.reference_candidates import CandidateSelection
from boulder_v1.reference_control import ProjectionWorkspace
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.static_state import StaticReference, _integration_state
from boulder_v1.whole_body_motion import WholeBodyMotion, plan_timed_preparation


def clear_geometry():
    report = SimpleNamespace(feasible=True, to_dict=lambda: {"feasible": True},
                             to_summary=lambda: {"feasible": True})
    return SimpleNamespace(feasible=True, nominal_result=report, to_dict=report.to_dict,
                           to_summary=report.to_summary), report


class ContactHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_synthetic_scene()
        cls.profile = ClimberProfile("static_contact_handoffs")
        cls.model = mujoco.MjModel.from_xml_string(build_mjcf(cls.scene, cls.profile))
        cls.seed = cls.model.qpos0.copy()
        for side in ("left", "right"):
            for name, angle in (("hip_pitch", .15), ("knee", .3), ("ankle_pitch", .15),
                                ("shoulder_pitch", .3), ("elbow", 1.4), ("wrist", -.3)):
                cls.seed[int(cls.model.joint(f"{side}_{name}").qposadr[0])] = angle
        joints = cls.model.actuator_trnid[:, 0]
        cls.qi, cls.vi = cls.model.jnt_qposadr[joints], cls.model.jnt_dofadr[joints]

    def setUp(self):
        self.assertFalse(GUARDS.violations)
        self.data = mujoco.MjData(self.model)
        self.data.eq_active[:] = False
        self.data.qpos[:] = self.seed
        self.contacts = dict(self.scene.start_configuration)
        self.path = FootPathSpec(tracking_mode="contact")
        self.continuation = ContactContinuationSpec(alignment_s=.2, capture_s=.2)
        self.reference = self.ref(self.seed, self.contacts)
        self.state = motion.initialize_contact_reference(self.model, self.seed, self.seed,
            np.zeros(self.model.nv), self.contacts, time_s=0.)
        self.manager = SimpleNamespace(model=self.model, data=self.data, scene=self.scene, profile=self.profile,
            initialized=True, mode=ContactMode.PHYSICAL, _attachments={}, capture_events=[], releases=[],
            last_capture_failure={}, fatigue_enabled=True, _fatigue_step_count=0, _fatigue_last_time=0.,
            require_session=Mock(), fatigue_snapshot=Mock(return_value={}), enable_fatigue=Mock(),
            contact_configuration=lambda: dict(self.contacts),
            completed_native_step=Mock(side_effect=AssertionError("Mock dispatch cannot count native intervals")))
        self.calls = []

    def ref(self, pose, contacts):
        targets = {self.model.joint(int(j)).name: float(pose[q])
                   for j, q in zip(self.model.actuator_trnid[:, 0], self.qi)}
        return StaticReference(tuple(pose), targets, contacts, ())

    def target(self, limb, hold):
        geometry = canonical_geometry(self.scene.region(hold))
        return geometry.hand_frame if limb.is_hand else geometry.foot_frame

    def summary(self, *args):
        return SimpleNamespace(contact_configuration=dict(self.contacts), time=float(self.data.time), finite=True,
            qpos=tuple(self.data.qpos), qvel=tuple(self.data.qvel), ctrl=tuple(self.data.ctrl),
            eq_active=tuple(self.data.eq_active), qacc_warmstart=tuple(self.data.qacc_warmstart),
            hand_states={}, foot_states={})

    def endpoint(self):
        return {"state": self.summary(), "integration_state": tuple(_integration_state(self.model, self.data)),
                "contacts": dict(self.contacts), "contacts_valid": True, "pelvis_world_m": (0., 0., 1.),
                "climber_com_world_m": (0., 0., 1.), "contact_snapshot": None}

    def fake_owner(self, model, data, scene, profile, reference, manager, request, **kwargs):
        """TEST_ONLY result protocol; no physics, attachment, solve or admission."""
        incoming = kwargs.get("reference_state")
        initial = self.summary()
        self.calls.append((reference, request, dict(kwargs)))
        data.time += .6
        self.contacts[request.limb] = request.target
        final_ref = self.ref(reference.qpos, self.contacts)
        final_state = None
        if incoming is not None:
            completed = replace(incoming, time_s=float(data.time), accepted_index=incoming.accepted_index + 300,
                                qdd_ref=(0.,) * model.nv)
            final_state = motion.finish_contact_move(model, completed, final_ref, request.limb,
                                                     self.target(request.limb, request.target), self.contacts)
        result = {"success": True, "status": "SUCCESS", "reason": "TEST_ONLY mocked owner",
            "initial_state": initial, "final_state": self.summary(), "steps": 300, "duration_s": .6,
            "initial_contacts": dict(initial.contact_configuration), "new_contacts": dict(self.contacts),
            "final_contacts": dict(self.contacts), "final_reference": final_ref, "events": [], "phases": [],
            "released": True, "capture": None, "terminal_observation": {}, "support_admission": None,
            "readiness": {"ready": True, "duration": .5, "time": float(data.time)}}
        if final_state is not None:
            result["final_reference_state"] = final_state
        return result

    def test_stopped_hand_foot_boundaries_preserve_all_other_anchors_and_history(self):
        for order in ((Limb.RIGHT_HAND, Limb.LEFT_FOOT), (Limb.LEFT_FOOT, Limb.RIGHT_HAND)):
            state, contacts = self.state, dict(self.contacts)
            reference = self.reference
            for index, moving in enumerate(order):
                old = state
                contacts[moving] = "H5" if moving.is_hand else "H6"
                target = self.target(moving, contacts[moving])
                completed = replace(state, time_s=index + 1., accepted_index=state.accepted_index + 7,
                                    continuation_plan=object(), continuation_index=3, source_departure=object())
                reference = self.ref(state.q_ref, contacts)
                finished = motion.finish_contact_move(self.model, completed, reference, moving, target, contacts)
                self.assertTrue(finished.locked)
                self.assertIsNone(finished.continuation_plan)
                self.assertIsNone(finished.source_departure)
                for limb in Limb:
                    self.assertEqual(finished.anchors[limb], target if limb == moving else old.anchors[limb])
                measured = self.seed.copy()
                measured[0] += .00001
                rebound = self.ref(np.r_[measured[:7], np.asarray(reference.qpos)[7:]], contacts)
                state = motion.begin_contact_move(self.model, finished, measured, rebound, contacts, time_s=index + 1.)
                self.assertFalse(state.locked)
                self.assertEqual(state.anchors, finished.anchors)
                self.assertEqual(state.qd_ref, finished.qd_ref)
                self.assertEqual(state.qdd_ref, finished.qdd_ref)
                self.assertEqual(state.accepted_index, finished.accepted_index)
                np.testing.assert_array_equal(np.asarray(state.q_ref)[self.qi], np.asarray(old.q_ref)[self.qi])
                self.assertIs(copy.deepcopy(state), state)

    def test_handoff_rejects_rate_clock_motor_and_contact_identity_resets(self):
        rate = np.zeros(self.model.nv)
        rate[self.vi[0]] = .001
        changed = self.seed.copy()
        changed[self.qi[0]] += 1e-6
        invalid = ((replace(self.state, qd_ref=tuple(rate)), self.reference, self.contacts, 0.),
                   (self.state, self.ref(changed, self.contacts), self.contacts, 0.),
                   (self.state, self.reference, {**self.contacts, Limb.LEFT_HAND: "H5"}, 0.),
                   (self.state, self.reference, self.contacts, .002))
        for state, reference, contacts, time in invalid:
            with self.assertRaises(ValueError):
                motion.begin_contact_move(self.model, state, self.seed, reference, contacts, time_s=time)

    def test_planning_helpers_pass_exact_nonzero_history_and_all_four_anchors(self):
        rates, acceleration = np.zeros(self.model.nv), np.zeros(self.model.nv)
        rates[self.vi[0]], acceleration[self.vi[0]] = .001, .1
        state = replace(self.state, qd_ref=tuple(rates), qdd_ref=tuple(acceleration))
        for capture in (False, True):
            with patch("boulder_v1.contact_reference.plan_contact_alignment", return_value=object()) as align, \
                    patch("boulder_v1.contact_reference.plan_contact_capture", return_value=object()) as stop:
                result = hand._plan_contact_hand(self.model, self.seed, state, Limb.RIGHT_HAND,
                    state.anchors[Limb.RIGHT_HAND], self.contacts, dt=.002, path=self.path,
                    spec=self.continuation, capture=capture)
            called = stop if capture else align
            self.assertIs(result, called.return_value)
            self.assertIs(called.call_args.args[2], state.q_ref)
            self.assertIs(called.call_args.args[3], state.qd_ref)
            self.assertIs(called.call_args.kwargs["contact_anchors"], state.anchors)
            self.assertEqual(called.call_args.kwargs["foot_anchors"], state.foot_anchors)
            self.assertIs(called.call_args.kwargs["incoming_qdd_ref"], state.qdd_ref)
            self.assertNotIn("workspace", called.call_args.kwargs)
        self.assertEqual(state.anchors, self.state.anchors)

    def test_timed_preparation_history_join_keeps_nonzero_phase_entry_rate(self):
        rate = np.zeros(self.model.nv)
        rate[self.vi[0]] = .001
        geometric_first, goal = self.seed.copy(), self.seed.copy()
        geometric_first[self.qi[0]] += .003
        goal[self.qi[0]] += .0001
        plan = plan_timed_preparation(self.model, (geometric_first, goal), .2, .002,
                                     self.state.q_ref, rate, history_join=True)
        self.assertTrue(plan.feasible, (plan.reason, plan.failure))
        np.testing.assert_array_equal(plan.qpos[0], self.state.q_ref)
        np.testing.assert_array_equal(plan.qd_ref[0], rate)
        self.assertFalse(np.array_equal(plan.qpos[0], geometric_first))
        self.assertEqual(plan.qpos[-1], plan.qpos[-2])
        self.assertFalse(any(plan.qd_ref[-1]))

    def test_prospective_waist_not_measured_ancestors_drives_hand_task_fk(self):
        nominal = self.seed.copy()
        nominal[int(self.model.joint("waist_yaw").qposadr[0])] += 1e-6
        target = motion.reference_frames(self.model, nominal)[Limb.RIGHT_HAND]
        measured = self.seed.copy()
        measured[int(self.model.joint("waist_yaw").qposadr[0])] += .1
        interval, pose = clear_geometry()
        with patch("boulder_v1.geometry_preflight.assess_interval_clearance", return_value=interval), \
                patch("boulder_v1.geometry_preflight.inspect_pose_geometry", return_value=pose):
            proposed = motion.sample_contact_reference(self.model, measured, self.state, Limb.RIGHT_HAND,
                target, nominal, dt=.002, spec=self.path, phase="REACH", time_s=0., allowed_pairs=(),
                workspace=ProjectionWorkspace(self.model))
        self.assertTrue(proposed.feasible, proposed.reason)
        frames = motion.reference_frames(self.model, proposed.q_ref)
        self.assertEqual(proposed.shaped_frame, frames[Limb.RIGHT_HAND])
        np.testing.assert_allclose(proposed.shaped_frame.position, target.position, atol=1e-10, rtol=0)
        np.testing.assert_allclose(proposed.shaped_frame.normal, target.normal, atol=1e-10, rtol=0)
        for limb in Limb:
            if limb != Limb.RIGHT_HAND:
                np.testing.assert_allclose(frames[limb].position, self.state.anchors[limb].position, atol=1e-10, rtol=0)
        waist = int(self.model.joint("waist_yaw").qposadr[0])
        self.assertLess(abs(proposed.q_ref[waist]), 1e-5)
        self.assertNotEqual(proposed.q_ref[waist], measured[waist])
        self.assertEqual(proposed.governor_state.anchors, self.state.anchors)
        self.assertEqual(self.state.time_s, 0.)  # A sampler proposal did not adopt history.

    def test_locked_reference_cannot_resume_compensation_under_changing_raw_root(self):
        locked = replace(self.state, locked=True)
        guide = self.seed.copy()
        guide[self.qi] += 1e-4
        interval, pose = clear_geometry()
        with patch("boulder_v1.geometry_preflight.assess_interval_clearance", return_value=interval), \
                patch("boulder_v1.geometry_preflight.inspect_pose_geometry", return_value=pose):
            accepted = motion.sample_contact_reference(self.model, self.seed, locked, Limb.RIGHT_HAND,
                locked.anchors[Limb.RIGHT_HAND], guide, dt=.002, spec=self.path, phase="SETTLE", time_s=0.,
                allowed_pairs=(), workspace=ProjectionWorkspace(self.model))
            self.assertTrue(accepted.feasible, accepted.reason)
            self.assertEqual(accepted.q_ref, locked.q_ref)
            self.assertFalse(any(accepted.qd_ref))
            changed = self.seed.copy()
            changed[0] += .0004
            failed = motion.sample_contact_reference(self.model, changed, accepted.governor_state, Limb.RIGHT_HAND,
                locked.anchors[Limb.RIGHT_HAND], guide, dt=.002, spec=self.path, phase="SETTLE", time_s=.002,
                allowed_pairs=(), workspace=ProjectionWorkspace(self.model))
        self.assertFalse(failed.feasible)
        self.assertEqual((failed.q_ref, failed.qd_ref), ((), ()))
        self.assertIs(failed.governor_state, accepted.governor_state)

    def test_transfer_dispatch_and_legacy_kwargs_remain_separate(self):
        for contact in (False, True):
            for limb, target in ((Limb.RIGHT_HAND, "H5"), (Limb.LEFT_FOOT, "H6")):
                self.contacts = dict(self.scene.start_configuration)
                self.data.time = 0.
                foot = FootRequest(limb, self.contacts[limb], target, path=self.path if contact else None) if limb.is_foot else None
                request = transfers.TransferRequest(limb, self.contacts[limb], target, self.contacts, foot_request=foot)
                options = dict(reference_state=self.state, contact_path=self.path,
                               reference_continuation=self.continuation) if contact else {}
                with patch.object(transfers, "get_state_summary", side_effect=self.summary), \
                        patch.object(hand, "execute_single_hand", side_effect=self.fake_owner), \
                        patch.object(transfers.foot_transfer, "execute_foot_transfer", side_effect=self.fake_owner):
                    result = transfers.execute_transfer(self.model, self.data, self.scene, self.profile,
                        self.reference, self.manager, request, **options)
                self.assertTrue(result["success"], result["reason"])
                kwargs = self.calls[-1][2]
                if contact:
                    self.assertIs(kwargs["reference_state"], self.state)
                    self.assertEqual(result["final_reference_state"].contact_ids, self.contacts)
                    self.assertEqual("contact_path" in kwargs, limb.is_hand)
                    self.assertEqual("reference_continuation" in kwargs, limb.is_hand)
                else:
                    self.assertNotIn("reference_state", kwargs)
                    self.assertNotIn("contact_path", kwargs)
                    self.assertNotIn("reference_continuation", kwargs)
                    self.assertNotIn("final_reference_state", result)

    def test_transfer_rejects_missing_or_changed_successful_contact_history(self):
        for corruption in ("missing", "rate", "anchor", "index"):
            self.contacts = dict(self.scene.start_configuration)
            self.data.time = 0.
            request = transfers.TransferRequest(Limb.RIGHT_HAND, self.contacts[Limb.RIGHT_HAND], "H5", self.contacts)

            def owner(*args, **kwargs):
                result = self.fake_owner(*args, **kwargs)
                state = result["final_reference_state"]
                if corruption == "missing":
                    del result["final_reference_state"]
                elif corruption == "rate":
                    rate = np.zeros(self.model.nv)
                    rate[self.vi[0]] = 1e-8
                    result["final_reference_state"] = replace(state, qd_ref=tuple(rate))
                elif corruption == "anchor":
                    frame = state.anchors[Limb.LEFT_HAND]
                    changed = replace(frame, position=tuple(np.asarray(frame.position) + (.001, 0., 0.)))
                    result["final_reference_state"] = replace(state, anchors={**state.anchors, Limb.LEFT_HAND: changed})
                else:
                    result["final_reference_state"] = replace(state, accepted_index=state.accepted_index - 1)
                return result

            with patch.object(transfers, "get_state_summary", side_effect=self.summary), \
                    patch.object(hand, "execute_single_hand", side_effect=owner):
                failed = transfers.execute_transfer(self.model, self.data, self.scene, self.profile,
                    self.reference, self.manager, request, reference_state=self.state, contact_path=self.path)
            self.assertFalse(failed["success"], corruption)
            self.assertEqual(failed["status"], "CONTROL_FAILURE")
            self.assertIsNone(failed["final_reference"])
            self.assertFalse(failed["readiness"]["ready"])
            self.assertEqual(failed["terminal_observation"]["status"], "CONTROL_FAILURE")

    def test_malformed_legacy_foot_request_still_rejects_without_dispatch(self):
        request = transfers.TransferRequest(Limb.LEFT_FOOT, self.contacts[Limb.LEFT_FOOT], "H6",
                                            self.contacts, foot_request=object())
        with patch.object(transfers, "get_state_summary", side_effect=self.summary), \
                patch.object(transfers.foot_transfer, "execute_foot_transfer", side_effect=AssertionError("Dispatched invalid request")):
            result = transfers.execute_transfer(self.model, self.data, self.scene, self.profile,
                                                self.reference, self.manager, request)
        self.assertEqual(result["status"], "INVALID_REQUEST")
        self.assertEqual(result["steps"], 0)
        self.assertNotIn("final_reference_state", result)

    def session(self):
        session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
        session._bind(self.model, self.data, self.scene, self.profile, self.seed, {}, foot_reference_mode="bounded",
                      execution_mode="audited", keep_samples=False, foot_path=self.path,
                      reference_continuation=self.continuation)
        session.reference, session.manager, session.initialized = self.reference, self.manager, True
        session.reference_state = self.state
        session.measure = self.endpoint
        return session

    def test_session_hand_to_foot_and_foot_to_hand_carry_exact_owner_output(self):
        for order in ((Limb.RIGHT_HAND, Limb.LEFT_FOOT), (Limb.LEFT_FOOT, Limb.RIGHT_HAND)):
            self.contacts = dict(self.scene.start_configuration)
            self.data.time = 0.
            session = self.session()
            guide = WholeBodyMotion(Frame(tuple(self.seed[:3]), tuple(map(tuple, np.eye(3)))),
                                    {"waist_yaw": 0., "waist_pitch": 0., "waist_roll": 0.})
            assessment = SimpleNamespace(feasible=True, diagnostics={"candidate_admission": {"feasible": True}})
            selection = CandidateSelection(True, 0, "nominal", guide, (("nominal", assessment),), "FEASIBLE", "TEST_ONLY")

            def transfer(*args, **kwargs):
                initial_integration = tuple(_integration_state(self.model, self.data))
                result = self.fake_owner(*args, **kwargs)
                result.update(initial_integration_state=initial_integration,
                              final_integration_state=tuple(_integration_state(self.model, self.data)))
                return result

            with ExitStack() as stack:
                stack.enter_context(patch.object(skills, "get_state_summary", side_effect=self.summary))
                stack.enter_context(patch.object(skills, "execute_transfer", side_effect=transfer))
                stack.enter_context(patch.object(skills, "choose_hand_reference", return_value=selection))
                stack.enter_context(patch("boulder_v1.foot_reference_candidates.choose_foot_reference", return_value=selection))
                stack.enter_context(patch.object(session, "_preflight_selected_geometry", return_value={"feasible": True}))
                for moving in order:
                    before = session.reference_state
                    reference = session.reference
                    result = session.move(moving, "H5" if moving.is_hand else "H6")
                    self.assertTrue(result["success"], result["reason"])
                    supplied = self.calls[-1][2]["reference_state"]
                    self.assertIs(self.calls[-1][0], reference)
                    self.assertEqual(supplied.q_ref, before.q_ref)
                    self.assertEqual(supplied.qd_ref, before.qd_ref)
                    self.assertEqual(supplied.anchors, before.anchors)
                    self.assertEqual(supplied.accepted_index, before.accepted_index)
                    self.assertIs(session.reference_state, result["final_reference_state"])
                    self.assertTrue(session.reference_state.locked)
                    self.assertEqual(self.calls[-1][1].whole_body.reference_mode, "timed")
        self.manager.completed_native_step.assert_not_called()

    def test_stationary_contact_hand_uses_full_primitive_without_a_body_guide(self):
        session = self.session()

        def transfer(*args, **kwargs):
            initial = tuple(_integration_state(self.model, self.data))
            result = self.fake_owner(*args, **kwargs)
            result.update(initial_integration_state=initial,
                final_integration_state=tuple(_integration_state(self.model, self.data)))
            return result

        with patch.object(skills, "get_state_summary", side_effect=self.summary), \
                patch.object(skills, "execute_transfer", side_effect=transfer), \
                patch.object(skills, "choose_hand_reference", side_effect=AssertionError("Unexpected body guide")), \
                patch.object(skills, "inspect_pose_geometry", return_value=clear_geometry()[1]):
            result = session.move(Limb.RIGHT_HAND, "H5", preparation_mode="none")
        self.assertTrue(result["success"], result["reason"])
        self.assertIsNone(self.calls[-1][1].whole_body)
        self.assertEqual(self.calls[-1][2]["contact_path"], self.path)
        self.assertEqual(result["planning_config"]["preparation_mode"], "none")
        self.manager.completed_native_step.assert_not_called()

    def test_session_failed_owner_retains_nonzero_last_completed_history(self):
        session = self.session()
        rate = np.zeros(self.model.nv)
        rate[self.vi[0]] = .001
        completed = replace(self.state, qd_ref=tuple(rate), time_s=.002, accepted_index=1)

        def rejected(*args, **kwargs):
            initial = self.summary()
            integration = tuple(_integration_state(self.model, self.data))
            self.data.time = .002
            return {"success": False, "status": "REFERENCE_TRACKING_INFEASIBLE", "reason": "TEST_ONLY rejection",
                "initial_state": initial, "final_state": self.summary(), "initial_integration_state": integration,
                "final_integration_state": tuple(_integration_state(self.model, self.data)), "steps": 1,
                "duration_s": .002, "final_contacts": dict(self.contacts), "final_reference": None,
                "final_reference_state": completed, "readiness": {"ready": False, "duration": 0.}}

        foot = FootRequest(Limb.LEFT_FOOT, self.contacts[Limb.LEFT_FOOT], "H6", path=self.path)
        with patch.object(skills, "get_state_summary", side_effect=self.summary), \
                patch.object(skills, "execute_transfer", side_effect=rejected), \
                patch.object(skills, "inspect_pose_geometry", return_value=clear_geometry()[1]):
            result = session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="none")
        self.assertFalse(result["success"])
        self.assertIs(session.reference_state, completed)
        self.assertEqual(session.reference_state.qd_ref, tuple(rate))
        self.assertTrue(session._stopped)

    def test_query_mutation_guard_includes_reference_state(self):
        session = self.session()
        with patch.object(skills, "get_state_summary", side_effect=self.summary):
            before = session._query_state()
            session.reference_state = replace(self.state, accepted_index=1)
            self.assertNotEqual(session._query_state(), before)

    def test_contact_candidate_timing_uses_accepted_history_not_zero_defaults(self):
        session = self.session()
        rates = np.zeros(self.model.nv)
        rates[self.vi[0]] = .001
        session.reference_state = replace(self.state, qd_ref=tuple(rates))
        request = transfers.TransferRequest(Limb.LEFT_FOOT, self.contacts[Limb.LEFT_FOOT], "H6", self.contacts)
        assessment = SimpleNamespace(motion=SimpleNamespace(prepare_s=.2), preparation_qpos=(tuple(self.seed),))
        rejected = SimpleNamespace(feasible=False, classification="TEST_ONLY", reason="Stop before other static queries",
                                   failure={}, metadata={})
        with patch.object(skills, "plan_timed_preparation", return_value=rejected) as planner:
            result = session._admit_functional_candidate(request, self.path, assessment)
        self.assertFalse(result["feasible"])
        self.assertIs(planner.call_args.kwargs["initial_qref"], session.reference_state.q_ref)
        self.assertIs(planner.call_args.kwargs["initial_qdref"], session.reference_state.qd_ref)
        self.assertIs(planner.call_args.kwargs["history_join"], True)

    def test_source_initialization_once_and_explicit_sequence_can_reuse_state(self):
        session = self.session()
        session.initialized = False
        session.reference_state = None
        with patch.object(session, "preflight_source", return_value=clear_geometry()[1]), \
                patch.object(skills, "initialize_static_reference", return_value=(self.reference, self.manager)), \
                patch.object(skills, "execute_static_hold", return_value={"success": True}), \
                patch.object(motion, "initialize_contact_reference", wraps=motion.initialize_contact_reference) as initialize:
            session.initialize()
            self.assertEqual(initialize.call_count, 1)
            with self.assertRaises(RuntimeError):
                session.initialize()
            self.assertEqual(initialize.call_count, 1)
        carried = replace(session.reference_state, locked=True, accepted_index=17)
        with patch.object(skills.NativeClimbingSession, "execute", autospec=True,
                          side_effect=lambda owner, *a, **kw: owner.reference_state) as execute, \
                patch.object(motion, "initialize_contact_reference", side_effect=AssertionError("Recaptured anchors")):
            result = skills.execute_skill_sequence(self.model, self.data, self.scene, self.profile, self.reference,
                self.manager, object(), foot_path=self.path, reference_continuation=self.continuation,
                reference_state=carried, execution_mode="audited")
        self.assertIs(result, carried)
        execute.assert_called_once()

    def test_sequence_facade_carries_state_without_reinitializing_between_moves(self):
        first = transfers.TransferRequest(Limb.RIGHT_HAND, self.contacts[Limb.RIGHT_HAND], "H5", self.contacts)
        after = {**self.contacts, Limb.RIGHT_HAND: "H5"}
        second = transfers.TransferRequest(Limb.LEFT_FOOT, after[Limb.LEFT_FOOT], "H6", after)
        with patch.object(transfers, "get_state_summary", side_effect=self.summary), \
                patch.object(transfers, "execute_transfer", side_effect=self.fake_owner), \
                patch.object(motion, "initialize_contact_reference", side_effect=AssertionError("Recaptured anchors")):
            result = transfers.execute_transfer_sequence(self.model, self.data, self.scene, self.profile,
                (first, second), self.reference, self.manager, reference_state=self.state,
                contact_path=self.path, reference_continuation=self.continuation)
        self.assertTrue(result["success"], result["reason"])
        supplied = self.calls[-1][2]["reference_state"]
        previous = result["moves"][0]["final_reference_state"]
        self.assertEqual(supplied.anchors, previous.anchors)
        self.assertEqual(supplied.qd_ref, previous.qd_ref)
        self.assertEqual(supplied.accepted_index, previous.accepted_index)
        self.assertIs(result["final_reference_state"], result["moves"][-1]["final_reference_state"])

    def test_contact_sequence_rejects_mixed_modes_before_any_move(self):
        first = transfers.TransferRequest(Limb.RIGHT_HAND, self.contacts[Limb.RIGHT_HAND], "H5", self.contacts)
        after = {**self.contacts, Limb.RIGHT_HAND: "H5"}
        old_foot = FootRequest(Limb.LEFT_FOOT, after[Limb.LEFT_FOOT], "H6")
        second = transfers.TransferRequest(old_foot.limb, old_foot.source, old_foot.target, after, foot_request=old_foot)
        with patch.object(transfers, "get_state_summary", side_effect=self.summary), \
                patch.object(transfers, "execute_transfer", side_effect=AssertionError("Mixed sequence dispatched")):
            result = transfers.execute_transfer_sequence(self.model, self.data, self.scene, self.profile,
                (first, second), self.reference, self.manager, reference_state=self.state, contact_path=self.path)
        self.assertFalse(result["success"])
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["failed_index"], 1)
        self.assertIs(result["final_reference_state"], self.state)

    def test_hand_owner_structural_completion_lock_and_legacy_separation(self):
        # Inspect production code without invoking its native owner or replacing
        # guarded stepping with a fake function that could hide an unsafe call.
        tree = ast.parse(inspect.getsource(inspect.unwrap(hand.execute_single_hand)))
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step")
        completed = next(n for n in ast.walk(step) if isinstance(n, ast.Call)
                         and ast.unparse(n.func) == "manager.completed_native_step")
        adoptions = [n for n in ast.walk(step) if isinstance(n, ast.Assign)
                     and any(ast.unparse(t) == "contact_state" for t in n.targets)]
        self.assertEqual(len(adoptions), 1)
        self.assertGreater(adoptions[0].lineno, completed.lineno)
        self.assertIn("proposal.governor_state", ast.unparse(adoptions[0]))
        run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run")
        capture = next(n for n in ast.walk(run) if isinstance(n, ast.If) and ast.unparse(n.test) == "contact_tracking"
                       and any(isinstance(c, ast.Call) and ast.unparse(c.func) == "finish_contact_move" for c in ast.walk(n)))
        self.assertNotIn("solve_contact_pose", ast.unparse(capture))
        self.assertIn("locked=True", ast.unparse(capture))
        self.assertIn("tracker = ReadinessTracker", ast.unparse(capture))
        self.assertIn("pose[:7] = data.qpos[:7]", ast.unparse(capture))
        self.assertIn("initialize_static_reference", ast.unparse(capture))
