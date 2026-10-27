"""Guarded reference continuity and TEST_ONLY owner dispatch, never physical evidence."""
from collections import Counter
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards() before application/test imports")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import foot_planning as planning, foot_transfer as ft
from boulder_v1.contact_reference import (ContactContinuationSpec, foot_reference_frames,
                                        plan_contact_alignment, plan_contact_capture)
from boulder_v1.geometry_preflight import (ClearanceEnvelopeResult, IntervalClearanceResult, assess_interval_clearance,
                                         contact_pairs, inspect_pose_geometry)
from boulder_v1.schema import Limb
from tests import test_functional_foot_control as functional
from tests.test_coordinated_foot_reference import archived_source_boundary


class ContinuationSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, _, cls.seed = ft.make_foot_transfer_fixture()
        cls.dt = float(cls.model.opt.timestep)
        joints = cls.model.actuator_trnid[:, 0]
        cls.qi, cls.vi = cls.model.jnt_qposadr[joints], cls.model.jnt_dofadr[joints]
        cls.pairs = contact_pairs(cls.model, cls.scene.start_configuration)
        cls.path = planning.FootPathSpec(tracking_mode="coordinated")
        cls.spec = ContactContinuationSpec(alignment_s=.4, capture_s=.4)

    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def sample(self, state, *, nominal=None, plan=None, index=None, phase=None, target=None, **kwargs):
        if nominal is None:
            nominal = plan.qpos[index] if plan is not None else state.q_ref
        return planning.sample_coordinated_foot_reference(self.model, self.seed, state.q_ref, state.qd_ref,
            Limb.LEFT_FOOT, target or state.foot_anchors[Limb.LEFT_FOOT], nominal,
            dt=self.dt, spec=self.path, state=state, allowed_pairs=self.pairs,
            continuation_plan=plan, continuation_index=index, continuation_phase=phase, **kwargs)

    def consume(self, state, plan, phase, target=None):
        self.assertTrue(plan.feasible, (plan.reason, plan.failure))
        for index in range(1, len(plan.qpos)):
            sample = self.sample(state, plan=plan, index=index, phase=phase, target=target)
            self.assertTrue(sample.feasible, (phase, index, sample.reason, sample.failure))
            np.testing.assert_allclose(sample.q_ref, plan.qpos[index], atol=1e-10, rtol=0)
            np.testing.assert_allclose(sample.qd_ref, plan.qd_ref[index], atol=1e-9, rtol=0)
            self.assertLessEqual(np.max(np.abs(np.asarray(sample.qd_ref)[self.vi])), .5 + 1e-10)
            self.assertLessEqual(np.max(np.abs((np.asarray(sample.qd_ref)[self.vi]
                - np.asarray(state.qd_ref)[self.vi]) / self.dt)), 2. + 1e-7)
            self.assertEqual(sample.governor_state.foot_anchors, state.foot_anchors)
            self.assertIs(sample.governor_state.continuation_plan, plan)
            self.assertEqual(sample.governor_state.continuation_index, index)
            self.assertEqual(sample.metadata["reference_continuation"]["reference_index"], index)
            self.assertIn("fixed_contact_reference_residuals", sample.metadata)
            state = sample.governor_state
        return state

    def test_request_opt_in_is_frozen_and_defaults_to_legacy(self):
        request = ft.FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target")
        self.assertIsNone(request.reference_continuation)
        request = replace(request, path=self.path, reference_continuation=self.spec)
        with self.assertRaises(FrozenInstanceError):
            request.reference_continuation = None
        with self.assertRaises(FrozenInstanceError):
            request.reference_continuation.alignment_s = .1

    def test_compact_interval_reporting_preserves_references_and_full_failures(self):
        model, _, scene, _, seed = ft.make_foot_transfer_fixture(.001)
        state = planning.initialize_coordinated_foot_reference(model, seed, seed, np.zeros(model.nv))
        nominal = seed.copy()
        nominal[int(model.joint("left_knee").qposadr[0])] += 1e-6
        values = dict(dt=.001, spec=self.path, state=state,
                      allowed_pairs=contact_pairs(model, scene.start_configuration), interval_clearance=True,
                      foot_tasks=foot_reference_frames(model, nominal))
        args = model, seed, state.q_ref, state.qd_ref, Limb.LEFT_FOOT, state.foot_anchors[Limb.LEFT_FOOT], nominal
        reports = []
        def interval(*args, **kwargs):
            report = assess_interval_clearance(*args, **kwargs)
            reports.append(report)
            return report
        with patch("boulder_v1.geometry_preflight.assess_interval_clearance", new=interval), \
                patch("boulder_v1.geometry_preflight.inspect_pose_geometry", wraps=inspect_pose_geometry) as inspect:
            full = planning.sample_coordinated_foot_reference(*args, **values)
        self.assertTrue(full.feasible, full.reason)
        self.assertEqual(len(reports), 1)
        self.assertEqual(inspect.call_count, 1)  # Candidate only; actual comes from interval.nominal_result.
        np.testing.assert_array_equal(inspect.call_args.args[1], full.q_ref)
        self.assertFalse(np.array_equal(inspect.call_args.args[1], seed))
        self.assertEqual(full.metadata["actual_geometry"]["pair_counts"], reports[0].nominal_result.pair_counts)
        self.assertNotIn("geometry_details", full.metadata)
        with patch.object(IntervalClearanceResult, "to_dict", side_effect=AssertionError("serialized full accepted interval")):
            compact = planning.sample_coordinated_foot_reference(*args, **values, geometry_details=False)
        self.assertTrue(compact.feasible, compact.reason)
        self.assertFalse(compact.metadata["geometry_details"])
        self.assertNotIn("pair_inventory", compact.metadata["geometry"])
        self.assertNotIn("geom_bounds", compact.metadata["geometry"])
        self.assertEqual(compact.metadata["geometry"]["eligible_pairs"], len(full.metadata["geometry"]["pair_inventory"]))
        compact_bounds = dict(compact.metadata["geometry"]["bounds"])
        self.assertIs(compact_bounds.pop("retain_contributions"), False)
        self.assertEqual(compact_bounds, full.metadata["geometry"]["bounds"])
        self.assertFalse(compact.metadata["geometry"]["contributions_retained"])
        compact_assumptions = compact.metadata["geometry"]["assumptions"]
        self.assertEqual(compact_assumptions[:-1], full.metadata["geometry"]["assumptions"])
        self.assertIn("Diagnostic hinge contribution records omitted", compact_assumptions[-1])
        for name in ("minimum_interval_clearance_m", "worst_pair", "guarantee_scope"):
            self.assertEqual(compact.metadata["geometry"][name], full.metadata["geometry"][name])
        self.assertEqual(compact.q_ref, full.q_ref)
        self.assertEqual(compact.qd_ref, full.qd_ref)
        self.assertEqual(compact.governor_state, full.governor_state)
        model.opt.timestep = .002
        values["dt"] = .002
        with patch.object(IntervalClearanceResult, "to_summary", side_effect=AssertionError("summarized rejected interval")):
            failed = planning.sample_coordinated_foot_reference(*args, **values, geometry_details=False)
        self.assertFalse(failed.feasible)
        self.assertTrue(failed.metadata["geometry_details"])
        self.assertIn("pair_inventory", failed.metadata["geometry"])
        self.assertIn("geom_bounds", failed.metadata["geometry"])
        for invalid in (None, 0, 1, "summary"):
            rejected = planning.sample_coordinated_foot_reference(*args, **values, geometry_details=invalid)
            self.assertFalse(rejected.feasible)
            self.assertEqual(rejected.failure["stage"], "input")

    def test_real_alignment_stabilize_unload_nonzero_capture_and_settle_reference_joins(self):
        full_segment_report = ClearanceEnvelopeResult.to_dict
        summaries = 0
        segment_pairs = None
        def compact_segment_report(report):
            nonlocal summaries, segment_pairs
            if not report.feasible:
                return full_segment_report(report)
            if segment_pairs is None:
                segment_pairs = len(full_segment_report(report)["pair_inventory"])
            self.assertGreater(segment_pairs, 0)
            self.assertEqual(len(report.pair_inventory), segment_pairs)
            self.assertTrue(all(row.pair_counts["checked"] == segment_pairs for row in report.nominal_results))
            summaries += 1
            return {name: getattr(report, name) for name in (
                "feasible", "classification", "reason", "minimum_robust_clearance_m", "worst_pair",
                "bounds", "reference_interpolation", "assumptions", "continuous_certified")} | {
                    "eligible_pairs": len(report.pair_inventory),
                    "classification_counts": dict(Counter(row.classification for row in report.pair_inventory))}
        # Compact serialization only: every real segment/pair gate still runs.
        serialization = patch.object(ClearanceEnvelopeResult, "to_dict", new=compact_segment_report)
        serialization.start()
        self.addCleanup(serialization.stop)
        reference = self.seed.copy()
        for side in ("left", "right"):
            reference[int(self.model.joint(side + "_ankle_pitch").qposadr[0])] += .0038
        state = planning.initialize_coordinated_foot_reference(
            self.model, self.seed, reference, np.zeros(self.model.nv))
        original_anchors = state.foot_anchors
        legacy = self.sample(state)
        self.assertFalse(legacy.feasible)
        plan = plan_contact_alignment(self.model, self.seed, state.q_ref, state.qd_ref, dt=self.dt,
            spec=self.spec, path_spec=self.path, foot_anchors=state.foot_anchors, allowed_pairs=self.pairs)
        state = self.consume(state, plan, "SOURCE_ALIGNMENT")
        self.assertEqual(np.max(np.abs(state.qd_ref)), 0.)
        # Ordinary source stabilization and a stationary UNLOAD retain the same
        # exact history. This is reference-only, not readiness or load transfer.
        for _ in ("SOURCE_STABILIZE", "UNLOAD"):
            sample = self.sample(state)
            self.assertTrue(sample.feasible, sample.reason)
            state = sample.governor_state
        # A real common-clock flight bridge and reach query return to this same
        # canonical source frame. No source/target identity or native evidence is
        # inferred from this kinematic query.
        begin = foot_reference_frames(self.model, self.seed)[Limb.LEFT_FOOT]
        flight = planning.plan_foot_path(self.model, state.q_ref, Limb.LEFT_FOOT, begin, begin,
            replace(self.path, lift_s=.4, separation_s=.1, reach_s=.8, bridge_s=.4,
                    separation_m=.0002, clearance_m=0., outward_m=0., clearance_margin_m=0.),
            dt=self.dt, initial_velocity=state.qd_ref, measured_qpos=self.seed)
        self.assertTrue(flight.feasible, flight.reason)
        # Consume a nonzero incoming REACH reference from the real planner, then
        # capture it with the real two-leg quintic and the real sampler.
        poses = [*flight.bridge_qpos, *flight.lift_qpos, *flight.reach_qpos]
        capture_index = len(flight.bridge_qpos) + len(flight.lift_qpos) + len(flight.reach_qpos) // 4
        for pose in poses[:capture_index]:
            tasks = foot_reference_frames(self.model, pose)
            sample = self.sample(state, nominal=pose, target=tasks[Limb.LEFT_FOOT], foot_tasks=tasks)
            self.assertTrue(sample.feasible, (sample.reason, sample.failure))
            state = sample.governor_state
        self.assertGreater(np.max(np.abs(np.asarray(state.qd_ref)[self.vi])), 0.)
        incoming_qd = state.qd_ref
        capture = plan_contact_capture(self.model, self.seed, state.q_ref, state.qd_ref,
            Limb.LEFT_FOOT, begin, dt=self.dt, spec=self.spec, path_spec=self.path,
            foot_anchors=state.foot_anchors, allowed_pairs=self.pairs, incoming_qdd_ref=state.qdd_ref)
        self.assertEqual(capture.qd_ref[0], incoming_qd, capture.reason)
        state = self.consume(state, capture, "LOAD", begin)
        self.assertEqual(state.foot_anchors, original_anchors)
        self.assertEqual(np.max(np.abs(state.qd_ref)), 0.)
        final = np.asarray(state.q_ref)
        sample = self.sample(state, nominal=final, target=begin,
                             foot_tasks=foot_reference_frames(self.model, final), landing=True)
        self.assertTrue(sample.feasible, sample.reason)
        np.testing.assert_array_equal(sample.q_ref, final)
        self.assertEqual(np.max(np.abs(sample.qd_ref)), 0.)
        self.assertGreater(summaries, 0)
        self.assertFalse(sample.metadata["native_execution"] or GUARDS.violations)

    def test_real_adaptive_capture_stop_and_world_hold_keep_accepted_history(self):
        model, _, scene, _, seed = ft.make_foot_transfer_fixture(.001)
        state = planning.initialize_coordinated_foot_reference(model, seed, seed, np.zeros(model.nv))
        acceleration = np.zeros(model.nv)
        acceleration[int(model.joint("left_ankle_pitch").dofadr[0])] = .18
        state = replace(state, qdd_ref=tuple(acceleration))  # Analytical incoming reference acceleration, not physical qvel.
        pairs = contact_pairs(model, scene.start_configuration)
        target = state.foot_anchors[Limb.LEFT_FOOT]
        plan = plan_contact_capture(model, seed, state.q_ref, state.qd_ref, Limb.LEFT_FOOT, target,
            dt=.001, spec=ContactContinuationSpec(alignment_s=.1, capture_s=1.), path_spec=self.path,
            foot_anchors=state.foot_anchors, allowed_pairs=pairs, incoming_qdd_ref=state.qdd_ref)
        self.assertTrue(plan.feasible, (plan.reason, plan.failure))
        self.assertEqual(plan.duration_s, .5)
        self.assertFalse(plan.metadata["capture_horizon_selection"]["attempts"][0]["feasible"])
        self.assertEqual(plan.metadata["initial_qdd_ref"], state.qdd_ref)
        for index, pose in enumerate(plan.qpos[1:], 1):
            sample = planning.sample_coordinated_foot_reference(model, seed, state.q_ref, state.qd_ref,
                Limb.LEFT_FOOT, target, pose, dt=.001, spec=self.path, state=state, allowed_pairs=pairs,
                continuation_plan=plan, continuation_index=index, continuation_phase="LOAD", landing=True,
                interval_clearance=True, geometry_details=False, reference_time_s=(index - 1) * .001)
            self.assertTrue(sample.feasible, (index, sample.reason, sample.failure))
            self.assertEqual(sample.governor_state.accepted_index, state.accepted_index + 1)
            state = sample.governor_state
        self.assertFalse(any(state.qd_ref))
        hold = np.asarray(state.q_ref).copy()
        hold[:7] = state.generation_root_qpos
        tasks = foot_reference_frames(model, hold)
        for index in range(20):
            sample = planning.sample_coordinated_foot_reference(model, seed, state.q_ref, state.qd_ref,
                Limb.LEFT_FOOT, target, hold, dt=.001, spec=self.path, state=state, allowed_pairs=pairs,
                foot_tasks=tasks, landing=True, interval_clearance=True, geometry_details=False,
                reference_time_s=plan.duration_s + index * .001)
            self.assertTrue(sample.feasible, sample.reason)
            self.assertEqual(sample.q_ref, state.q_ref)
            self.assertEqual(sample.qd_ref, state.qd_ref)
            self.assertEqual(sample.governor_state.accepted_index, state.accepted_index + 1)
            self.assertEqual(sample.governor_state.foot_anchors, state.foot_anchors)
            state = sample.governor_state
        self.assertFalse(GUARDS.violations)

    def test_explicit_nominal_tasks_preserve_both_leg_knots_without_widening_anchors(self):
        state = planning.initialize_coordinated_foot_reference(
            self.model, self.seed, self.seed, np.zeros(self.model.nv))
        nominal = self.seed.copy()
        for side in ("left", "right"):
            nominal[int(self.model.joint(side + "_knee").qposadr[0])] += 1e-6
        tasks = foot_reference_frames(self.model, nominal)
        sample = self.sample(state, nominal=nominal, foot_tasks=tasks)
        self.assertTrue(sample.feasible, sample.reason)
        np.testing.assert_array_equal(sample.q_ref, nominal)
        for foot in state.foot_anchors:
            self.assertTrue(sample.metadata["ik"][foot.value]["nominal_fast_path"])
        wrong = dict(tasks)
        wrong[Limb.LEFT_FOOT] = state.foot_anchors[Limb.LEFT_FOOT]
        rejected = self.sample(state, nominal=nominal, foot_tasks=wrong)
        self.assertFalse(rejected.feasible)
        self.assertIn("nominal plan root", rejected.reason)

    def test_preparation_legs_are_preserved_or_diagnosed_not_erased_by_root_ik(self):
        state = planning.initialize_coordinated_foot_reference(
            self.model, self.seed, self.seed, np.zeros(self.model.nv))
        nominal = self.seed.copy()
        nominal[2] += .000005
        for side in ("left", "right"):
            nominal[int(self.model.joint(side + "_knee").qposadr[0])] += 1e-6
        sample = self.sample(state, nominal=nominal, foot_tasks=foot_reference_frames(self.model, nominal),
                             preserve_nominal_legs=True)
        self.assertTrue(sample.feasible, sample.reason)
        np.testing.assert_array_equal(np.asarray(sample.q_ref)[self.qi], nominal[self.qi])
        for foot in state.foot_anchors:
            self.assertTrue(sample.metadata["ik"][foot.value]["nominal_legs_preserved"])
        nominal[2] += .005
        rejected = self.sample(state, nominal=nominal, foot_tasks=foot_reference_frames(self.model, nominal),
                               preserve_nominal_legs=True)
        self.assertFalse(rejected.feasible)
        self.assertEqual(rejected.failure["stage"], "residual")
        self.assertIn("preparation is unsupported", rejected.reason)
        self.assertIs(rejected.governor_state, state)

    def test_plan_binding_rejects_phase_history_index_and_envelope_forgery(self):
        state = planning.initialize_coordinated_foot_reference(
            self.model, self.seed, self.seed, np.zeros(self.model.nv))
        plan = plan_contact_alignment(self.model, self.seed, state.q_ref, state.qd_ref, dt=self.dt,
            spec=ContactContinuationSpec(alignment_s=.008, capture_s=.008),
            path_spec=self.path, foot_anchors=state.foot_anchors, allowed_pairs=self.pairs)
        self.assertTrue(plan.feasible, plan.reason)
        envelopes = [dict(row) for row in plan.residual_envelopes]
        envelopes[1][Limb.LEFT_FOOT] = {**envelopes[1][Limb.LEFT_FOOT], "position_limit_m": 1.}
        forged = replace(plan, residual_envelopes=envelopes)
        for candidate, index, phase in ((plan, 1, "LIFT"), (plan, 2, "SOURCE_ALIGNMENT"),
                                         (forged, 1, "SOURCE_ALIGNMENT"),
                                         (replace(plan, metadata="unbound"), 1, "SOURCE_ALIGNMENT")):
            result = self.sample(state, plan=candidate, index=index, phase=phase)
            self.assertFalse(result.feasible)
            self.assertEqual(result.failure["stage"], "continuation_binding")
            self.assertIs(result.governor_state, state)
        changed_rate = np.zeros(self.model.nv)
        changed_rate[self.vi[0]] = .001
        changed = replace(state, qd_ref=tuple(changed_rate))
        result = self.sample(changed, plan=plan, index=1, phase="SOURCE_ALIGNMENT")
        self.assertFalse(result.feasible)
        self.assertIn("incoming reference history", result.reason)
        accepted = self.sample(state, plan=plan, index=1, phase="SOURCE_ALIGNMENT")
        self.assertTrue(accepted.feasible, accepted.reason)
        following = accepted.governor_state
        changed_parameters = planning.sample_coordinated_foot_reference(self.model, self.seed,
            following.q_ref, following.qd_ref, Limb.LEFT_FOOT, following.foot_anchors[Limb.LEFT_FOOT],
            plan.qpos[2], dt=self.dt, spec=replace(self.path, landing_position_limit_m=.0001),
            state=following, allowed_pairs=self.pairs, continuation_plan=plan, continuation_index=2,
            continuation_phase="SOURCE_ALIGNMENT")
        self.assertFalse(changed_parameters.feasible)
        self.assertEqual(changed_parameters.failure["stage"], "continuation_binding")

    def test_one_ms_right_capture_preserves_nonzero_history_and_virtual_root(self):
        model, _, scene, _, seed = ft.make_foot_transfer_fixture(.001)
        reference, velocity = seed.copy(), np.zeros(model.nv)
        reference[0] += .2
        for side in ("left", "right"):
            joint = model.joint(side + "_ankle_pitch")
            reference[int(joint.qposadr[0])] += .0001
            velocity[int(joint.dofadr[0])] = -.001
        state = planning.initialize_coordinated_foot_reference(model, seed, reference, velocity)
        pairs = contact_pairs(model, scene.start_configuration)
        target = state.foot_anchors[Limb.RIGHT_FOOT]
        plan = plan_contact_capture(model, seed, reference, velocity, Limb.RIGHT_FOOT, target,
            dt=.001, spec=ContactContinuationSpec(alignment_s=.1, capture_s=.1), path_spec=self.path,
            foot_anchors=state.foot_anchors, allowed_pairs=pairs)
        self.assertTrue(plan.feasible, (plan.reason, plan.failure))
        np.testing.assert_array_equal(plan.qd_ref[0], velocity)
        for index, pose in enumerate(plan.qpos[1:], 1):
            sample = planning.sample_coordinated_foot_reference(model, seed, state.q_ref, state.qd_ref,
                Limb.RIGHT_FOOT, target, pose, dt=.001, spec=self.path, state=state, allowed_pairs=pairs,
                continuation_plan=plan, continuation_index=index, continuation_phase="LOAD", interval_clearance=True,
                geometry_details=False)
            self.assertTrue(sample.feasible, (index, sample.reason, sample.failure))
            np.testing.assert_allclose(sample.q_ref, pose, rtol=0, atol=1e-10)
            np.testing.assert_array_equal(np.asarray(sample.q_ref)[:7], reference[:7])
            self.assertIn("EVERY instant", sample.metadata["geometry_condition"])
            state = sample.governor_state
        self.assertEqual(np.max(np.abs(state.qd_ref)), 0.)
        self.assertFalse(GUARDS.violations)

    def test_literal_source_boundary_respects_interval_verdict_without_native_replay(self):
        try:
            model, boundary, reference, velocity, pairs = archived_source_boundary("refinement-1")
        except FileNotFoundError:
            self.skipTest("Read-only historical source boundary not installed")
        measured = np.asarray(boundary["qpos"])
        for dt in (.001, .002):
            with self.subTest(dt=dt):
                # Compile-time clock choice for this isolated static query only.
                model.opt.timestep = dt
                state = planning.initialize_coordinated_foot_reference(model, measured, reference, velocity)
                plan = plan_contact_alignment(model, measured, reference, velocity, dt=dt,
                    spec=ContactContinuationSpec(alignment_s=.2, capture_s=.2), path_spec=self.path,
                    foot_anchors=state.foot_anchors, allowed_pairs=pairs)
                self.assertTrue(plan.feasible, (plan.reason, plan.failure))
                sample = planning.sample_coordinated_foot_reference(model, measured, reference, velocity,
                    Limb.LEFT_FOOT, state.foot_anchors[Limb.LEFT_FOOT], plan.qpos[1], dt=dt, spec=self.path,
                    state=state, allowed_pairs=pairs, continuation_plan=plan, continuation_index=1,
                    continuation_phase="SOURCE_ALIGNMENT", interval_clearance=True, geometry_details=False)
                interval = assess_interval_clearance(model, measured, dt, pairs)
                self.assertEqual(sample.feasible, interval.feasible, (sample.reason, sample.failure))
                if dt == .001:
                    self.assertTrue(sample.feasible, sample.reason)
                if not interval.feasible:
                    self.assertEqual(sample.failure["stage"], "geometry")
                    self.assertIs(sample.governor_state, state)
                    self.assertEqual(sample.q_ref, ())
                self.assertTrue(sample.metadata["initial_handoff"]["alignment_bridge_implemented"])
                for foot in state.foot_anchors:
                    residual = sample.metadata["fixed_contact_reference_residuals"][foot.value]
                    self.assertGreater(residual["position_limit_m"], .00025)
                    self.assertGreater(residual["rotation_limit_rad"], .001)
                self.assertFalse(sample.metadata["native_execution"] or sample.metadata["continuous_physical_certified"])


class SourceDepartureTests(unittest.TestCase):
    """Real plans/FK/sampler on analytical 1 ms inputs, NOT native trajectories."""

    cases = {}
    statistics = {}

    @classmethod
    def case(cls, limb=Limb.LEFT_FOOT, dt=.001):
        key = limb, dt
        if key not in cls.cases:
            from scripts.functional_climbing_support import build_exact_fixture
            from tests.test_contact_pipeline import bench

            # Same seed/profile/controls, with both canonical future targets retained.
            bundle = build_exact_fixture(bench(dt=dt))
            model, scene, seed = bundle.model, bundle.scene, bundle.seed
            spec = planning.FootPathSpec(tracking_mode="coordinated", bridge_s=.8, lift_s=.1,
                separation_s=.02, reach_s=.008, clearance_m=0., outward_m=0.)
            begin = foot_reference_frames(model, seed)[limb]
            target = replace(begin, position=tuple(np.asarray(begin.position) + .01 * np.asarray(begin.normal)))
            pairs = contact_pairs(model, {l: h for l, h in scene.start_configuration.items() if l != limb})
            plan = planning.plan_foot_path(model, seed, limb, begin, target, spec, dt=dt,
                allowed_pairs=pairs, source_pair=contact_pairs(model, {limb: scene.start_configuration[limb]})[0],
                reference_continuation=ContactContinuationSpec())
            if not plan.feasible:
                raise AssertionError(plan.reason)
            joints = model.actuator_trnid[:, 0]
            cls.cases[key] = SimpleNamespace(model=model, scene=scene, seed=seed, spec=spec, limb=limb,
                plan=plan, pairs=pairs, dt=dt, qi=model.jnt_qposadr[joints], vi=model.jnt_dofadr[joints])
        return cls.cases[key]

    def boundary(self, case, index=2):
        # One analytical boundary with exact plan-derived reference secants, not
        # physical qvel or reconstructed native history. Entry anchors stay fixed.
        state = planning.initialize_coordinated_foot_reference(
            case.model, case.seed, case.seed, np.zeros(case.model.nv))
        pose = np.asarray(case.plan.bridge_qpos[index - 1])
        before = case.seed if index == 1 else np.asarray(case.plan.bridge_qpos[index - 2])
        velocity = np.zeros(case.model.nv)
        velocity[case.vi] = (pose[case.qi] - before[case.qi]) / case.dt
        state = replace(state, q_ref=tuple(pose), qd_ref=tuple(velocity), accepted_index=index)
        departure = planning.initialize_source_departure(case.model, pose, state.q_ref, case.limb, case.plan,
            bridge_start_time_s=0., release_time_s=index * case.dt, reference_index=index)
        return pose.copy(), state, departure

    def sample(self, case, measured, state, departure, **kwargs):
        index = departure.reference_index
        pose = case.plan.bridge_qpos[min(index, len(case.plan.bridge_qpos) - 1)]
        values = dict(dt=case.dt, spec=case.spec, state=state, allowed_pairs=case.pairs,
            foot_tasks=foot_reference_frames(case.model, pose), interval_clearance=True,
            reference_time_s=index * case.dt, source_departure=departure)
        values.update(kwargs)
        return planning.sample_coordinated_foot_reference(case.model, measured, state.q_ref, state.qd_ref,
            case.limb, case.plan.bridge_frames[min(index, len(case.plan.bridge_frames) - 1)], pose, **values)

    def test_real_rf_bridge_first_positive_then_zero_with_original_allowance(self):
        from scripts.functional_climbing_support import build_exact_fixture
        from tests.test_contact_pipeline import bench

        bundle = build_exact_fixture(bench())
        model, seed, limb, dt = bundle.model, bundle.seed, Limb.RIGHT_FOOT, .001
        spec = planning.FootPathSpec(tracking_mode="coordinated", bridge_s=2., lift_s=.1,
            separation_s=.02, reach_s=.008, clearance_m=0., outward_m=0.)
        begin = foot_reference_frames(model, seed)[limb]
        target = replace(begin, position=tuple(np.asarray(begin.position) + .01 * np.asarray(begin.normal)))
        pairs = contact_pairs(model, {l: h for l, h in bundle.scene.start_configuration.items() if l != limb})
        source = contact_pairs(model, {limb: "right_foot"})[0]
        plan = planning.plan_foot_path(model, seed, limb, begin, target, spec, dt=dt, allowed_pairs=pairs,
            source_pair=source, reference_continuation=ContactContinuationSpec())
        self.assertTrue(plan.feasible, plan.reason)
        state = planning.initialize_coordinated_foot_reference(model, seed, seed, np.zeros(model.nv))
        first = planning.sample_coordinated_foot_reference(model, seed, state.q_ref, state.qd_ref, limb,
            plan.bridge_frames[0], plan.bridge_qpos[0], dt=dt, spec=spec, state=state,
            allowed_pairs=(*pairs, source), foot_tasks=foot_reference_frames(model, plan.bridge_qpos[0]),
            interval_clearance=True, reference_time_s=0., geometry_details=False)
        self.assertTrue(first.feasible, first.reason)
        state = first.governor_state
        departure = planning.initialize_source_departure(model, state.q_ref, state.q_ref, limb, plan,
            bridge_start_time_s=0., release_time_s=dt, reference_index=1)
        high_water = departure.reference_gap_high_water_m
        self.assertGreater(high_water, 0.)
        self.assertLess(high_water, 1e-6)
        second = planning.sample_coordinated_foot_reference(model, state.q_ref, state.q_ref, state.qd_ref, limb,
            plan.bridge_frames[1], plan.bridge_qpos[1], dt=dt, spec=spec, state=state, allowed_pairs=pairs,
            foot_tasks=foot_reference_frames(model, plan.bridge_qpos[1]), interval_clearance=True,
            reference_time_s=dt, source_departure=departure, geometry_details=False)
        self.assertTrue(second.feasible, (second.reason, second.failure))
        diagnostic = second.metadata["source_departure"]
        self.assertEqual(diagnostic["reference_gap_m"], 0.)
        self.assertEqual(diagnostic["reference_midpoint_gap_m"], 0.)
        self.assertGreaterEqual(diagnostic["reference_nonpenetration_residual_m"], 0.)
        self.assertGreaterEqual(diagnostic["reference_progress_residual_m"], 0.)
        self.assertEqual(second.governor_state.source_departure.reference_gap_high_water_m, high_water)
        self.assertFalse(diagnostic["native_release_verified"] or second.metadata["geometry_details"])
        self.assertEqual(second.governor_state.source_departure.deadline_time_s, 2.)
        self.assertFalse(GUARDS.violations)

    def test_compact_corridor_reporting_keeps_exception_and_all_gate_results(self):
        case = self.case()
        measured, state, departure = self.boundary(case)
        with patch("boulder_v1.geometry_preflight.inspect_pose_geometry", wraps=inspect_pose_geometry) as inspect:
            full = self.sample(case, measured, state, departure)
        self.assertEqual(inspect.call_count, 1)  # Actual zero-gap report reuses the interval nominal result.
        np.testing.assert_array_equal(inspect.call_args.args[1], full.q_ref)
        with patch.object(IntervalClearanceResult, "to_dict", side_effect=AssertionError("serialized full accepted corridor")):
            compact = self.sample(case, measured, state, departure, geometry_details=False)
        self.assertTrue(full.feasible and compact.feasible, compact.reason)
        self.assertNotIn("geometry_details", full.metadata)
        self.assertFalse(compact.metadata["geometry_details"])
        self.assertEqual(compact.q_ref, full.q_ref)
        self.assertEqual(compact.qd_ref, full.qd_ref)
        self.assertEqual(compact.governor_state, full.governor_state)
        self.assertNotIn("pair_inventory", compact.metadata["geometry"])
        self.assertEqual(compact.metadata["geometry"]["eligible_pairs"], len(full.metadata["geometry"]["pair_inventory"]))
        self.assertEqual(compact.metadata["geometry"]["classification_counts"]["DEPARTURE_CORRIDOR_UNCERTIFIED"], 1)
        self.assertTrue(any(set(row["geoms"]) == set(departure.source_pair)
                            for row in compact.metadata["geometry"]["failing_pairs"]))
        self.assertFalse(compact.metadata["source_departure"]["intended"]
                         or compact.metadata["geometry"]["conditional_interval_separation"])

    def test_numeric_gap_allowance_keeps_high_water_and_deadline_limits(self):
        case = self.case()
        measured, _, departure = self.boundary(case)
        uncertainty = case.plan.metadata["source_departure"]["numeric_uncertainty_m"]
        nominal = case.plan.bridge_qpos[departure.reference_index]
        for offset, admitted in ((0., True), (-.5 * uncertainty, True), (-1.01 * uncertainty, False)):
            reference = case.seed.copy()
            reference[2] += offset
            result = planning.assess_source_departure_geometry(case.model, measured, reference, nominal,
                dt=case.dt, spec=case.spec, source_departure=departure,
                time_s=departure.reference_index * case.dt, allowed_pairs=case.pairs, geometry_details=False)
            self.assertEqual(result["feasible"], admitted, result["reason"])
            if admitted:
                self.assertEqual(result["next_state"].reference_gap_high_water_m, departure.reference_gap_high_water_m)
                self.assertFalse(result["source_departure"]["native_release_verified"])
            else:
                self.assertIs(result["next_state"], departure)
        progressed = replace(departure, reference_gap_high_water_m=2 * uncertainty)
        result = planning.assess_source_departure_geometry(case.model, measured, case.seed, nominal,
            dt=case.dt, spec=case.spec, source_departure=progressed,
            time_s=progressed.reference_index * case.dt, allowed_pairs=case.pairs)
        self.assertFalse(result["feasible"])
        self.assertIn("nondecreasing", result["reason"])
        last = replace(departure, reference_index=len(case.plan.bridge_qpos) - 1,
                       reference_gap_high_water_m=0.)
        result = planning.assess_source_departure_geometry(case.model, measured, case.seed, case.plan.bridge_qpos[-1],
            dt=case.dt, spec=case.spec, source_departure=last, time_s=last.reference_index * case.dt,
            allowed_pairs=case.pairs)
        self.assertFalse(result["feasible"])
        self.assertIn("deadline", result["reason"])

    def test_pair_deadline_history_and_other_hold_gates_cannot_be_widened(self):
        case = self.case()
        measured, state, departure = self.boundary(case)
        with self.assertRaises(FrozenInstanceError):
            departure.release_time_s = 10.
        with self.assertRaises(ValueError):
            replace(departure, source_pair=("left_foot_geom", "geom_foot_target"))
        for kwargs in ({"allowed_pairs": (*case.pairs, departure.source_pair)},
                       {"reference_time_s": departure.deadline_time_s + case.dt},
                       {"allowed_pairs": ()}):
            sample = self.sample(case, measured, state, departure, **kwargs)
            self.assertFalse(sample.feasible)
            self.assertIs(sample.governor_state, state)
        accepted = self.sample(case, measured, state, departure)
        self.assertTrue(accepted.feasible, accepted.reason)
        reset = self.sample(case, np.asarray(accepted.q_ref), accepted.governor_state, departure)
        self.assertFalse(reset.feasible)
        self.assertIn("descriptor/history", reset.reason)
        blocked_endpoint = planning.check_source_departure_endpoint(case.model, measured, departure,
                                                                    time_s=departure.deadline_time_s)
        self.assertFalse(blocked_endpoint["feasible"])
        self.assertEqual(blocked_endpoint["minimum_gap_m"], .001)
        self.assertFalse(blocked_endpoint["native_contact_verified"])

    def test_negative_actual_gap_and_backwards_reference_are_rejected(self):
        case = self.case()
        measured, state, departure = self.boundary(case, index=30)
        for offset, expected in ((-.000002 - case.plan.metadata["source_departure"]["reference_gaps_m"][30],
                                   "Actual released source"), (-.000002, "nondecreasing")):
            changed = measured.copy()
            changed[2] += offset
            sample = self.sample(case, changed, state, departure)
            self.assertFalse(sample.feasible)
            self.assertEqual(sample.failure["stage"], "source_departure", sample.failure)
            self.assertIn(expected, sample.reason)
            self.assertIs(sample.governor_state, state)

    def test_two_ms_foreign_target_interval_rejection_survives_source_corridor(self):
        case = self.case(dt=.002)
        measured, state, departure = self.boundary(case)
        sample = self.sample(case, measured, state, departure, geometry_details=False)
        self.assertFalse(sample.feasible)
        self.assertEqual(sample.failure["stage"], "source_departure")
        self.assertEqual(sample.metadata["geometry"]["classification"], "INSUFFICIENT_INTERVAL_CLEARANCE")
        self.assertTrue(sample.metadata["geometry_details"])
        foreign = next(row for row in sample.metadata["geometry"]["pair_inventory"]
                       if set(row["geoms"]) == {"left_foot_geom", "geom_foot_target"})
        self.assertFalse(foreign["intended"])
        self.assertEqual(foreign["classification"], "INSUFFICIENT_INTERVAL_CLEARANCE")
        self.assertIs(sample.governor_state, state)

    def test_finite_unload_tail_rebind_preserves_release_deadline_and_history(self):
        case = self.case()
        pose = np.asarray(case.plan.bridge_qpos[99])
        state = planning.initialize_coordinated_foot_reference(
            case.model, case.seed, pose, np.zeros(case.model.nv))
        departure = planning.initialize_source_departure(case.model, pose, pose, case.limb, case.plan,
            bridge_start_time_s=.003, release_time_s=0., reference_index=0, time_s=0.)
        for tick in range(3):
            sample = planning.sample_coordinated_foot_reference(case.model, pose, state.q_ref, state.qd_ref,
                case.limb, state.foot_anchors[case.limb], pose, dt=case.dt, spec=case.spec, state=state,
                allowed_pairs=case.pairs, foot_tasks=foot_reference_frames(case.model, pose),
                interval_clearance=True, source_departure=departure,
                reference_time_s=tick * case.dt, geometry_details=False)
            self.assertTrue(sample.feasible, sample.reason)
            self.assertEqual(sample.metadata["source_departure"]["phase"], "UNLOAD_TAIL")
            state, departure = sample.governor_state, sample.governor_state.source_departure
        old_deadline = departure.deadline_time_s
        begin = foot_reference_frames(case.model, pose)[case.limb]
        target = replace(begin, position=tuple(np.asarray(begin.position) + .01 * np.asarray(begin.normal)))
        plan = planning.plan_foot_path(case.model, state.q_ref, case.limb, begin, target, case.spec,
            dt=case.dt, initial_velocity=state.qd_ref, measured_qpos=pose, allowed_pairs=case.pairs,
            source_pair=departure.source_pair, reference_continuation=ContactContinuationSpec())
        self.assertTrue(plan.feasible, plan.reason)
        rebound = replace(departure, plan=plan)
        sample = planning.sample_coordinated_foot_reference(case.model, pose, state.q_ref, state.qd_ref,
            case.limb, plan.bridge_frames[0], plan.bridge_qpos[0], dt=case.dt, spec=case.spec, state=state,
            allowed_pairs=case.pairs, foot_tasks=foot_reference_frames(case.model, plan.bridge_qpos[0]),
            interval_clearance=True, source_departure=rebound, reference_time_s=.003, geometry_details=False)
        self.assertTrue(sample.feasible, (sample.reason, sample.failure))
        self.assertEqual(sample.governor_state.source_departure.pending_samples, 3)
        self.assertEqual(sample.governor_state.source_departure.reference_index, 1)
        self.assertEqual(sample.governor_state.source_departure.deadline_time_s, old_deadline)


class ContinuationOwnerProtocolTests(unittest.TestCase):
    """TEST_ONLY owner dispatch; real reference kernels, no physical success claim."""

    def test_rejected_alignment_plan_is_atomic_before_any_command(self):
        h = functional.FunctionalExecutionTests("runTest")
        h.setUp()
        request = replace(h.request, path=replace(h.request.path, tracking_mode="coordinated"),
                          reference_continuation=ContactContinuationSpec(alignment_s=.002, capture_s=.12))
        with ExitStack() as stack:
            h.patches(stack)
            command = stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            result = ft.execute_foot_transfer(*h.h.args, request)
        self.assertFalse(result["success"])
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["phases"], [])
        command.assert_not_called()
        self.assertFalse(GUARDS.violations)

    def test_real_motor_plan_rejection_adds_no_source_execution(self):
        h = functional.FunctionalExecutionTests("runTest")
        h.setUp()
        incoming = np.asarray(h.h.reference.qpos).copy()
        incoming[int(h.h.model.joint("left_ankle_pitch").qposadr[0])] += .0038
        h.h.reference = replace(h.h.reference, qpos=tuple(incoming),
                                target_pose=dict(zip(h.h.names, incoming[h.h.qi])))
        h.h.args = (*h.h.args[:4], h.h.reference, h.h.manager)
        request = replace(h.request, path=replace(h.request.path, tracking_mode="coordinated"),
                          reference_continuation=ContactContinuationSpec(alignment_s=.004, capture_s=.12))
        with ExitStack() as stack:
            h.patches(stack)
            command = stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            result = ft.execute_foot_transfer(*h.h.args, request)
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
        self.assertEqual((result["steps"], result["phases"]), (0, []))
        self.assertEqual(result["tracking_failure"]["stage"], "continuation_plan")
        self.assertFalse(result["reference_continuation"]["plans"][0]["feasible"])
        command.assert_not_called()
        np.testing.assert_array_equal(result["terminal_observation"]["q_ref"], incoming)
        self.assertFalse(GUARDS.violations)

    def test_alignment_does_not_authorize_early_native_source_release(self):
        h = functional.FunctionalExecutionTests("runTest")
        h.setUp()
        h.source_force, h.release_tick = 10., 1
        h.h.model.opt.timestep = .001
        request = replace(h.request, path=replace(h.request.path, tracking_mode="coordinated"),
                          reference_continuation=ContactContinuationSpec(alignment_s=.008, capture_s=.12))
        with ExitStack() as stack:
            h.patches(stack)
            stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=inspect_pose_geometry))
            result = ft.execute_foot_transfer(*h.h.args, request)
        self.assertEqual(result["status"], "SOURCE_PHASE_FAILURE", result["reason"])
        self.assertEqual(result["phases"], ["SOURCE_ALIGNMENT"])
        self.assertFalse(result["released"] or result["success"])
        self.assertEqual(result["source_phase_failure"]["phase"], "SOURCE_ALIGNMENT")
        self.assertFalse(GUARDS.violations)

    def test_native_owner_recontact_aborts_inside_real_reference_corridor(self):
        # TEST_ONLY sensor/clock declarations. Real reference plan, sampler and
        # geometry are exercised; this is deliberately an abort, NOT a rollout.
        case = SourceDepartureTests.case()
        h = functional.FunctionalExecutionTests("runTest")
        h.setUp()
        h.h.model.opt.timestep = .001
        h.source_force, h.release_tick = 10., 19
        h.h.plan = lambda *args, **kwargs: case.plan
        request = replace(h.request, path=case.spec,
            reference_continuation=ContactContinuationSpec(alignment_s=.008, capture_s=.12))
        last_reference = [np.asarray(h.h.reference.qpos)]
        original, original_feet = planning.sample_coordinated_foot_reference, h.h.feet
        def sample(*args, **kwargs):
            result = original(*args, **kwargs)
            if result.feasible and kwargs.get("measured_time_s") is not None:
                last_reference[0] = np.asarray(result.q_ref)
            return result
        def owner(model, data):
            h.h.tick += 1
            data.time += model.opt.timestep
            data.qpos[:] = last_reference[0]
            h.h.moving_gone = h.h.tick >= h.release_tick
            if h.h.tick >= 10:
                h.source_force = 4.
        def feet():
            values = original_feet()
            if h.h.tick >= 20:
                stance = values[Limb.RIGHT_FOOT]
                contact = replace(stance.contacts[0], shoe_geom="left_foot_geom", surface_geom="geom_left_foot",
                                  region_id="left_foot", normal_force=0., admissible=False)
                values[Limb.LEFT_FOOT] = replace(stance, contacts=(contact,), normal_force=0., supporting=False)
            return values
        h.clock, h.h.feet = owner, feet
        with ExitStack() as stack:
            h.patches(stack)
            stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=inspect_pose_geometry))
            stack.enter_context(patch.object(ft, "sample_coordinated_foot_reference", new=sample))
            result = ft.execute_foot_transfer(*h.h.args, request)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "CONTACT_LOSS", result["reason"])
        self.assertIn("Native source recontact", result["reason"])
        corridor = result["reference_continuation"]["source_departure"]
        self.assertEqual((corridor["samples_checked"], corridor["below_margin_samples"]), (1, 1))
        self.assertFalse(corridor["intended"] or corridor["continuous_physical_certified"])
        self.assertFalse(GUARDS.violations)

    def _run_capture_owner(self, *, load_s=2., capture_s=1., acceleration=.18, target_offset_m=0.,
                           recontact_during_hold=False):
        # Sensors, clock, flight and geometry are TEST_ONLY protocol doubles.
        # The contact quintics and coordinated sampler remain real. This is NOT
        # a canonical landing, contact acquisition or physical readiness witness.
        h = functional.FunctionalExecutionTests("runTest")
        h.setUp()
        h.source_force, h.release_tick, h.touch_tick = 10., 14, 30
        clock = h.clock
        def owner(model, data):
            clock(model, data)
            if h.h.tick >= 6:
                h.source_force = 4.
        h.clock = owner
        original_plan = h.h.plan
        joint = h.h.model.joint("left_ankle_pitch")
        def flight(*args, **kwargs):
            plan = original_plan(*args, **kwargs)
            if kwargs.get("phase") == "reach":
                poses = list(plan.reach_qpos)
                pose = np.asarray(poses[3]).copy()
                pose[int(joint.qposadr[0])] += acceleration * float(h.h.model.opt.timestep) ** 2
                poses[3] = tuple(pose)
                frames = list(plan.reach_frames)
                frames[3] = foot_reference_frames(h.h.model, pose)[Limb.LEFT_FOOT]
                plan = replace(plan, reach_qpos=poses, reach_frames=frames)
            return plan
        h.h.plan = flight
        request = replace(h.request, load_s=load_s, path=replace(h.request.path, tracking_mode="coordinated"),
            reference_continuation=ContactContinuationSpec(alignment_s=.008, capture_s=capture_s),
            settle_timeout_s=.004)
        frames = foot_reference_frames(h.h.model, h.h.reference.qpos)
        target = replace(frames[Limb.LEFT_FOOT], position=tuple(
            np.asarray(frames[Limb.LEFT_FOOT].position) + (0., 0., target_offset_m)))
        records, admissions = [], []
        recontact_tick = None
        original = planning.sample_coordinated_foot_reference
        def sample(*args, **kwargs):
            nonlocal recontact_tick
            result = original(*args, **kwargs)
            if kwargs.get("measured_time_s") is not None:
                records.append((kwargs["state"], kwargs, result))
                plan = kwargs.get("continuation_plan")
                if (recontact_during_hold and plan is not None and kwargs.get("continuation_phase") == "LOAD"
                        and kwargs.get("continuation_index") == len(plan.qpos) - 1 and result.feasible):
                    recontact_tick = h.h.tick + 3
            return result
        original_feet = h.h.feet
        def feet():
            values = original_feet()
            if recontact_tick is not None and h.h.tick >= recontact_tick:
                stance = values[Limb.RIGHT_FOOT]
                contact = replace(stance.contacts[0], shoe_geom="left_foot_geom", surface_geom="geom_left_foot",
                                  region_id="left_foot", normal_force=0., admissible=False)
                values[Limb.LEFT_FOOT] = replace(stance, contacts=(contact,), normal_force=0., supporting=False)
            return values
        h.h.feet = feet
        def admit(model, scratch, scene, profile, pose, contacts, **kwargs):
            if contacts[Limb.LEFT_FOOT] == request.target:
                admissions.append(np.asarray(pose).copy())
                self.assertIsNot(scratch, h.h.data)
                self.assertEqual(np.max(np.abs(records[-1][2].qd_ref)), 0.)
                return replace(h.h.reference, qpos=tuple(pose), contact_intent=contacts,
                               target_pose=dict(zip(h.h.names, np.asarray(pose)[h.h.qi]))), None
            return None
        def segment(*args, **kwargs):
            return SimpleNamespace(feasible=True, minimum_robust_clearance_m=None,
                nominal_result=functional.clear_geometry(),
                to_summary=lambda: {"feasible": True, "scope": "TEST_ONLY geometry dispatch, not clearance evidence"},
                to_dict=lambda: {"feasible": True, "scope": "TEST_ONLY geometry dispatch, not clearance evidence"})
        with ExitStack() as stack:
            h.patches(stack)
            trackers = stack.enter_context(patch.object(ft, "ReadinessTracker", wraps=ft.ReadinessTracker))
            stack.enter_context(patch.object(ft, "_canonical_surface", return_value=SimpleNamespace(
                foot_frame=target)))
            stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=functional.clear_geometry))
            stack.enter_context(patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", new=segment))
            stack.enter_context(patch("boulder_v1.geometry_preflight.assess_interval_clearance", new=segment))
            stack.enter_context(patch.object(ft, "sample_coordinated_foot_reference", new=sample))
            stack.enter_context(patch.object(ft, "initialize_static_reference", new=admit))
            retarget = stack.enter_context(patch.object(ft, "solve_contact_pose", side_effect=AssertionError("retargeted")))
            result = ft.execute_foot_transfer(*h.h.args, request)
        return SimpleNamespace(result=result, h=h, request=request, records=records, admissions=admissions,
                               trackers=trackers, retarget=retarget, joint=joint)

    def test_mocked_owner_dispatch_admits_produced_stop_without_measured_retarget(self):
        run = self._run_capture_owner()
        result, h, records, admissions = run.result, run.h, run.records, run.admissions
        self.assertEqual(result["status"], "TIMEOUT", result["reason"])
        self.assertFalse(result["success"])
        self.assertEqual(result["phases"], ["SOURCE_ALIGNMENT", "SOURCE_STABILIZE", "UNLOAD", "LIFT",
                                           "THREE_POINT", "REACH", "LANDING", "LOAD", "SETTLE"])
        self.assertEqual(len(admissions), 1)
        self.assertEqual(run.trackers.call_count, 3)  # Entry, post-alignment source window, and SETTLE.
        self.assertTrue(all(options["geometry_details"] is False for _, options, _ in records))
        np.testing.assert_array_equal(admissions[0][h.h.qi],
                                      np.asarray(result["terminal_observation"]["q_ref"])[h.h.qi])
        self.assertTrue(all(plan["preflight_complete"] for plan in result["reference_continuation"]["plans"]))
        for (state, _, previous), (following, _, _) in zip(records, records[1:]):
            self.assertIs(following, previous.governor_state)
            self.assertEqual(following.foot_anchors, state.foot_anchors)
        load = [row for row in result["samples"] if row["phase"] == "LOAD"]
        dt = result["dt_s"]
        self.assertEqual(len(load), round(run.request.load_s / dt))
        self.assertAlmostEqual(result["load_duration_s"], 2., places=9)
        plan = next(options["continuation_plan"] for _, options, _ in records
                    if options.get("continuation_phase") == "LOAD")
        self.assertAlmostEqual(plan.metadata["initial_qdd_ref"][int(run.joint.dofadr[0])], .18, places=8)
        self.assertEqual(plan.metadata["capture_horizon_selection"]["chosen_duration_s"], .5)
        self.assertFalse(plan.metadata["capture_horizon_selection"]["attempts"][0]["feasible"])
        stop_ticks = len(plan.qpos) - 1
        self.assertEqual(result["reference_continuation"]["capture_stop_s"], .5)
        self.assertEqual(result["reference_continuation"]["load_s"], 2.)
        self.assertAlmostEqual(result["reference_continuation"]["capture_stop_time_s"]
                               - result["load_start_time_s"], .5, places=9)
        stopped = next(event for event in result["events"] if event.get("event") == "CAPTURE_REFERENCE_STOPPED")
        self.assertEqual((stopped["capture_stop_s"], stopped["load_s"], stopped["remaining_load_s"]), (.5, 2., 1.5))
        stop_reference = np.asarray(load[stop_ticks - 1]["q_ref"])
        for index, row in enumerate(load, 1):
            expected = ft.minimum_jerk(index * dt, run.request.load_s)[0]
            self.assertAlmostEqual(row["load_intent"]["requested_moving_weight"], expected, places=12)
            if index >= stop_ticks:
                np.testing.assert_array_equal(row["qd_ref"], np.zeros(h.h.model.nv))
                np.testing.assert_array_equal(row["q_ref"], stop_reference)
        self.assertLess(load[stop_ticks - 1]["load_intent"]["requested_moving_weight"], .11)
        self.assertEqual(load[-1]["load_intent"]["requested_moving_weight"], 1.)
        run.retarget.assert_not_called()
        self.assertFalse(GUARDS.violations)

    def test_capture_stop_exceeding_original_load_is_atomic_before_load(self):
        run = self._run_capture_owner(load_s=.1, capture_s=.2, acceleration=0.)
        result = run.result
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
        self.assertEqual(result["tracking_failure"]["stage"], "capture_duration")
        self.assertEqual(result["reference_continuation"]["capture_stop_s"], .2)
        self.assertNotIn("LOAD", result["phases"])
        self.assertEqual(result["steps"], run.h.touch_tick)
        self.assertIsNone(result["load_start_time_s"])
        self.assertIsNone(result["load_complete_time_s"])
        self.assertFalse(run.admissions or result["success"])
        run.retarget.assert_not_called()

    def test_rejected_capture_entry_adds_no_loading(self):
        run = self._run_capture_owner(acceleration=0., target_offset_m=.002)
        result = run.result
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
        self.assertEqual(result["tracking_failure"]["plan_failure"]["stage"], "capture_entry")
        self.assertNotIn("LOAD", result["phases"])
        self.assertEqual(result["steps"], run.h.touch_tick)
        self.assertIsNone(result["load_start_time_s"])
        self.assertFalse(run.admissions or result["success"])

    def test_source_recontact_after_capture_stop_still_aborts_load_hold(self):
        run = self._run_capture_owner(recontact_during_hold=True)
        result = run.result
        self.assertEqual(result["status"], "CONTACT_LOSS", result["reason"])
        self.assertIn("Native source recontact", result["reason"])
        self.assertIsNotNone(result["reference_continuation"]["capture_stop_time_s"])
        self.assertGreater(result["steps"], run.h.touch_tick + round(
            result["reference_continuation"]["capture_stop_s"] / result["dt_s"]))
        self.assertIsNone(result["load_complete_time_s"])
        self.assertFalse(result["success"] or run.admissions)
