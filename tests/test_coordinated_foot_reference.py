"""Guarded static references and TEST_ONLY clocks, not native-grid replay.

The optional archive witness reads one literal recorded root/reference boundary.
Its explicit governor state is a diagnostic fixture, NOT native governor history.
The 20 ms archive cannot certify a 1/2 ms replay or a successful continuation.
"""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, asdict, replace
import json
import math
from pathlib import Path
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
from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_ik import FootReferenceWorkspace, HandReferenceResult
from boulder_v1.geometry_preflight import (GeometryPreflightResult, assess_segment_clearance_envelope,
                                          contact_pairs, inspect_path_geometry)
from boulder_v1.schema import Limb
from tests.test_foot_planning import foot_frame
from tests.test_functional_foot_control import FunctionalExecutionTests


def clear_geometry(*args, **kwargs):
    return GeometryPreflightResult(True, "SAMPLED_CLEAR", "TEST_ONLY geometry protocol", (), None, {})


def archived_source_boundary(job):
    """Compile archived XML and read ONE literal boundary; never restore an episode."""
    archive = Path(__file__).resolve().parents[1] / (
        f"outputs/functional-qualification-plan-v1/generations/0001/jobs/{job}/functional-evidence.json")
    evidence = json.loads(archive.read_text())
    inputs = evidence["fixture_inputs"]
    model = mujoco.MjModel.from_xml_string(inputs["mjcf_xml"])
    boundary = evidence["literal_after_source"]
    incoming = evidence["moves"][0]["incoming_reference"]
    reference = np.asarray(incoming["qpos"])
    # The archived source holds the seed reference at zero reference rate.
    # Physical qvel is deliberately NOT substituted for reference history.
    first = evidence["moves"][0]["underlying_result"]["sparse_path_samples"][0]
    np.testing.assert_array_equal(reference, first["q_ref"])
    np.testing.assert_array_equal(first["qd_ref"], np.zeros(model.nv))
    pairs = contact_pairs(model, {Limb(l): h for l, h in incoming["contact_intent"].items()})
    return model, boundary, reference, np.asarray(first["qd_ref"]), pairs


class CoordinatedReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, _, cls.seed = ft.make_foot_transfer_fixture()
        cls.pairs = contact_pairs(cls.model, cls.scene.start_configuration)
        cls.qi = cls.model.jnt_qposadr[cls.model.actuator_trnid[:, 0]]
        cls.vi = cls.model.jnt_dofadr[cls.model.actuator_trnid[:, 0]]

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.scene, cls.seed, cls.pairs, cls.qi, cls.vi

    def setUp(self):
        self.assertFalse(GUARDS.violations)
        self.spec = planning.FootPathSpec(tracking_mode="coordinated")
        self.state = planning.initialize_coordinated_foot_reference(
            self.model, self.seed, self.seed, np.zeros(self.model.nv))

    def sample(self, limb=Limb.LEFT_FOOT, **kwargs):
        state = kwargs.pop("state", self.state)
        values = dict(measured_qpos=self.seed, q_ref=state.q_ref, qd_ref=state.qd_ref,
                      limb=limb, desired_frame=state.foot_anchors[limb], nominal_pose=self.seed,
                      dt=.002, spec=self.spec, state=state, allowed_pairs=self.pairs,
                      measured_time_s=1., reference_time_s=1.)
        values.update(kwargs)
        return planning.sample_coordinated_foot_reference(self.model, **values)

    def geometry_mocks(self, stack):
        stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=clear_geometry))
        stack.enter_context(patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", new=clear_geometry))

    def test_old_path_dict_defaults_and_new_bounds_are_frozen_and_not_retimed(self):
        old = {k: v for k, v in asdict(planning.FootPathSpec()).items()
               if not k.startswith(("governor_", "tracking_position", "tracking_rotation", "landing_"))}
        self.assertEqual(planning.FootPathSpec(**old).tracking_mode, "nominal")
        slow = self.spec.retimed(2.)
        for key in asdict(self.spec):
            if key not in ("lift_s", "reach_s", "separation_s", "bridge_s"):
                self.assertEqual(getattr(slow, key), getattr(self.spec, key))
        with self.assertRaises(FrozenInstanceError):
            self.spec.governor_lag_m = 1.
        for key, value in (("governor_response_s", 0.), ("governor_lag_m", True),
                           ("governor_acceleration_rad_s2", math.nan), ("governor_speed_m_s", -1.),
                           ("landing_position_limit_m", .001), ("landing_rotation_limit_rad", .01)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.spec, **{key: value}).validate(.002)
        with self.assertRaises(TypeError):
            self.state.foot_anchors[Limb.LEFT_FOOT] = self.state.foot_anchors[Limb.RIGHT_FOOT]

    def test_nominal_fast_path_both_feet_and_virtual_reference_root_are_exact(self):
        for foot in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            reference = self.seed.copy()
            reference[0] += .1
            state = planning.initialize_coordinated_foot_reference(
                self.model, self.seed, reference, np.zeros(self.model.nv))
            with patch.object(planning, "solve_foot_reference", side_effect=AssertionError("unneeded IK")):
                result = self.sample(foot, state=state)
            self.assertTrue(result.feasible, result.reason)
            np.testing.assert_array_equal(result.q_ref, reference)
            self.assertEqual(result.governor_state.foot_anchors, state.foot_anchors)
            self.assertEqual(result.metadata["reference_target_time_s"], 1.002)
            self.assertFalse(result.metadata["root_adopted"] or result.metadata["continuous_certified"])

    def test_synthetic_root_stress_both_legs_native_intervals_and_accepted_motor_bounds(self):
        # Analytical input only. Geometry is isolated here; real geometry has its own test.
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            for dt in (.001, .002):
                state, workspace = self.state, FootReferenceWorkspace(self.model)
                changed = set()
                with ExitStack() as stack:
                    self.geometry_mocks(stack)
                    for tick in range(1, round(.1 / dt) + 1):
                        measured = self.seed.copy()
                        blend, _ = ft.minimum_jerk(tick * dt, .1)
                        measured[2] += .0001 * blend
                        mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., .0001 * blend)), 1.)
                        result = self.sample(limb, measured_qpos=measured, state=state, dt=dt, workspace=workspace)
                        self.assertTrue(result.feasible, (limb, dt, tick, result.reason, result.failure))
                        rate = np.asarray(result.qd_ref)[self.vi]
                        accel = (rate - np.asarray(state.qd_ref)[self.vi]) / dt
                        self.assertLessEqual(np.max(np.abs(rate)), .5 + 1e-10)
                        self.assertLessEqual(np.max(np.abs(accel)), 2. + 1e-7)
                        self.assertLessEqual(np.linalg.norm(result.governor_state.root_velocity_world[:3]),
                                             self.spec.governor_speed_m_s + 1e-12)
                        for offset, limit in ((0, self.spec.governor_acceleration_m_s2),
                                              (3, self.spec.governor_acceleration_rad_s2)):
                            self.assertLessEqual(np.linalg.norm(result.metadata["proposed_root_acceleration_world"][offset:offset + 3]),
                                                 limit + 1e-10)
                        for foot in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
                            if not result.metadata["ik"][foot.value]["nominal_fast_path"]:
                                changed.add(foot)
                        self.assertEqual(result.governor_state.anchor_root_qpos, self.state.anchor_root_qpos)
                        self.assertEqual(result.governor_state.foot_anchors, self.state.foot_anchors)
                        state = result.governor_state
                self.assertEqual(changed, {Limb.LEFT_FOOT, Limb.RIGHT_FOOT})

    def test_raw_limits_reject_before_filter_and_quaternion_double_cover_is_identical(self):
        for kind in ("translation", "rotation"):
            measured = self.seed.copy()
            if kind == "translation":
                measured[0] += .021
            else:
                mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., .051)), 1.)
            spec = replace(self.spec, governor_speed_m_s=0., governor_speed_rad_s=0.)
            with patch.object(planning, "solve_foot_reference", side_effect=AssertionError("raw check came too late")):
                result = self.sample(measured_qpos=measured, nominal_pose=measured, spec=spec)
            self.assertFalse(result.feasible)
            self.assertEqual(result.failure["stage"], "root_correction")
            self.assertIs(result.governor_state, self.state)
        negative = self.seed.copy()
        negative[3:7] *= -1
        a, b = self.sample(), self.sample(measured_qpos=negative)
        self.assertTrue(a.feasible and b.feasible, (a.reason, b.reason))
        self.assertEqual(a.q_ref, b.q_ref)
        self.assertEqual(a.governor_state, b.governor_state)
        self.assertEqual(b.metadata["root_rotation_rad"], 0.)

    def test_synthetic_root_step_avoids_exact_raw_root_acceleration_without_clipping(self):
        measured = self.seed.copy()
        measured[2] += .0001
        for dt in (.001, .002):
            for foot in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
                exact = planning.sample_world_foot_reference(self.model, measured, self.seed,
                    np.zeros(self.model.nv), foot, self.state.foot_anchors[foot], self.seed, dt=dt)
                self.assertFalse(exact.feasible)
                self.assertEqual(exact.failure["stage"], "reference")
                with ExitStack() as stack:
                    self.geometry_mocks(stack)
                    governed = self.sample(foot, measured_qpos=measured, dt=dt)
                self.assertTrue(governed.feasible, governed.reason)
                self.assertGreater(governed.metadata["governor_lag_m"], 0.)
                self.assertLess(governed.metadata["governor_lag_m"], self.spec.governor_lag_m)
                self.assertLessEqual(np.max(np.abs(np.asarray(governed.qd_ref)[self.vi])) / dt, 2. + 1e-7)
                generation = np.asarray(governed.q_ref).copy()
                generation[:7] = governed.governor_state.generation_root_qpos
                for leg in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
                    actual = foot_frame(self.model, generation, leg)
                    self.assertLess(np.linalg.norm(np.asarray(actual.position) - self.state.foot_anchors[leg].position), 1e-10)

    def test_malformed_times_and_governor_state_are_fail_closed(self):
        for kwargs in ({"measured_time_s": "now"}, {"reference_time_s": "later"}, {"dt": 0.},
                       {"state": replace(self.state, root_velocity_world=(0.,))},
                       {"spec": replace(self.spec, governor_response_s=1e-300)}):
            result = self.sample(**kwargs)
            self.assertFalse(result.feasible)
            self.assertEqual(result.q_ref, ())

    def test_lag_and_true_original_target_residual_reject_without_mutating_history(self):
        before = self.seed.tobytes(), repr(self.state)
        for reason, displacement in (("governor", .003), ("residual", .0003)):
            measured = self.seed.copy()
            measured[2] += displacement
            result = self.sample(measured_qpos=measured,
                spec=replace(self.spec, governor_speed_m_s=0., governor_acceleration_m_s2=0.))
            self.assertFalse(result.feasible)
            self.assertEqual(result.failure["stage"], reason)
            self.assertEqual((result.q_ref, result.qd_ref), ((), ()))
            self.assertIs(result.governor_state, self.state)
            self.assertEqual(result.metadata["last_accepted_generation_root_qpos"], self.state.generation_root_qpos)
            self.assertFalse(result.metadata["proposal_accepted"])
        measured = self.seed.copy()
        mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., .002)), 1.)
        result = self.sample(measured_qpos=measured,
            spec=replace(self.spec, governor_speed_rad_s=0., governor_acceleration_rad_s2=0.))
        self.assertFalse(result.feasible)
        self.assertEqual(result.failure["stage"], "residual")
        stance = result.metadata["raw_root_reference_residuals"][Limb.RIGHT_FOOT.value]
        self.assertGreater(stance["rotation_rad"], stance["rotation_limit_rad"])
        self.assertEqual(before, (self.seed.tobytes(), repr(self.state)))

    def test_motor_infeasibility_is_structured_not_clipped_and_handoff_cannot_reset(self):
        for foot in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            target = replace(self.state.foot_anchors[foot], position=tuple(
                np.asarray(self.state.foot_anchors[foot].position) + (0., 0., .00001)))
            result = self.sample(foot, desired_frame=target)
            self.assertFalse(result.feasible)
            self.assertEqual(result.failure["stage"], "reference")
            self.assertEqual(result.failure["origin"], "desired_pose")
            self.assertEqual(result.failure["constraint"], "acceleration")
            self.assertGreater(abs(result.failure["acceleration_rad_s2"]), 2.)
            self.assertIn("joint", result.failure)
            self.assertIs(result.governor_state, self.state)
        velocity = np.zeros(self.model.nv)
        velocity[self.vi[0]] = .001
        result = self.sample(qd_ref=velocity)
        self.assertFalse(result.feasible)
        self.assertEqual(result.failure["stage"], "input")
        self.assertIn("history", result.reason)

    def test_landing_envelope_checks_original_target_not_only_governor_lag(self):
        # Synthetic rigid yaw around the fixed stance foot: stance position stays
        # exact, while the other foot acquires a nonzero tangential residual.
        pivot = np.asarray(self.state.foot_anchors[Limb.RIGHT_FOOT].position)
        angle = .0008
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
        measured = self.seed.copy()
        measured[:3] = pivot + rotation @ (measured[:3] - pivot)
        mujoco.mju_quatIntegrate(measured[3:7], np.array((0., 0., angle)), 1.)
        spec = replace(self.spec, governor_speed_m_s=0., governor_speed_rad_s=0., landing_position_limit_m=.0001)
        with ExitStack() as stack:
            self.geometry_mocks(stack)
            flight = self.sample(measured_qpos=measured, spec=spec)
            landing = self.sample(measured_qpos=measured, spec=spec, landing=True)
        self.assertTrue(flight.feasible, flight.reason)
        self.assertFalse(landing.feasible)
        self.assertEqual(landing.failure["stage"], "residual")
        residual = landing.metadata["raw_root_reference_residuals"][Limb.LEFT_FOOT.value]
        self.assertGreater(residual["position_m"], spec.landing_position_limit_m)
        self.assertLess(landing.metadata["governor_lag_m"], spec.governor_lag_m)
        self.assertIs(landing.governor_state, self.state)

    def test_singular_or_unresolved_ik_and_braking_rom_fail_closed(self):
        target = replace(self.state.foot_anchors[Limb.LEFT_FOOT], position=(10., 10., 10.))
        unresolved = HandReferenceResult(tuple(self.seed), False, 1, 1., 1., 0., "TEST_ONLY singular/stalled IK")
        with patch.object(planning, "solve_foot_reference", return_value=unresolved):
            result = self.sample(desired_frame=target)
        self.assertFalse(result.feasible)
        self.assertEqual(result.failure["stage"], "ik")
        self.assertIs(result.governor_state, self.state)
        joint = self.model.joint("left_knee")
        q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
        previous, wanted, velocity = self.seed.copy(), self.seed.copy(), np.zeros(self.model.nv)
        previous[q] = joint.range[1] - .001
        wanted[q], velocity[v] = previous[q] + .0002, .1
        with self.assertRaises(planning.FootReferenceROMError) as caught:
            planning.foot_reference_goal(self.model, wanted, previous, velocity, .002)
        self.assertEqual(caught.exception.metadata["origin"], "braking_goal")
        self.assertEqual(caught.exception.metadata["joint"], "left_knee")
        self.assertAlmostEqual(caught.exception.metadata["rate_rad_s"], .1)

    def test_actual_and_candidate_envelope_forward_margin_without_foreign_target_exemption(self):
        seen = []
        def inspect(model, pose, allowed, **kwargs):
            seen.append((np.array(pose), tuple(allowed), kwargs))
            return clear_geometry()
        def segment(model, start, end, allowed, **kwargs):
            return inspect(model, (start, end), allowed, **kwargs)
        with patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=inspect), \
                patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", new=segment), \
                patch("boulder_v1.geometry_preflight.inspect_path_geometry", side_effect=AssertionError("redundant sampled path")):
            result = self.sample(Limb.RIGHT_FOOT)
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(len(seen), 2)
        np.testing.assert_array_equal(seen[0][0], self.seed)
        self.assertEqual(seen[1][0].shape, (2, self.model.nq))
        for _, pairs, options in seen:
            self.assertEqual(options["clearance_m"], self.spec.clearance_margin_m)
            self.assertNotIn(("left_foot_geom", "geom_foot_target"), pairs)
        self.assertEqual(seen[1][2], {"clearance_m": self.spec.clearance_margin_m,
            "root_translation_error_m": 0., "root_rotation_error_rad": 0.,
            "hinge_error_bounds_rad": 0., "numeric_uncertainty_m": 1e-6})
        # The retained LF target is 5 mm away from the LF stance shoe in this fixture.
        blocked = self.sample(Limb.RIGHT_FOOT, spec=replace(self.spec, clearance_margin_m=.006))
        self.assertFalse(blocked.feasible)
        self.assertEqual(blocked.failure["stage"], "geometry")
        self.assertTrue(any(set(v["geoms"]) == {"left_foot_geom", "geom_foot_target"}
                            for v in blocked.metadata["actual_geometry"]["violations"]))
        collision = GeometryPreflightResult(False, "INSUFFICIENT_ROBUST_CLEARANCE", "TEST_ONLY segment bound", (), -.001, {})
        with patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=clear_geometry), \
                patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", return_value=collision):
            blocked = self.sample()
        self.assertFalse(blocked.feasible)
        self.assertIs(blocked.governor_state, self.state)

    def test_segment_envelope_rejects_even_when_sampled_nominal_path_is_clear(self):
        # Synthetic nonleg measurement error leaves both foot tasks unchanged.
        # A conservative bound rejection is insufficient evidence, not proof of
        # a hidden collision or a native tracking failure.
        measured = self.seed.copy()
        measured[int(self.model.joint("left_shoulder_pitch").qposadr[0])] -= .1
        before = (measured.tobytes(), self.seed.tobytes(), repr(self.state),
                  self.model.body_pos.tobytes(), self.model.geom_pos.tobytes(), self.model.geom_size.tobytes())
        sampled = inspect_path_geometry(self.model, (measured, self.seed), self.pairs,
                                        clearance_m=self.spec.clearance_margin_m, max_samples=33)
        self.assertTrue(sampled.feasible, sampled.reason)
        with patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope",
                   wraps=assess_segment_clearance_envelope) as segment:
            result = self.sample(measured_qpos=measured)
        segment.assert_called_once()
        self.assertFalse(result.feasible)
        self.assertEqual(result.failure["stage"], "geometry")
        self.assertTrue(result.metadata["actual_geometry"]["feasible"])
        report = result.metadata["geometry"]
        self.assertEqual(report["classification"], "INSUFFICIENT_ROBUST_CLEARANCE")
        self.assertTrue(all(r["feasible"] for r in report["nominal_results"]))
        self.assertLess(report["minimum_robust_clearance_m"], self.spec.clearance_margin_m)
        retained = next(p for p in report["pair_inventory"]
                        if set(p["geoms"]) == {"left_foot_geom", "geom_foot_target"})
        self.assertFalse(retained["intended"])
        self.assertIs(result.governor_state, self.state)
        self.assertEqual((result.q_ref, result.qd_ref), ((), ()))
        self.assertEqual(before, (measured.tobytes(), self.seed.tobytes(), repr(self.state),
            self.model.body_pos.tobytes(), self.model.geom_pos.tobytes(), self.model.geom_size.tobytes()))

    def test_zero_error_segment_pass_is_conditional_not_physical_or_support_certification(self):
        measured = self.seed.copy()
        q = int(self.model.joint("left_shoulder_pitch").qposadr[0])
        measured[q] -= 1e-5
        result = self.sample(measured_qpos=measured)
        self.assertTrue(result.feasible, result.reason)
        self.assertNotEqual(result.q_ref[q], measured[q])
        self.assertFalse(result.metadata["native_execution"])
        self.assertFalse(result.metadata["continuous_certified"])
        self.assertFalse(result.metadata["continuous_physical_certified"])
        self.assertFalse(result.metadata["intended_support_robust_certified"])
        self.assertIn("ASSUMED", result.metadata["geometry_condition"])
        self.assertIn("NOT measured or achieved zero tracking error", result.metadata["geometry_condition"])
        report = result.metadata["geometry"]
        self.assertEqual(report["classification"], "CONDITIONALLY_CLEAR")
        self.assertEqual(len(report["nominal_results"]), 2)
        self.assertEqual(report["bounds"]["root_translation_error_m"], 0.)
        self.assertEqual(report["bounds"]["root_rotation_error_rad"], 0.)
        self.assertEqual(report["bounds"]["numeric_uncertainty_m"], 1e-6)
        self.assertTrue(all(value == 0. for key, value in report["bounds"].items()
                            if key.startswith("hinge_error_rad/")))
        self.assertTrue(all(g["tracking_error_m"] == 0. for g in report["geom_bounds"]))
        self.assertIn("root rotation shortest SO(3) geodesic", report["reference_interpolation"])
        self.assertIn("hinges raw unwrapped linear qpos", report["reference_interpolation"])
        intended = [p for p in report["pair_inventory"] if p["intended"]]
        self.assertTrue(intended)
        self.assertTrue(all(p["lower_bound_m"] is None and p["classification"] == "INTENDED_NOMINAL_ONLY"
                            for p in intended))
        self.assertFalse(report["continuous_certified"])

    def test_archived_lf_single_boundary_motor_failure_not_native_history_replay(self):
        archive = Path(__file__).resolve().parents[1] / (
            "outputs/functional-qualification-plan-v1/generations/0001/jobs/refinement-1/move-00.json")
        if not archive.is_file():
            self.skipTest("Read-only historical LF artifact not installed; synthetic tests remain independent")
        raw = json.loads(archive.read_text())["raw"]["underlying_result"]
        terminal = raw["terminal_observation"]
        self.assertEqual(terminal["phase"], "LIFT")
        self.assertAlmostEqual(terminal["time_s"], 8.256, places=9)
        spec = planning.FootPathSpec(**raw["request"]["path"])
        plan = raw["path_plans"][-1]["metadata"]
        begin, target = (Frame(**plan["knots"][key]) for key in ("source", "target"))
        lift, _, _ = planning.foot_path_frames(begin, target, spec, dt=.002)
        lift_start = next(e["time_s"] for e in raw["events"] if e.get("phase") == "LIFT")
        index = round((terminal["time_s"] + .002 - lift_start - spec.bridge_s) / .002) - 1
        desired = lift[index]
        nominal = np.array(terminal["q_ref"])
        nominal[:7] = plan["measured_root_qpos"]
        measured = np.array(terminal["qpos"])
        reference, velocity = np.array(terminal["q_ref"]), np.array(terminal["qd_ref"])
        failure = planning.sample_world_foot_reference(self.model, measured, reference, velocity,
            Limb.LEFT_FOOT, desired, nominal, dt=.002)
        self.assertFalse(failure.feasible)
        self.assertEqual(failure.failure["joint"], "left_hip_roll")
        self.assertAlmostEqual(abs(failure.failure["acceleration_rad_s2"]), 2.389608, places=5)
        # Deliberately explicit ONE-BOUNDARY state fixture, not reconstructed governor history.
        state = planning.initialize_coordinated_foot_reference(self.model, measured, reference, velocity)
        coordinated = self.sample(state=state, measured_qpos=measured, nominal_pose=nominal,
                                  desired_frame=desired)
        self.assertFalse(coordinated.feasible)
        self.assertIs(coordinated.governor_state, state)
        np.testing.assert_array_equal(state.q_ref, reference)
        np.testing.assert_array_equal(state.qd_ref, velocity)
        self.assertFalse(GUARDS.violations)

    def test_archived_after_source_handoff_mismatch_fails_for_lf_and_rf(self):
        for job, limb in (("refinement-1", Limb.LEFT_FOOT), ("RF-bench-2ms", Limb.RIGHT_FOOT)):
            with self.subTest(job=job):
                try:
                    model, boundary, reference, velocity, pairs = archived_source_boundary(job)
                except FileNotFoundError:
                    self.skipTest("Read-only after-source archive not installed")
                measured = np.asarray(boundary["qpos"])
                time = boundary["time_s"]
                state = planning.initialize_coordinated_foot_reference(
                    model, measured, reference, velocity, measured_time_s=time)
                before = measured.tobytes(), reference.tobytes(), velocity.tobytes()
                sample = planning.sample_coordinated_foot_reference(model, measured, reference, velocity,
                    limb, state.foot_anchors[limb], reference, dt=.002, spec=self.spec, state=state,
                    allowed_pairs=pairs, measured_time_s=time, reference_time_s=time)
                self.assertFalse(sample.feasible)
                self.assertEqual(sample.failure["stage"], "reference")
                self.assertEqual(sample.failure["joint"], "right_ankle_pitch")
                self.assertAlmostEqual(sample.failure["rate_rad_s"], -2.28882154048643, places=9)
                self.assertAlmostEqual(sample.failure["acceleration_rad_s2"], -1144.410770243215, places=6)
                for foot in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
                    residual = sample.metadata["initial_handoff"]["incoming_reference_residuals"][foot.value]
                    self.assertAlmostEqual(residual["position_m"], .0006334086983565684, places=12)
                    self.assertAlmostEqual(residual["rotation_rad"], .003832175685230887, places=12)
                    self.assertGreater(residual["position_m"], residual["position_limit_m"])
                    self.assertGreater(residual["rotation_rad"], residual["rotation_limit_rad"])
                    self.assertLess(sample.metadata["ik"][foot.value]["position_error_m"], 1e-10)
                self.assertEqual(sample.metadata["last_accepted_kind"], "incoming_handoff")
                self.assertEqual(sample.metadata["anchor_capture_time_s"], time)
                self.assertEqual(sample.metadata["generation_root_input_time_s"], time)
                self.assertEqual(sample.metadata["reference_target_time_s"], time + .002)
                self.assertIsNone(sample.metadata["last_accepted_reference_target_time_s"])
                self.assertIs(sample.governor_state, state)
                self.assertEqual(before, (measured.tobytes(), reference.tobytes(), velocity.tobytes()))
                self.assertNotIn(("left_foot_geom", "geom_foot_target"), pairs)

    def test_archived_one_second_quintic_bridge_first_knot_still_violates_original_anchor_envelope(self):
        for job in ("refinement-1", "RF-bench-2ms"):
            with self.subTest(job=job):
                try:
                    model, boundary, reference, velocity, _ = archived_source_boundary(job)
                except FileNotFoundError:
                    self.skipTest("Read-only after-source archive not installed")
                measured = np.asarray(boundary["qpos"])
                state = planning.initialize_coordinated_foot_reference(model, measured, reference, velocity)
                incoming = reference.copy()
                incoming[:7] = measured[:7]
                candidate = incoming.copy()
                dt, duration = .002, 1.  # Declared diagnostic task bridge, never automatic retiming.
                for foot, anchor in state.foot_anchors.items():
                    begin = foot_frame(model, incoming, foot)
                    target = ft.reach_frame(begin, anchor, dt, duration, 0.)
                    solution = planning.solve_foot_reference(model, candidate, foot, target, tolerance=1e-10)
                    self.assertTrue(solution.converged, solution.reason)
                    candidate = np.asarray(solution.qpos).copy()
                    initial_rotation_error = np.linalg.norm(planning._rotation_error(
                        np.asarray(begin.rotation), np.asarray(anchor.rotation), False))
                    # Six serial hinges, each limited to a*dt^2 from rest. Even
                    # the maximum possible orientation correction is insufficient.
                    lower_bound = initial_rotation_error - 6 * planning._REFERENCE_ACCELERATION * dt ** 2
                    self.assertGreater(lower_bound, self.spec.landing_rotation_limit_rad)
                candidate[:7] = reference[:7]
                _, shaped, rate = planning.foot_reference_goal(model, candidate, reference, velocity, dt)
                qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
                vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
                np.testing.assert_allclose(shaped[qi], candidate[qi], atol=1e-10, rtol=0)
                self.assertLess(np.max(np.abs(rate[vi] - velocity[vi])) / dt, 2.)
                shaped[:7] = measured[:7]
                for foot, anchor in state.foot_anchors.items():
                    frame = foot_frame(model, shaped, foot)
                    self.assertGreater(np.linalg.norm(np.asarray(frame.position) - anchor.position),
                                       self.spec.landing_position_limit_m)
                    self.assertGreater(np.linalg.norm(planning._rotation_error(
                        np.asarray(frame.rotation), np.asarray(anchor.rotation), False)),
                        self.spec.landing_rotation_limit_rad)


class CoordinatedPhaseTests(unittest.TestCase):
    """TEST_ONLY sensor clock dispatch; mj_step is replaced, never executed."""

    def test_phase_joins_keep_anchors_history_and_load_original_target(self):
        h = FunctionalExecutionTests("runTest")
        h.setUp()
        h.request = replace(h.request, path=replace(h.request.path, tracking_mode="coordinated"))
        h.touch_tick = 26
        records = []
        original = planning.sample_coordinated_foot_reference
        def sample(*args, **kwargs):
            result = original(*args, **kwargs)
            records.append((h.h.tick, kwargs["state"], args[5], result))
            return result
        with ExitStack() as stack:
            h.patches(stack)
            stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=clear_geometry))
            stack.enter_context(patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", new=clear_geometry))
            stack.enter_context(patch.object(ft, "sample_coordinated_foot_reference", new=sample))
            result = ft.execute_foot_transfer(*h.h.args, h.request)
        self.assertFalse(result["success"])
        self.assertEqual(result["tracking_mode"], "coordinated")
        phases = {row["steps"]: row["phase"] for row in result["samples"]}
        self.assertEqual({phases[tick + 1] for tick, _, _, sampled in records if sampled.feasible},
                         {"SOURCE_STABILIZE", "UNLOAD", "LIFT", "THREE_POINT", "REACH", "LANDING"})
        for (_, state, _, sample), (_, following, _, _) in zip(records, records[1:]):
            self.assertIs(following, sample.governor_state)
            self.assertEqual(following.foot_anchors, records[0][1].foot_anchors)
            self.assertEqual(following.anchor_root_qpos, records[0][1].anchor_root_qpos)
        self.assertEqual(result["tracking_failure"]["phase"], "LOAD")
        self.assertEqual(result["tracking_failure"]["stage"], "reference")
        trace = result["terminal_observation"]["path_tracking"]
        self.assertTrue(trace["reference_generation"]["proposal_accepted"])
        self.assertFalse(trace["rejected_proposal"]["metadata"]["proposal_accepted"])
        expected_target = ft._reference_values(records[-1][2])
        self.assertEqual(trace["rejected_proposal"]["metadata"]["original_targets"][Limb.LEFT_FOOT], expected_target)
        np.testing.assert_array_equal(result["terminal_observation"]["q_ref"], records[-1][1].q_ref)
        np.testing.assert_array_equal(result["terminal_observation"]["qd_ref"], records[-1][1].qd_ref)
        self.assertFalse(GUARDS.violations)

    def test_test_only_load_and_settle_dispatch_use_the_same_state_without_native_success(self):
        h = FunctionalExecutionTests("runTest")
        h.setUp()
        h.request = replace(h.request, settle_timeout_s=.004,
                            path=replace(h.request.path, tracking_mode="coordinated"))
        h.touch_tick = 26
        records = []
        original = planning.sample_coordinated_foot_reference
        def sample(*args, **kwargs):
            # LOAD/SETTLE are protocol stubs, not IK/capture or readiness evidence.
            if h.h.tick < 26:
                result = original(*args, **kwargs)
            else:
                state = replace(kwargs["state"], accepted_index=kwargs["state"].accepted_index + 1)
                result = planning.FootReferenceSample(True, "TEST_ONLY", "TEST_ONLY phase dispatch", state.q_ref,
                    state.qd_ref, foot_frame(args[0], state.q_ref, args[4]), None,
                    {"proposal_accepted": True, "scope": "TEST_ONLY no kinematic or physical evidence"}, state)
            records.append((h.h.tick, kwargs["state"], args[5], kwargs["landing"], result))
            return result
        with ExitStack() as stack:
            h.patches(stack)
            base_tracker = ft.ReadinessTracker
            class FinalUnreadyTracker(base_tracker):
                count = 0
                def __init__(self, *args):
                    type(self).count += 1
                    self.evidence = replace(base_tracker.evidence, ready=type(self).count == 1)
            stack.enter_context(patch.object(ft, "ReadinessTracker", FinalUnreadyTracker))
            stack.enter_context(patch.object(ft, "solve_contact_pose", return_value=SimpleNamespace(
                admitted=True, reference=h.h.reference)))
            stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=clear_geometry))
            stack.enter_context(patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", new=clear_geometry))
            stack.enter_context(patch.object(ft, "sample_coordinated_foot_reference", new=sample))
            result = ft.execute_foot_transfer(*h.h.args, h.request)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "TIMEOUT", result["reason"])
        self.assertIsNotNone(result["load_complete_time_s"])
        self.assertIn("SETTLE", result["phases"])
        for (_, _, _, _, previous), (_, state, _, _, _) in zip(records, records[1:]):
            self.assertIs(state, previous.governor_state)
            self.assertEqual(state.foot_anchors, records[0][1].foot_anchors)
        for _, _, target, tight, _ in records:
            if tight:
                np.testing.assert_allclose(target.rotation, np.eye(3), atol=1e-12)
        self.assertFalse(GUARDS.violations)

    def test_after_source_actual_reference_mismatch_rejects_before_command_with_complete_epochs(self):
        try:
            _, boundary, reference, velocity, _ = archived_source_boundary("refinement-1")
        except FileNotFoundError:
            self.skipTest("Read-only after-source archive not installed")
        h = FunctionalExecutionTests("runTest")
        h.setUp()
        h.request = replace(h.request, path=replace(h.request.path, tracking_mode="coordinated"))
        h.h.data.qpos[:] = boundary["qpos"]  # Literal static diagnostic input, not a physics resume.
        h.h.data.time = boundary["time_s"]
        np.testing.assert_array_equal(reference, h.h.reference.qpos)
        with ExitStack() as stack:
            h.patches(stack)
            control = stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            result = ft.execute_foot_transfer(*h.h.args, h.request)
        self.assertEqual(result["status"], "REFERENCE_TRACKING_INFEASIBLE", result["reason"])
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["phases"], ["SOURCE_STABILIZE"])
        control.assert_not_called()
        self.assertFalse(any(e.get("event") == "SOURCE_READY" for e in result["events"]))
        trace = result["terminal_observation"]["path_tracking"]
        self.assertIsNone(trace["reference_generation"])
        rejected = trace["rejected_proposal"]["metadata"]
        self.assertEqual(rejected["generation_root_input_time_s"], boundary["time_s"])
        self.assertEqual(rejected["reference_target_time_s"], boundary["time_s"] + .002)
        self.assertEqual(result["coordinated_reference"]["anchor_capture_time_s"], boundary["time_s"])
        self.assertEqual(result["coordinated_reference"]["last_accepted_kind"], "incoming_handoff")
        np.testing.assert_array_equal(result["terminal_observation"]["q_ref"], reference)
        np.testing.assert_array_equal(result["terminal_observation"]["qd_ref"], velocity)
        self.assertFalse(GUARDS.violations)

    def test_compatible_reference_mismatch_preserves_entry_anchors_across_source_ready_and_unload(self):
        h = FunctionalExecutionTests("runTest")
        h.setUp()
        h.request = replace(h.request, path=replace(h.request.path, tracking_mode="coordinated"))
        reference = np.asarray(h.h.reference.qpos).copy()
        q = int(h.h.model.joint("left_ankle_pitch").qposadr[0])
        reference[q] += 1e-6  # Small but real input-reference mismatch with measured feet.
        h.h.reference = replace(h.h.reference, qpos=tuple(reference),
                                target_pose=dict(zip(h.h.names, reference[h.h.qi])))
        h.h.args = (*h.h.args[:4], h.h.reference, h.h.manager)
        records = []
        original, clock, plan = planning.sample_coordinated_foot_reference, h.clock, h.h.plan
        def sample(*args, **kwargs):
            result = original(*args, **kwargs)
            records.append((h.h.tick, kwargs["state"], result))
            return result
        def drift(model, data):
            clock(model, data)
            if h.h.tick == 1:
                data.qpos[0] += 1e-8  # TEST_ONLY changed measurement after local readiness, not integration.
        def stop_after_unload(*args, **kwargs):
            if "measured_qpos" in kwargs:
                return planning.FootPathPlan(False, "PATH_PLAN_INFEASIBLE", "TEST_ONLY stop after handoff", (), (), (), (), (), (), {})
            return plan(*args, **kwargs)
        h.clock, h.h.plan = drift, stop_after_unload
        with ExitStack() as stack:
            h.patches(stack)
            stack.enter_context(patch("boulder_v1.geometry_preflight.inspect_pose_geometry", new=clear_geometry))
            stack.enter_context(patch("boulder_v1.geometry_preflight.assess_segment_clearance_envelope", new=clear_geometry))
            stack.enter_context(patch.object(ft, "sample_coordinated_foot_reference", new=sample))
            result = ft.execute_foot_transfer(*h.h.args, h.request)
        self.assertEqual(result["status"], "PATH_PLAN_INFEASIBLE", result["reason"])
        self.assertIn("UNLOAD", result["phases"])
        ready = next(e for e in result["events"] if e.get("event") == "SOURCE_READY")
        self.assertGreater(ready["time_s"], result["coordinated_reference"]["anchor_capture_time_s"])
        self.assertGreater(records[0][2].metadata["initial_handoff"]["incoming_reference_residuals"]["LEFT_FOOT"]["rotation_rad"], 0.)
        for tick, state, sample in records:
            self.assertTrue(sample.feasible, sample.reason)
            self.assertEqual(state.anchor_time_s, 0.)
            self.assertEqual(state.foot_anchors, records[0][1].foot_anchors)
            self.assertEqual(state.anchor_root_qpos, records[0][1].anchor_root_qpos)
            self.assertEqual(sample.governor_state.generation_root_input_time_s, tick * .002)
            self.assertAlmostEqual(sample.governor_state.reference_target_time_s, (tick + 1) * .002)
        for (_, _, previous), (_, state, _) in zip(records, records[1:]):
            self.assertIs(state, previous.governor_state)
        self.assertFalse(result["success"] or GUARDS.violations)
