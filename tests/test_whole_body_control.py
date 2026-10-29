"""Guarded copied-observation/controller tests. No native integration or episodes."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install nonphysical guards before controller/test imports")

from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_motion import ContactReferenceState, RootReferenceGuide, sample_contact_reference
from boulder_v1.foot_planning import FootPathSpec
from boulder_v1.schema import Limb
from boulder_v1.static_state import _integration_state
from boulder_v1.whole_body_control import (DynamicsSpec, DynamicsCommand, dynamics_scope, current_dynamics,
    solve_qp, solve_whole_body, apply_dynamics_command)
from scripts.verify_dynamics_control import recorded_case, NATIVE


class WholeBodyQPTests(unittest.TestCase):
    def test_saved_native_lift_qp_converges_without_relaxing_its_inequalities(self):
        from scripts.validate_functional_climbing import read_receipt
        path = NATIVE.parent / "macro1-lift-qp-diagnosis-v5/report.json"
        if not path.exists():
            self.skipTest("Saved native LIFT QP is not installed")
        report = read_receipt(path)
        problem = report["results"][0]["independent_observations"][0]["metadata"]["qp_failure_diagnostics"]
        x, info = solve_qp(problem["matrix"], problem["target"], problem["inequalities"], problem["bounds"], max_iterations=80)
        self.assertLessEqual(info["primal_residual"], 1e-8)
        self.assertLessEqual(info["dual_stationarity"], 1e-8)
        self.assertTrue(np.all(np.asarray(problem["inequalities"]) @ x <= np.asarray(problem["bounds"]) + 1e-8))

    def test_saved_native_post_separation_qp_has_certified_bounded_suboptimality(self):
        from scripts.validate_functional_climbing import read_receipt
        path = NATIVE.parent / "macro1-autonomous-local-v1/campaigns/0005-converged-lift/jobs/LF-support-1ms/worker-result.json"
        if not path.exists():
            self.skipTest("Saved post-separation native QP is not installed")
        result = read_receipt(path)["result"]
        problem = result["moves"][0]["terminal_observation"]["path_tracking"]["rejected_proposal"]["metadata"]["dynamics"]["qp_failure_diagnostics"]
        x, info = solve_qp(problem["matrix"], problem["target"], problem["inequalities"], problem["bounds"], max_iterations=80)
        self.assertLessEqual(info["relative_objective_gap_bound"], .01)
        self.assertTrue(np.all(np.asarray(problem["inequalities"]) @ x <= np.asarray(problem["bounds"]) + 1e-8))

    def test_next_saved_native_qp_is_polished_on_original_feasible_faces(self):
        from scripts.validate_functional_climbing import read_receipt
        path = NATIVE.parent / "macro1-autonomous-local-v1/campaigns/0006-certified-control/jobs/LF-support-1ms/worker-result.json"
        if not path.exists():
            self.skipTest("Next native QP is not installed")
        result = read_receipt(path)["result"]
        problem = result["moves"][0]["terminal_observation"]["path_tracking"]["rejected_proposal"]["metadata"]["dynamics"]["qp_failure_diagnostics"]
        x, info = solve_qp(problem["matrix"], problem["target"], problem["inequalities"], problem["bounds"], max_iterations=80)
        self.assertTrue(info["optimality_converged"])
        self.assertEqual(info["method"], "feasible_primal_active_set")
        self.assertTrue(np.all(np.asarray(problem["inequalities"]) @ x <= np.asarray(problem["bounds"]) + 1e-8))

    def test_saved_native_qp_boundary_exit_uses_the_same_feasible_certificate(self):
        from scripts.validate_functional_climbing import read_receipt
        path = NATIVE.parent / "macro1-autonomous-local-v1/campaigns/0012-restored-domain-control/jobs/LF-support-1ms/worker-result.json"
        if not path.exists():
            self.skipTest("Native QP boundary-exit observation is not installed")
        result = read_receipt(path)["result"]
        problem = result["moves"][0]["terminal_observation"]["path_tracking"]["rejected_proposal"]["metadata"]["dynamics"]["qp_failure_diagnostics"]
        x, info = solve_qp(problem["matrix"], problem["target"], problem["inequalities"], problem["bounds"], max_iterations=80)
        self.assertLessEqual(info["relative_objective_gap_bound"], .01)
        self.assertTrue(np.all(np.asarray(problem["inequalities"]) @ x <= np.asarray(problem["bounds"]) + 1e-8))

    def test_consolidated_proposal_is_non_authorizing_and_requires_actual_same_controller_parents(self):
        from pathlib import Path
        from dataclasses import asdict
        from scripts.validate_functional_climbing import read_json, validate_config, DYNAMICS_FIELDS
        config = read_json(Path(__file__).resolve().parents[1] / "configs/functional_climbing_dynamics_v1.json")
        validate_config(config)
        self.assertFalse(config["native_authorized"] or config["training_authorized"])
        self.assertEqual({k: asdict(DynamicsSpec())[k] for k in DYNAMICS_FIELDS}, DYNAMICS_FIELDS)
        self.assertEqual(len(config["jobs"]), 4)
        self.assertEqual(config["jobs"][-1]["min_pelvis_rise_m"], .07)
        self.assertEqual(len(config["jobs"][-1]["requires_success"]), 3)
        self.assertTrue(all(j["dynamics"] == DYNAMICS_FIELDS for j in config["jobs"]))
        revised = read_json(Path(__file__).resolve().parents[1] / "configs/functional_climbing_support_transfer_v2.json")
        validate_config(revised)
        self.assertTrue(all(not j["dynamics"]["force_schedule_hard"] and j["dynamics"]["support_bias_fraction"] == .5
                             for j in revised["jobs"]))
        stabilized = read_json(Path(__file__).resolve().parents[1] / "configs/functional_climbing_stabilized_contact_v3.json")
        validate_config(stabilized)
        self.assertTrue(all(j["dynamics"]["support_stabilization"] for j in stabilized["jobs"]))
        for old, new in zip(revised["jobs"], stabilized["jobs"]):
            self.assertEqual({k: v for k, v in old.items() if k != "dynamics"}, {k: v for k, v in new.items() if k != "dynamics"})
        hand = read_json(Path(__file__).resolve().parents[1] / "configs/functional_climbing_hand_comparison_v1.json")
        validate_config(hand)
        self.assertFalse(hand["native_authorized"] or hand["training_authorized"])
        self.assertEqual(len(hand["jobs"]), 1)
        self.assertEqual(hand["jobs"][0]["dynamics"], stabilized["jobs"][0]["dynamics"])
        self.assertEqual(hand["jobs"][0]["qualification_scope"], "prerequisite")
        self.assertEqual(hand["jobs"][0]["moves"], [["RIGHT_HAND", "reach_target"]])

    def test_qualifier_never_confuses_a_motor_guide_with_static_admission(self):
        from scripts.functional_climbing_support import _source_reference_valid
        old = dict(source_reference_admitted=True)
        new = dict(source_reference_admitted=False, source_motor_guide_valid=True,
                   controller_backend="native_response_whole_body_qp")
        self.assertTrue(_source_reference_valid(old))
        self.assertFalse(_source_reference_valid(old, dynamics=True))
        self.assertFalse(_source_reference_valid(new))
        self.assertTrue(_source_reference_valid(new, dynamics=True))

    def test_qp_constrained_corner_and_coupled_face(self):
        x, info = solve_qp(np.eye(2), (2., -1.), ((1., 0.), (-1., 0.), (0., -1.)), (1., 0., 0.))
        np.testing.assert_allclose(x, (1., 0.), atol=1e-8)
        self.assertLessEqual(info["primal_residual"], 1e-8)
        x, _ = solve_qp(np.eye(2), (2., 2.), ((1., 1.),), (1.,))
        np.testing.assert_allclose(x, (.5, .5), atol=1e-8)

    def test_qp_inconsistent_inequalities_fail_without_partial_commands(self):
        with self.assertRaises(ValueError):
            solve_qp(np.eye(1), (0.,), ((1.,), (-1.,)), (0., -1.), max_iterations=20)

    def test_qp_scaled_correlated_constraints_and_regularization(self):
        matrix = np.diag((1e3, 1., .1))
        target = matrix @ np.array((2., 2., 2.))
        a = np.array(((1., 1., 0.), (1., 1.000001, 0.), (0., 1., 1.), (-1., 0., 0.)))
        x, info = solve_qp(matrix, target, a, (1., 1.000001, 1., 0.))
        self.assertTrue(np.all(a @ x <= np.array((1., 1.000001, 1., 0.)) + 1e-8))
        self.assertLess(info["dual_stationarity"], 1e-6)

    def test_invalid_spec_values_and_scope_restore(self):
        for kwargs in ({"body_response_s": 0.}, {"qp_iterations": True}, {"refinements": 99},
                       {"trust_fraction": float("nan")}, {"motor_reserve_fraction": .5}, {"support_stabilization": 1}):
            with self.assertRaises(ValueError):
                DynamicsSpec(**kwargs)
        self.assertIsNone(current_dynamics())
        spec = DynamicsSpec()
        with self.assertRaises(RuntimeError), dynamics_scope(spec):
            self.assertIs(current_dynamics(), spec)
            raise RuntimeError("scope unwinds")
        self.assertIsNone(current_dynamics())


class RecordedWholeBodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (NATIVE / "jobs/LF-contact-1ms/functional-evidence.json").exists():
            raise unittest.SkipTest("Read-only native contact-control observations are not installed")
        cls.bundle, cls.data, cls.manager, cls.record, cls.raw_state = recorded_case()
        cls.model = cls.bundle.model
        cls.terminal = cls.record["moves"][0]["underlying_result"]["terminal_observation"]
        cls.frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                      for l, v in cls.raw_state["anchors"].items()}
        cls.base = mujoco.MjData(cls.model)
        mujoco.mj_copyData(cls.base, cls.model, cls.data)
        cls.capacities = dict(cls.manager.capacities)
        cls.qi = cls.model.jnt_qposadr[cls.model.actuator_trnid[:, 0]]
        cls.vi = cls.model.jnt_dofadr[cls.model.actuator_trnid[:, 0]]

    def setUp(self):
        mujoco.mj_copyData(self.data, self.model, self.base)
        self.manager.capacities.update(self.capacities)
        self.assertFalse(mujoco._nonphysical_entries["mj_step"][1].violations)

    def solve(self, **kwargs):
        return solve_whole_body(self.model, self.data, self.manager, self.frames, self.raw_state["anchor_root_qpos"],
            self.terminal["q_ref"], self.terminal["qd_ref"], **kwargs)

    def test_recorded_endpoint_brakes_body_and_momentum_with_actual_native_force_authority(self):
        result = self.solve(remaining_s=.027)
        self.assertTrue(result.feasible, result.reason)
        m = result.metadata
        self.assertLess(m["acceleration_objective_after"], m["acceleration_objective_before"])
        self.assertLess(m["root_acceleration"][1], 0.)
        self.assertLess(np.dot(m["angular_momentum"], m["angular_momentum_rate"]), 0.)
        self.assertLess(m["motor_utilization_max"], .98)
        self.assertLess(m["dynamics_balance_residual"], 1e-6)
        self.assertFalse(m["root_actuated"] or m["physical_success"] or m["future_stopping_certified"])
        self.assertEqual(m["integration_calls"], 0)

    def test_original_source_seed_has_an_admissible_full_dynamics_command(self):
        from boulder_v1.contact_motion import reference_frames
        self.data.qpos[:] = self.bundle.seed
        self.data.qvel[:] = 0.
        self.data.ctrl[:] = 0.
        result = solve_whole_body(self.model, self.data, self.manager,
            reference_frames(self.model, self.bundle.seed), self.bundle.seed[:7], self.bundle.seed,
            np.zeros(self.model.nv), stance_settled=False)
        self.assertTrue(result.feasible, result.reason)

    def test_saved_native_startup_settles_before_latching_patch_hold(self):
        from scripts.validate_functional_climbing import read_receipt
        from boulder_v1.contact_motion import reference_frames
        root = NATIVE.parent / "macro1-autonomous-local-v1/campaigns"
        path = root / "0010-contact-patch-control/jobs/LF-support-1ms/worker-result.json"
        if not path.exists():
            self.skipTest("Native source-settling observation is not installed")
        source = read_receipt(path)["result"]
        b, data, manager, record, state = recorded_case("LF-support-1ms", root / "0009-discrete-stance-control")
        self.assertEqual(record["fixture_inputs"]["model_xml_sha256"], source["fixture_inputs"]["model_xml_sha256"])
        mujoco.mj_setState(b.model, data, np.asarray(source["final_measurement"]["integration_state"]), mujoco.mjtState.mjSTATE_INTEGRATION)
        manager.capacities.update({Limb(l): h["capacity"] for l, h in source["final_measurement"]["contact_snapshot"]["hands"].items()})
        guide = np.asarray(source["literal_source"]["qpos"])
        before = _integration_state(b.model, data).tobytes()
        proposal = solve_whole_body(b.model, data, manager, reference_frames(b.model, guide), guide[:7],
            guide, np.zeros(b.model.nv), stance_settled=False,
            spec=replace(DynamicsSpec(**source["job"]["dynamics"]),
                motor_reserve_fraction=source["job"]["source_startup"]["motor_reserve_fraction"]))
        self.assertTrue(proposal.feasible, proposal.reason)
        self.assertFalse(proposal.metadata["stance_patch_hold_enabled"])
        self.assertEqual(_integration_state(b.model, data).tobytes(), before)

    def test_native_stance_points_have_explicit_no_slip_velocity_barriers(self):
        root = NATIVE.parent / "macro1-autonomous-local-v1/campaigns/0007-active-set-control"
        if not (root / "jobs/LF-support-1ms/functional-evidence.json").exists():
            self.skipTest("Native stance-slip observation is not installed")
        b, data, manager, record, state = recorded_case("LF-support-1ms", root, warmstart=True)
        raw = record["moves"][0]["underlying_result"]
        sample = raw["sparse_path_samples"][-2]
        with np.load(root / "jobs/LF-support-1ms/trajectory.npz", allow_pickle=False) as archive:
            index = int(np.argmin(np.abs(archive["time_s"] - sample["time_s"])))
            self.assertAlmostEqual(float(archive["time_s"][index]), sample["time_s"], places=8)
            for name in ("qpos", "qvel", "ctrl", "eq_active"):
                getattr(data, name)[:] = archive[name][index]
            data.time = float(archive["time_s"][index])
        intent = sample["path_tracking"]["reference_generation"]
        frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                  for l, v in intent["controller_targets"].items()}
        before = _integration_state(b.model, data).tobytes()
        proposal = solve_whole_body(b.model, data, manager, frames, intent["root_target"],
            sample["q_ref"], sample["qd_ref"], previous_frames=frames, moving=Limb.LEFT_FOOT,
            spec=DynamicsSpec(**record["job"]["dynamics"]))
        self.assertTrue(proposal.feasible, proposal.reason)
        self.assertGreaterEqual(proposal.metadata["support_contact_points"], 3)
        self.assertEqual(proposal.metadata["support_patch_guard_points"], 4)
        self.assertLessEqual(proposal.metadata["support_slip_velocity_bound_m_s"], .01 + 1e-9)
        lo, hi = proposal.metadata["predicted_stance_patch_gap_range_m"]
        self.assertGreaterEqual(lo, -.001 + 1e-6 - 1e-9)
        self.assertLessEqual(hi, 1e-6 + 1e-9)
        self.assertEqual(_integration_state(b.model, data).tobytes(), before)

    def test_saved_native_contact_mode_can_restore_optimizer_domain_without_relaxing_physics(self):
        root = NATIVE.parent / "macro1-autonomous-local-v1/campaigns/0011-readiness-patch-control"
        if not (root / "jobs/LF-support-1ms/functional-evidence.json").exists():
            self.skipTest("Native contact-mode boundary is not installed")
        b, data, manager, record, state = recorded_case("LF-support-1ms", root, warmstart=True)
        terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
        supplied = terminal["path_tracking"]["rejected_proposal"]["metadata"]
        frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                  for l, v in supplied["controller_targets"].items()}
        previous = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                    for l, v in state["task_frames"].items()}
        before = _integration_state(b.model, data).tobytes()
        proposal = solve_whole_body(b.model, data, manager, frames, supplied["root_target"],
            terminal["q_ref"], terminal["qd_ref"], previous_frames=previous, moving=Limb.LEFT_FOOT,
            spec=DynamicsSpec(**record["job"]["dynamics"]))
        self.assertTrue(proposal.feasible, proposal.reason)
        self.assertEqual(proposal.metadata["qp_feasibility_restorations"], 1)
        self.assertEqual(proposal.metadata["admitted_trust_radius"], 1.)
        self.assertLessEqual(proposal.metadata["motor_utilization_max"], .98 + 1e-8)
        self.assertLessEqual(proposal.metadata["support_slip_velocity_bound_m_s"], .01 + 1e-9)
        self.assertLess(proposal.metadata["dynamics_balance_residual"], 1e-6)
        self.assertEqual(_integration_state(b.model, data).tobytes(), before)

    def test_implicitfast_velocity_prediction_uses_modified_mass_without_stepping(self):
        result = self.solve()
        self.assertTrue(result.feasible, result.reason)
        scratch = mujoco.MjData(self.model)
        mujoco.mj_copyData(scratch, self.model, self.data)
        scratch.ctrl[:] = np.asarray(result.torques_Nm) / self.model.actuator_gear[:, 0]
        mujoco.mj_forward(self.model, scratch)
        mass = np.empty((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, scratch, mass)
        acceleration = np.asarray(result.metadata["integration_acceleration"])
        dt = float(self.model.opt.timestep)
        np.testing.assert_allclose((mass + dt * np.diag(self.model.dof_damping)) @ acceleration,
            mass @ np.asarray(result.qacc), atol=1e-9)
        np.testing.assert_allclose(result.metadata["predicted_next_velocity"], self.data.qvel + dt * acceleration, atol=1e-12)
        self.assertGreater(np.linalg.norm(acceleration - result.qacc), 1e-8)

    def test_support_stabilization_requires_braking_authority_without_a_phase_deadline(self):
        velocity = np.array((.03, 0., 0., 0., 0., 0.))
        acceleration = np.array((.01, 0., 0., 0., 0., 0.))
        result = self.solve(spec=DynamicsSpec(support_stabilization=True),
            root_velocity_target=velocity, root_acceleration_target=acceleration)
        self.assertTrue(result.feasible, result.reason)
        self.assertTrue(result.metadata["continuous_braking"])
        horizon = result.metadata["instantaneous_stop_horizon_s"]
        error = self.data.qvel + horizon * np.asarray(result.metadata["integration_acceleration"])
        error[:6] -= velocity + horizon * acceleration
        transport = np.asarray(result.metadata["kinematic_velocity_intent"])
        np.testing.assert_allclose(transport[:6], velocity, atol=1e-8)
        self.assertGreater(np.max(np.abs(transport[self.vi])), .01)
        error[self.vi] -= transport[self.vi]
        self.assertLessEqual(np.linalg.norm(error[:3]), .02 + 1e-9)
        self.assertLessEqual(np.linalg.norm(error[3:6]), .05 + 1e-9)
        self.assertLessEqual(np.max(np.abs(error[self.vi])), .1 + 1e-9)
        self.assertFalse(self.solve().metadata["continuous_braking"])

    def test_saved_native_braking_faces_use_phase_consistent_error_bounds(self):
        for name in ("0014-support-stabilized-control", "0015-braking-reserved-control", "0016-adaptive-braking-control",
                     "0017-phase-consistent-control"):
            root = NATIVE.parent / "macro1-autonomous-local-v1/campaigns" / name
            if not (root / "jobs/LF-support-1ms/functional-evidence.json").exists():
                self.skipTest("Native braking-face observation is not installed")
            b, data, manager, record, state = recorded_case("LF-support-1ms", root, warmstart=True)
            terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
            supplied = terminal["path_tracking"]["rejected_proposal"]["metadata"]
            frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                      for l, v in supplied["controller_targets"].items()}
            previous = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                        for l, v in state["task_frames"].items()}
            intent = terminal["load_intent"]
            guide = RootReferenceGuide(**state["root_guide"])
            dt = float(b.model.opt.timestep)
            poses = [np.asarray(terminal["q_ref"]).copy() for _ in range(3)]
            for index, pose in enumerate(poses):
                pose[:7] = guide.at(data.time + index * dt)
            v0, v1 = np.zeros(b.model.nv), np.zeros(b.model.nv)
            mujoco.mj_differentiatePos(b.model, v0, dt, poses[0], poses[1])
            mujoco.mj_differentiatePos(b.model, v1, dt, poses[1], poses[2])
            before = _integration_state(b.model, data).tobytes()
            proposal = solve_whole_body(b.model, data, manager, frames, supplied["root_target"],
                terminal["q_ref"], terminal["qd_ref"], previous_frames=previous, moving=Limb.LEFT_FOOT,
                moving_weight=intent["moving_weight"], moving_normal_force_N=intent["moving_normal_force_target_N"],
                moving_support_required=intent["moving_weight"] > .05,
                root_velocity_target=v0[:6], root_acceleration_target=(v1[:6] - v0[:6]) / dt,
                spec=DynamicsSpec(**record["job"]["dynamics"]))
            self.assertTrue(proposal.feasible, proposal.reason)
            future = data.qvel + .25 * np.asarray(proposal.metadata["integration_acceleration"])
            future[6:] -= np.asarray(proposal.metadata["kinematic_velocity_intent"])[6:]
            self.assertLessEqual(np.max(np.abs(future[6:])), .1 + 1e-9)
            self.assertEqual(proposal.metadata["braking_hinge_numerical_reserve_rad_s"], 1e-6)
            self.assertEqual(proposal.metadata["braking_hinge_scope"], "World-task velocity error")
            self.assertLessEqual(np.max(np.abs(proposal.metadata["predicted_next_velocity"][6:])), 1.)
            self.assertEqual(proposal.metadata["support_patch_guard_points"], 8)
            self.assertEqual(proposal.metadata["support_persistent_patch_guard_points"], 4)
            self.assertEqual(proposal.metadata["transitioning_contact_prediction_horizon_s"], .001)
            if name.startswith("0017"):
                self.assertGreater(proposal.metadata["braking_error_model_resets"], 0)
            self.assertEqual(_integration_state(b.model, data).tobytes(), before)

    def test_saved_native_warmstart_refines_without_changing_live_state_or_solver_settings(self):
        root = NATIVE.parent / "macro1-autonomous-local-v1/campaigns/0002-support-transfer"
        if not (root / "jobs/LF-support-1ms/functional-evidence.json").exists():
            self.skipTest("Native support-transfer endpoint is not installed")
        b, data, manager, record, state = recorded_case("LF-support-1ms", root, warmstart=True)
        terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
        rejected = terminal["path_tracking"]["rejected_proposal"]["metadata"]
        frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                  for l, v in rejected["controller_targets"].items()}
        previous = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
                    for l, v in state["task_frames"].items()}
        before = _integration_state(b.model, data).tobytes()
        options = rejected["dynamics"]
        proposal = solve_whole_body(b.model, data, manager, frames, rejected["root_target"],
            terminal["q_ref"], terminal["qd_ref"], previous_frames=previous, moving=Limb.LEFT_FOOT,
            moving_weight=terminal["load_intent"]["moving_weight"], moving_support_required=True,
            moving_normal_force_N=terminal["load_intent"]["moving_normal_force_target_N"],
            root_velocity_target=options["root_velocity_target"], root_acceleration_target=options["root_acceleration_target"],
            spec=DynamicsSpec(**record["job"]["dynamics"]))
        self.assertTrue(proposal.feasible, proposal.reason)
        self.assertGreater(proposal.metadata["numerical_restarts"], 0)
        self.assertLess(proposal.metadata["dynamics_balance_residual"], 1e-6)
        self.assertEqual(_integration_state(b.model, data).tobytes(), before)
        self.assertEqual(b.model.opt.tolerance, 1e-10)
        self.assertEqual(b.model.opt.iterations, 100)

    def test_dynamic_session_is_explicit_and_requires_contact_history(self):
        from boulder_v1.climbing_skills import NativeClimbingSession
        from boulder_v1.contact_reference import ContactContinuationSpec
        with self.assertRaises(ValueError):
            NativeClimbingSession(dynamics=DynamicsSpec())
        session = NativeClimbingSession(dynamics=DynamicsSpec(),
            foot_path=FootPathSpec(tracking_mode="contact", support_coverage="all"),
            reference_continuation=ContactContinuationSpec())
        self.assertFalse(session.initialized)
        self.assertIsInstance(session.dynamics, DynamicsSpec)

    def test_query_preserves_complete_live_state_derived_arrays_model_and_capacity_history(self):
        before = _integration_state(self.model, self.data).tobytes()
        derived = [getattr(self.data, n).copy() for n in ("qacc", "qfrc_actuator", "qfrc_constraint", "qacc_warmstart")]
        model = [getattr(self.model, n).copy() for n in ("eq_data", "actuator_gear", "actuator_ctrlrange", "geom_friction")]
        result = self.solve()
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(_integration_state(self.model, self.data).tobytes(), before)
        for name, original in zip(("qacc", "qfrc_actuator", "qfrc_constraint", "qacc_warmstart"), derived):
            np.testing.assert_array_equal(getattr(self.data, name), original)
        for name, original in zip(("eq_data", "actuator_gear", "actuator_ctrlrange", "geom_friction"), model):
            np.testing.assert_array_equal(getattr(self.model, name), original)
        self.assertEqual(self.manager.capacities, self.capacities)

    def test_total_torque_application_does_not_add_another_pd_term(self):
        result = self.solve()
        self.assertTrue(result.feasible, result.reason)
        command = apply_dynamics_command(self.model, self.data, self.terminal["q_ref"], result)
        np.testing.assert_allclose(command.commanded_Nm, result.torques_Nm, atol=1e-12)
        np.testing.assert_allclose(self.data.ctrl * self.model.actuator_gear[:, 0], result.torques_Nm, atol=1e-12)
        self.assertFalse(any(command.saturated))
        self.assertFalse(any(command.stiffness_Nm_rad) or any(command.damping_Nms_rad))
        self.assertFalse(self.data.qfrc_applied.any() or self.data.xfrc_applied.any())

    def test_forged_failed_or_oversized_total_torque_is_atomic(self):
        original = self.data.ctrl.copy()
        for proposal in (DynamicsCommand(False, "unresolved"), DynamicsCommand(True, "forged", (1e12,) * self.model.nu)):
            with self.assertRaises(ValueError):
                apply_dynamics_command(self.model, self.data, self.terminal["q_ref"], proposal)
            np.testing.assert_array_equal(self.data.ctrl, original)

    def test_invalid_clock_external_force_and_grasp_activation_fail_closed(self):
        self.assertFalse(self.solve(remaining_s=.0001).feasible)
        self.data.qfrc_applied[0] = 1.
        result = self.solve()
        self.assertFalse(result.feasible)
        self.assertEqual(result.torques_Nm, ())
        self.data.qfrc_applied[0] = 0.
        self.data.eq_active[:] = False
        self.assertFalse(self.solve().feasible)

    def test_exhausted_grips_are_not_replaced_by_fabricated_support(self):
        self.manager.capacities.update({l: 0. for l in self.capacities})
        result = self.solve()
        self.assertFalse(result.feasible)
        self.assertEqual(result.torques_Nm, ())

    def test_small_unload_changes_use_native_reactions_not_free_force_variables(self):
        normals = []
        for weight in (1., .99, .98):
            result = self.solve(moving=Limb.LEFT_FOOT, moving_weight=weight,
                moving_normal_force_N=weight * 352.717121)
            self.assertTrue(result.feasible, result.reason)
            normals.append(result.metadata["predicted_forces_world_N"]["LEFT_FOOT"][2])
        self.assertLess(normals[-1], normals[0])
        self.assertLessEqual(normals[-1], .98 * 352.717121 + 1e-3)

    def test_optional_zero_force_contact_does_not_require_a_positive_friction_margin(self):
        from boulder_v1.contact_ik import solve_foot_reference
        from boulder_v1.contact_motion import reference_frames
        # Counterfactual static pose only; no physical liftoff event is produced.
        frame = reference_frames(self.model, self.data.qpos)[Limb.LEFT_FOOT]
        raised = Frame(tuple(np.asarray(frame.position) + .01 * np.asarray(frame.normal)), frame.rotation)
        solved = solve_foot_reference(self.model, self.data.qpos, Limb.LEFT_FOOT, raised)
        self.assertTrue(solved.converged)
        self.data.qpos[:] = solved.qpos
        self.data.qvel[:] = 0.
        self.data.ctrl[:] = 0.
        frames = reference_frames(self.model, self.data.qpos)
        result = solve_whole_body(self.model, self.data, self.manager, frames, self.data.qpos[:7], self.data.qpos,
            np.zeros(self.model.nv), supports=self.state().contact_ids, moving=Limb.LEFT_FOOT, moving_weight=0., moving_normal_force_N=0.)
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(result.metadata["predicted_forces_world_N"]["LEFT_FOOT"], (0., 0., 0.))

    def test_force_trajectory_is_not_a_physical_upper_capacity_in_soft_mode(self):
        result = self.solve(moving=Limb.LEFT_FOOT, moving_weight=.5, moving_normal_force_N=100.,
            spec=DynamicsSpec(force_schedule_hard=False))
        self.assertTrue(result.feasible, result.reason)
        self.assertFalse(result.metadata["force_schedule_hard"])
        self.assertTrue(result.metadata["hard_force_and_actuator_limits"])
        self.assertLessEqual(result.metadata["motor_utilization_max"], .98 + 1e-8)

    def test_support_body_trajectory_is_phase_authored_bounded_and_does_not_adopt_state(self):
        from boulder_v1.whole_body_control import support_transfer_guide
        before = _integration_state(self.model, self.data).tobytes()
        start = tuple(self.raw_state["anchor_root_qpos"])
        guide = support_transfer_guide(self.model, self.data, self.manager, Limb.LEFT_FOOT, (start,), .001, 2., .5)
        self.assertEqual(guide.roots[0], start)
        self.assertGreater(guide.roots[-1][0], start[0])
        self.assertEqual(guide.roots[-1][2], start[2])
        speed = np.linalg.norm(np.diff(np.asarray(guide.roots)[:, :3], axis=0), axis=1) / .001
        self.assertLessEqual(np.max(speed), .08 + 1e-8)
        self.assertEqual(_integration_state(self.model, self.data).tobytes(), before)

    def test_dynamic_reference_is_guide_intent_not_a_static_contact_admission(self):
        from boulder_v1.whole_body_control import dynamics_reference
        guide = dynamics_reference(self.model, self.terminal["q_ref"], self.state().contact_ids,
            self.raw_state["anchor_root_qpos"])
        self.assertFalse(guide.admitted)
        np.testing.assert_array_equal(np.asarray(guide.qpos)[self.qi], np.asarray(self.terminal["q_ref"])[self.qi])
        self.assertEqual(guide.residuals, ())

    def test_preparation_uses_separate_geometric_seed_without_adopting_it(self):
        from boulder_v1.whole_body_control import dynamics_reference, geometric_planning_reference
        from boulder_v1.whole_body_motion import WholeBodyMotion, prepare_whole_body, reference_frames
        from boulder_v1.static_state import StaticReference
        guide = dynamics_reference(self.model, self.terminal["q_ref"], self.state().contact_ids,
            self.raw_state["anchor_root_qpos"])
        before = _integration_state(self.model, self.data).tobytes()
        with dynamics_scope(DynamicsSpec()):
            geometry = geometric_planning_reference(self.model, self.bundle.scene, self.bundle.profile, guide)
            root, _ = reference_frames(self.model, geometry.qpos)
            motion = WholeBodyMotion(root, {n: geometry.target_pose[n] for n in ("waist_yaw", "waist_pitch", "waist_roll")},
                prepare_s=.2, reference_mode="timed")
            _, path, _ = prepare_whole_body(self.model, self.bundle.scene, self.bundle.profile, guide, motion)
        self.assertIsInstance(geometry, StaticReference)
        self.assertTrue(path)
        self.assertFalse(guide.admitted)
        np.testing.assert_array_equal(np.asarray(guide.qpos)[self.qi], np.asarray(self.terminal["q_ref"])[self.qi])
        self.assertEqual(_integration_state(self.model, self.data).tobytes(), before)

    def test_dynamics_continuation_preserves_history_without_old_capture_fk_gates(self):
        from boulder_v1.contact_motion import reference_frames
        from boulder_v1.contact_reference import ContactContinuationSpec
        from boulder_v1.whole_body_control import plan_dynamics_continuation, bind_dynamics_continuation
        state = self.state()
        # A synthetic task endpoint on the existing measured pose, NOT native acquisition.
        target = reference_frames(self.model, self.data.qpos)[Limb.RIGHT_HAND]
        plan = plan_dynamics_continuation(self.model, self.data.qpos, state, dt=.001,
            spec=ContactContinuationSpec(), phase="capture", moving=Limb.RIGHT_HAND, target=target)
        self.assertTrue(plan.feasible, plan.reason)
        self.assertEqual(plan.qpos[0], state.q_ref)
        self.assertEqual(plan.qd_ref[0], state.qd_ref)
        self.assertFalse(any(plan.qd_ref[-1]))
        self.assertEqual(plan.task_frames[0], state.anchors)
        self.assertEqual(plan.task_frames[-1][Limb.RIGHT_HAND], target)
        bind_dynamics_continuation(self.model, state, plan, 1, "CAPTURE", .001)
        bad_frames = list(plan.task_frames)
        bad_frames[1] = {**bad_frames[1], Limb.RIGHT_HAND: target}
        forged = replace(plan, task_frames=tuple(bad_frames))
        with self.assertRaises(ValueError):
            bind_dynamics_continuation(self.model, state, forged, 1, "CAPTURE", .001)
        with self.assertRaises(ValueError):
            bind_dynamics_continuation(self.model, state, plan, 2, "CAPTURE", .001)

    def test_actuation_keeps_existing_runtime_instrumentation_visible(self):
        from boulder_v1 import runtime
        with patch.object(runtime, "compute_pose_control", wraps=runtime.compute_pose_control) as tap:
            result = self.solve()
            self.assertTrue(result.feasible, result.reason)
            apply_dynamics_command(self.model, self.data, self.terminal["q_ref"], result)
        self.assertEqual(sum(call.args[1] is self.data for call in tap.call_args_list), 1)

    def test_frozen_normal_force_target_does_not_compound_with_current_load(self):
        target = .98 * 352.717121
        first = self.solve(moving=Limb.LEFT_FOOT, moving_weight=.98, moving_normal_force_N=target)
        self.assertTrue(first.feasible, first.reason)
        apply_dynamics_command(self.model, self.data, self.terminal["q_ref"], first)
        second = self.solve(moving=Limb.LEFT_FOOT, moving_weight=.98, moving_normal_force_N=target)
        self.assertTrue(second.feasible, second.reason)
        a = first.metadata["predicted_forces_world_N"]["LEFT_FOOT"][2]
        b = second.metadata["predicted_forces_world_N"]["LEFT_FOOT"][2]
        self.assertLess(abs(a - b), .01)
        self.assertLessEqual(b, target + 1e-6)

    def test_new_controller_source_preflight_cannot_authorize_or_dispatch(self):
        from pathlib import Path
        from scripts.validate_functional_climbing import read_json
        from scripts.functional_climbing_support import preflight_job
        for config in ("functional_climbing_dynamics_v1.json", "functional_climbing_stabilized_contact_v3.json"):
            job = read_json(Path(__file__).resolve().parents[1] / "configs" / config)["jobs"][0]
            result = preflight_job(job, baseline_only=True, controller_source_sha256="a" * 64)
            self.assertTrue(result["complete"], result["gaps"])
            self.assertTrue(result["dynamics_source_command"]["feasible"], result["dynamics_source_command"]["reason"])
            self.assertFalse(result["native_dispatch_ready"] or result["physical_success"])
            self.assertEqual(result["native_steps"], 0)

    def test_standalone_hand_preflight_never_dispatches_to_the_foot_planner(self):
        from pathlib import Path
        from scripts.validate_functional_climbing import read_json
        from scripts.functional_climbing_support import preflight_job
        job = read_json(Path(__file__).resolve().parents[1] / "configs/functional_climbing_hand_comparison_v1.json")["jobs"][0]
        with patch("scripts.functional_climbing_support._assess_path", side_effect=AssertionError("Hand-only preflight called foot planner")):
            result = preflight_job(job, baseline_only=False, controller_source_sha256="a" * 64)
        self.assertTrue(result["complete"], result["gaps"])
        self.assertTrue(result["native_dispatch_ready"], result["gaps"])
        self.assertEqual(result["nominal_geometry"]["hand_task_samples"], 32)
        self.assertNotIn("foot", result["nominal_geometry"])
        self.assertFalse(result["physical_success"])
        self.assertEqual((result["native_steps"], result["native_episodes"]), (0, 0))

    def state(self, *, locked=False):
        return ContactReferenceState(tuple(self.terminal["q_ref"]),
            (0.,) * self.model.nv if locked else tuple(self.terminal["qd_ref"]), self.frames,
            {Limb(l): h for l, h in self.terminal["declared_support_contacts"].items()},
            tuple(self.raw_state["anchor_root_qpos"]), float(self.data.time), 2., accepted_index=973,
            generation_root_qpos=tuple(self.raw_state["generation_root_qpos"]), locked=locked,
            motor_torque_Nm=tuple(self.data.ctrl * self.model.actuator_gear[:, 0]))

    def test_both_limb_adapters_preserve_guides_and_only_propose_history(self):
        for moving in (Limb.LEFT_FOOT, Limb.RIGHT_HAND):
            state = self.state()
            before = _integration_state(self.model, self.data).tobytes()
            with dynamics_scope(DynamicsSpec()), patch("boulder_v1.reference_control.project_reference", side_effect=AssertionError("Old knot projector must not run")):
                sample = sample_contact_reference(self.model, self.data.qpos, state, moving,
                    self.frames[moving], state.q_ref, dt=.001, spec=FootPathSpec(tracking_mode="contact", support_coverage="all"),
                    phase="SOURCE_STABILIZE", time_s=float(self.data.time),
                    allowed_pairs=[(l.value.lower() + "_geom", "geom_" + h) for l, h in state.contact_ids.items()],
                    dynamics_data=self.data, dynamics_manager=self.manager)
            self.assertTrue(sample.feasible, sample.reason)
            self.assertEqual(state.accepted_index, 973)
            self.assertEqual(sample.governor_state.accepted_index, 974)
            self.assertEqual(sample.governor_state.time_s, state.time_s + .001)
            self.assertLessEqual(np.max(np.abs(sample.qd_ref)), .5 + 1e-10)
            self.assertLessEqual(np.max(np.abs((np.asarray(sample.qd_ref) - state.qd_ref) / .001)), 2. + 1e-7)
            self.assertEqual(_integration_state(self.model, self.data).tobytes(), before)

    def test_locked_posture_guide_stays_exact_while_torque_controls_body(self):
        state = self.state(locked=True)
        with dynamics_scope(DynamicsSpec()):
            sample = sample_contact_reference(self.model, self.data.qpos, state, Limb.LEFT_FOOT,
                self.frames[Limb.LEFT_FOOT], state.q_ref, dt=.001,
                spec=FootPathSpec(tracking_mode="contact", support_coverage="all"), phase="SETTLE",
                time_s=float(self.data.time), allowed_pairs=[(l.value.lower() + "_geom", "geom_" + h) for l, h in state.contact_ids.items()],
                locked=True, dynamics_data=self.data, dynamics_manager=self.manager)
        self.assertTrue(sample.feasible, sample.reason)
        self.assertEqual(sample.q_ref, state.q_ref)
        self.assertEqual(sample.qd_ref, state.qd_ref)
        self.assertTrue(sample.governor_state.locked)
        self.assertTrue(sample.governor_state.motor_torque_Nm)
