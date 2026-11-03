"""Fast declared-case/tap tests plus an explicitly selectable heavy native suite.

Fast: python -m unittest tests.test_evaluation_support.CaseTests \
    tests.test_evaluation_support.QualityMeterTests \
    tests.test_evaluation_support.DeclaredTransportTests -v
Heavy (two complete ON/OFF comparisons, no training):
    python -m unittest tests.test_evaluation_support.NativeQualityEquivalenceTests -v
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from scripts import evaluation_support as evaluation
from scripts import ppo_pilot_support as pilot
from boulder_v1.fatigue import HandFatigueState
from boulder_v1.grasp import ContactSnapshot, HandGraspState
from boulder_v1.pretraining import SCOPE_A, scope_cases
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.static_state import ReadinessEvidence, _integration_state
from boulder_v1.support import FootContact, FootSupportState


def declaration(**profile):
    return {"id": "held-out-example", "category": "grip_interpolation", "scope": "held_out",
            "profile": {"name": "declared", **profile}, "task": {"left_quality": .8, "right_quality": .6}}


class StubNative(gym.Env):
    def __init__(self, profile, **kwargs):
        self.profile, self.kwargs = profile, kwargs
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(0., 1., (1,), dtype=np.float32)
        self.wait_action = 1
        self.result = (np.zeros(1, dtype=np.float32), 1., False, True, {"termination_reason": "ACTION_BUDGET"})

    def step(self, action):
        return self.result

    def reset(self, **kwargs):
        return self.result[0], {"observation_schema_version": 2}

    def action_masks(self):
        return np.ones(2, dtype=bool)

    def action_index(self, limb, target):
        return 0


class CaseTests(unittest.TestCase):
    def test_partial_and_full_profile_and_case_are_immutable(self):
        value = declaration(grip_capacity=630., grip_fatigue_rate=.03, grip_recovery_rate=.08)
        case = evaluation.EvaluationCase.from_dict(value)
        self.assertEqual(case.name, value["id"])
        self.assertEqual(case.task_name, case.name)
        self.assertEqual(case.profile.grip_capacity, 630.)
        self.assertEqual(case.profile.torso_length, ClimberProfile("base").torso_length)
        value["profile"]["grip_capacity"] = 1.
        value["task"]["left_quality"] = .1
        self.assertEqual(case.profile.grip_capacity, 630.)
        self.assertEqual(case.task.left_quality, .8)
        full = declaration()
        full["profile"] = case.profile.to_dict()
        full["task"] = {"left_quality": .8, "right_quality": .6}
        self.assertEqual(evaluation.EvaluationCase.from_dict(full), case)
        for obj, name, value in ((case, "id", "other"), (case.profile, "name", "other"), (case.task, "left_quality", .2)):
            with self.assertRaises(FrozenInstanceError):
                setattr(obj, name, value)

    def test_only_grip_and_rates_vary_at_baseline_geometry_mass_rom_motor_power(self):
        variable = {"name", "grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"}
        baseline = ClimberProfile("baseline")
        for field in fields(baseline):
            if field.name not in variable:
                with self.subTest(field=field.name), self.assertRaisesRegex(ValueError, field.name):
                    evaluation.EvaluationCase.from_dict(declaration(**{field.name: getattr(baseline, field.name) * 1.01}))
        for key, values in {"grip_capacity": (0., -1., True, float("inf")),
                            "grip_fatigue_rate": (-1., float("nan"), True),
                            "grip_recovery_rate": (-1., float("inf"))}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    evaluation.EvaluationCase.from_dict(declaration(**{key: value}))
        for quality in (0., -1., 1.1, True, float("nan"), float("inf")):
            value = declaration()
            value["task"]["left_quality"] = quality
            with self.assertRaises(ValueError):
                evaluation.EvaluationCase.from_dict(value)

    def test_declaration_is_explicit_and_never_extends_scope_a(self):
        before = tuple(scope_cases())
        for key, replacement in (("scope", "A"), ("id", ""), ("category", ""), ("task", {}), ("profile", "old/output.json")):
            with self.subTest(key=key), self.assertRaises((ValueError, TypeError)):
                evaluation.EvaluationCase.from_dict(declaration() | {key: replacement})
        with self.assertRaises(ValueError):
            evaluation.EvaluationCase.from_dict(declaration() | {"oracle": True})
        self.assertEqual(tuple(scope_cases()), before)
        self.assertEqual(len(SCOPE_A.case_index), 9)

    def test_factory_constructs_own_case_and_original_schema_budget_without_source_run(self):
        case = evaluation.EvaluationCase.from_dict(declaration())
        with patch.object(evaluation, "BoulderEnv", StubNative):
            env = evaluation.DeclaredEvaluationEnv(case, meter=False)
            self.addCleanup(env.close)
            self.assertIsNot(env.case, case)
            self.assertEqual(env.case, case)
            first = env.case
            child = env._make_env(0)
            self.assertIsNot(child.case, first)
            self.assertEqual(child.case, first)
            self.assertIs(child.unwrapped.profile, child.case.profile)
            self.assertIs(child.unwrapped.kwargs["task"], child.case.task)
            self.assertEqual(child.unwrapped.kwargs, dict(task=case.task, execution_mode="training", fatigue_enabled=True,
                             timestep=.002, max_actions=12, max_time_s=120., record_samples=False))
            self.assertIs(env.observation_space, env.env.observation_space)
            self.assertIsNone(env.quality)
            self.assertEqual(env.wait_action, 1)
            self.assertEqual(env.action_index(Limb.RIGHT_HAND, "target"), 0)
            np.testing.assert_array_equal(child.action_masks(), [True, True])

    def test_only_intrinsic_budget_truncations_become_terminal(self):
        with patch.object(evaluation, "BoulderEnv", StubNative):
            child = evaluation._DeclaredBudgetEnv(evaluation.EvaluationCase.from_dict(declaration()))
        for reason, native_term, native_trunc in (("ACTION_BUDGET", False, True), ("TIME_BUDGET", False, True),
                ("EXTERNAL_LIMIT", False, True), ("PHYSICAL_FAILURE", True, False), ("GOAL", True, False)):
            native = child.unwrapped
            native.result = (native.result[0], 3.5, native_term, native_trunc, {"termination_reason": reason})
            observation, reward, terminated, truncated, info = child.step(0)
            budget = reason in ("ACTION_BUDGET", "TIME_BUDGET")
            self.assertIs(observation, native.result[0])
            self.assertEqual(reward, 3.5)
            self.assertEqual((terminated, truncated), (native_term or budget, native_trunc and not budget))
            self.assertEqual((info["native_terminated"], info["native_truncated"]), (native_term, native_trunc))
            self.assertEqual(info["training_scope"], "held_out")
            self.assertEqual(info["scope_case"], child.case.name)
            self.assertEqual(info["discount_contract"], "ordinary_per_action")

    def test_timestep_rejected_before_either_constructor_can_build_native_model(self):
        case = evaluation.EvaluationCase.from_dict(declaration())
        with patch.object(evaluation, "BoulderEnv", side_effect=AssertionError("No construction")) as native:
            for value in (True, False, None, ".001", .003, .0005, float("nan"), float("inf"), [.001]):
                for factory in (evaluation._DeclaredBudgetEnv, evaluation.DeclaredEvaluationEnv):
                    with self.subTest(value=value, factory=factory), self.assertRaises(ValueError):
                        factory(case, timestep=value)
            native.assert_not_called()

    def test_one_ms_constructor_and_reset_reconstruct_requested_model_case_and_meter(self):
        from tests.test_strategy_support import AuditedSession
        case = evaluation.EvaluationCase.from_dict(declaration(grip_capacity=613., grip_fatigue_rate=.037))
        with AuditedSession(case) as session:
            env = evaluation.DeclaredEvaluationEnv(case, timestep=.001)
            self.addCleanup(env.close)
            initial, initial_meter = env.env.unwrapped, env.meter
            self.assertEqual(initial.model.opt.timestep, .001)
            self.assertEqual(initial.profile.grip_capacity, 613.)
            for seed in (31, 32):
                _, info = env.reset(seed=seed)
                base = env.env.unwrapped
                self.assertIsNot(base, initial)
                self.assertIsNot(env.meter, initial_meter)
                self.assertEqual(base.timestep, .001)
                self.assertEqual(base.model.opt.timestep, .001)
                self.assertEqual(base.profile, case.profile)
                self.assertEqual(env.case.task, case.task)
                self.assertEqual(info["pilot"]["source_native_steps"], 2000)
                self.assertEqual(info["quality"]["source"]["native_intervals"], 2000)
                self.assertEqual(info["quality"]["source"]["fatigue_updates"], 2000)
                self.assertEqual(info["quality"]["actions"]["native_intervals"], 0)
                initial, initial_meter = base, env.meter
            self.assertTrue(all(base.closed for base in session.created[:-1]))


def foot(hold, *, supporting=True, slipping=False):
    contact = FootContact(hold, "shoe", "geom_" + hold, (0., 0., 0.), (0., 0., 1.), (0., 0., 10.),
                          10., 0., 0., 1., 0., 1., 1., True)
    return FootSupportState(contacting=True, supporting=supporting, slipping=slipping, normal_force=10.,
                            support_regions=(hold,), support_surfaces=("geom_" + hold,), contacts=(contact,))


class SyntheticSession(gym.Env):
    """Noncontiguous actuator DOFs catch accidental qpos/velocity indexing."""

    def __init__(self):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.5), actuator_trnid=np.array([[2, -1], [1, -1]]),
            jnt_type=np.array([0, 3, 3]), jnt_dofadr=np.array([0, 8, 6]),
            actuator_gear=np.array([[10.], [20.]]), actuator_ctrlrange=np.array([[-1., 1.], [-1., 1.]]),
            joint=lambda j: SimpleNamespace(name={2: "hip", 1: "elbow"}[j]))
        self.data = SimpleNamespace(time=0., qvel=np.zeros(9), qacc=np.zeros(9), ctrl=np.zeros(2),
            qfrc_actuator=np.zeros(9), qfrc_applied=np.zeros(9), xfrc_applied=np.zeros((1, 6)),
            warning=[SimpleNamespace(number=0)])
        self.scene, self.profile = object(), ClimberProfile("synthetic")
        self.reference = SimpleNamespace(contact_intent={l: l.value.lower() for l in Limb})
        self.last_transfer = None
        self.manager = SimpleNamespace(model=self.model, data=self.data, profile=self.profile, scene=self.scene,
            foot_sensor=evaluation.FootSupportSensor(), states={l: HandFatigueState() for l in evaluation.HANDS})
        self.manager.fatigue_snapshot = lambda: dict(self.manager.states)
        self.feet = {l: foot(l.value.lower()) for l in evaluation.FEET}
        self.hands = {l: HandGraspState(True, l.value.lower(), (10., 0., 0.), 10., 100., 90., True, True)
                      for l in evaluation.HANDS}
        self.desired, self.applied, self.velocity = [5., -8.], [2., -4.], np.zeros(9)
        self.readiness = ReadinessEvidence(True, .75, time=.5)


class SyntheticMotorSession(SyntheticSession, evaluation.motor_env.MotorEnv):
    """Exercise MotorEnv's real read-only goal/intent API with no native model."""

    def __init__(self):
        SyntheticSession.__init__(self)
        self.mode, self._move_index, self._task_moves = "route", 0, 4
        self._contacts = dict(self.reference.contact_intent)


class QualityMeterTests(unittest.TestCase):
    def setUp(self):
        self.base = SyntheticSession()
        self.meter = evaluation.QualityMeter(self.base)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.calls = Counter()

        def control(model, data, *args, **kwargs):
            self.calls["control"] += 1
            desired, limits = np.array(self.base.desired), np.array([10., 20.])
            commanded = np.clip(desired, -limits, limits)
            data.ctrl[:] = commanded / limits
            return runtime_command(desired, commanded, limits)

        def native_step(model, data):
            self.calls["step"] += 1
            data.qvel[:] = self.base.velocity
            data.qacc[:] = 7.
            data.qfrc_actuator[[6, 8]] = self.base.applied
            data.time += model.opt.timestep

        def complete(manager, before, *, applied_data):
            self.calls["complete"] += 1
            manager.states = {l: HandFatigueState(.9, h.active, h.region_id, 100., .1, 90. if h.active else None,
                10. if h.active else 0., manager.states[l].step_count + 1, applied_data.time,
                "applied_preintegration_solve" if h.active else "detached_recovery", before, .5)
                for l, h in self.base.hands.items()}

        def snapshot(manager):
            self.calls["snapshot"] += 1
            return ContactSnapshot(manager.data.time, "physical", self.base.hands, self.base.feet, {}, ())

        def measure(sensor, model, data, scene, *, fresh=True):
            self.calls["feet"] += 1
            return self.base.feet

        def readiness(tracker, before):
            self.calls["readiness"] += 1
            return self.base.readiness

        for module in (evaluation.runtime, evaluation.static_control, evaluation.single_hand, evaluation.foot_transfer,
                       evaluation.rl_env, evaluation.motor_env):
            self.stack.enter_context(patch.object(module, "compute_pose_control", control))
        for owner, name, replacement in ((mujoco, "mj_step", native_step),
                (evaluation.GraspManager, "completed_native_step", complete),
                (evaluation.GraspManager, "contact_snapshot", snapshot),
                (evaluation.FootSupportSensor, "measure", measure),
                (evaluation.ReadinessTracker, "sample_after_step", readiness)):
            self.stack.enter_context(patch.object(owner, name, replacement))
        self.stack.enter_context(patch.object(mujoco, "mj_forward", side_effect=AssertionError("No new solves")))
        self.stack.enter_context(patch.object(evaluation.runtime, "compile_model", side_effect=AssertionError("No construction")))

    def interval(self, *, endpoint=True, applied=False, readiness=False):
        base = self.base
        evaluation.runtime.compute_pose_control(base.model, base.data)
        before = base.data.time
        mujoco.mj_step(base.model, base.data)
        evaluation.GraspManager.completed_native_step(base.manager, before, applied_data=base.data)
        if endpoint:
            evaluation.GraspManager.contact_snapshot(base.manager)
        if applied:
            base.manager.foot_sensor.measure(base.model, base.data, base.scene, fresh=False)
        if readiness:
            tracker = SimpleNamespace(model=base.model, data=base.data, manager=base.manager)
            evaluation.ReadinessTracker.sample_after_step(tracker, before)

    def test_known_velocities_native_qacc_fd_jerk_work_and_macro_continuity(self):
        self.base.velocity[[0, 3, 6, 8]] = [3., 4., 1., -2.]
        with self.meter.observe("source"):
            self.interval()
        self.base.velocity[[0, 3, 6, 8]] = [0., 0., 3., -1.]
        self.base.applied = [4., -2.]
        with self.meter.observe("actions"):
            self.interval()
        self.base.velocity[[6, 8]] = [2., 1.]
        self.base.applied = [-2., 6.]
        with self.meter.observe("actions"):
            self.interval()
        result = self.meter.summary()
        self.assertEqual(result["actuator_joints"], ["hip", "elbow"])
        self.assertEqual(result["actuator_dof_indices"], [6, 8])
        source, actions = result["source"], result["actions"]
        self.assertEqual((source["native_intervals"], actions["native_intervals"]), (1, 2))
        self.assertEqual((source["fatigue_updates"], actions["fatigue_updates"]), (1, 2))
        self.assertEqual(actions["duration_s"], 1.)
        self.assertEqual(actions["fatigue_duration_s"], 1.)
        self.assertEqual(source["metrics"]["root_generalized_linear_speed_m_s"]["rms"], 3.)
        self.assertEqual(source["metrics"]["root_generalized_angular_speed_rad_s"]["max_abs"], 4.)
        self.assertEqual(source["metrics"]["fd_jerk_rad_s3"]["samples"], 0)
        self.assertIsNone(source["metrics"]["fd_jerk_rad_s3"]["rms"])
        metrics = actions["metrics"]
        np.testing.assert_allclose(metrics["hinge_velocity_rad_s"]["rms"], np.sqrt([6.5, 1.]))
        np.testing.assert_allclose(metrics["applied_native_qacc_rad_s2"]["rms"], [7., 7.])
        np.testing.assert_allclose(metrics["fd_acceleration_rad_s2"]["rms"], np.sqrt([10., 10.]))
        np.testing.assert_allclose(metrics["fd_jerk_rad_s3"]["max_abs"], [12., 12.])
        self.assertEqual(metrics["fd_jerk_rad_s3"]["samples"], 2)
        self.assertEqual(metrics["torque_variation_Nm"]["sum"], [8., 10.])
        self.assertEqual(metrics["torque_rate_Nm_s"]["max_abs"], [12., 16.])
        self.assertEqual(source["metrics"]["work_positive_J"]["sum"], [.5, 2.])
        self.assertEqual(metrics["work_positive_J"]["sum"], [4., 1.5])
        self.assertEqual(metrics["work_negative_J"]["sum"], [-2.5, 0.])
        self.assertEqual(metrics["work_absolute_J"]["sum"], [6.5, 1.5])
        self.assertEqual(metrics["external_force_max_abs"]["max_abs"], 0.)
        self.assertEqual(metrics["native_warning_count"]["max_abs"], 0.)
        json.dumps(result, allow_nan=False)

    def test_applied_hand_load_evidence_does_not_invent_foot_contact_queries(self):
        with self.meter.observe("source"):
            self.interval()
        source = self.meter.summary()["source"]
        self.assertEqual(source["counts"]["applied_hand_load_checked_intervals"], 1)
        self.assertEqual(source["contacts"]["applied"]["sampled_intervals"], 0)
        states = {l: replace(s, load=1000.) for l, s in self.base.manager.states.items()}
        with patch.object(self.base.manager, "fatigue_snapshot", return_value=states):
            with self.meter.observe("actions"):
                self.interval()
        self.assertEqual(self.meter.summary()["actions"]["counts"].get("applied_hand_load_checked_intervals", 0), 0)

    def test_filtered_native_jerk_keeps_source_to_action_history(self):
        self.base.velocity[[6, 8]] = [1., -2.]
        with self.meter.observe("source"):
            self.interval()
        with self.meter.observe("actions"):
            self.interval()
        alpha = -np.expm1(-.5 / .05)
        first = alpha * np.array([2., -4.])
        second = first * (1. - alpha)
        result = self.meter.summary()
        np.testing.assert_allclose(result["source"]["metrics"]["filtered_jerk_rad_s3"]["sum"], first / .5)
        np.testing.assert_allclose(result["actions"]["metrics"]["filtered_jerk_rad_s3"]["sum"], (second - first) / .5)
        self.assertEqual(result["actions"]["metrics"]["filtered_jerk_rad_s3"]["samples"], 1)

    def test_requested_clipping_and_native_at_limit_are_distinct(self):
        self.base.desired, self.base.applied = [11., -20.], [2., -20.]
        with self.meter.observe():
            self.interval()
        metrics = self.meter.summary()["actions"]["metrics"]
        self.assertEqual(metrics["requested_clipped"]["mean"], [1., 0.])
        self.assertEqual(metrics["applied_at_limit"]["mean"], [0., 1.])
        self.assertEqual(metrics["requested_torque_Nm"]["max_abs"], [11., 20.])
        self.assertEqual(metrics["commanded_torque_Nm"]["max_abs"], [10., 20.])

    def test_moving_foot_airborne_is_not_stance_failure_but_raw_both_feet_is_false(self):
        self.base.feet[Limb.LEFT_FOOT] = FootSupportState()
        with self.meter.observe("actions", Limb.LEFT_FOOT):
            self.interval()
            evaluation.GraspManager.contact_snapshot(self.base.manager)
            evaluation.GraspManager.contact_snapshot(self.base.manager)
        contacts = self.meter.summary()["actions"]["contacts"]["endpoint"]
        self.assertEqual(contacts["raw_queries"], 3)
        self.assertEqual(contacts["sampled_intervals"], 1)
        self.assertEqual(contacts["required_stance_valid_fraction"], 1.)
        self.assertEqual(contacts["raw_both_feet_support_fraction"], 0.)
        with self.meter.observe("actions", Limb.RIGHT_HAND):
            self.interval()
        contacts = self.meter.summary()["actions"]["contacts"]["endpoint"]
        self.assertEqual(contacts["required_stance_valid_fraction"], .5)
        self.base.feet[Limb.LEFT_FOOT] = foot("wrong_hold")
        with self.meter.observe("source"):
            self.interval()
        self.assertEqual(self.meter.summary()["source"]["contacts"]["endpoint"]["required_stance_valid_fraction"], 0.)

    def test_motor_owner_uses_current_intent_and_current_goal_each_interval_across_route(self):
        self.base = SyntheticMotorSession()
        self.meter = evaluation.QualityMeter(self.base)
        source, before = self.base.reference, dict(self.base.reference.contact_intent)
        with self.meter.observe("actions", Limb.LEFT_FOOT):
            for index, (moving, target) in enumerate(evaluation.motor_env.ROUTE):
                self.base._move_index = index
                if moving.is_foot:
                    self.base.feet[moving] = FootSupportState()
                self.interval(applied=True)
                self.assertEqual(self.meter._pending["moving"], moving)
                self.assertEqual(self.meter._pending["intent"], self.base._contacts)
                # Later intent changes must not rewrite the preceding interval.
                interval_intent = dict(self.meter._pending["intent"])
                self.base._contacts[moving] = target
                self.assertEqual(self.meter._pending["intent"], interval_intent)
                if moving.is_foot:
                    self.base.feet[moving] = foot(target)
                else:
                    self.base.hands[moving] = replace(self.base.hands[moving], region_id=target)
        result = self.meter.summary()["actions"]
        self.assertEqual(result["native_intervals"], 4)
        for epoch in ("applied", "endpoint"):
            self.assertEqual(result["contacts"][epoch]["required_stance_valid_fraction"], 1.)
            self.assertEqual(result["contacts"][epoch]["raw_both_feet_support_fraction"], .5)
        self.assertIs(self.base.reference, source)
        self.assertEqual(dict(source.contact_intent), before)

    def test_motor_hold_goal_none_overrides_stale_observe_moving_limb(self):
        self.base = SyntheticMotorSession()
        self.base.mode = "hold"
        self.base.feet[Limb.LEFT_FOOT] = FootSupportState()
        self.meter = evaluation.QualityMeter(self.base)
        with self.meter.observe("actions", Limb.LEFT_FOOT):
            self.interval()
            self.assertIsNone(self.meter._pending["moving"])
        self.assertEqual(self.meter.summary()["actions"]["contacts"]["endpoint"]["required_stance_valid_fraction"], 0.)

    def test_applied_and_endpoint_coverage_separate_and_worst_query_fold(self):
        with self.meter.observe():
            self.interval(applied=True)
            self.base.feet[Limb.RIGHT_FOOT] = foot("right_foot", slipping=True)
            evaluation.GraspManager.contact_snapshot(self.base.manager)
            self.base.feet[Limb.RIGHT_FOOT] = foot("right_foot")
            self.interval(endpoint=False)
        contacts = self.meter.summary()["actions"]["contacts"]
        self.assertEqual(contacts["endpoint"]["coverage_fraction"], .5)
        self.assertEqual(contacts["applied"]["coverage_fraction"], .5)
        self.assertEqual(contacts["endpoint"]["raw_queries"], 2)
        self.assertEqual(contacts["endpoint"]["required_stance_valid_fraction"], 0.)
        self.assertEqual(contacts["applied"]["required_stance_valid_fraction"], 1.)
        self.assertIsNone(contacts["applied"]["attached_hands_valid_fraction"])

    def test_endpoint_only_never_invents_applied_feet_and_unmeasured_is_none(self):
        with self.meter.observe():
            self.interval()
        result = self.meter.summary()
        applied = result["actions"]["contacts"]["applied"]
        self.assertFalse(applied["available"])
        self.assertEqual(applied["coverage_fraction"], 0.)
        self.assertIsNone(applied["required_stance_valid_fraction"])
        self.assertIsNone(result["source"]["contacts"]["applied"]["coverage_fraction"])
        self.assertIsNone(result["source"]["metrics"]["applied_torque_Nm"]["max_abs"])

    def test_pending_flushed_before_control_write_and_last_abort_interval_always_counted(self):
        original = evaluation.runtime.compute_pose_control
        with self.assertRaisesRegex(ValueError, "physical abort"):
            with self.meter.observe():
                self.interval()
                self.base.desired = [50., 50.]
                evaluation.runtime.compute_pose_control(self.base.model, self.base.data)
                self.assertIsNone(self.meter._pending)
                self.assertEqual(self.meter.summary()["actions"]["contacts"]["endpoint"]["sampled_intervals"], 1)
                # Future pre-integration query must not contaminate the old endpoint.
                self.base.feet[Limb.RIGHT_FOOT] = FootSupportState()
                evaluation.GraspManager.contact_snapshot(self.base.manager)
                before = self.base.data.time
                mujoco.mj_step(self.base.model, self.base.data)
                evaluation.GraspManager.completed_native_step(self.base.manager, before, applied_data=self.base.data)
                raise ValueError("physical abort before stats collection")
        result = self.meter.summary()["actions"]
        self.assertIs(evaluation.runtime.compute_pose_control, original)
        self.assertIsNone(evaluation.QualityMeter._active)
        self.assertEqual((result["native_intervals"], result["fatigue_updates"]), (2, 2))
        self.assertEqual(result["contacts"]["endpoint"]["required_stance_valid_fraction"], 1.)
        self.assertEqual(result["contacts"]["endpoint"]["coverage_fraction"], .5)

    def test_delegated_step_advance_then_raise_retains_unavailable_interval_and_exception_identity(self):
        original_step = mujoco.mj_step
        error = RuntimeError("Native warning after integration")
        fatigue = self.base.manager.fatigue_snapshot()

        def audited_step(model, data):
            original_step(model, data)
            self.calls["audited_native_steps"] += 1
            data.warning[0].number = 1
            raise error

        with patch.object(mujoco, "mj_step", side_effect=audited_step) as delegated:
            with self.assertRaises(RuntimeError) as raised:
                with self.meter.observe("source"):
                    self.interval()
            self.assertIs(mujoco.mj_step, delegated)
            delegated.assert_called_once_with(self.base.model, self.base.data)
        self.assertIs(raised.exception, error)
        self.assertEqual(self.base.data.time, self.base.model.opt.timestep)
        quality = self.meter.summary()
        self.assertFalse(quality["available"])
        self.assertEqual(quality["unavailable_reason"], "RuntimeError: Native warning after integration")
        source = quality["source"]
        self.assertEqual(source["native_intervals"], 1)
        self.assertEqual(source["duration_s"], self.base.model.opt.timestep)
        self.assertEqual(source["counts"]["observed_unavailable_intervals"], 1)
        self.assertEqual(source["fatigue_updates"], 0)
        self.assertEqual(source["fatigue_duration_s"], 0.)
        self.assertEqual(source["metrics"]["hinge_velocity_rad_s"]["samples"], 0)
        self.assertIsNone(source["metrics"]["hinge_velocity_rad_s"]["rms"])
        self.assertEqual(source["contacts"]["endpoint"]["coverage_fraction"], 0.)
        self.assertEqual(self.calls["step"], 1)
        self.assertEqual(self.calls["audited_native_steps"], 1)
        self.assertEqual(self.calls["complete"], 0)
        self.assertEqual(self.base.manager.fatigue_snapshot(), fatigue)
        self.assertEqual(quality["actions"]["native_intervals"], 0)
        self.assertIsNone(self.meter._pending)
        self.assertIsNone(evaluation.QualityMeter._active)

    def test_delegated_step_preintegration_raise_preserves_history_without_fabricated_interval(self):
        with self.meter.observe("source"):
            self.interval()
        source = self.meter.summary()["source"]
        before = self.base.data.time
        fatigue = self.base.manager.fatigue_snapshot()
        error = RuntimeError("Pre-step integrity check failed")
        with patch.object(mujoco, "mj_step", side_effect=error) as delegated:
            with self.assertRaises(RuntimeError) as raised:
                with self.meter.observe("actions"):
                    self.interval()
            self.assertIs(mujoco.mj_step, delegated)
            delegated.assert_called_once_with(self.base.model, self.base.data)
        self.assertIs(raised.exception, error)
        self.assertEqual(self.base.data.time, before)
        quality = self.meter.summary()
        self.assertFalse(quality["available"])
        self.assertEqual(quality["unavailable_reason"], "RuntimeError: Pre-step integrity check failed")
        self.assertEqual(quality["source"], source)
        actions = quality["actions"]
        self.assertEqual(actions["native_intervals"], 0)
        self.assertEqual(actions["duration_s"], 0.)
        self.assertEqual(actions["counts"]["observed_unavailable_intervals"], 0)
        self.assertEqual(actions["fatigue_updates"], 0)
        self.assertEqual(actions["metrics"]["hinge_velocity_rad_s"]["samples"], 0)
        self.assertEqual(self.calls["step"], 1)  # Only the earlier successful source interval.
        self.assertEqual(self.calls["complete"], 1)
        self.assertEqual(self.base.manager.fatigue_snapshot(), fatigue)
        self.assertIsNone(self.meter._pending)
        self.assertIsNone(evaluation.QualityMeter._active)

    def test_taps_call_originals_once_and_ignore_scratch_models_data_managers_trackers(self):
        base = self.base
        scratch = SyntheticSession()
        with self.meter.observe():
            self.interval(readiness=True)
            evaluation.runtime.compute_pose_control(base.model, scratch.data)
            mujoco.mj_step(base.model, scratch.data)
            evaluation.GraspManager.completed_native_step(scratch.manager, 0., applied_data=scratch.data)
            evaluation.GraspManager.contact_snapshot(scratch.manager)
            base.manager.foot_sensor.measure(base.model, scratch.data, base.scene, fresh=False)
            tracker = SimpleNamespace(model=base.model, data=scratch.data, manager=scratch.manager)
            evaluation.ReadinessTracker.sample_after_step(tracker, 0.)
            impostor = SimpleNamespace(**vars(base.manager))
            evaluation.GraspManager.completed_native_step(impostor, 0., applied_data=base.data)
            evaluation.GraspManager.contact_snapshot(impostor)
            evaluation.FootSupportSensor().measure(base.model, base.data, base.scene, fresh=False)
            tracker = SimpleNamespace(model=base.model, data=base.data, manager=impostor)
            evaluation.ReadinessTracker.sample_after_step(tracker, 0.)
        self.assertEqual(dict(self.calls), dict(control=2, step=2, complete=3, snapshot=3, readiness=3, feet=2))
        result = self.meter.summary()["actions"]
        self.assertEqual(result["native_intervals"], 1)
        self.assertEqual(result["owner_readiness"]["raw_queries"], 1)
        self.assertEqual(result["contacts"]["endpoint"]["raw_queries"], 1)
        self.assertFalse(result["contacts"]["applied"]["available"])

    def test_all_control_aliases_tapped_and_restored_even_exception(self):
        modules = (evaluation.runtime, evaluation.static_control, evaluation.single_hand, evaluation.foot_transfer,
                   evaluation.rl_env, evaluation.motor_env)
        originals = [m.compute_pose_control for m in modules]
        methods = ((mujoco, "mj_step"), (evaluation.GraspManager, "completed_native_step"),
                   (evaluation.GraspManager, "contact_snapshot"), (evaluation.FootSupportSensor, "measure"),
                   (evaluation.ReadinessTracker, "sample_after_step"))
        original_methods = [getattr(owner, name) for owner, name in methods]
        with self.assertRaisesRegex(ValueError, "stop"):
            with self.meter.observe():
                for module in modules:
                    module.compute_pose_control(self.base.model, self.base.data)
                raise ValueError("stop")
        self.assertEqual([m.compute_pose_control for m in modules], originals)
        self.assertEqual([getattr(owner, name) for owner, name in methods], original_methods)
        self.assertEqual(self.calls["control"], 6)
        self.assertEqual(self.meter.summary()["actions"]["counts"]["control_queries"], 6)

    def test_detached_hands_excluded_and_owner_readiness_not_recertified(self):
        self.base.hands[Limb.RIGHT_HAND] = HandGraspState(False, None, (0., 0., 0.), 0., None, None, False, False)
        with self.meter.observe():
            self.interval(readiness=True)
        result = self.meter.summary()["actions"]
        self.assertEqual(result["contacts"]["endpoint"]["attached_hands_valid_fraction"], 1.)
        self.assertEqual(result["hands"]["applied"]["RIGHT_HAND"]["load_N"]["samples"], 0)
        self.assertIsNone(result["hands"]["endpoint"]["RIGHT_HAND"]["load_N"]["max"])
        self.assertEqual(result["owner_readiness"], dict(sampled_intervals=1, raw_queries=1, ready_intervals=1,
                                                       ready_fraction=1., max_duration_s=.75))
        self.assertEqual(self.calls["readiness"], 1)
        self.base.last_transfer = {"final_reference": self.base.reference}
        self.meter.record_completion({"readiness": {"ready": True, "duration": .8, "time": .5}, "transfer_success": True})
        completion = self.meter.summary()["actions"]["completion_readiness"]
        self.assertTrue(completion["ready"] and completion["reference_matches_final"])
        self.assertEqual(completion["duration_s"], .8)

    def test_no_nested_contexts_and_nonfinite_quality_explicitly_unavailable(self):
        with self.meter.observe():
            with self.assertRaisesRegex(RuntimeError, "one environment"):
                with evaluation.QualityMeter(self.base).observe():
                    self.fail("nested taps")
        self.base.velocity[6] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            with self.meter.observe():
                self.interval()
        self.assertFalse(self.meter.summary()["available"])
        self.assertIn("Nonfinite", self.meter.summary()["unavailable_reason"])


def runtime_command(desired, commanded, limits):
    return evaluation.runtime.TorqueCommand(("hip", "elbow"), (1., 1.), (1., 1.), tuple(desired), tuple(commanded),
                                            tuple(limits), tuple(abs(commanded) / limits), tuple(abs(desired) > limits))


def without_quality_or_timing(value):
    if isinstance(value, dict):
        return {k: without_quality_or_timing(v) for k, v in value.items()
                if k not in ("quality", "wall_time_s", "reset_wall_time_s", "t")}
    if isinstance(value, list):
        return [without_quality_or_timing(v) for v in value]
    return value


class DeclaredTransportTests(unittest.TestCase):
    """Exercise the real PilotEnv reset/step/audit/log path with synthetic physics."""

    def setUp(self):
        from tests import test_ppo_pilot_support as synthetic
        self.case = evaluation.EvaluationCase.from_dict(declaration())
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.created = []

        def factory(profile, **kwargs):
            base = synthetic.SyntheticEnv(replace(self.case, profile=profile, task=kwargs["task"]))
            self.created.append(base)
            base.model.actuator_trnid = np.array([[1, -1]])
            base.model.jnt_type = np.array([0, 3])
            base.model.jnt_dofadr = np.array([0, 6])
            base.model.actuator_gear = np.array([[100.]])
            base.model.actuator_ctrlrange = np.array([[-1., 1.]])
            base.model.joint = lambda j: SimpleNamespace(name="hip")
            interval = base.interval

            def measured_interval():
                if len(base.data.qvel) == 3:
                    base.data.qvel, base.data.qacc, base.data.qfrc_actuator = np.zeros(7), np.zeros(7), np.zeros(7)
                    base.reference = SimpleNamespace(contact_intent={l: "target" for l in Limb})
                evaluation.runtime.compute_pose_control(base.model, base.data)
                interval()
                evaluation.GraspManager.contact_snapshot(base.manager)

            base.interval = measured_interval
            return base

        command = evaluation.runtime.TorqueCommand(("hip",), (1.,), (1.,), (0.,), (0.,), (100.,), (0.,), (False,))
        self.stack.enter_context(patch.object(evaluation, "BoulderEnv", factory))
        self.stack.enter_context(patch.object(mujoco, "mj_step", synthetic.synthetic_step))
        self.stack.enter_context(patch.object(evaluation.GraspManager, "completed_native_step", synthetic.synthetic_complete))
        self.stack.enter_context(patch.object(evaluation.GraspManager, "contact_snapshot", lambda gm: gm.contact_snapshot()))
        for module in (evaluation.runtime, evaluation.static_control, evaluation.single_hand, evaluation.foot_transfer, evaluation.rl_env):
            self.stack.enter_context(patch.object(module, "compute_pose_control", return_value=command))
        for name, replacement in (("_integration_state", synthetic.integration), ("_model_sha", lambda m: m.token),
                                  ("fresh_data", synthetic.fresh_endpoint)):
            self.stack.enter_context(patch.object(pilot, name, replacement))

    def test_reset_reconstructs_case_and_quality_logs_source_rejection_and_terminal(self):
        with TemporaryDirectory() as directory:
            env = evaluation.DeclaredEvaluationEnv(self.case, output=directory)
            self.addCleanup(env.close)
            original_case = env.case
            _, source = env.reset(seed=123)
            self.assertIsNot(env.case, original_case)
            self.assertEqual(source["quality"]["source"]["native_intervals"], 2)
            self.assertEqual(source["quality"]["actions"]["native_intervals"], 0)
            env.env.unwrapped.mode = "reject"
            _, _, terminated, _, info = env.step(0)
            self.assertFalse(terminated)
            self.assertEqual(info["quality"]["actions"]["native_intervals"], 0)
            self.assertTrue(info["pilot"]["preexecution_rejection"])
            env.env.unwrapped.mode = "goal"
            _, _, terminated, _, info = env.step(0)
            self.assertTrue(terminated)
            self.assertEqual(info["quality"], env.quality)
            self.assertEqual(info["pilot"]["quality"], env.quality)
            self.assertEqual(info["pilot_episode"]["quality"], env.quality)
            self.assertEqual(env.quality["actions"]["native_intervals"], 1)
            self.assertEqual(env.quality["actions"]["fatigue_updates"], 1)
            self.assertEqual(json.loads((Path(directory) / "episodes.jsonl").read_text()), info["pilot_episode"])
            rows = [json.loads(line) for line in (Path(directory) / "actions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1], info["pilot"])
            old_meter, old_case = env.meter, env.case
            env.reset(seed=124)
            self.assertIsNot(env.case, old_case)
            self.assertIsNot(env.meter, old_meter)
            self.assertEqual(env.quality["actions"]["native_intervals"], 0)
            self.assertTrue(all(base.closed for base in self.created[:-1]))

    def test_meter_on_off_transport_and_physical_abort_safeguards_unchanged(self):
        records = []
        for enabled in (False, True):
            env = evaluation.DeclaredEvaluationEnv(self.case, meter=enabled)
            self.addCleanup(env.close)
            source = env.reset(seed=321)
            env.env.unwrapped.mode = "physical"
            result = env.step(0)
            self.assertTrue(result[2] and result[4]["physical_failure"])
            self.assertFalse(result[4]["pilot"]["large_fall"])
            self.assertTrue(result[4]["pilot_episode"]["evidence_valid"])
            if enabled:
                self.assertEqual(result[4]["quality"]["actions"]["native_intervals"], 1)
            records.append(without_quality_or_timing(pilot.evidence_value((source, result))))
        self.assertEqual(*records)


class NativeQualityEquivalenceTests(unittest.TestCase):
    """HEAVY: run explicitly in the main runner, not as a focused smoke test.

    Plan 1: source, WAIT, RH up, LF up, LH up to GOAL (roughly 14k intervals).
    Plan 2: source, atomic invalid and unreachable rejections, RH up, RH return to
    right_hand, stopping at the expected physical source-contact abort. Never
    request a return after GOAL. Both plans compare every integrated interval.
    """

    def run_plan(self, enabled, *, abort=False):
        value = declaration()
        value["task"] = {"left_quality": 1., "right_quality": 1.}
        env = evaluation.DeclaredEvaluationEnv(evaluation.EvaluationCase.from_dict(value), meter=enabled)
        digest, readiness_digest = hashlib.sha256(), hashlib.sha256()
        counts, records = {"intervals": 0, "readiness": 0}, []
        native_complete = evaluation.GraspManager.completed_native_step
        native_sample = evaluation.ReadinessTracker.sample_after_step

        def completed(manager, before, *, applied_data=None):
            result = native_complete(manager, before, applied_data=applied_data)
            base = env.env.unwrapped
            if manager is base.manager and applied_data is base.data:
                counts["intervals"] += 1
                for array in (_integration_state(base.model, base.data), base.data.efc_force,
                              base.data.qacc, base.data.qfrc_actuator):
                    payload = array.tobytes()
                    digest.update(len(payload).to_bytes(8, "little"))
                    digest.update(payload)
                # Binary float fields retain exact native fatigue evolution.
                for state in manager.fatigue_snapshot().values():
                    digest.update(np.array([state.stamina, state.load, state.effective_capacity or 0.,
                                            state.step_count, state.time, state.interval_start_time, state.dt], dtype=np.float64).tobytes())
                    digest.update(json.dumps(pilot.evidence_value(state), sort_keys=True).encode())
            return result

        def sampled(tracker, before):
            result = native_sample(tracker, before)
            if tracker.manager is env.env.unwrapped.manager and tracker.data is env.env.unwrapped.data:
                counts["readiness"] += 1
                readiness_digest.update(json.dumps(pilot.evidence_value(result), sort_keys=True).encode())
            return result

        def record(result):
            base = env.env.unwrapped
            payload = pilot.evidence_value(result)
            records.append(without_quality_or_timing(payload))
            records.append(pilot.evidence_value({"mask": env.action_masks(), "readiness": base._readiness,
                "reference_qpos": base.reference.qpos, "reference_targets": base.reference.target_pose,
                "reference_contacts": base.reference.contact_intent, "fatigue": base.manager.fatigue_snapshot(),
                "capture_events": base.manager.capture_events, "releases": base.manager.releases}))

        try:
            with patch.object(evaluation.GraspManager, "completed_native_step", completed), \
                    patch.object(evaluation.ReadinessTracker, "sample_after_step", sampled):
                record(env.reset(seed=7001))
                if abort:
                    for action in (-1, env.action_index(Limb.RIGHT_HAND, "unreachable_target")):
                        before = counts["intervals"]
                        result = env.step(action)
                        record(result)
                        self.assertEqual(counts["intervals"], before)
                        self.assertTrue(result[4]["pilot"]["preexecution_rejection"])
                        self.assertFalse(result[2] or result[3])
                    plan = ((Limb.RIGHT_HAND, "reach_target"), (Limb.RIGHT_HAND, "right_hand"))
                else:
                    result = env.step(env.wait_action)
                    record(result)
                    self.assertEqual(result[4]["status"], "SUCCESS")
                    self.assertFalse(result[2] or result[3])
                    plan = ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"),
                            (Limb.LEFT_HAND, "left_reach_target"))
                for index, (limb, target) in enumerate(plan):
                    base, before_reference = env.env.unwrapped, env.env.unwrapped.reference
                    before_steps = counts["intervals"]
                    result = env.step(env.action_index(limb, target))
                    record(result)
                    last = index == len(plan) - 1
                    if abort and last:
                        self.assertTrue(result[2] and result[4]["physical_failure"], result[4]["reason"])
                        self.assertGreater(counts["intervals"], before_steps)
                        self.assertIs(base.reference, before_reference)
                        self.assertFalse(result[4]["pilot"]["large_fall"])
                    else:
                        self.assertTrue(result[4]["transfer_success"], result[4]["reason"])
                        self.assertEqual(result[2], last)
                        self.assertIs(base.reference, base.last_transfer["final_reference"])
                    self.assertFalse(result[3])
                    if not last:
                        self.assertFalse(result[2])  # No continuing a broken chain.
            info = result[4]
            self.assertEqual(info["goal_reached"], not abort)
            self.assertTrue(info["pilot_episode"]["evidence_valid"])
            if enabled:
                quality = info["pilot_episode"]["quality"]
                self.assertEqual(quality, env.quality)
                self.assertEqual(quality["source"]["native_intervals"], 1000)
                self.assertEqual(quality["actions"]["native_intervals"], counts["intervals"] - 1000)
                self.assertEqual(quality["actions"]["fatigue_updates"], counts["intervals"] - 1000)
                self.assertTrue(quality["available"])
            return counts, digest.hexdigest(), readiness_digest.hexdigest(), records
        finally:
            env.close()

    def test_source_wait_three_action_goal_meter_on_off_identical(self):
        self.assertEqual(self.run_plan(False), self.run_plan(True))

    def test_atomic_rejections_and_physical_abort_include_failing_interval_identically(self):
        self.assertEqual(self.run_plan(False, abort=True), self.run_plan(True, abort=True))


if __name__ == "__main__":
    unittest.main()
