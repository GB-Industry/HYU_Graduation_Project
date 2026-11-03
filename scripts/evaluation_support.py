"""Declared held-out cases and opt-in, value-only native quality telemetry.

QualityMeter(env).observe("source" | "actions", moving_limb=None) taps existing
calls only. Use one environment per worker process, never concurrent threads.
summary() returns separate cumulative source/actions summaries. Vector metrics
follow actuator_joints/actuator_dof_indices, not assumed qpos offsets. Each metric
has samples, sum, mean, rms, min, max and max_abs; unsampled values are None.
For requested_clipped/applied_at_limit, mean is the per-joint interval fraction.
Work is signed native joint torque times midpoint generalized hinge velocity,
NOT metabolic energy. Root speeds are generalized qvel norms, not world twists.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace
import math
from unittest.mock import patch

import gymnasium as gym
import mujoco
import numpy as np

from scripts.ppo_pilot_support import PilotEnv, evidence_value
from boulder_v1 import foot_transfer, motor_env, rl_env, runtime, single_hand, static_control
from boulder_v1.grasp import GraspManager
from boulder_v1.pretraining import BoundedGripEnv
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.rl_fixture import TaskConfig
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.static_state import FEET, HANDS, ReadinessTracker
from boulder_v1.support import FootSupportSensor


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    category: str
    profile: ClimberProfile
    task: TaskConfig
    scope: str = "held_out"

    def __post_init__(self):
        for key in ("id", "category"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f"{key} must be a nonempty string")
        if self.scope != "held_out":
            raise ValueError("Evaluation cases must declare scope='held_out'")
        if not isinstance(self.profile, ClimberProfile) or not isinstance(self.task, TaskConfig):
            raise TypeError("Evaluation cases require a ClimberProfile and TaskConfig")
        baseline = ClimberProfile("baseline")
        variable = {"name", "grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"}
        for field in fields(baseline):
            if field.name not in variable and getattr(self.profile, field.name) != getattr(baseline, field.name):
                raise ValueError(f"Held-out grip evaluation requires baseline {field.name}")

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) != {"id", "category", "profile", "task", "scope"}:
            raise ValueError("Declare id, category, profile, task and scope explicitly")
        if not isinstance(value["profile"], Mapping) or not isinstance(value["task"], Mapping):
            raise TypeError("profile and task must be dictionaries of constructor arguments")
        if set(value["task"]) != {"left_quality", "right_quality"}:
            raise ValueError("Declare both task hand qualities explicitly")
        return cls(value["id"], value["category"], ClimberProfile(**value["profile"]),
                   TaskConfig(**value["task"]), value["scope"])

    @property
    def name(self):
        return self.id

    @property
    def task_name(self):
        return self.id


class _DeclaredBudgetEnv(BoundedGripEnv):
    def __init__(self, case, *, timestep=.002):
        if isinstance(timestep, bool) or not isinstance(timestep, (int, float)) or timestep not in (.002, .001):
            raise ValueError("Declared timestep must be .002 or .001 seconds")
        self._case = case
        gym.Wrapper.__init__(self, BoulderEnv(
            case.profile, task=case.task, execution_mode="training", fatigue_enabled=True,
            timestep=timestep, max_actions=12, max_time_s=120., record_samples=False))

    def _scope_info(self, info, native_terminated=False, native_truncated=False, budget_terminal=False):
        return super()._scope_info(info, native_terminated, native_truncated, budget_terminal) | {
            "training_scope": self.case.scope}


class _Moments:
    def __init__(self):
        self.samples = 0

    def add(self, value):
        value = np.asarray(value, dtype=float)
        if not np.isfinite(value).all():
            raise RuntimeError("Nonfinite native quality measurement")
        if not self.samples:
            self.total = np.zeros_like(value)
            self.squares = np.zeros_like(value)
            self.minimum, self.maximum = value.copy(), value.copy()
        self.samples += 1
        self.total += value
        self.squares += value * value
        self.minimum = np.minimum(self.minimum, value)
        self.maximum = np.maximum(self.maximum, value)

    def summary(self):
        if not self.samples:
            return dict(samples=0, sum=None, mean=None, rms=None, min=None, max=None, max_abs=None)
        return evidence_value(dict(samples=self.samples, sum=self.total,
            mean=self.total / self.samples, rms=np.sqrt(self.squares / self.samples), min=self.minimum, max=self.maximum,
            max_abs=np.maximum(np.abs(self.minimum), np.abs(self.maximum))))


_METRICS = (
    "root_generalized_linear_speed_m_s", "root_generalized_angular_speed_rad_s",
    "hinge_velocity_rad_s", "applied_native_qacc_rad_s2", "fd_acceleration_rad_s2",
    "fd_jerk_rad_s3", "filtered_jerk_rad_s3", "applied_torque_Nm", "torque_variation_Nm", "torque_rate_Nm_s",
    "work_positive_J", "work_negative_J", "work_absolute_J", "requested_torque_Nm",
    "commanded_torque_Nm", "command_limits_Nm", "requested_clipped", "applied_at_limit",
    "external_force_max_abs", "root_actuator_force_max_abs", "native_warning_count",
)


class QualityMeter:
    """Session-bound scoped taps; no stepping, forward solves or physical writes.

    Intervals remain pending until the next live control call (before its write)
    or context exit, including exceptional/aborting exits. Existing queries at
    that endpoint fold once, pessimistically, into interval contact fractions;
    raw query counts are separate. Scratch/planning sessions never contribute.
    Clock-advancing delegated-step failures are counted as unavailable intervals,
    without inventing physical measurements or completed fatigue callbacks.
    """

    _active = None

    def __init__(self, env):
        self.env = env
        self._model, self._live_data, self._manager = self._base.model, None, None
        self._phases = {}
        for phase in ("source", "actions"):
            self._phases[phase] = {
                "counts": Counter(), "metrics": {k: _Moments() for k in _METRICS},
                "hands": {epoch: {l: {k: _Moments() for k in ("load_N", "capacity_N", "utilization", "margin_N")}
                                  for l in HANDS} for epoch in ("applied", "endpoint")},
                "contacts": {epoch: Counter() for epoch in ("applied", "endpoint")},
                "readiness": Counter(), "completion_readiness": None,
            }
        self._pending = self._command = None
        self._previous_acceleration = self._previous_torque = self._previous_end = None
        self._filtered_acceleration = None
        self._joint_names, self._dofs = (), None
        self._timestep = None
        self._error = None

    @property
    def _base(self):
        base = self.env.unwrapped
        return base.env.unwrapped if isinstance(base, PilotEnv) else base

    def _owned(self, model, data):
        if model is not self._model or model is not self._base.model or data is not self._base.data:
            return False
        if self._live_data is None:
            self._live_data = data
        return data is self._live_data

    def _owned_manager(self, manager):
        base = self._base
        if (manager is None or manager is not base.manager or not self._owned(manager.model, manager.data)
                or manager.scene is not base.scene or manager.profile is not base.profile):
            return False
        if self._manager is None:
            self._manager = manager
        return manager is self._manager

    def _start_interval(self, before, velocity):
        base, bucket = self._base, self._phases[self._phase]
        model, data, vi = base.model, base.data, self._dofs
        dt = float(model.opt.timestep)
        if self._pending is not None:
            raise RuntimeError("Missing control boundary before native quality interval")
        if abs(float(data.time) - before - dt) > 1e-12:
            raise RuntimeError("Discontinuous native quality clock")
        after, torque = data.qvel.copy(), data.qfrc_actuator[vi].copy()
        acceleration = (after[vi] - velocity[vi]) / dt
        filtered_before = np.zeros_like(acceleration) if self._filtered_acceleration is None else self._filtered_acceleration
        filtered = filtered_before + (-math.expm1(-dt / .05)) * (acceleration - filtered_before)
        filtered_jerk = (filtered - filtered_before) / dt
        self._filtered_acceleration = filtered
        metrics = bucket["metrics"]
        values = {
            "root_generalized_linear_speed_m_s": np.linalg.norm(after[self._root:self._root + 3]),
            "root_generalized_angular_speed_rad_s": np.linalg.norm(after[self._root + 3:self._root + 6]),
            "hinge_velocity_rad_s": after[vi], "applied_native_qacc_rad_s2": data.qacc[vi],
            "fd_acceleration_rad_s2": acceleration, "filtered_jerk_rad_s3": filtered_jerk, "applied_torque_Nm": torque,
            "applied_at_limit": np.abs(torque) >= self._limits,
            "external_force_max_abs": max(float(np.max(np.abs(data.qfrc_applied), initial=0.)),
                                           float(np.max(np.abs(data.xfrc_applied), initial=0.))),
            "root_actuator_force_max_abs": np.max(np.abs(data.qfrc_actuator[self._root:self._root + 6])),
            "native_warning_count": sum(int(w.number) for w in data.warning),
        }
        work = torque * ((velocity[vi] + after[vi]) / 2.) * dt
        values.update(work_positive_J=np.maximum(work, 0.), work_negative_J=np.minimum(work, 0.),
                      work_absolute_J=np.abs(work))
        if self._previous_end is not None:
            if abs(before - self._previous_end) > 1e-12:
                raise RuntimeError("Gap in native quality history")
            values.update(fd_jerk_rad_s3=(acceleration - self._previous_acceleration) / dt,
                          torque_variation_Nm=np.abs(torque - self._previous_torque),
                          torque_rate_Nm_s=(torque - self._previous_torque) / dt)
        if self._command is not None and self._command[0] == before:
            command = self._command[1]
            values.update(requested_torque_Nm=command.desired_Nm, commanded_torque_Nm=command.commanded_Nm,
                          command_limits_Nm=command.limits_Nm, requested_clipped=command.saturated)
        for key, value in values.items():
            metrics[key].add(value)
        self._previous_end = float(data.time)
        self._previous_acceleration, self._previous_torque = acceleration, torque
        bucket["counts"]["native_intervals"] += 1
        intent = base.contact_intent if hasattr(base, "contact_intent") else base.reference.contact_intent
        moving = (None if self._phase == "source" or base.goal is None else base.goal[0]) if isinstance(base, motor_env.MotorEnv) else self._moving
        self._pending = {"time": float(data.time), "before": before, "dt": dt, "fatigue": False,
                         "intent": dict(intent), "moving": moving,
                         "endpoint": {}, "applied": {}, "readiness": {}}

    def _fatigue(self, manager, before):
        pending, bucket = self._pending, self._phases[self._phase]
        if pending is None or pending["fatigue"] or pending["before"] != before:
            raise RuntimeError("Missing or duplicate quality fatigue interval")
        pending["fatigue"] = True
        bucket["counts"]["fatigue_updates"] += 1
        states = manager.fatigue_snapshot()
        attached = [state for state in states.values() if state.attached]
        if set(states) == set(HANDS) and attached and all(
                state.force_epoch == "applied_preintegration_solve" and state.time == float(manager.data.time)
                and state.interval_start_time == before and state.effective_capacity is not None
                and math.isfinite(state.effective_capacity) and state.effective_capacity > 0
                and math.isfinite(state.load) and 0 <= state.load <= state.effective_capacity for state in attached):
            bucket["counts"]["applied_hand_load_checked_intervals"] += 1
        for limb, state in states.items():
            if not state.attached:
                bucket["counts"]["detached_hand_intervals"] += 1
                continue
            hand = bucket["hands"]["applied"][limb]
            hand["load_N"].add(state.load)
            if state.effective_capacity is not None:
                hand["capacity_N"].add(state.effective_capacity)
                hand["margin_N"].add(state.effective_capacity - state.load)
                if state.effective_capacity > 0:
                    hand["utilization"].add(state.load / state.effective_capacity)

    def _contacts(self, epoch, feet, hands=None):
        pending = self._pending
        if pending is None:
            self._phases[self._phase]["counts"][epoch + "_queries_without_interval"] += 1
            return
        folded = pending[epoch]
        folded["raw_queries"] = folded.get("raw_queries", 0) + 1
        required = [l for l in FEET if l != pending["moving"]]
        checks = {
            "required_stance_valid": all(feet[l].measurement_valid and feet[l].supporting
                and not feet[l].slipping and feet[l].primary_region == pending["intent"][l] for l in required),
            "raw_both_feet_support": all(feet[l].measurement_valid and feet[l].supporting
                                         and not feet[l].slipping for l in FEET),
            "feet_measurement_valid": all(feet[l].measurement_valid for l in FEET),
        }
        for limb in FEET:
            checks[limb.value + "_supporting"] = feet[limb].measurement_valid and feet[limb].supporting
            checks[limb.value + "_not_slipping"] = feet[limb].measurement_valid and not feet[limb].slipping
        if hands is not None:
            attached = {l: h for l, h in hands.items() if h.active}
            folded["detached_hand_queries"] = folded.get("detached_hand_queries", 0) + len(hands) - len(attached)
            if attached:
                checks["attached_hands_valid"] = all(h.valid and h.measurement_valid for h in attached.values())
            for limb, hand in attached.items():
                if not hand.measurement_valid:
                    continue
                # Fold endpoint loads pessimistically, once per hand per interval.
                values = {"load_N": hand.load, "capacity_N": hand.capacity, "margin_N": hand.margin,
                          "utilization": hand.load / hand.capacity if hand.capacity is not None and hand.capacity > 0 else None}
                previous = folded.setdefault("hands", {}).setdefault(limb, {})
                for key, value in values.items():
                    if value is not None:
                        operation = min if key in ("capacity_N", "margin_N") else max
                        previous[key] = operation(previous.get(key, value), value)
        for key, value in checks.items():
            folded[key] = folded.get(key, True) and bool(value)

    def _flush(self):
        pending = self._pending
        if pending is None:
            return
        bucket = self._phases[self._phase]
        for epoch in ("applied", "endpoint"):
            folded, counts = pending[epoch], bucket["contacts"][epoch]
            if not folded:
                continue
            counts["sampled_intervals"] += 1
            for key, value in folded.items():
                if key == "hands":
                    for limb, metrics in value.items():
                        for name, number in metrics.items():
                            bucket["hands"][epoch][limb][name].add(number)
                elif isinstance(value, bool):
                    counts[key + "_samples"] += 1
                    counts[key + "_intervals"] += int(value)
                else:
                    counts[key] += value
        readiness = pending["readiness"]
        if readiness:
            counts = bucket["readiness"]
            counts["sampled_intervals"] += 1
            counts["raw_queries"] += readiness["raw_queries"]
            counts["ready_intervals"] += int(readiness["ready"])
            counts["max_duration_s"] = max(counts["max_duration_s"], readiness["duration"])
        self._pending = None

    @contextmanager
    def observe(self, phase="actions", moving_limb=None):
        if phase not in self._phases or (moving_limb is not None and not isinstance(moving_limb, Limb)):
            raise ValueError("Declare source/actions and an actual moving Limb or None")
        if QualityMeter._active is not None:
            raise RuntimeError("Quality taps require one environment per process; no nested contexts or threads")
        base, model = self._base, self._base.model
        joints = model.actuator_trnid[:, 0]
        if np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
            raise RuntimeError("Quality metrics require compiled actuated hinge DOFs")
        roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(roots) != 1:
            raise RuntimeError("Quality metrics require one free root")
        self._root = int(model.jnt_dofadr[roots[0]])
        self._timestep = float(model.opt.timestep)
        self._dofs = model.jnt_dofadr[joints].copy()
        self._joint_names = tuple(model.joint(int(j)).name for j in joints)
        self._limits = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        self._phase, self._moving, self._command = phase, moving_limb, None
        step, complete = mujoco.mj_step, GraspManager.completed_native_step
        snapshot, measure = GraspManager.contact_snapshot, FootSupportSensor.measure
        readiness = ReadinessTracker.sample_after_step

        def native_step(m, d, *args, **kwargs):
            owned = self._owned(m, d)
            if owned:
                before, velocity = float(d.time), d.qvel.copy()
            try:
                result = step(m, d, *args, **kwargs)
            except Exception as error:
                if owned:
                    self._error = f"{type(error).__name__}: {error}"
                    elapsed = float(d.time) - before
                    if elapsed > 0:
                        counts = self._phases[phase]["counts"]
                        counts["observed_unavailable_intervals"] += 1
                        # The saved PilotEnv wrapper can fail after its native step.
                        if abs(elapsed - self._timestep) <= 1e-12:
                            counts["native_intervals"] += 1
                raise
            if owned:
                try:
                    self._start_interval(before, velocity)
                except RuntimeError as error:
                    self._error = str(error)
                    raise
            return result

        def completed(manager, before, *, applied_data=None):
            result = complete(manager, before, applied_data=applied_data)
            if self._owned_manager(manager) and applied_data is base.data:
                self._fatigue(manager, before)
            return result

        def contact_snapshot(manager, *args, **kwargs):
            result = snapshot(manager, *args, **kwargs)
            if self._owned_manager(manager):
                self._contacts("endpoint", result.feet, result.hands)
            return result

        def foot_measure(sensor, m, d, scene, *, fresh=True):
            result = measure(sensor, m, d, scene, fresh=fresh)
            if (self._owned(m, d) and base.manager is not None and sensor is base.manager.foot_sensor
                    and self._owned_manager(base.manager) and scene is base.scene and not fresh):
                self._contacts("applied", result)
            return result

        def sample(tracker, before):
            result = readiness(tracker, before)
            if (self._owned(tracker.model, tracker.data) and self._owned_manager(tracker.manager)
                    and self._pending is not None):
                folded = self._pending["readiness"]
                folded["raw_queries"] = folded.get("raw_queries", 0) + 1
                folded["ready"] = folded.get("ready", False) or result.ready
                folded["duration"] = max(folded.get("duration", 0.), result.duration)
            return result

        def control_tap(original):
            def control(m, d, *args, **kwargs):
                owned = self._owned(m, d)
                if owned:
                    self._flush()  # Never mix a new ctrl epoch into the previous endpoint.
                result = original(m, d, *args, **kwargs)
                if owned:
                    self._phases[phase]["counts"]["control_queries"] += 1
                    self._command = (float(d.time), result)
                return result
            return control

        QualityMeter._active = self
        try:
            with ExitStack() as stack:
                for module in (runtime, static_control, single_hand, foot_transfer, rl_env, motor_env):
                    stack.enter_context(patch.object(module, "compute_pose_control", control_tap(module.compute_pose_control)))
                for owner, name, replacement in (
                    (mujoco, "mj_step", native_step), (GraspManager, "completed_native_step", completed),
                    (GraspManager, "contact_snapshot", contact_snapshot), (FootSupportSensor, "measure", foot_measure),
                    (ReadinessTracker, "sample_after_step", sample)):
                    stack.enter_context(patch.object(owner, name, replacement))
                try:
                    yield self
                finally:
                    self._flush()
        finally:
            QualityMeter._active = None

    def record_completion(self, info):
        readiness = info.get("readiness")
        if readiness is not None:
            move = self._base.last_transfer
            self._phases[self._phase]["completion_readiness"] = evidence_value({
                "ready": readiness.get("ready"), "duration_s": readiness.get("duration"),
                "time_s": readiness.get("time"),
                "reference_matches_final": self._base.reference is move["final_reference"]
                    if info.get("transfer_success") and move is not None else None})

    def summary(self):
        result = {"schema_version": 1, "enabled": True, "available": self._error is None,
                  "unavailable_reason": self._error, "actuator_joints": list(self._joint_names),
                  "actuator_dof_indices": self._dofs.tolist() if self._dofs is not None else [],
                  "timestep_s": self._timestep,
                  "epochs": {"kinematics": "native_integration_endpoint",
                             "applied": "applied_preintegration_solve",
                             "endpoint": "fresh_endpoint_solve_before_next_control_write",
                             "applied_hand_capacity": "post_completed_native_step_fatigue_state",
                             "applied_foot_sensor": "existing live sensor: preintegration force/geometry, endpoint qvel"},
                  "command_coverage": "Last existing live command paired with its integrated interval; "
                                      "nonintegrated requests counted only in control_queries",
                  "stance_rule": "Moving foot excluded, not phase certification; MotorEnv uses its current goal per interval "
                                 "and copied current intent; legacy owners use observe moving_limb and reference intent; "
                                 "hand goals, HOLD and legacy WAIT/source require both intended stance feet",
                  "work_definition": "native joint torque * midpoint generalized hinge velocity * dt; not metabolic",
                  "filtered_jerk_definition": "50ms exponential filter of actual native finite-difference acceleration, then native derivative; zero initial source filter, continuous across source/actions and skills; failed final intervals retained",
                  "applied_hand_load_evidence": "Once-per-native applied reaction/capacity fatigue snapshots; not invented contact-sensor queries"}
        for phase, bucket in self._phases.items():
            counts = bucket["counts"]
            native = counts["native_intervals"]
            contacts = {}
            for epoch, samples in bucket["contacts"].items():
                n = samples["sampled_intervals"]
                contacts[epoch] = dict(samples) | {
                    "sampled_intervals": n, "native_intervals": native,
                    "coverage_fraction": n / native if native else None,
                    "available": bool(n), "raw_queries": samples["raw_queries"],
                    "detached_hand_queries": samples["detached_hand_queries"],
                    "unavailable_reason": None if n else "No existing owned post-step query observed"}
                for key in ("required_stance_valid", "raw_both_feet_support", "feet_measurement_valid", "attached_hands_valid",
                            *(l.value + suffix for l in FEET for suffix in ("_supporting", "_not_slipping"))):
                    denominator = samples[key + "_samples"]
                    contacts[epoch][key + "_fraction"] = samples[key + "_intervals"] / denominator if denominator else None
                    contacts[epoch][key + "_samples"] = denominator
                    contacts[epoch][key + "_intervals"] = samples[key + "_intervals"]
            ready = bucket["readiness"]
            result[phase] = {
                "native_intervals": native, "duration_s": native * self._timestep if self._timestep is not None else 0.,
                "fatigue_updates": counts["fatigue_updates"],
                "fatigue_duration_s": counts["fatigue_updates"] * self._timestep if self._timestep is not None else 0.,
                 "counts": {k: counts[k] for k in ("native_intervals", "fatigue_updates", "control_queries",
                    "observed_unavailable_intervals", "detached_hand_intervals", "applied_hand_load_checked_intervals",
                    "endpoint_queries_without_interval", "applied_queries_without_interval")},
                "metrics": {k: v.summary() for k, v in bucket["metrics"].items()},
                "contacts": contacts,
                "hands": {epoch: {l.value: {k: v.summary() for k, v in metrics.items()} for l, metrics in hands.items()}
                          for epoch, hands in bucket["hands"].items()},
                "owner_readiness": {"sampled_intervals": ready["sampled_intervals"], "raw_queries": ready["raw_queries"],
                    "ready_intervals": ready["ready_intervals"],
                    "ready_fraction": ready["ready_intervals"] / ready["sampled_intervals"] if ready["sampled_intervals"] else None,
                    "max_duration_s": ready["max_duration_s"] if ready["sampled_intervals"] else None},
                "completion_readiness": bucket["completion_readiness"],
            }
        return result


class DeclaredEvaluationEnv(PilotEnv):
    """Original schema-2 pilot, constructed solely from an immutable declaration."""

    def __init__(self, case, output=None, meter=True, *, timestep=.002):
        if not isinstance(case, EvaluationCase):
            raise TypeError("case must be an EvaluationCase")
        if not isinstance(meter, bool):
            raise TypeError("meter must be a bool")
        if isinstance(timestep, bool) or not isinstance(timestep, (int, float)) or timestep not in (.002, .001):
            raise ValueError("Declared timestep must be .002 or .001 seconds")
        self._declared_timestep = timestep
        self._declared_case, self._meter_enabled = case, meter
        super().__init__(output=output, training=False, case_index=0)

    def _make_env(self, index):
        env = _DeclaredBudgetEnv(replace(self._declared_case), timestep=self._declared_timestep)
        self.meter = QualityMeter(env) if self._meter_enabled else None
        return env

    @property
    def quality(self):
        return self.meter.summary() if self.meter is not None else None

    @contextmanager
    def _audit_native(self):
        with super()._audit_native():
            if self.meter is None:
                yield
            else:
                with self.meter.observe(self._quality_phase, self._moving_limb):
                    yield

    def _compact(self, info):
        if self.meter is not None:
            self.meter.record_completion(info)
        return super()._compact(info)

    def _append(self, filename, value):
        value["quality"] = self.quality
        super()._append(filename, value)

    def reset(self, *, seed=None, options=None):
        self._quality_phase, self._moving_limb = "source", None
        observation, info = super().reset(seed=seed, options=options)
        info["quality"] = info["pilot"]["quality"] = self.quality
        return observation, info

    def step(self, action):
        self._quality_phase, self._moving_limb = "actions", None
        base = self.env.unwrapped
        if (not isinstance(action, (bool, np.bool_)) and self.action_space.contains(action)
                and int(action) != self.wait_action):
            self._moving_limb = base.limbs[int(action) // len(base.hold_ids)]
        observation, reward, terminated, truncated, info = super().step(action)
        info["quality"] = self.quality
        return observation, reward, terminated, truncated, info
