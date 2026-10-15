"""Schema-2 pilot transport and read-only native evidence, not a physics wrapper.

Cases change only by constructing a new named environment at reset. All native
observations, rewards, masks and finite-horizon flags are forwarded unchanged.
Source freezing belongs to the caller, never to the action loop.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import gymnasium as gym
import mujoco
import numpy as np

from boulder_v1.contact import GripDecision
from boulder_v1.execution import execution_scope
from boulder_v1.fatigue import advance_stamina
from boulder_v1.grasp import GraspManager
from boulder_v1.pretraining import make_scoped_env, scope_cases
from boulder_v1.static_state import _integration_state
from boulder_v1.support import fresh_data

CASES = tuple(scope_cases())


def evidence_value(value):
    """JSON values without MappingProxy deepcopy or silent NaN sanitization."""
    if isinstance(value, Enum):
        return evidence_value(value.value)
    if isinstance(value, GripDecision):
        result = {f.name: getattr(value, f.name) for f in fields(value)}
        if (value.utilization == math.inf and value.maintain is False
                and math.isfinite(value.required_load) and value.required_load >= 0
                and math.isfinite(value.effective_capacity) and 0 <= value.effective_capacity <= 1e-9):
            result.update(utilization=None, utilization_available=False,
                          utilization_unavailable_reason="zero-capacity guard ratio")
        return evidence_value(result)
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: evidence_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(evidence_value(k)): evidence_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return evidence_value(value.tolist())
    if isinstance(value, np.generic):
        return evidence_value(value.item())
    if isinstance(value, (list, tuple)):
        return [evidence_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite evidence is not JSON evidence")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported evidence type: {type(value).__name__}")


def write_json(path, value, exclusive=False):
    """Publish a fully fsynced JSON file atomically; exclusive never overwrites."""
    path = Path(path)
    text = json.dumps(evidence_value(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def source_hashes():
    paths = [p for p in (ROOT / "src").rglob("*") if p.is_file()
             and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")]
    paths.append(ROOT / "scripts/ppo_pilot_support.py")
    trainer = ROOT / "scripts/train_ppo_pilot.py"
    if trainer.is_file():
        paths.append(trainer)
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def action_label(env, index):
    base = env.unwrapped
    if isinstance(base, PilotEnv):
        base = base.env.unwrapped
    if isinstance(index, (bool, np.bool_)) or not base.action_space.contains(index):
        return f"INVALID:{index}"
    if int(index) == base.wait_action:
        return "WAIT"
    return f"{base.limbs[int(index) // len(base.hold_ids)].value}:{base.hold_ids[int(index) % len(base.hold_ids)]}"


def _model_sha(model):
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def check_safety(obs, reward, info):
    """Finite data and exact reward accounting; physical aborts are not corruption."""
    try:
        evidence_value(obs)
        evidence_value(info)
        if not math.isfinite(reward):
            raise ValueError("Nonfinite reward")
        mask = np.asarray(obs["action_mask"])
        if mask.ndim != 1 or not np.isin(mask, (0, 1)).all():
            raise ValueError("Invalid structural mask")
        if np.asarray(obs["observation_valid"]).shape != (1,) or obs["observation_valid"][0] != 1:
            raise ValueError("Invalid native observation")
        if not info.get("observation_valid", False) or info.get("status") == "NONFINITE_STATE":
            raise ValueError("Native numerical corruption")
        if "reward_terms" in info and reward != sum(info["reward_terms"].values()):
            raise ValueError("Reward breakdown is not exact")
    except (ValueError, TypeError, KeyError, OverflowError) as failure:
        raise RuntimeError(str(failure)) from failure


def _channels(base):
    data = base.data
    arrays = (data.qpos, data.qvel, data.ctrl, data.qacc_warmstart, data.qacc,
              data.efc_force, data.qfrc_actuator, data.qfrc_applied, data.xfrc_applied)
    if not math.isfinite(float(data.time)) or not all(np.isfinite(v).all() for v in arrays):
        raise RuntimeError("Nonfinite authoritative native state/forces")
    if data.qfrc_applied.any() or data.xfrc_applied.any() or data.qfrc_actuator[:6].any():
        raise RuntimeError("Undeclared external or root forces")
    if any(w.number for w in data.warning):
        raise RuntimeError("Native warning or numerical recovery")


class PilotEnv(gym.Env):
    """Spawn-picklable child factory with a coprime nine-cell episode schedule."""

    metadata = {"render_modes": []}

    def __init__(self, rank=0, output=None, training=True, case_index=None, seed=314159):
        super().__init__()
        for name, value in (("rank", rank), ("seed", seed)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(training, bool):
            raise TypeError("training must be a bool")
        if case_index is not None and (isinstance(case_index, bool) or not isinstance(case_index, Integral)
                                       or not 0 <= case_index < len(CASES)):
            raise ValueError("case_index must select one of the nine cells")
        if not training and case_index is None:
            raise ValueError("Evaluation requires a fixed case_index")
        self.rank, self.seed, self.training, self.case_index = int(rank), int(seed), training, case_index
        self.output = None if output is None else Path(output)
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=True)
        self.episode_index = -1
        self._done = True
        # Construction declares spaces only. No settling or native episode here.
        self.env = self._make_env(self.rank % len(CASES) if case_index is None else case_index)
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space

    def _make_env(self, index):
        case = CASES[index]
        return make_scoped_env(case.profile.name, case.task_name, record_samples=False)

    @property
    def case(self):
        return self.env.case

    @property
    def wait_action(self):
        return self.env.wait_action

    def action_index(self, limb, target):
        return self.env.action_index(limb, target)

    def _append(self, filename, value):
        if self.output is not None:
            text = json.dumps(evidence_value(value), separators=(",", ":"), allow_nan=False) + "\n"
            with (self.output / filename).open("a", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())

    @contextmanager
    def _audit_native(self):
        """Observe stock native calls exactly once, including source settling."""
        base = self.env.unwrapped
        step, complete = mujoco.mj_step, GraspManager.completed_native_step

        def native_step(model, data, *args, **kwargs):
            if model is not base.model or data is not base.data or self._updates != self._native_steps:
                raise RuntimeError("Unowned session or missing fatigue interval")
            _channels(base)
            before = float(data.time)
            result = step(model, data, *args, **kwargs)
            self._native_steps += 1
            _channels(base)
            if abs(float(data.time) - before - base.timestep) > 1e-12:
                raise RuntimeError("Discontinuous native clock")
            return result

        def completed(manager, before, *, applied_data=None):
            if (manager is not base.manager or applied_data is not base.data
                    or manager.model is not base.model or manager.data is not base.data
                    or manager.profile is not base.profile or manager.scene is not base.scene
                    or not manager.fatigue_enabled or self._native_steps != self._updates + 1):
                raise RuntimeError("Unowned or duplicate fatigue callback")
            prior = dict(manager.fatigue_snapshot())
            loads = {l: math.hypot(*manager._reaction(l, applied_data)) if manager.is_attached(l) else 0.
                     for l in prior}
            integration = _integration_state(base.model, base.data).copy()
            complete(manager, before, applied_data=applied_data)
            self._updates += 1
            current = manager.fatigue_snapshot()
            for limb, state in current.items():
                expected = advance_stamina(prior[limb].stamina, attached=state.attached, load=loads[limb],
                    base_capacity=state.base_capacity, fatigue_rate=manager.profile.grip_fatigue_rate,
                    recovery_rate=manager.profile.grip_recovery_rate, dt=base.timestep)
                if not (state.step_count == prior[limb].step_count + 1 == self._updates
                        and state.time == float(base.data.time) and state.interval_start_time == before
                        and state.dt == base.timestep and state.load == loads[limb] and state.stamina == expected
                        and state.force_epoch == ("applied_preintegration_solve" if state.attached else "detached_recovery")):
                    raise RuntimeError("Inexact native fatigue clock/count/load/evolution")
            if not np.array_equal(integration, _integration_state(base.model, base.data)):
                raise RuntimeError("Fatigue callback changed native integration state")
            _channels(base)

        with patch.object(mujoco, "mj_step", native_step), \
                patch.object(GraspManager, "completed_native_step", completed):
            yield
        if self._updates != self._native_steps:
            raise RuntimeError("Native steps and fatigue intervals differ")

    def _measure(self):
        base = self.env.unwrapped
        _channels(base)
        state = _integration_state(base.model, base.data).copy()
        fatigue, reference = dict(base.manager.fatigue_snapshot()), base.reference
        with execution_scope(base.execution_mode, base.model):
            endpoint = fresh_data(base.model, base.data)
            pelvis = endpoint.body("pelvis").xpos.copy()
            # subtree_com excludes wall/holds, unlike whole-model COM or root qpos.
            com = endpoint.subtree_com[base.model.body("climber_root").id].copy()
            snapshot = base.manager.contact_snapshot()
        if (not np.array_equal(state, _integration_state(base.model, base.data))
                or fatigue != base.manager.fatigue_snapshot() or reference is not base.reference):
            raise RuntimeError("Endpoint measurement mutated state/fatigue/reference")
        measurement_valid = all(h.measurement_valid for h in snapshot.hands.values()) and all(
            f.measurement_valid for f in snapshot.feet.values())
        if not measurement_valid:
            raise RuntimeError("Invalid native contact measurement")
        result = {"pelvis_world_m": pelvis, "climber_com_world_m": com,
                  "hands": snapshot.hands, "feet": snapshot.feet, "contacts": snapshot.configuration,
                  "contact_measurement_valid": bool(measurement_valid),
                  "contacts_valid": all(h.active and h.valid for h in snapshot.hands.values()) and all(
                      f.supporting and not f.slipping for f in snapshot.feet.values()),
                  "fatigue": fatigue, "native_time_s": float(base.data.time),
                  "contact_force_epoch": "fresh_endpoint_solve"}
        try:
            return evidence_value(result)
        except (ValueError, TypeError) as failure:
            raise RuntimeError(str(failure)) from failure

    def action_masks(self):
        base = self.env.unwrapped
        if base.manager is None:
            return self.env.action_masks()
        state, fatigue, reference = (_integration_state(base.model, base.data).copy(),
                                     dict(base.manager.fatigue_snapshot()), base.reference)
        with execution_scope(base.execution_mode, base.model):
            mask = self.env.action_masks()
        if (np.asarray(mask).shape != (self.action_space.n,) or not np.isin(mask, (0, 1)).all()
                or not np.array_equal(state, _integration_state(base.model, base.data))
                or fatigue != base.manager.fatigue_snapshot() or reference is not base.reference):
            raise RuntimeError("Invalid mask or impure structural query")
        if not self._done and not np.asarray(mask).any():
            raise RuntimeError("Empty mask at a live decision")
        return mask

    def _compact(self, info):
        keys = ("scope_case", "training_scope", "status", "reason", "goal_reached", "physical_failure",
                "transfer_success", "observation_valid", "termination_reason", "action_duration_s", "reward_terms",
                "observation_schema_version", "native_terminated", "native_truncated", "scope_budget_terminal",
                "discount_contract", "native_time_s", "episode_time_s", "actions_taken", "pelvis_highwater_gain_m")
        try:
            return evidence_value({k: info[k] for k in keys if k in info})
        except (ValueError, TypeError) as failure:
            raise RuntimeError(str(failure)) from failure

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("Reset options cannot change named pilot cells")
        super().reset(seed=seed)
        self.env.close()
        self.episode_index += 1
        index = (self.rank + 4 * self.episode_index) % len(CASES) if self.case_index is None else self.case_index
        self.env = self._make_env(index)
        if self.env.observation_space != self.observation_space or self.env.action_space != self.action_space:
            raise RuntimeError("Named cell changed the original schema-2 spaces")
        self.episode_seed = int(seed) if seed is not None else self.seed + self.rank + 1009 * self.episode_index
        self._native_steps = self._updates = 0
        self._started = time.perf_counter()
        self._model_hash = _model_sha(self.env.unwrapped.model)
        self._done = False
        with self._audit_native():
            observation, raw = self.env.reset(seed=self.episode_seed)
        base = self.env.unwrapped
        self._session = (base.model, base.data, base.manager, base.scene, base.profile)
        self._initial = self._measure()
        self._minimum_pelvis_z = self._initial["pelvis_world_m"][2]
        self._source_steps = self._native_steps
        self._rows, self._return, self._terms = [], 0., Counter()
        info = self._compact(raw)
        check_safety(observation, 0., info)
        if not self.observation_space.contains(observation) or not np.array_equal(
                observation["action_mask"], self.action_masks()):
            raise RuntimeError("Reset observation/structural mask mismatch")
        if (self._source_steps != round(2. / base.timestep) or _model_sha(base.model) != self._model_hash
                or not self._initial["contacts_valid"]):
            raise RuntimeError("Invalid settled source/count/model")
        info["pilot"] = {"rank": self.rank, "episode_index": self.episode_index, "seed": self.episode_seed,
                         "scope_case": self.case.name, "source_native_steps": self._source_steps,
                         "compiled_model_sha256": self._model_hash, "initial": self._initial,
                         "reset_wall_time_s": time.perf_counter() - self._started}
        return observation, info

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Reset a new pilot episode before stepping")
        base = self.env.unwrapped
        before = self._measure()
        state, fatigue, reference = (_integration_state(base.model, base.data).copy(),
                                     dict(base.manager.fatigue_snapshot()), base.reference)
        count, mask = self._native_steps, self.action_masks()
        release_count = len(base.manager.releases)
        label = action_label(self, action)
        started = time.perf_counter()
        with self._audit_native():
            observation, reward, terminated, truncated, raw = self.env.step(action)
        self._done = bool(terminated or truncated)
        info = self._compact(raw)
        check_safety(observation, reward, info)
        if not self.observation_space.contains(observation) or not np.array_equal(
                observation["action_mask"], self.action_masks()):
            raise RuntimeError("Observation/structural mask mismatch")
        after = self._measure()
        steps = self._native_steps - count
        if (any(a is not b for a, b in zip(self._session,
                (base.model, base.data, base.manager, base.scene, base.profile)))
                or _model_sha(base.model) != self._model_hash):
            raise RuntimeError("Native session or compiled model changed within episode")
        if abs(info["action_duration_s"] - steps * base.timestep) > 1e-8 or any(
                s.step_count - fatigue[l].step_count != steps for l, s in base.manager.fatigue_snapshot().items()):
            raise RuntimeError("Inexact decision duration or fatigue count")
        move = base.last_transfer
        if move is not None:
            if (move["steps"] != steps or not np.array_equal(state, move["initial_integration_state"])
                    or not np.array_equal(_integration_state(base.model, base.data), move["final_integration_state"])):
                raise RuntimeError("Broken native executor state handoff")
        expected_reference = move["final_reference"] if info.get("transfer_success") and move is not None else reference
        if base.reference is not expected_reference:
            raise RuntimeError("Broken control reference handoff")
        physical = bool(info.get("physical_failure"))
        if physical and not terminated:
            raise RuntimeError("Physical abort is not terminal")
        rejection = steps == 0 and not physical and not info.get("transfer_success") and info["status"] != "SUCCESS"
        if rejection and (not np.array_equal(state, _integration_state(base.model, base.data))
                          or fatigue != base.manager.fatigue_snapshot() or reference is not base.reference):
            raise RuntimeError("Zero-time rejection changed state/fatigue/reference")
        z = after["pelvis_world_m"][2]
        self._minimum_pelvis_z = min(self._minimum_pelvis_z, z)
        drop = max(0., self._initial["pelvis_world_m"][2] - z)
        large_fall = bool(drop > .15 and not rejection)
        admission = (move or {}).get("support_admission")
        admission = None if admission is None else {k: admission[k] for k in (
            "admitted", "reason", "scope", "finite", "contacts", "native_hands", "native_feet",
            "estimated_hands", "estimated_feet", "applied_unintended", "endpoint_unintended",
            "motor_utilization_max", "root_balance_residual") if k in admission}
        guard = (move or {}).get("guard_failure")
        if guard is not None:
            guard = {k: guard[k] for k in ("force_epoch", "hands", "feet", "decisions", "source_contact",
                "unintended_contacts", "applied_unintended", "endpoint_unintended", "time_s", "steps") if k in guard}
            if "decisions" in guard:
                guard["decisions"] = {l: GripDecision(**d) if isinstance(d, Mapping) else d
                                      for l, d in guard["decisions"].items()}
            guard["force_epoch_available"] = guard.get("force_epoch") is not None
            guard.setdefault("force_epoch", None)
        releases = base.manager.releases[release_count:]
        try:
            guard_value = evidence_value(guard)
        except (ValueError, TypeError) as failure:
            raise RuntimeError(str(failure)) from failure
        contact_guard = bool(releases) or bool(guard_value and (
            any(guard_value.get(k) for k in ("unintended_contacts", "applied_unintended", "endpoint_unintended"))
            or any(d.get("maintain") is False for d in guard_value.get("decisions", {}).values())
            or any(h.get("active") is False or h.get("valid") is False for h in guard_value.get("hands", {}).values())
            or any(f.get("supporting") is False or f.get("slipping") is True for f in guard_value.get("feet", {}).values())))
        native_contact_class = ("ENDPOINT_NATIVE_CONTACT_INVALID" if not after["contacts_valid"] else
                                "NATIVE_CONTACT_GUARD_FAILURE" if contact_guard else None)
        admission_failure = bool(admission is not None and admission.get("admitted") is False) or (
            info["status"] == "CONTROL_FAILURE" and "remaining-hand capacity" in info["reason"])
        support_failure = None if not admission_failure else {
            "reason": info["reason"], "remaining_hand_capacity_failure": "remaining-hand capacity" in info["reason"],
            "source_admission": admission, "estimated_demand_N": None, "remaining_capacity_N": None,
            "failed_estimator_load_available": False, "force_epoch": None,
            "scope": "Reported admission/estimator failure; endpoint loads are in after, not failed estimated demand"}
        control_class = ("SUPPORT_ADMISSION_FAILURE_NOT_NATIVE_RUPTURE" if admission_failure else "CONTROL_FAILURE") \
            if info["status"] == "CONTROL_FAILURE" else None
        outcome = ("GOAL" if info.get("goal_reached") else "MEASURED_LARGE_FALL" if large_fall else
                   "SUPPORT_ADMISSION_ABORT_NOT_MEASURED_FALL" if physical and admission_failure and not contact_guard else
                   "PHYSICAL_ABORT_NOT_MEASURED_FALL" if physical else
                   "STRUCTURAL_REJECTION_NOT_FALL" if info["status"] == "INVALID_ACTION" else
                   "LOCAL_REFERENCE_REJECTION_NOT_FALL" if rejection else info["status"])
        diagnostics = {k: move.get(k) if move is not None else None for k in (
            "actuator_utilization_max", "foot_slip_max_m_s", "max_tracking_error_m", "diagnostics")}
        row = {"rank": self.rank, "episode_index": self.episode_index, "seed": self.episode_seed,
               "scope_case": self.case.name, "decision": len(self._rows) + 1,
               "action_index": int(action) if isinstance(action, Integral) else str(action), "action_label": label,
               "action": label, "actor_steps": steps,
               "mask_count": int(np.count_nonzero(mask)), "allowed_action_indices": np.flatnonzero(mask),
               "allowed_action_labels": [action_label(self, int(i)) for i in np.flatnonzero(mask)],
               "action_structurally_admitted": bool(self.action_space.contains(action) and mask[int(action)])
                   if not isinstance(action, (bool, np.bool_)) else False,
               "outcome": outcome, "reward": reward, "reward_terms": info["reward_terms"],
               "status": info["status"], "reason": info["reason"], "terminated": bool(terminated),
               "truncated": bool(truncated), "termination_reason": info.get("termination_reason"),
               "physical_failure": physical, "goal_reached": bool(info.get("goal_reached")),
               "preexecution_rejection": rejection, "invalid_action": info["status"] == "INVALID_ACTION",
               "contact_invalid": not after["contacts_valid"], "native_contact_failure_class": native_contact_class,
               "control_failure_class": control_class, "support_admission_failure": support_failure,
               "support_admission": admission, "guard_failure": guard_value,
               "last_applied_interval_hands": after["fatigue"] if steps else None,
               "large_fall": large_fall, "pelvis_drop_from_initial_m": drop,
               "pelvis_gain_m": z - self._initial["pelvis_world_m"][2],
               "com_gain_m": after["climber_com_world_m"][2] - self._initial["climber_com_world_m"][2],
               "before": before, "after": after, "progress": observation["progress"],
               "action_duration_s": info["action_duration_s"], "native_intervals": steps,
               "episode_physical_time_s": float(base.data.time) - self._initial["native_time_s"],
               "wall_time_s": time.perf_counter() - started, "diagnostics": diagnostics,
               "grip_guard_releases": releases, "capture_events": base.manager.capture_events,
               "compiled_model_sha256": self._model_hash, "state_fatigue_reference_checks_passed": True}
        try:
            row = evidence_value(row)
        except (ValueError, TypeError) as failure:
            raise RuntimeError(str(failure)) from failure
        self._rows.append(row)
        self._return += reward
        self._terms.update(info["reward_terms"])
        self._append("actions.jsonl", row)
        info["pilot"] = row
        if self._done:
            episode = {"rank": self.rank, "episode_index": self.episode_index, "seed": self.episode_seed,
                "scope_case": self.case.name, "goal_reached": bool(info.get("goal_reached")),
                "physical_failure": physical, "termination_reason": info.get("termination_reason"),
                "outcome": outcome, "reward": self._return, "return": self._return, "reward_terms": dict(self._terms),
                "action_count": len(self._rows), "action_labels": [r["action_label"] for r in self._rows],
                "first_action": self._rows[0]["action_label"], "pelvis_gain_m": row["pelvis_gain_m"],
                "com_gain_m": row["com_gain_m"], "pelvis_highwater_gain_m": info.get("pelvis_highwater_gain_m"),
                "maximum_measured_pelvis_drop_m": max(0., self._initial["pelvis_world_m"][2] - self._minimum_pelvis_z),
                "large_fall": any(r["large_fall"] for r in self._rows),
                "rejections": sum(r["preexecution_rejection"] and not r["invalid_action"] for r in self._rows),
                "invalid_actions": sum(r["invalid_action"] for r in self._rows),
                "contact_invalid_decisions": sum(r["contact_invalid"] for r in self._rows),
                "native_contact_failure_classes": dict(Counter(r["native_contact_failure_class"] for r in self._rows
                                                               if r["native_contact_failure_class"])),
                "control_failure_classes": dict(Counter(r["control_failure_class"] for r in self._rows
                                                         if r["control_failure_class"])),
                "support_admission_failures": sum(r["support_admission_failure"] is not None for r in self._rows),
                "native_duration_s": row["episode_physical_time_s"], "source_native_intervals": self._source_steps,
                "source_duration_s": self._source_steps * base.timestep,
                "native_intervals": self._native_steps - self._source_steps, "fatigue_updates": self._updates,
                "initial": self._initial, "final": after, "compiled_model_sha256": self._model_hash,
                "wall_time_s": time.perf_counter() - self._started, "evidence_valid": True}
            self._append("episodes.jsonl", episode)
            info["pilot_episode"] = episode
            info["episode"] = {"r": self._return, "l": len(self._rows), "t": episode["wall_time_s"]}
        return observation, reward, terminated, truncated, info

    def close(self):
        self.env.close()
        self._done = True
