#!/usr/bin/env python3
"""Native reference-alias audit and one bounded five-action ascent; no PPO.

An admitted counterfactual on identical native data proves controller relevance,
not that equivalent natural histories reach this exact state. Schema 2 reduces
aliasing; float32 compression, endpoint/future foot-force solves, moving constraint
data and other unexposed internals preclude a strict Markov-completeness claim.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boulder_v1 import rl_env
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.runtime import compute_pose_control
from boulder_v1.schema import Limb
from boulder_v1.static_state import FEET, HANDS, _integration_state, initialize_static_reference
from boulder_v1.whole_body_motion import reference_frames
from boulder_v1.whole_body_reference import solve_whole_body_reference

NEW_FIELDS = frozenset(("control_reference", "warmstart"))


def source_hashes():
    paths = [*ROOT.joinpath("src").rglob("*.py"), Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def native_snapshot(env):
    """Copy integration state, defined native measurements and owner evidence."""
    values = {f"{label}.{name}": value.copy() if isinstance(value, np.ndarray) else value
              for label, owner in (("model", env.model), ("option", env.model.opt),
                                   ("stat", env.model.stat))
              for name in dir(owner) if not name.startswith("_")
              if isinstance(value := getattr(owner, name), (np.ndarray, float, int, bool, str))}
    # Inactive sparse/dual workspace getters can expose uninitialized arena
    # memory with this primal solver. Compare defined outputs, not that workspace.
    values.update({f"data.{name}": getattr(env.data, name).copy() for name in (
        "qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "act", "eq_active", "qfrc_applied", "xfrc_applied",
        "qfrc_bias", "qfrc_passive", "qfrc_actuator", "qfrc_constraint", "actuator_force", "efc_force",
        "xpos", "xquat", "xmat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat")})
    values.update(integration=_integration_state(env.model, env.data),
                  contacts=tuple((float(c.dist), int(c.geom1), int(c.geom2), tuple(c.pos), tuple(c.frame),
                                  tuple(c.friction), int(c.efc_address)) for c in env.data.contact),
                  warnings=tuple((int(w.number), int(w.lastinfo)) for w in env.data.warning),
                  fatigue=dict(env.manager.fatigue_snapshot()),
                  captures=copy.deepcopy(env.manager.capture_events),
                  releases=copy.deepcopy(env.manager.releases),
                  attachments=env.manager.active_attachments())
    return values


def assert_native_unchanged(before, env):
    after = native_snapshot(env)
    if before.keys() != after.keys():
        raise AssertionError("Native snapshot fields changed")
    for key in before:
        if isinstance(before[key], np.ndarray):
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)
        elif before[key] != after[key]:
            raise AssertionError(f"Native/owner evidence changed: {key}")


def audit_reference_alias(env):
    """Admit on separate scratch, then compare one control request without mj_step."""
    original = env.reference
    native = native_snapshot(env)
    forbidden = AssertionError("Observation/counterfactual attempted native integration or future selection")
    with patch("mujoco.mj_step", side_effect=forbidden), \
            patch.object(rl_env, "choose_hand_reference", side_effect=forbidden), \
            patch.object(rl_env, "foot_motion", side_effect=forbidden), \
            patch.object(rl_env, "execute_transfer", side_effect=forbidden):
        before = env._observation()
        before_info = env._info("AUDIT", "Read-only source", 0.)
        root, frames = reference_frames(env.model, original.qpos)
        waist = {name: original.target_pose[name] for name in ("waist_yaw", "waist_pitch", "waist_roll")}
        waist["waist_pitch"] += .03
        solution = solve_whole_body_reference(
            env.model, env.scene, env.profile, original.qpos, original.contact_intent,
            root_target=root, waist_target=waist, support_frames=frames)
        if not solution.converged:
            raise AssertionError(solution.reason)
        for residual in solution.residuals:
            if residual.target != frames[residual.limb]:
                raise AssertionError("Counterfactual changed a fixed contact target")
        np.testing.assert_allclose(solution.qpos[:7], original.qpos[:7], rtol=0, atol=1e-15)
        admission_data = mujoco.MjData(env.model)
        alternate, admitted_manager = initialize_static_reference(
            env.model, admission_data, env.scene, env.profile, solution.qpos,
            original.contact_intent, **env.manager._capacity_kwargs(original.contact_intent))
        admitted = admitted_manager.contact_snapshot()
        if (admitted.configuration != dict(original.contact_intent)
                or any(not h.active or not h.valid for h in admitted.hands.values())
                or any(not f.supporting or f.slipping for f in admitted.feet.values())):
            raise AssertionError("Counterfactual did not pass four-contact native admission")
        try:
            env.reference = alternate
            after = env._observation()
            after_info = env._info("AUDIT", "Read-only source", 0.)
        finally:
            env.reference = original
            env._observation()
        base_fields = sorted(before.keys() - NEW_FIELDS)
        for key in base_fields:
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)
        np.testing.assert_array_equal(before["warmstart"], after["warmstart"])
        if before_info != after_info:
            raise AssertionError("Reference substitution changed physical info")
        if np.array_equal(before["control_reference"], after["control_reference"]):
            raise AssertionError("Schema 2 failed to distinguish admitted references")

        # Match WAIT's first support allocation using the SAME native foot points
        # and capacity bounds. No forces, reference qpos or roots are injected.
        snapshot = env.manager.contact_snapshot()
        points = {}
        for limb in FEET:
            loaded = [c for c in snapshot.feet[limb].contacts
                      if c.admissible and c.region_id == original.contact_intent[limb]]
            if not snapshot.feet[limb].supporting or snapshot.feet[limb].slipping or not loaded:
                raise AssertionError("Source lacks intended native foot support")
            points[limb] = tuple(np.average([c.point for c in loaded], axis=0,
                                           weights=[c.normal_force for c in loaded]))
        allocation = estimate_support_torques(
            env.model, env.scene, env.profile, env.data.qpos, original.contact_intent,
            foot_points=points, grip_capacities={
                l: env.manager.grip_capacity(l, env.scene.region(original.contact_intent[l])) for l in HANDS})
        scratch = [mujoco.MjData(env.model), mujoco.MjData(env.model)]
        for data in scratch:
            mujoco.mj_copyData(data, env.model, env.data)
            np.testing.assert_array_equal(_integration_state(env.model, data), native["integration"])
        commands = [compute_pose_control(env.model, data, reference.target_pose,
                                         feedforward=allocation["torques_Nm"])
                    for data, reference in zip(scratch, (original, alternate))]
        for data, command in zip(scratch, commands):
            np.testing.assert_array_equal(data.qpos, env.data.qpos)
            np.testing.assert_array_equal(data.qvel, env.data.qvel)
            np.testing.assert_array_equal(data.qacc_warmstart, env.data.qacc_warmstart)
            if (not np.isfinite(command.commanded_Nm).all()
                    or np.any(np.abs(command.commanded_Nm) > np.array(command.limits_Nm))
                    or any(env.model.joint(name).type[0] != mujoco.mjtJoint.mjJNT_HINGE
                           for name in command.joint_names)):
                raise AssertionError("Counterfactual command exceeds the unchanged motor interface")
        delta = np.abs(np.array(commands[1].commanded_Nm) - commands[0].commanded_Nm)
        largest = int(delta.argmax())
        if delta[largest] <= .01:
            raise AssertionError("Admitted reference did not meaningfully change commanded torque")
        assert_native_unchanged(native, env)
    return {"scope": "Admitted counterfactual controller relevance, not equivalent natural histories",
            "old_observation_exact_alias": True, "old_fields_compared": base_fields,
            "physical_info_exactly_equal": True, "alternate_static_admitted": True,
            "same_native_state_in_two_independent_scratch_data": True,
            "native_integration_steps": 0, "live_native_model_and_fatigue_unchanged": True,
            "fixed_contact_targets_unchanged": True, "virtual_root_unchanged": True,
            "waist_pitch_offset_rad": .03, "solve_iterations": solution.iterations,
            "max_contact_position_error_m": max(r.position_error for r in solution.residuals),
            "max_contact_orientation_error_rad": max(r.orientation_error for r in solution.residuals),
            "max_waist_error_rad": max(solution.waist_errors.values()),
            "control_reference_max_delta": float(np.max(np.abs(after["control_reference"] - before["control_reference"]))),
            "largest_torque_delta_Nm": float(delta[largest]), "largest_torque_delta_joint": commands[0].joint_names[largest],
            "original_command_Nm": commands[0].commanded_Nm[largest],
            "alternate_command_Nm": commands[1].commanded_Nm[largest],
            "motor_limit_Nm": commands[0].limits_Nm[largest],
            "support_root_balance_residual": allocation["root_balance_residual"]}


def run_audit(execution_mode="audited"):
    start = time.perf_counter()
    hashes = source_hashes()
    env = BoulderEnv(execution_mode=execution_mode, max_actions=5)
    observation, info = env.reset(seed=17)
    alias = audit_reference_alias(env)
    schema = {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                    "bounds": "unbounded" if key in NEW_FIELDS else "declared Gym space"}
              for key, value in observation.items()}
    route = ((None, None), (Limb.RIGHT_HAND, "reach_target"), (None, None),
             (Limb.LEFT_FOOT, "foot_target"), (Limb.LEFT_HAND, "left_reach_target"))
    rows = []
    execute = rl_env.execute_transfer
    calls = 0

    def checked_transfer(model, data, scene, profile, reference, manager, request, **kwargs):
        nonlocal calls
        if reference is not env.reference:
            raise AssertionError("Transfer did not receive the exact current reference")
        result = execute(model, data, scene, profile, reference, manager, request, **kwargs)
        calls += 1
        return result

    with patch.object(rl_env, "execute_transfer", side_effect=checked_transfer):
        for index, (limb, target) in enumerate(route):
            incoming = env.reference
            action = env.wait_action if limb is None else env.action_index(limb, target)
            observation, reward, terminated, truncated, info = env.step(action)
            if (not env.observation_space.contains(observation)
                    or not all(np.isfinite(v).all() for v in observation.values())
                    or not observation["observation_valid"][0] or info["observation_schema_version"] != 2
                    or not info["observation_valid"] or not np.isfinite(reward)):
                raise AssertionError("Native route returned an invalid schema-2 observation")
            if (info["status"] != "SUCCESS" or truncated or terminated != (index == len(route) - 1)
                    or info["goal_reached"] != (index == len(route) - 1)
                    or limb is None and env.reference is not incoming
                    or limb is not None and env.reference is not env.last_transfer["final_reference"]):
                raise AssertionError(f"Native route action {index}: {info['status']}: {info['reason']}")
            rows.append({"action": "WAIT" if limb is None else f"{limb.value}:{target}",
                         "status": info["status"], "reward": reward, "terminated": terminated,
                         "truncated": truncated, "goal_reached": info["goal_reached"],
                         "native_time_s": info["native_time_s"], "action_duration_s": info["action_duration_s"],
                         "observation_valid": info["observation_valid"],
                         "reference_is_exact_current_object": True})
    if calls != 3 or info["termination_reason"] != "GOAL":
        raise AssertionError("Five-action native route failed to finish at GOAL")
    return {"observation_schema_version": 2, "execution_mode": execution_mode,
            "source_hashes": hashes, "source_hashes_stable_during_run": source_hashes() == hashes,
            "ppo_or_training_run": False, "strict_markov_completeness_claimed": False,
            "limitations": ["Float32 compression is not injective",
                            "Foot-force points come from endpoint/future scratch solves",
                            "Full moving-constraint data and other native/manager internals are not exposed",
                            "Compiled model and geometry are constant within an environment, not fully observed",
                            "Counterfactual aliasing is not empirical equivalent-natural-history evidence"],
            "normalization": {"control_reference": "CURRENT reference qpos: root xyz relative to settled source / leg_reach; quaternion unchanged; motor hinges (angle - ROM midpoint) / ROM half-range",
                              "warmstart": "CURRENT data.qacc_warmstart: root linear / leg_reach in s^-2; remaining angular/hinge entries in rad/s^2; no clipping",
                              "reference_root_role": "Virtual metadata only; all 25 actuators are hinges, never free-root commands"},
            "dimensions": {name: int(getattr(env.model, name)) for name in ("nq", "nv", "nu")},
            "schema": schema, "reference_alias": alias, "native_five_action_route": rows,
            "goal_reached": info["goal_reached"], "wall_time_s": time.perf_counter() - start}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--output-file", type=Path, default=ROOT / "outputs/stage6b1-observation.json")
    parser.add_argument("--execution-mode", choices=("audited", "training"), default="audited")
    args = parser.parse_args(argv)
    if not args.output.parent.is_dir() or args.output.exists() or args.output.is_symlink():
        parser.error("Use a NEW output file in an existing parent directory")
    report = run_audit(args.execution_mode)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "goal_reached": report["goal_reached"],
                      "source_hashes_stable_during_run": report["source_hashes_stable_during_run"],
                      "largest_torque_delta_Nm": report["reference_alias"]["largest_torque_delta_Nm"],
                      "strict_markov_completeness_claimed": False, "wall_time_s": report["wall_time_s"]},
                     allow_nan=False))
    return 0 if report["source_hashes_stable_during_run"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
