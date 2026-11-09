"""Independent Stage1 static pose authoring, never execution or imitation data.

Only the original baseline case, scratch geometry and bounded force estimates
are inputs. Native capture and startup assessment below are instantaneous scratch
solves, not integrated episodes. Main owns supervision and any later qualification.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize

from .contact_geometry import Frame
from .contact_ik import solve_contact_pose
from .geometry_preflight import contact_pairs, inspect_pose_geometry
from .motor_cases import case_fixture
from .motion_support import estimate_support_torques
from .runtime import validate_reference_pose
from .schema import Limb
from .static_control import StaticStartupSpec, assess_static_startup
from .static_state import initialize_static_reference
from .support_allocation import support_allocation_scope
from .whole_body_motion import reference_frames
from .whole_body_reference import solve_whole_body_reference

__all__ = ["build_pose_bank"]

_IK_ITERATIONS = 48
_OPT_ITERATIONS = 6
_OPT_EVALUATIONS = 40  # Per contact configuration and objective, including probes.
_FINALISTS = 3
_TOLERANCE = 1e-6
_WAIST = ("waist_yaw", "waist_pitch", "waist_roll")
# dx, dy, dz, world-Z pelvis yaw, waist yaw offset, waist pitch offset.
_STARTS = (
    ("train", "static_seed", (0., 0., 0., 0., 0., 0.)),
    ("train", "moderate_crouch", (.012, -.012, -.025, .04, -.025, .055)),
    ("train", "moderate_lateral", (-.018, -.008, -.012, -.05, .035, .025)),
    ("heldout", "moderate_crouch", (-.009, -.017, -.019, -.035, .02, .045)),
    ("heldout", "moderate_lateral", (.021, -.005, .009, .065, -.04, -.025)),
    ("train", "exploratory_raise003", (0., 0., .003, 0., 0., 0.)),
    ("train", "exploratory_lateral003", (.003, 0., .003, .01, -.01, 0.)),
    ("heldout", "exploratory_raise005", (-.002, .001, .005, -.008, .008, 0.)),
    ("train", "exploratory_pelvis016", (0., 0., .008, .16, -.16, 0.)),
    ("train", "exploratory_pelvis022", (.002, 0., .012, .22, -.22, 0.)),
    ("train", "exploratory_pelvis026", (-.002, .001, .008, .26, -.26, 0.)),
    ("heldout", "exploratory_pelvis019", (.001, -.001, .01, .19, -.19, 0.)),
)
_OBJECTIVES = {
    "neutral_facing": (-.10, .10),
    "left_hip_turned": (-.48, -.12),
    "right_hip_turned": (.12, .48),
}


class _Stopped(RuntimeError):
    pass


class _EvaluationLimit(RuntimeError):
    pass


class _BudgetFailure(RuntimeError):
    def __init__(self, error):
        self.error = error


def _effort(model, qpos, torque):
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(int(j)).name for j in joints]
    limits = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    torque = np.asarray(torque, dtype=float)
    if torque.shape != (25,) or not np.isfinite(torque).all() or np.any(np.abs(torque) > limits):
        raise ValueError("Estimated effort requires finite, unclipped motor torques")
    upper = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
    squared = (torque / limits) ** 2
    elbows = [qpos[int(model.joint(side + "_elbow").qposadr[0])] for side in ("left", "right")]
    # A weak bent-elbow preference, not an all-straight or maximum-extension goal.
    comfort = float(np.mean(((np.asarray(elbows) - .6) / .8) ** 2))
    all_effort, upper_effort = float(np.sum(squared)), float(np.sum(squared[upper]))
    return {"all_effort": all_effort, "upper_effort": upper_effort,
            "moderate_arm_penalty": comfort, "objective": all_effort + upper_effort + .04 * comfort}


def build_pose_bank(budget, output=None, *, before_optimizer=None):
    """Return a JSON-value ``stage1_pose_bank_v1`` authoring report.

    ``budget`` is a required zero-argument headroom predicate returning bool.
    Main should close over its monotonic deadline/cleanup reserve and resource
    meter. False returns a partial bank; exceptions from the predicate propagate.
    Checks bracket each bounded library call and each optimizer evaluation. They
    cannot interrupt a library call: external supervision is still required.

    ``output`` optionally names a NEW JSON file in an existing directory; nothing
    is read from it. No XML is exported: all poses bind to the original case XML
    hash, which main can export from case_fixture's metadata. Torque arrays are
    Nm in actuator order, NOT normalized actions or MuJoCo ctrl (divide by gear).
    Starts and candidates require exact capture AND original startup assessment;
    neither those gates nor optimization constitute physical validation.
    All configurations' unoptimized starts are attempted before candidate search.
    """
    if not callable(budget):
        raise TypeError("budget must be a zero-argument bool headroom predicate")
    if before_optimizer is not None and not callable(before_optimizer):
        raise TypeError("before_optimizer must charge the granted invocation before execution")
    authoring = {
        "source": "case_fixture(train_baseline, train_nominal); static seed and scratch geometry only",
        "fixed_world": True, "trajectory_inputs": False, "teacher_actions": False,
        "imitation_data": False, "physical_validated": False,
        "torque_units": "Nm", "torque_order": [],
        "effort_definition": {"upper_effort": "sum of physical-capacity-normalized squared torque over ten arm motors; excludes waist",
                              "all_effort": "sum of physical-capacity-normalized squared torque over all 25 motors",
                              "objective": "all_effort + upper_effort + 0.04 * moderate_arm_penalty"},
        "parameter_order": ["root_dx_m", "root_dy_m", "root_dz_m", "pelvis_yaw_rad", "waist_yaw_delta_rad", "waist_pitch_delta_rad"],
        "hip_turn_convention": "world-Z pelvis rotation; left negative, right positive; feet frames unchanged",
        "limits": {"contact_configurations": 2, "start_proposals_per_configuration": len(_STARTS),
                   "ik_iterations_per_solve": _IK_ITERATIONS, "optimizer_iterations": _OPT_ITERATIONS,
                   "evaluations_per_objective": _OPT_EVALUATIONS, "finalists_per_objective": _FINALISTS,
                   "startup_iterations": 4, "inherited_fixture_contact_ik_iterations": 200,
                   "inherited_force_allocation_iterations": 2000},
        "calls": {}, "contact_configurations": [], "failed_proposals": [],
        "search_completed": False, "stop_reason": None,
        "scope": "Local static authoring only; no integrated hold, sustained support, readiness or global optimum certified",
    }
    bank = {"schema": "stage1_pose_bank_v1", "model_xml_sha256": None, "physical_parameters": None,
            "starts": [], "candidates": [], "authoring": authoring}

    def check():
        try:
            allowed = budget()
        except Exception as error:
            # A supervisor's ValueError must not become a failed pose proposal.
            raise _BudgetFailure(error) from error
        if type(allowed) is not bool:
            raise TypeError("budget() must return bool, with deadline/headroom enforced by main")
        if not allowed:
            raise _Stopped("Main headroom predicate stopped static authoring")

    def call(name, function, *args, **kwargs):
        check()
        if name == "optimizer" and before_optimizer is not None:
            try:
                before_optimizer()
            except Exception as error:
                raise _BudgetFailure(error) from error
        authoring["calls"][name] = authoring["calls"].get(name, 0) + 1
        value = function(*args, **kwargs)
        check()
        return value

    def failed(proposal, stage, cause, **details):
        authoring["failed_proposals"].append({"id": proposal, "stage": stage, "cause": str(cause),
                                               "physical_validated": False, **details})

    try:
        model, _, scene, profile, original_seed, metadata = call("fixture", case_fixture,
            profile_key="train_baseline", world_key="train_nominal")
        if (model.nq, model.nv, model.nu) != (32, 31, 25):
            raise ValueError("Stage1 requires the original 32/31/25 free-root motor rig")
        digest = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
        if digest != metadata["model_xml_sha256"]:
            raise ValueError("Original model XML hash mismatch")
        bank["model_xml_sha256"] = digest
        bank["physical_parameters"] = profile.to_dict()
        joints = model.actuator_trnid[:, 0]
        names = [model.joint(int(j)).name for j in joints]
        authoring["torque_order"] = names
        limits = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        original_seed = np.array(original_seed, dtype=float, copy=True)
        configurations = [("C0", dict(scene.start_configuration)),
                          ("LF_foot_target", {**scene.start_configuration, Limb.LEFT_FOOT: "foot_target"})]

        def admit(pose, configured, contacts):
            validate_reference_pose(model, pose)
            geometry = call("geometry", inspect_pose_geometry, model, pose, contact_pairs(model, contacts))
            if not geometry.feasible:
                raise ValueError("Geometry rejected: " + geometry.reason)
            data = mujoco.MjData(model)
            reference, manager = call("capture", initialize_static_reference, model, data, configured,
                                      profile, np.array(pose, copy=True), dict(contacts))
            with support_allocation_scope("constrained"):
                startup = call("startup", assess_static_startup, model, data, manager.scene, profile,
                               reference, manager, spec=StaticStartupSpec())
            if not startup["admissible"]:
                raise ValueError("Startup rejected: " + startup["reason"])
            preload = np.array([startup["feedforward_Nm"][n] for n in names])
            stance = np.array([startup["allocation"]["torques_Nm"][n] for n in names])
            if (not np.isfinite([preload, stance]).all()
                    or np.any(np.abs(preload) > .9 * limits) or np.any(np.abs(stance) > limits)):
                raise ValueError("Startup/stance torque outside original motor bounds; no clipping allowed")
            if not np.allclose(reference.qpos, pose, rtol=0, atol=1e-12):
                raise ValueError("Admission changed the proposed coordinates")
            return {"qpos": list(reference.qpos), "preload": preload.tolist(), "stance_feedforward": stance.tolist(),
                    "contacts": {l.value: contacts[l] for l in Limb}, "physical_validated": False,
                    "estimated_effort": _effort(model, reference.qpos, stance),
                    "admission": {"geometry_feasible": True, "capture_admitted": True,
                                  "startup_admissible": True, "steps": 0,
                                  "selected_candidate": startup["selected_candidate"],
                                  "native_forward_solves": startup.get("native_forward_solves", 0),
                                  "reason": startup["reason"],
                                  "scope": "Exact scratch capture and instantaneous motor-only startup; future support unproven"}}

        def solve(parameters):
            x = np.asarray(parameters)
            c, s = math.cos(x[3]), math.sin(x[3])
            rotation = np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.))) @ np.asarray(root.rotation)
            goal = Frame(tuple(np.asarray(root.position) + x[:3]), tuple(map(tuple, rotation)))
            return call("whole_body_ik", solve_whole_body_reference, model, configured, profile, seed.copy(),
                dict(contacts), root_target=goal,
                waist_target={**waist, "waist_yaw": waist["waist_yaw"] + x[4], "waist_pitch": waist["waist_pitch"] + x[5]},
                support_frames=dict(frames), max_iterations=_IK_ITERATIONS, tolerance=_TOLERANCE)

        contexts = []
        for config_id, contacts in configurations:
            configured = replace(scene, start_configuration=dict(contacts))
            config_record = {"id": config_id, "contacts": {l.value: contacts[l] for l in Limb},
                             "resolved": False, "physical_validated": False}
            authoring["contact_configurations"].append(config_record)
            try:
                seed = original_seed.copy()
                if config_id != "C0":
                    solved = call("contact_ik", solve_contact_pose, model, configured, profile, seed,
                                  dict(contacts), max_iterations=_IK_ITERATIONS, tolerance=_TOLERANCE)
                    if not solved.admitted:
                        raise ValueError("Contact configuration capture unresolved: " + solved.reason)
                    seed = np.array(solved.qpos, copy=True)
                    # Same declared initial compression as make_natural_fixture,
                    # applied once to a newly authored source, never tuned to load.
                    seed[2] -= 1e-6
                    config_record["initial_compression_m"] = 1e-6
                validate_reference_pose(model, seed)
                root, frames = call("frames", reference_frames, model, seed)
                waist = {n: float(seed[int(model.joint(n).qposadr[0])]) for n in _WAIST}
                config_record["resolved"] = True
            except ValueError as error:
                failed(config_id, "configuration", error)
                continue

            contexts.append((config_id, configured, contacts, seed, root, frames, waist))
            for index, (split, family, parameters) in enumerate(_STARTS):
                proposal = f"{config_id}_start_{index}"
                try:
                    solved = solve(parameters)
                    if not solved.converged:
                        raise ValueError("Whole-body geometry unresolved: " + solved.reason)
                    entry = admit(solved.qpos, configured, contacts)
                    if any(np.max(np.abs(np.asarray(entry["qpos"]) - old["qpos"])) < 1e-4 for old in bank["starts"]):
                        raise ValueError("Duplicate start pose, including across train/heldout splits")
                    bank["starts"].append({"id": proposal, "split": split, "family": f"{config_id}_{family}",
                        "role": "unoptimized_ppo_start", "parameters": list(parameters), **entry})
                except ValueError as error:
                    failed(proposal, "start", error, split=split, parameters=list(parameters))

        for config_id, configured, contacts, seed, root, frames, waist in contexts:
            for objective, yaw_bounds in _OBJECTIVES.items():
                proposal = f"{config_id}_{objective}"
                bounds = [(-.04, .04), (-.035, .025), (-.04, .055), yaw_bounds]
                for name, radius in (("waist_yaw", .45), ("waist_pitch", .18)):
                    joint = model.joint(name)
                    bounds.append((max(-radius, float(joint.range[0]) - waist[name]),
                                   min(radius, float(joint.range[1]) - waist[name])))
                cache = {}

                def evaluate(parameters):
                    check()
                    x = np.asarray(parameters, dtype=float)
                    key = tuple(x)
                    if key in cache:
                        return cache[key]
                    if len(cache) >= _OPT_EVALUATIONS:
                        raise _EvaluationLimit("Bounded posture evaluation cap reached")
                    row = {"cost": 1e6, "margins": np.full(6, -1.), "parameters": x.tolist()}
                    cache[key] = row
                    try:
                        if (x.shape != (6,) or not np.isfinite(x).all()
                                or any(not lo <= v <= hi for v, (lo, hi) in zip(x, bounds))):
                            raise ValueError("Optimizer proposal outside finite posture bounds")
                        solved = solve(x)
                        if not solved.converged or solved.collisions:
                            raise ValueError("Whole-body geometry unresolved: " + solved.reason)
                        pose = np.array(solved.qpos)
                        validate_reference_pose(model, pose)
                        matrix = np.empty(9)
                        mujoco.mju_quat2Mat(matrix, pose[3:7])
                        delta = matrix.reshape(3, 3) @ np.asarray(root.rotation).T
                        actual_yaw = math.atan2(delta[1, 0], delta[0, 0])
                        if abs(actual_yaw - x[3]) > _TOLERANCE:
                            raise ValueError("Solved pelvis did not actually explore the requested hip turn")
                        estimate = call("support_estimate", estimate_support_torques, model, configured, profile,
                                        pose, dict(contacts), allocation_mode="constrained", motor_reserve_fraction=.1)
                        diag = estimate["allocation_diagnostics"]
                        feet, hands = list(diag["feet"].values()), list(diag["hands"].values())
                        margins = np.array([
                            1. - max([r.position_error / _TOLERANCE for r in solved.residuals]
                                     + [r.orientation_error / _TOLERANCE for r in solved.residuals]
                                     + [v / _TOLERANCE for v in solved.waist_errors.values()]),
                            1. - estimate["root_balance_residual"] / 1e-8,
                            min(f["normal_margin_N"] for f in feet) / 100.,
                            min(f["l1_friction_margin_N"] for f in feet) / 100.,
                            min(h["margin_N"] for h in hands) / 100.,
                            1. - diag["optimization_motor_utilization_max"],
                        ])
                        effort = _effort(model, pose, [estimate["torques_Nm"][n] for n in names])
                        if not np.isfinite(margins).all() or np.any(margins < 0):
                            raise ValueError("Constrained geometry/root/friction/capacity/torque margins rejected")
                        row.update(cost=effort["objective"], margins=margins, qpos=pose,
                                   effort=effort, allocation=diag, actual_pelvis_yaw_rad=actual_yaw)
                    except ValueError as error:
                        failed(proposal, "optimization_evaluation", error, parameters=x.tolist())
                    return row

                optimization = {"success": False, "message": "Not run"}
                try:
                    # Independently solved yaw probes, not a path or warm-start trajectory.
                    seeds = []
                    for fraction in (.5, .1, .9):
                        yaw = (1. - fraction) * yaw_bounds[0] + fraction * yaw_bounds[1]
                        x = np.array([0., 0., .01, yaw, np.clip(-yaw, *bounds[4]), 0.])
                        seeds.append((evaluate(x)["cost"], x))
                    x0 = min(seeds, key=lambda item: item[0])[1]
                    result = call("optimizer", minimize, lambda x: evaluate(x)["cost"], x0.copy(),
                        method="SLSQP", bounds=bounds,
                        constraints=[{"type": "ineq", "fun": lambda x: evaluate(x)["margins"].copy()}],
                        options={"maxiter": _OPT_ITERATIONS, "ftol": 1e-4, "eps": .002})
                    optimization = {"success": bool(result.success), "message": str(result.message)}
                    evaluate(result.x)
                except _EvaluationLimit as error:
                    optimization.update(success=False, message=str(error))
                except ValueError as error:
                    failed(proposal, "optimizer", error)
                    optimization["message"] = str(error)
                ranked = sorted((row for row in cache.values() if "qpos" in row), key=lambda row: row["cost"])
                candidate_index = len(bank["candidates"])
                for row in ranked[:_FINALISTS]:
                    try:
                        entry = admit(row["qpos"], configured, contacts)
                        candidate = {"id": proposal, "family": objective, "objective": objective,
                            "role": "efficient_candidate_not_ppo_start_or_imitation", **entry,
                            "search_effort": row["effort"], "estimated_allocation": row["allocation"],
                            "parameters": row["parameters"], "actual_pelvis_yaw_rad": row["actual_pelvis_yaw_rad"],
                            "optimization": {**optimization, "evaluations": len(cache), "bounds": bounds,
                                             "selection": "lowest original stance-feedforward effort among admitted finalists; local estimate only"}}
                        if len(bank["candidates"]) == candidate_index:
                            bank["candidates"].append(candidate)
                        elif entry["estimated_effort"]["objective"] < bank["candidates"][candidate_index]["estimated_effort"]["objective"]:
                            bank["candidates"][candidate_index] = candidate
                    except ValueError as error:
                        failed(proposal, "candidate_admission", error, parameters=row["parameters"])
                if len(bank["candidates"]) == candidate_index:
                    failed(proposal, "candidate", "No exactly admitted constrained finalist")
        authoring["search_completed"] = True
    except _BudgetFailure as error:
        raise error.error
    except _Stopped as error:
        authoring["stop_reason"] = str(error)
        failed("authoring", "budget", error)
    except ValueError as error:
        authoring["stop_reason"] = str(error)
        failed("authoring", "fixture", error)

    configurations_present = {tuple(sorted(s["contacts"].items())) for s in bank["starts"]}
    authoring["counts"] = {"starts": len(bank["starts"]), "candidates": len(bank["candidates"]),
                           "train": sum(s["split"] == "train" for s in bank["starts"]),
                           "heldout": sum(s["split"] == "heldout" for s in bank["starts"]),
                           "start_contact_configurations": len(configurations_present)}
    authoring["start_requirements_met"] = (len(configurations_present) >= 2
        and authoring["counts"]["train"] >= 2 and authoring["counts"]["heldout"] >= 1)
    payload = json.dumps(bank, indent=2, sort_keys=True, allow_nan=False)
    if output is not None:
        with Path(output).open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    return bank
