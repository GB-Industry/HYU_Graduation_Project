"""Static torque control on admitted contacts; no contact forces or root wrench injection."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from enum import Enum
import math

import mujoco
import numpy as np

from .contact import effective_grip_capacity
from .fatigue import bounded_capacity
from .contact_geometry import ContactMode
from .execution import NativeStats, canonical_geometry, execution_boundary, training
from .geometry_preflight import assess_interval_clearance, contact_pairs
from .grasp import AttachmentStateError, MAX_HELD_SURFACE_DISTANCE
from .locomotion import get_state_summary
from .runtime import compiled_numerical_issues, compute_pose_control, validate_reference_pose
from .static_state import (FEET, HANDS, ReadinessTracker, _canonical_surface, _finite_state,
                           _foot_residual, _unexpected_loaded_contacts)
from .support import FORCE_TOLERANCE, fresh_data
from .support_allocation import allocate_support_forces, current_allocation_mode


class StaticStatus(str, Enum):
    SUCCESS = "SUCCESS"
    REFERENCE_INVALID = "REFERENCE_INVALID"
    TORQUE_LIMITED = "TORQUE_LIMITED"
    CONTACT_LOSS = "CONTACT_LOSS"
    GRASP_OVERLOAD = "GRASP_OVERLOAD"
    STABILIZATION_TIMEOUT = "STABILIZATION_TIMEOUT"
    NONFINITE_STATE = "NONFINITE_STATE"


@dataclass(frozen=True)
class StaticStartupSpec:
    """Explicit instantaneous assessment, optionally used for motor-only preload.

    assess returns without integration; preloaded permits the maintained hold to
    use an admitted candidate. Neither mode certifies future support/readiness.
    The reserve bounds total initial torque, not only feedforward. Zero reserve
    is available for analytical comparison, never for a preloaded hold.
    """

    mode: str = "preloaded"
    max_iterations: int = 4
    transition_s: float = .2
    motor_reserve_fraction: float = .1

    def __post_init__(self):
        if not isinstance(self.mode, str) or self.mode not in ("assess", "preloaded"):
            raise ValueError("Static startup mode must be 'assess' or 'preloaded'")
        if type(self.max_iterations) is not int or not 0 <= self.max_iterations <= 6:
            raise ValueError("Static startup requires 0..6 optimization iterations")
        if (type(self.transition_s) not in (int, float) or not 0 < self.transition_s <= 1.
                or not math.isfinite(self.transition_s)):
            raise ValueError("Static startup transition_s must be finite and in (0, 1]")
        if (type(self.motor_reserve_fraction) not in (int, float)
                or not 0 <= self.motor_reserve_fraction < 1. or not math.isfinite(self.motor_reserve_fraction)):
            raise ValueError("Static startup motor_reserve_fraction must be finite and in [0, 1)")


def _static_source_error(model, data):
    """Fixed maintained motion-safety limits, not static-convergence thresholds."""
    if not _finite_state(model, data):
        return "Nonfinite whole-source state"
    hinges = model.jnt_dofadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
    if (np.linalg.norm(data.qvel[:3]) > .10 or np.linalg.norm(data.qvel[3:6]) > .50
            or np.max(np.abs(data.qvel[hinges]), initial=0.) > 1.):
        return "Whole-source speed safety exceeded (root 0.10 m/s, 0.50 rad/s; hinge 1.0 rad/s)"
    return ""


def assess_static_startup(model, data, scene, profile, reference, manager, *, spec=StaticStartupSpec(), nominal_feet_fraction=.9):
    """Value-only INSTANTANEOUS native diagnostics on copies; never step or adopt.

    Start with full maintained support feedforward, then bounded deterministic
    finite-difference least squares of actual native qacc, including free-root
    rows. Every solve starts from the same live state/warmstart and hand
    equalities. No model, attachment, fatigue, readiness or live-control writes.
    qvel + dt*qacc and contact-point velocities are heuristics, not future bounds.
    Nonzero unactuated requirements remain explicit, never injected or discarded.
    Full preload outside the reserve remains diagnostic only; without a feasible
    seed this bounded optimizer rejects rather than clipping or relaxing bounds.
    """
    if not isinstance(spec, StaticStartupSpec):
        raise ValueError("spec must be a StaticStartupSpec")
    result = {"admissible": False, "reason": "Startup assessment not completed", "spec": asdict(spec),
              "scope": "INSTANTANEOUS copied-state native solve; not equilibrium, future support or readiness",
              "steps": 0, "candidates": [], "selected_candidate": None,
              "analytical_only": spec.motor_reserve_fraction == 0.,
              "transition": {"duration_s": float(spec.transition_s), "shape": "cubic smoothstep",
                             "destination": "maintained quasistatic feedforward plus unchanged impedance",
                             "first_command_may_be_nonzero": True, "torque_slew_rate_guaranteed": False,
                             "prehistory_s": 0.},
              "source_speed_limits": {"root_linear_m_s": .10, "root_angular_rad_s": .50, "hinge_rad_s": 1.}}
    try:
        manager.require_session(model, data, scene)
        if manager.mode != ContactMode.PHYSICAL or manager.profile != profile:
            raise ValueError("Static startup requires the bound physical profile")
        issues = compiled_numerical_issues(model)
        if issues:
            raise ValueError(f"Invalid compiled numerics: {', '.join(issues)}")
        dt = float(model.opt.timestep)
        if abs(spec.transition_s / dt - round(spec.transition_s / dt)) > 1e-8 or spec.transition_s < dt:
            raise ValueError("Static startup transition must use whole native intervals")
        if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
            raise ValueError("Static startup rejects undeclared external forces")
        if any(w.number for w in data.warning):
            raise ValueError("Static startup rejects numerical warnings")
        error = _static_source_error(model, data)
        if error:
            raise ValueError(error)
        validate_reference_pose(model, reference.qpos)
        validate_reference_pose(model, data.qpos)
        joints = model.actuator_trnid[:, 0]
        dofs = model.jnt_dofadr[joints]
        roots = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if (len(roots) != 1 or model.jnt_dofadr[roots[0]] != 0 or len(set(dofs)) != model.nu
                or set(dofs) != set(range(6, model.nv))):
            raise ValueError("Static startup requires one free root and distinct motors on every hinge")
        if dict(reference.contact_intent) != dict(scene.start_configuration):
            raise ValueError("Reference contact intent differs from initialized episode")
        attachments = manager.active_attachments()
        if (set(reference.contact_intent) != set((*FEET, *HANDS)) or set(attachments) != set(HANDS)
                or any(attachments[l].region.id != reference.contact_intent[l] for l in HANDS)
                or set(np.flatnonzero(data.eq_active)) != {a.eq_id for a in attachments.values()}):
            raise ValueError("Static startup requires exactly the declared active hand equalities")
        allowed = {frozenset((f"{l.value.lower()}_geom", f"geom_{h}"))
                   for l, h in reference.contact_intent.items()}
        allocation = estimate_static_feedforward(model, scene, profile, reference,
            **manager._capacity_kwargs(reference.contact_intent),
            **({} if nominal_feet_fraction == .9 else dict(nominal_feet_fraction=nominal_feet_fraction)))
        result["allocation"] = allocation
        scratch = mujoco.MjData(model)
        mujoco.mj_copyData(scratch, model, data)
        feedback = compute_pose_control(model, scratch, reference.target_pose, feedforward={})
        names, physical_limits = feedback.joint_names, np.array(feedback.limits_Nm)
        limits = (1. - spec.motor_reserve_fraction) * physical_limits
        result["physical_motor_limits_Nm"] = dict(zip(names, physical_limits.tolist()))
        result["optimization_motor_limits_Nm"] = dict(zip(names, limits.tolist()))
        result["motor_reserve_scope"] = "total initial motor torque; engineering reserve, NOT future feedback headroom certification"
        feedback_torque = np.array(feedback.desired_Nm)
        full = feedback_torque + np.array([allocation["torques_Nm"][n] for n in names])
        weights = np.ones(model.nv)
        weights[:3], weights[3:6] = 10., 2.
        result["qacc_objective_weights"] = weights.tolist()
        solves = 0

        def solve(torque, *, diagnostic=False):
            nonlocal solves
            if not np.isfinite(torque).all() or np.any(np.abs(torque) > physical_limits):
                raise ValueError("Startup candidate requires motor clipping")
            if not diagnostic and np.any(np.abs(torque) > limits):
                raise ValueError("Startup optimization candidate exceeds engineering motor reserve")
            mujoco.mj_copyData(scratch, model, data)
            scratch.ctrl[:] = torque / model.actuator_gear[:, 0]
            mujoco.mj_forward(model, scratch)
            solves += 1
            if any(w.number for w in scratch.warning) or not _finite_state(model, scratch):
                raise ValueError("Startup native solve produced a warning/nonfinite state")
            if (np.any(scratch.qfrc_actuator[:6])
                    or not np.allclose(scratch.qfrc_actuator[dofs], torque, rtol=0, atol=1e-9)):
                raise ValueError("Startup native actuator torque differs from requested motor torque")
            return scratch.qacc.copy()

        def measure(label, torque, *, diagnostic=False):
            qacc = solve(torque, diagnostic=diagnostic)
            reasons, hands, geometry = [], {}, {}
            if np.any(np.abs(torque) > limits):
                reasons.append("Total initial motor torque exceeds engineering motor reserve")
            feet = manager.foot_sensor.measure(model, scratch, scene, fresh=False)
            for limb in (*FEET, *HANDS):
                region = scene.region(reference.contact_intent[limb])
                canonical = _canonical_surface(model, scratch, region)
                if limb.is_foot:
                    residual = asdict(_foot_residual(model, scratch, limb, region, canonical))
                    residual["limb"] = limb.value
                    geometry[limb.value] = residual
                    foot = feet[limb]
                    if (not foot.measurement_valid or not foot.supporting or foot.slipping
                            or foot.support_regions != (region.id,)
                            or any(c.normal_force > FORCE_TOLERANCE and not c.admissible for c in foot.contacts)):
                        reasons.append(f"{limb.value}: native support/friction/side-face/slip rejected")
                else:
                    g = manager._capture_measurement(limb, region, scratch, kinetic=False)
                    force = manager._reaction(limb, scratch)
                    load, capacity = math.hypot(*force), manager.grip_capacity(limb, region)
                    hands[limb.value] = {"force_world_N": force, "load_N": load,
                                        "capacity_N": capacity, "margin_N": capacity - load, "geometry": g}
                    if (load > capacity or g["penetration_m"] >= .001
                            or g["signed_geom_distance_m"] > MAX_HELD_SURFACE_DISTANCE):
                        reasons.append(f"{limb.value}: native capacity/geometry rejected")
            contacts = []
            predicted_velocity = data.qvel + dt * qacc
            for i, contact in enumerate(scratch.contact):
                pair = tuple(model.geom(int(g)).name for g in (contact.geom1, contact.geom2))
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, scratch, i, wrench)
                if not np.isfinite(wrench).all():
                    raise ValueError("Nonfinite startup contact wrench")
                if frozenset(pair) not in allowed:
                    reasons.append(f"Unexpected native contact: {pair}")
                jp, jr, op, ori = (np.zeros((3, model.nv)) for _ in range(4))
                mujoco.mj_jac(model, scratch, jp, jr, contact.pos, int(model.geom_bodyid[contact.geom1]))
                mujoco.mj_jac(model, scratch, op, ori, contact.pos, int(model.geom_bodyid[contact.geom2]))
                velocity = (jp - op) @ predicted_velocity
                normal = contact.frame[:3]
                contacts.append({"pair": pair, "position_world_m": contact.pos.tolist(),
                                 "frame": contact.frame.reshape(3, 3).tolist(), "distance_m": float(contact.dist),
                                 "efc_address": int(contact.efc_address), "wrench_contact_frame": wrench.tolist(),
                                 "heuristic_tangential_speed_m_s": float(np.linalg.norm(velocity - normal * (normal @ velocity)))})
            residual = scratch.qfrc_bias - scratch.qfrc_passive - scratch.qfrc_constraint - scratch.qfrc_actuator
            inverse = mujoco.MjData(model)
            mujoco.mj_copyData(inverse, model, scratch)
            inverse.qacc[:] = 0.
            mujoco.mj_inverse(model, inverse)
            if any(w.number for w in inverse.warning) or not np.isfinite(inverse.qfrc_inverse).all():
                raise ValueError("Startup inverse diagnostic produced a warning/nonfinite force")
            row = {"name": label, "admissible": not reasons, "reasons": reasons,
                   "commanded_Nm": dict(zip(names, torque.tolist())),
                   "feedforward_Nm": dict(zip(names, (torque - feedback_torque).tolist())),
                   "actuator_utilization_max": float(np.max(np.abs(torque) / physical_limits)),
                   "optimization_utilization_max": float(np.max(np.abs(torque) / limits)),
                   "motor_margin_min_Nm": float(np.min(physical_limits - np.abs(torque))),
                   "optimization_motor_margin_min_Nm": float(np.min(limits - np.abs(torque))),
                   "qacc": qacc.tolist(), "weighted_qacc_norm": float(np.linalg.norm(weights * qacc)),
                   "root_linear_acceleration_m_s2": float(np.linalg.norm(qacc[:3])),
                   "root_angular_acceleration_rad_s2": float(np.linalg.norm(qacc[3:6])),
                   "hinge_acceleration_max_rad_s2": float(np.max(np.abs(qacc[dofs]))),
                   "native_force_balance_residual": residual.tolist(),
                   "unactuated_root_residual": residual[:6].tolist(),
                   "zero_acceleration_inverse_required_generalized_force": inverse.qfrc_inverse.tolist(),
                   "zero_acceleration_inverse_unactuated_root_requirement": inverse.qfrc_inverse[:6].tolist(),
                   "heuristic_qvel_plus_dt_qacc": predicted_velocity.tolist(),
                   "prediction_scope": "first-order heuristic at unchanged geometry; NOT a certified future bound",
                   "hands": hands, "feet": {l.value: {**asdict(f), "status": f.status.value} for l, f in feet.items()},
                   "geometry": geometry, "native_contacts": contacts, "warnings": [int(w.number) for w in scratch.warning]}
            result["candidates"].append(row)
            return row, qacc

        measure("source_baseline", feedback_torque, diagnostic=True)
        best, qacc = measure("full_support_preload", full, diagnostic=True)
        torque = full.copy()
        for iteration in range(spec.max_iterations if np.all(np.abs(full) <= limits) else 0):
            sensitivity = np.zeros((model.nv, model.nu))
            for i in range(model.nu):
                delta = .001 if torque[i] + .001 <= limits[i] else -.001
                probe = torque.copy()
                probe[i] += delta
                sensitivity[:, i] = (solve(probe) - qacc) / delta
            # Stop at the first motor bound and refit the remaining free motors.
            # This bounds the optimization itself, not a clipped native command.
            matrix, target = weights[:, None] * sensitivity, -weights * qacc
            step, free = np.zeros(model.nu), np.ones(model.nu, dtype=bool)
            for _ in range(model.nu + 1):
                previous = step.copy()
                step[free] = np.linalg.lstsq(matrix[:, free], target - matrix[:, ~free] @ step[~free], rcond=1e-8)[0]
                crossed = free & ((torque + step > limits) | (torque + step < -limits))
                if not np.any(crossed):
                    break
                direction = step - previous
                bound = np.where(direction > 0, limits - torque, -limits - torque)
                crossing = np.flatnonzero(crossed)
                ratios = (bound[crossing] - previous[crossing]) / direction[crossing]
                hit = int(crossing[np.argmin(ratios)])
                step = previous + float(np.min(ratios)) * direction
                step[hit], free[hit] = bound[hit], False
            accepted = False
            for fraction in (.999999, .5, .25):
                trial = torque + fraction * step
                row, trial_qacc = measure(f"optimized_{iteration + 1}_{fraction:.6g}", trial)
                if row["weighted_qacc_norm"] < float(np.linalg.norm(weights * qacc)) - 1e-8:
                    torque, qacc, accepted = trial, trial_qacc, True
                    if row["admissible"] and (not best["admissible"] or row["weighted_qacc_norm"] < best["weighted_qacc_norm"]):
                        best = row
                    break
            if not accepted:
                break
        result.update(admissible=best["admissible"], selected_candidate=best["name"] if best["admissible"] else None,
                      reason="Instantaneous candidate admitted; future support/readiness unproven" if best["admissible"]
                             else "; ".join(best["reasons"]),
                      native_forward_solves=solves)
        if best["admissible"]:
            result["feedforward_Nm"] = best["feedforward_Nm"]
    except (ValueError, AttachmentStateError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result.update(admissible=False, reason=str(exc))
    return result


def estimate_static_feedforward(model, scene, profile, reference, *, grip_capacities=None, allocation_mode=None, nominal_feet_fraction=.9):
    """Minimum-change six-root-row balance at real overlap centers, checked not optimized.

    Default nominal shares are 45% per foot and 5% per hand. An explicit bounded
    nominal_feet_fraction changes only the estimated allocation prior, never the
    physical contact forces or constraints. An ordinary NumPy
    least-squares projection balances root force/moment. Only derived hinge torque
    is commanded. Friction, hand capacity and original motor ceilings must admit
    this candidate; failure means this estimate failed, not physical infeasibility.
    None inherits the explicit allocation scope (legacy by default). Opt-in
    constrained estimates do not certify native or impedance-feedback headroom.
    """
    mode = current_allocation_mode() if allocation_mode is None else allocation_mode
    if type(nominal_feet_fraction) not in (int, float) or not math.isfinite(nominal_feet_fraction) or not .1 <= nominal_feet_fraction <= .95:
        raise ValueError("Require an explicit bounded nominal support prior, not applied contact forces")
    if not isinstance(mode, str) or mode not in ("legacy", "constrained"):
        raise ValueError("allocation_mode must be 'legacy' or 'constrained'")
    validate_reference_pose(model, reference.qpos)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = reference.qpos
    scratch.eq_active[:] = False
    mujoco.mj_forward(model, scratch)
    weight = -model.body_subtreemass[model.body("climber_root").id] * model.opt.gravity
    blocks, nominal, points = [], [], []
    for limb in (*FEET, *HANDS):
        region = scene.region(reference.contact_intent[limb])
        if limb.is_foot:
            evidence = next(r for r in reference.residuals if r.limb == limb)
            if evidence.support_point_world is None:
                raise ValueError("Reference requires a measured sole/surface overlap point")
            point = np.array(evidence.support_point_world)
            body = model.geom(f"{limb.value.lower()}_geom").bodyid[0]
            share = .45 if nominal_feet_fraction == .9 else nominal_feet_fraction / 2.
        else:
            site = scratch.site(f"{limb.value.lower()}_site")
            point, body, share = site.xpos.copy(), model.site_bodyid[site.id], .05 if nominal_feet_fraction == .9 else (1.-nominal_feet_fraction) / 2.
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, scratch, jp, jr, point, int(body))
        blocks.append(jp.T)
        nominal.extend(share * weight)
        points.append(tuple(float(v) for v in point))
    jacobian = np.concatenate(blocks, axis=1)
    root = jacobian[:6]
    base = np.array(nominal)
    forces = base + np.linalg.lstsq(root, scratch.qfrc_bias[:6] - root @ base, rcond=None)[0]
    if mode == "constrained":
        joints = model.actuator_trnid[:, 0]
        dofs = model.jnt_dofadr[joints]
        ceiling = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        forces, allocation_diagnostics = allocate_support_forces(
            root, scratch.qfrc_bias[:6], base,
            foot_constraints={i: (canonical_geometry(scene.region(reference.contact_intent[l])).foot_surface_frame.rotation,
                                    min(1.8, scene.region(reference.contact_intent[l]).friction))
                              for i, l in enumerate((*FEET, *HANDS)) if l.is_foot},
            hand_capacities={i: bounded_capacity(effective_grip_capacity(
                profile, scene.region(reference.contact_intent[l]), scene.region(reference.contact_intent[l]).normal),
                l, grip_capacities) for i, l in enumerate((*FEET, *HANDS)) if l.is_hand},
            motor_rows=jacobian[dofs], motor_bias=scratch.qfrc_bias[dofs], motor_limits=ceiling)
    balance = root @ forces - scratch.qfrc_bias[:6]
    if not np.isfinite(forces).all() or np.max(np.abs(balance)) > 1e-8:
        raise ValueError("Static feedforward root balance did not converge")
    for index, limb in enumerate((*FEET, *HANDS)):
        region = scene.region(reference.contact_intent[limb])
        force = forces[3 * index:3 * index + 3]
        if limb.is_foot:
            local = np.array(canonical_geometry(region).foot_surface_frame.rotation).T @ force
            if local[2] <= 5. or np.abs(local[:2]).sum() > min(1.8, region.friction) * local[2] + 1e-8:
                raise ValueError("Static force estimate violates unilateral foot/friction bounds")
        elif np.linalg.norm(force) > bounded_capacity(
                effective_grip_capacity(profile, region, region.normal), limb, grip_capacities):
            raise ValueError("Static force estimate exceeds hand capacity")
    joints = model.actuator_trnid[:, 0]
    dofs = model.jnt_dofadr[joints]
    torque = scratch.qfrc_bias[dofs] - (jacobian @ forces)[dofs]
    ceiling = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    if not np.isfinite(torque).all() or np.any(np.abs(torque) > ceiling):
        raise ValueError("Static force estimate exceeds available motor torque")
    result = {"torques_Nm": {model.joint(int(j)).name: float(v) for j, v in zip(joints, torque)},
              "planned_forces_world_N": forces.reshape(4, 3).tolist(), "support_points_world_m": points,
              "max_root_balance_residual": float(np.max(np.abs(balance))),
              "scope": "reference force estimate; only derived hinge torques applied, no root/contact injection"}
    if mode == "constrained":
        result["allocation_diagnostics"] = allocation_diagnostics
    return result


@execution_boundary
def execute_static_hold(model, data, scene, profile, reference, manager, *, duration=11., settle=1.,
                        score_window=2., disturbance=None, observer=None, keep_samples=True, execution_mode=None,
                        startup: StaticStartupSpec | None = None, interval_clearance: bool = False, nominal_feet_fraction=.9,
                        feedforward_provider=None, target_provider=None):
    """Continue one explicit episode: native stepping, bounded grasps, isolated observers.

    Default protocol is 1s settling + 10s hold, final 2s scored. Feedforward ramps
    over 0.2s while collisions load naturally. A disturbance is a declared finite
    COM force pulse (body, start_s, duration_s, force_world_N), not a state edit.
    Pulse timing must identify whole native intervals relative to episode start.
    Observers receive nonterminal samples and a separate actual terminal snapshot;
    their exceptions propagate after declared external forces are restored.
    startup=None preserves that legacy ramp. Explicit startup is assessed before
    live control writes, and adds whole-source motion-safety guards throughout.
    interval_clearance opts into a pre-command actual-pose interval geometry gate
    and the same endpoint guards. Continuous actual speed caps remain assumptions,
    NOT established by those guards; intended support is not certified.
    """
    if type(interval_clearance) is not bool:
        raise ValueError("interval_clearance must be boolean")
    if feedforward_provider is not None and not callable(feedforward_provider):
        raise ValueError("Motor feedforward provider must be callable")
    if target_provider is not None and not callable(target_provider):
        raise ValueError("Motor target provider must be callable")
    control_target=reference.target_pose
    manager.require_session(model, data, scene)
    if manager.mode != ContactMode.PHYSICAL or manager.profile != profile:
        raise AttachmentStateError("Static physical execution requires its bound physical profile")
    dt = float(model.opt.timestep)
    if (not all(math.isfinite(v) for v in (duration, settle, score_window, dt)) or dt <= 0 or settle < .2
            or score_window <= 0 or duration < settle + score_window
            or abs(duration / dt - round(duration / dt)) > 1e-8):
        raise ValueError("Invalid static integration/settling/scoring budgets")
    total_steps = round(duration / dt)
    from .whole_body_control import current_dynamics, solve_whole_body, apply_dynamics_command
    dynamics = current_dynamics()
    dynamics_last = None
    if dynamics is not None and disturbance is not None:
        raise ValueError("Dynamics control does not yet support declared external-force disturbances")
    if dynamics is not None and (feedforward_provider is not None or target_provider is not None):
        raise ValueError("Motor-prior callbacks are not supported by the separate whole-body dynamics owner")
    if dynamics is not None:
        from dataclasses import replace
        startup_dynamics = (replace(dynamics, motor_reserve_fraction=max(dynamics.motor_reserve_fraction,
            startup.motor_reserve_fraction)) if isinstance(startup, StaticStartupSpec) else dynamics)
    startup_assessment = None
    clearance = None
    if interval_clearance:
        clearance = {"enabled": True, "assessed_intervals": 0, "admitted_intervals": 0, "rejected_intervals": 0,
                     "minimum_interval_clearance_m": None, "worst_pair": None, "worst_assessment": None,
                     "current_assessment": None, "assumptions": (),
                     "bounds": {"dt_s": dt, "root_linear_speed_m_s": .10, "root_angular_speed_rad_s": .50,
                                "hinge_speed_rad_s": 1., "clearance_m": .001, "numeric_uncertainty_m": 1e-6},
                     "conditional_interval_separation": False, "physical_continuous_certified": False,
                     "continuous_certified": False, "intended_support_certified": False,
                     "guarantee_scope": "CONDITIONAL retained unintended-pair interval separation; NOT physical continuous certification",
                     "count_scope": "prospective intervals including rejected attempts; initial gate reused for first command/interval"}
    whole_source_motion = None
    if startup is not None and (not isinstance(startup, StaticStartupSpec) or startup.transition_s > settle):
        raise ValueError("Static startup requires a StaticStartupSpec with transition_s <= settle")
    if startup is not None or interval_clearance:
        whole_source_motion = {"integrated_intervals": 0, "nonfinite_intervals": 0,
                               "speed_limit_exceedance_intervals": 0,
                               "root_linear_max_m_s": None, "root_angular_max_rad_s": None,
                               "joint_max_rad_s": None, "normalized_speed_peak": None,
                               "scope": "all returned integration endpoints, including rejected intervals; finite sampled extrema, NOT continuous-time bounds"}
    if startup is not None:
        startup_assessment = assess_static_startup(model, data, scene, profile, reference, manager, spec=startup,
            **({} if nominal_feet_fraction == .9 else dict(nominal_feet_fraction=nominal_feet_fraction)))
    initial = get_state_summary(model, data, manager)
    if startup_assessment is not None and (not startup_assessment["admissible"] or startup.mode == "assess"
                                           or startup.motor_reserve_fraction == 0.):
        rejected = not startup_assessment["admissible"] or startup.mode == "preloaded"
        reason = startup_assessment["reason"]
        if startup_assessment["admissible"]:
            reason = ("Zero motor reserve is analytical comparison only; no hold executed" if startup.motor_reserve_fraction == 0.
                      else "Assessment only; no hold executed")
        result = {"success": False, "status": StaticStatus.REFERENCE_INVALID.value if rejected
                  else StaticStatus.STABILIZATION_TIMEOUT.value, "reason": reason,
                  "steps": 0, "duration_s": 0., "initial_state": initial, "final_state": initial,
                  "contact_acceptance": False, "controller_convergence": False,
                  "startup": startup_assessment, "whole_source_motion": whole_source_motion,
                  "disturbance_realization": None}
        if keep_samples:
            result["samples"] = []
        if clearance is not None:
            result["interval_clearance"] = clearance
        return result
    start = float(data.time)
    tracker = ReadinessTracker(model, data, manager)
    stance_settled = False
    allowed = {frozenset((f"{limb.value.lower()}_geom", f"geom_{hold}"))
               for limb, hold in reference.contact_intent.items()}
    samples = []
    collect_rows = not training() or keep_samples
    native_stats = NativeStats(model) if not collect_rows else None
    scored_count, scored_ready, scored_rms_sum = 0, True, 0.
    scored_max = {key: None for key in ("root_linear_m_s", "root_angular_rad_s", "joint_max_rad_s", "joint_error_max_rad")}
    scored_foot_sum = {limb.value: 0. for limb in FEET}
    recovery_ready = response_root = response_joint = None
    status, reason, steps = StaticStatus.STABILIZATION_TIMEOUT, "Sustained stabilization not attained", 0
    max_applied = np.zeros(2)
    saturation_duration = 0.
    numerical_warnings = tuple(int(w.number) for w in data.warning)
    applied_external = data.xfrc_applied.copy()
    if np.any(data.qfrc_applied) or np.any(applied_external):
        raise ValueError("Static hold starts without undeclared external force")
    pulse_body = None
    realization = None
    if disturbance is not None:
        force = np.asarray(disturbance["force_world_N"], dtype=float)
        onset, pulse_duration = disturbance["start_s"], disturbance["duration_s"]
        pulse_body = model.body(disturbance["body"]).id
        if (force.shape != (3,) or not np.isfinite(force).all() or not math.isfinite(onset)
                or not math.isfinite(pulse_duration) or onset < settle or pulse_duration <= 0
                or onset + pulse_duration >= duration - score_window
                or model.body_subtreemass[pulse_body] <= 0 or model.body_weldid[pulse_body] == 0):
            raise ValueError("Invalid declared disturbance")
        pulse_start_step, pulse_steps = round(onset / dt), round(pulse_duration / dt)
        if (pulse_steps <= 0 or abs(onset / dt - pulse_start_step) > 1e-8
                or abs(pulse_duration / dt - pulse_steps) > 1e-8):
            raise ValueError("Disturbance timing must use whole native intervals")
        pulse_end_step = pulse_start_step + pulse_steps
        realization = {"applied_steps": 0, "integrated_impulse_world_Ns": [0., 0., 0.],
                       "realized_start_elapsed_s": None, "realized_end_elapsed_s": None,
                       "time_basis": "native integration intervals relative to episode start"}

    def assess_source_interval():
        clearance["assessed_intervals"] += 1
        current = {"interval_index": steps, "command_interval_start_s": float(data.time)}
        try:
            assessment = assess_interval_clearance(
                model, data.qpos, dt, contact_pairs(model, reference.contact_intent),
                root_linear_speed_m_s=.10, root_angular_speed_rad_s=.50, hinge_speed_rad_s=1., clearance_m=.001)
        except (ValueError, FloatingPointError) as exc:
            clearance["rejected_intervals"] += 1
            clearance["conditional_interval_separation"] = False
            clearance["current_assessment"] = {**current, "feasible": False, "classification": "UNCERTIFIED",
                                               "reason": str(exc)}
            raise ValueError("Conditional source interval clearance: " + str(exc)) from exc
        admitted = assessment.feasible and assessment.conditional_interval_separation
        clearance["admitted_intervals" if admitted else "rejected_intervals"] += 1
        clearance.update(bounds=dict(assessment.bounds), assumptions=assessment.assumptions,
                         guarantee_scope=assessment.guarantee_scope,
                         conditional_interval_separation=bool(admitted and not clearance["rejected_intervals"]))
        minimum = assessment.minimum_interval_clearance_m
        if minimum is not None and (clearance["minimum_interval_clearance_m"] is None
                                    or minimum < clearance["minimum_interval_clearance_m"]):
            clearance.update(minimum_interval_clearance_m=minimum, worst_pair=assessment.worst_pair,
                             worst_assessment={**current, "classification": assessment.classification,
                                 "minimum_interval_clearance_m": minimum, "worst_pair": assessment.worst_pair,
                                 "pair_counts": dict(assessment.nominal_result.pair_counts),
                                 "worst_pair_summary": next((asdict(p) for p in assessment.pair_inventory
                                                             if p.geoms == assessment.worst_pair), None)})
        if not admitted:
            # Retain the full current inventory only on rejection, never per row.
            clearance["current_assessment"] = {**current, **assessment.to_dict()}
            raise ValueError("Conditional source interval clearance: " + assessment.reason)

    try:
        if dict(reference.contact_intent) != dict(scene.start_configuration):
            raise ValueError("Reference contact intent differs from initialized episode")
        if interval_clearance:
            assess_source_interval()
        allocation = estimate_static_feedforward(model, scene, profile, reference,
            **manager._capacity_kwargs(reference.contact_intent),
            **({} if nominal_feet_fraction == .9 else dict(nominal_feet_fraction=nominal_feet_fraction)))
        if dynamics is None:
            command = compute_pose_control(model, data, reference.target_pose,
                                           feedforward={} if startup_assessment is None else startup_assessment["feedforward_Nm"])
        else:
            from .contact_motion import reference_frames
            dynamics_frames = reference_frames(model, reference.qpos)
            dynamics_last = solve_whole_body(model, data, manager, dynamics_frames, reference.qpos[:7],
                reference.qpos, np.zeros(model.nv), supports=reference.contact_intent, allowed_pairs=allowed,
                stance_settled=stance_settled, spec=startup_dynamics)
            if not dynamics_last.feasible:
                raise ValueError(dynamics_last.reason)
            command = apply_dynamics_command(model, data, reference.qpos, dynamics_last)
    except ValueError as exc:
        result = {"success": False, "status": StaticStatus.REFERENCE_INVALID.value, "reason": str(exc),
                  "steps": 0, "duration_s": 0., "initial_state": initial, "final_state": initial,
                  "samples": [], "contact_acceptance": False, "controller_convergence": False,
                  "disturbance_realization": realization}
        if startup_assessment is not None:
            result["startup"] = startup_assessment
        if whole_source_motion is not None:
            result["whole_source_motion"] = whole_source_motion
        if clearance is not None:
            result["interval_clearance"] = clearance
        if not collect_rows:
            result.pop("samples")
            result["diagnostics"] = {"mode": "training", "per_tick_rows": False, "chatter_collected": False}
        return result

    joints = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    hinges = model.jnt_dofadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE] if whole_source_motion is not None else None
    before, pulse_active = start, False

    def measure_row(hands, feet, evidence, unintended, *, terminal=False):
        linear, angular = float(np.linalg.norm(data.qvel[:3])), float(np.linalg.norm(data.qvel[3:6]))
        maximum = float(np.max(np.abs(data.qvel[vi])))
        rms = float(np.sqrt(np.mean(data.qvel[vi] ** 2)))
        readiness, control = asdict(evidence), asdict(command)
        if terminal:
            # Recovery may replace ctrl. Keep the last requested impedance metadata,
            # but never present its old commanded torque as the current live control.
            torque = data.ctrl * model.actuator_gear[:, 0]
            control.update(commanded_Nm=tuple(float(v) for v in torque),
                           utilization=tuple(float(v) for v in np.abs(torque) / command.limits_Nm),
                           matches_last_request=bool(np.array_equal(
                               data.ctrl, np.array(command.commanded_Nm) / model.actuator_gear[:, 0])))
            readiness.update(time=float(data.time), root_linear_speed=linear, root_angular_speed=angular,
                             max_hinge_speed=maximum, rms_hinge_speed=rms)
            if status != StaticStatus.SUCCESS:
                readiness.update(ready=False, duration=0., reason=reason)
        return {"time_s": float(data.time), "elapsed_s": float(data.time - start),
                "integrated_elapsed_s": steps * dt, "interval_index": steps - 1 if steps else None,
                "command_interval_start_s": before,
                "root_linear_m_s": linear, "root_angular_rad_s": angular,
                "joint_max_rad_s": maximum, "joint_rms_rad_s": rms,
                "joint_error_max_rad": float(np.max(np.abs(np.array([control_target[name] for name in command.joint_names]) - data.qpos[qi]))),
                "joint_velocity_rad_s": data.qvel[vi].tolist(), "ctrl": data.ctrl.tolist(), "command": control,
                "hands": {limb.value: asdict(hand) for limb, hand in hands.items()},
                "feet": {limb.value: asdict(foot) for limb, foot in feet.items()},
                "readiness": readiness, "unintended_contacts": unintended,
                "disturbance_active": bool(pulse_active and not terminal),
                "pose_available": bool(_finite_state(model, data)),
                "status": status.value if terminal else "RUNNING", "terminal": terminal,
                "reason": reason if terminal else "Static hold is running"}

    def observe(row):
        if observer is not None:
            observed_model = copy.copy(model)
            observed_data = mujoco.MjData(observed_model)
            mujoco.mj_copyData(observed_data, observed_model, data)
            observer(copy.deepcopy(row), observed_model, observed_data)

    try:
        for step in range(total_steps):
            before = float(data.time)
            if interval_clearance and step:
                try:
                    assess_source_interval()
                except ValueError as exc:
                    status, reason = StaticStatus.REFERENCE_INVALID, str(exc)
                    break
            elapsed = before - start
            scale = min(1., elapsed / .2)
            feedforward = {name: scale * value for name, value in allocation["torques_Nm"].items()}
            if startup_assessment is not None:
                blend = min(1., elapsed / startup.transition_s)
                blend = blend * blend * (3. - 2. * blend)
                feedforward = {name: (1. - blend) * startup_assessment["feedforward_Nm"][name] + blend * value
                               for name, value in allocation["torques_Nm"].items()}
            pulse_active = bool(pulse_body is not None and pulse_start_step <= step < pulse_end_step)
            if pulse_body is not None:
                data.xfrc_applied[pulse_body, :3] = force if pulse_active else 0.
            try:
                if dynamics is None:
                    if feedforward_provider is not None:
                        feedforward=feedforward_provider(model,data,manager,elapsed,feedforward)
                    if target_provider is not None:
                        control_target=target_provider(model,data,manager,elapsed,control_target)
                    command = compute_pose_control(model, data, control_target, feedforward=feedforward)
                else:
                    dynamics_last = solve_whole_body(model, data, manager, dynamics_frames, reference.qpos[:7],
                        reference.qpos, np.zeros(model.nv), supports=reference.contact_intent, allowed_pairs=allowed,
                        stance_settled=stance_settled,
                        spec=startup_dynamics if startup is not None and elapsed < startup.transition_s else dynamics)
                    if not dynamics_last.feasible:
                        raise ValueError(dynamics_last.reason)
                    command = apply_dynamics_command(model, data, reference.qpos, dynamics_last)
                decisions = manager.evaluate_and_update()
                if any(not d.maintain for d in decisions.values()) or any(not manager.is_attached(limb) for limb in HANDS):
                    status, reason = StaticStatus.GRASP_OVERLOAD, "Hand capacity/geometry failed before integration"
                    break
                if whole_source_motion is not None and (source_error := _static_source_error(model, data)):
                    status, reason = StaticStatus.STABILIZATION_TIMEOUT, source_error
                    break
                mujoco.mj_step(model, data)
                steps += 1
                if whole_source_motion is not None:
                    # Account before any endpoint guard can reject this interval;
                    # this is measurement only, never fatigue/readiness advancement.
                    speeds = (math.hypot(*data.qvel[:3]), math.hypot(*data.qvel[3:6]),
                              float(np.max(np.abs(data.qvel[hinges]), initial=0.)))
                    whole_source_motion["integrated_intervals"] += 1
                    ratios = tuple(v / bound for v, bound in zip(speeds, (.10, .50, 1.)))
                    finite = all(math.isfinite(v) for v in (*speeds, *ratios))
                    whole_source_motion["nonfinite_intervals"] += int(not finite)
                    whole_source_motion["speed_limit_exceedance_intervals"] += int(any(v > 1. for v in ratios))
                    for key, value in zip(("root_linear_max_m_s", "root_angular_max_rad_s", "joint_max_rad_s"), speeds):
                        if math.isfinite(value):
                            previous = whole_source_motion[key]
                            whole_source_motion[key] = value if previous is None else max(previous, value)
                    if finite:
                        peak = max(ratios)
                        previous = whole_source_motion["normalized_speed_peak"]
                        whole_source_motion["normalized_speed_peak"] = peak if previous is None else max(previous, peak)
                continuous_clock = abs(data.time - before - dt) <= 1e-12
                if pulse_active and continuous_clock and np.array_equal(data.xfrc_applied[pulse_body, :3], force):
                    realization["applied_steps"] += 1
                    realization["integrated_impulse_world_Ns"] = (force * (realization["applied_steps"] * dt)).tolist()
                    if realization["realized_start_elapsed_s"] is None:
                        realization["realized_start_elapsed_s"] = step * dt
                    realization["realized_end_elapsed_s"] = (step + 1) * dt
                if (not continuous_clock or tuple(int(w.number) for w in data.warning) != numerical_warnings):
                    manager.synchronize_from_live()
                    status, reason = StaticStatus.NONFINITE_STATE, "Numerical recovery or discontinuous clock"
                    break
                manager.completed_native_step(before, applied_data=data)
                applied_loads = [math.hypot(*manager._reaction(limb, data)) for limb in HANDS]
                max_applied = np.maximum(max_applied, applied_loads)
                if _unexpected_loaded_contacts(model, data, allowed):
                    status, reason = StaticStatus.CONTACT_LOSS, "Unintended body support in applied native solve"
                    break
                decisions = manager.evaluate_and_update(applied_data=data)
                if any(not d.maintain for d in decisions.values()):
                    status, reason = StaticStatus.GRASP_OVERLOAD, "Hand capacity/geometry failed over integration interval"
                    break
                snapshot = manager.contact_snapshot()
                endpoint = fresh_data(model, data)
                unintended = _unexpected_loaded_contacts(model, endpoint, allowed)
                if (any(not h.active or not h.valid for h in snapshot.hands.values()) or unintended
                        or any(not f.supporting or f.slipping for f in snapshot.feet.values())):
                    status, reason = StaticStatus.CONTACT_LOSS, "Native support/slip/hand geometry or unintended body contact failed"
                    break
                if whole_source_motion is not None and (source_error := _static_source_error(model, data)):
                    status, reason = StaticStatus.STABILIZATION_TIMEOUT, source_error
                    break
                evidence = tracker.sample_after_step(before)
                stance_settled = stance_settled or evidence.ready
                saturation_duration = saturation_duration + dt if any(command.saturated) else 0.
                if collect_rows:
                    row = measure_row(snapshot.hands, snapshot.feet, evidence, unintended)
                    samples.append(row)
                else:
                    native_stats.sample(data, command, snapshot, "HOLD")
                    linear, angular = float(np.linalg.norm(data.qvel[:3])), float(np.linalg.norm(data.qvel[3:6]))
                    maximum = float(np.max(np.abs(data.qvel[vi])))
                    if data.time - start >= duration - score_window - 1e-9:
                        scored_count += 1
                        scored_ready = scored_ready and evidence.ready
                        scored_rms_sum += float(np.sqrt(np.mean(data.qvel[vi] ** 2))) ** 2
                        metrics = (linear, angular, maximum,
                                   float(np.max(np.abs(np.array(reference.qpos)[qi] - data.qpos[qi]))))
                        for key, value in zip(scored_max, metrics):
                            scored_max[key] = value if scored_max[key] is None else max(scored_max[key], value)
                        for limb, foot in snapshot.feet.items():
                            scored_foot_sum[limb.value] += foot.normal_force
                    if disturbance is not None:
                        if recovery_ready is None and step >= pulse_end_step and not pulse_active and evidence.ready:
                            recovery_ready = steps * dt
                        if realization["applied_steps"] and pulse_start_step <= step < pulse_end_step + round(1. / dt):
                            response_root = linear if response_root is None else max(response_root, linear)
                            response_joint = maximum if response_joint is None else max(response_joint, maximum)
            except (ValueError, FloatingPointError) as exc:
                status, reason = StaticStatus.NONFINITE_STATE, str(exc)
                break
            if collect_rows and step % max(1, round(.05 / model.opt.timestep)) == 0:
                observe(row)
            if saturation_duration >= .5:
                status, reason = StaticStatus.TORQUE_LIMITED, "Motor capability saturation persisted for 0.5s"
                break
    finally:
        if pulse_body is not None:
            data.xfrc_applied[pulse_body, :3] = applied_external[pulse_body, :3]
    final = get_state_summary(model, data, manager)
    scored = [s for s in samples if s["elapsed_s"] >= duration - score_window - 1e-9]
    complete = steps == total_steps
    convergence = bool(status == StaticStatus.STABILIZATION_TIMEOUT and complete and len(samples) == steps
                       and scored and all(s["readiness"]["ready"] for s in scored)
                       and max(s["root_linear_m_s"] for s in scored) <= .02
                       and max(s["root_angular_rad_s"] for s in scored) <= .05
                       and max(s["joint_max_rad_s"] for s in scored) <= .1)
    if native_stats is not None:
        convergence = bool(status == StaticStatus.STABILIZATION_TIMEOUT and complete and native_stats.count == steps
                           and scored_count and scored_ready and scored_max["root_linear_m_s"] <= .02
                           and scored_max["root_angular_rad_s"] <= .05 and scored_max["joint_max_rad_s"] <= .1)
    if convergence:
        status, reason = StaticStatus.SUCCESS, "Complete hold with sustained native-contact static convergence"
    try:
        terminal_contacts = _unexpected_loaded_contacts(model, fresh_data(model, data), allowed)
    except ValueError:
        terminal_contacts = None
    terminal_row = measure_row(final.hand_states, final.foot_states, tracker.evidence, terminal_contacts, terminal=True)
    observe(terminal_row)
    result = {"success": convergence, "status": status.value, "reason": reason, "steps": steps,
              "duration_s": steps * dt, "settle_s": settle, "controlled_hold_s": duration - settle,
              "scored_window_s": score_window, "dt_s": dt,
              "contact_acceptance": bool(complete and len(samples) == steps
                                         and status not in (StaticStatus.CONTACT_LOSS, StaticStatus.GRASP_OVERLOAD,
                                                            StaticStatus.NONFINITE_STATE)),
              "controller_convergence": convergence,
              "initial_state": initial, "final_state": final, "allocation": allocation,
              "readiness": terminal_row["readiness"], "terminal_observation": terminal_row,
              "capture_events": copy.deepcopy(manager.capture_events),
              "release_events": copy.deepcopy(manager.releases), "max_applied_hand_load_N": max_applied.tolist(),
              "disturbance": disturbance, "disturbance_realization": realization,
              "scored": {key: max(s[key] for s in scored) if scored else None for key in
                         ("root_linear_m_s", "root_angular_rad_s", "joint_max_rad_s", "joint_error_max_rad")},
              "joint_rms_rad_s": float(np.sqrt(np.mean([s["joint_rms_rad_s"] ** 2 for s in scored]))) if scored else None,
              "actuator_utilization_max": max((max(s["command"]["utilization"]) for s in samples), default=0.),
              "actuator_utilization_mean": float(np.mean([s["command"]["utilization"] for s in samples])) if samples else 0.,
              "saturation_fraction": float(np.mean([any(s["command"]["saturated"]) for s in samples])) if samples else 0.}
    result["feet"] = {limb.value: {"support_fraction": float(np.mean([s["feet"][limb.value]["supporting"] for s in samples])),
                                  "slip_fraction": float(np.mean([s["feet"][limb.value]["slipping"] for s in samples])),
                                  "normal_min_N": min(s["feet"][limb.value]["normal_force"] for s in samples),
                                  "normal_mean_N": float(np.mean([s["feet"][limb.value]["normal_force"] for s in scored])) if scored else None,
                                  "tangential_max_N": max(s["feet"][limb.value]["tangential_force"] for s in samples),
                                  "slip_max_m_s": max(s["feet"][limb.value]["tangential_speed"] for s in samples)}
                      for limb in FEET} if samples else {}
    if native_stats is not None:
        count = native_stats.count
        result.update(contact_acceptance=bool(complete and count == steps and status not in (
                          StaticStatus.CONTACT_LOSS, StaticStatus.GRASP_OVERLOAD, StaticStatus.NONFINITE_STATE)),
                      scored=scored_max,
                      joint_rms_rad_s=math.sqrt(scored_rms_sum / scored_count) if scored_count else None,
                      actuator_utilization_max=native_stats.utilization_max,
                      actuator_utilization_mean=native_stats.utilization_sum / native_stats.utilization_count
                          if native_stats.utilization_count else 0.,
                      saturation_fraction=native_stats.saturated / count if count else 0.,
                      chatter=None, diagnostics={"mode": "training", "per_tick_rows": False, "chatter_collected": False})
        result["feet"] = {limb: {"support_fraction": f["support"] / count, "slip_fraction": f["slip"] / count,
                                  "normal_min_N": f["normal_min"],
                                  "normal_mean_N": scored_foot_sum[limb] / scored_count if scored_count else None,
                                  "tangential_max_N": f["tangential_max"], "slip_max_m_s": f["slip_max"]}
                          for limb, f in native_stats.feet.items()} if count else {}
    if disturbance is not None:
        recovery = next((s["integrated_elapsed_s"] for s in samples if s["interval_index"] >= pulse_end_step
                         and not s["disturbance_active"] and s["readiness"]["ready"]), None)
        response = [s for s in (*samples, terminal_row) if s["interval_index"] is not None
                    and pulse_start_step <= s["interval_index"] < pulse_end_step + round(1. / dt)] if realization["applied_steps"] else []
        result["recovery"] = {"ready_after_pulse_s": recovery,
                              "peak_root_speed_m_s": max((s["root_linear_m_s"] for s in response
                                                         if math.isfinite(s["root_linear_m_s"])), default=None),
                              "peak_joint_speed_rad_s": max((s["joint_max_rad_s"] for s in response
                                                             if math.isfinite(s["joint_max_rad_s"])), default=None)}
        if native_stats is not None:
            index = terminal_row["interval_index"]
            if (realization["applied_steps"] and index is not None
                    and pulse_start_step <= index < pulse_end_step + round(1. / dt)):
                linear, maximum = terminal_row["root_linear_m_s"], terminal_row["joint_max_rad_s"]
                if math.isfinite(linear):
                    response_root = linear if response_root is None else max(response_root, linear)
                if math.isfinite(maximum):
                    response_joint = maximum if response_joint is None else max(response_joint, maximum)
            result["recovery"] = {"ready_after_pulse_s": recovery_ready, "peak_root_speed_m_s": response_root,
                                  "peak_joint_speed_rad_s": response_joint}
    if scored:
        from .controller_diagnostics import _signal_metrics, VELOCITY_NOISE_FLOOR, TORQUE_NOISE_FLOOR
        velocity = np.array([s["joint_velocity_rad_s"] for s in scored])
        torque = np.array([s["command"]["commanded_Nm"] for s in scored])
        worst = int(np.argmax(np.mean(velocity ** 2, axis=0)))
        result["chatter"] = {"joint": samples[-1]["command"]["joint_names"][worst],
                             "velocity": _signal_metrics(velocity[:, worst], VELOCITY_NOISE_FLOOR, model.opt.timestep),
                             "torque": _signal_metrics(torque[:, worst], TORQUE_NOISE_FLOOR, model.opt.timestep)}
    if keep_samples:
        result["samples"] = samples
    if startup_assessment is not None:
        result["startup"] = startup_assessment
    if dynamics is not None:
        result["dynamics_control"] = dict(backend="native_response_whole_body_qp",
            total_torque=True, quasistatic_preload_used_as_command=False,
            last_proposal=dict(dynamics_last.metadata) if dynamics_last is not None else None)
    if whole_source_motion is not None:
        result["whole_source_motion"] = whole_source_motion
    if clearance is not None:
        result["interval_clearance"] = clearance
    return result


def run_static_benchmark(timestep=.002, *, disturbance=None, observer=None, keep_samples=True):
    """Unmodified Stage2 mixed scene/body/contact model with the Stage3 controller."""
    from .contact_benchmarks import make_mixed_fixture, _model_proof
    from .static_state import initialize_static_reference
    from .schema import Limb

    fixture = make_mixed_fixture(timestep)
    intent = {limb: limb.value.lower() for limb in Limb}
    reference, manager = initialize_static_reference(fixture.model, fixture.data, fixture.scene,
                                                     fixture.profile, fixture.reference, intent)
    result = execute_static_hold(fixture.model, fixture.data, manager.scene, fixture.profile,
                                 reference, manager, disturbance=disturbance, observer=observer,
                                 keep_samples=keep_samples)
    result["reference_admission"] = [asdict(r) for r in reference.residuals]
    result["model_proof"] = _model_proof(fixture)
    return result
