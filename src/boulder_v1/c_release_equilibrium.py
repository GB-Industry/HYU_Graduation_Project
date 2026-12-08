"""Read-only fixed-pose equilibrium screen for Native directional-v1 / Toe-v1.

Reactions are estimates, not commands. A witness is not release permission,
dynamic support, or evidence that the computed motor targets realize the loads.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import mujoco as mj
import numpy as np

from .grasp import MAX_HELD_SURFACE_DISTANCE
from .schema import Limb
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from .unified_body import Variant
from .unified_contact import ContactModel
from .unified_native import NativeContactEnv


_LIMBS = tuple(Limb)
_SIDES = 16
_TOL = 1e-6


@dataclass(frozen=True)
class Reaction:
    limb: Limb
    hold: str
    point_world_m: tuple[float, float, float]
    force_world_N: tuple[float, float, float]  # hold on climber
    contact_id: int | None  # scratch solve row; None for a hand anchor
    normal_N: float | None  # predicted, per foot point
    capacity_N: float | None  # fatigue-adjusted, per hand


@dataclass(frozen=True)
class ReleaseEquilibrium:
    status: Literal["feasible", "negative", "inconclusive"]
    reason: str  # machine-readable
    detail: str
    torque_targets_Nm: tuple[float, ...] | None = None  # actuator order
    torques_Nm: dict[str, float] = field(default_factory=dict)  # by hinge name
    reactions: tuple[Reaction, ...] = ()
    free_root_residual: tuple[float, ...] = ()  # three forces, three torques in root DOF coordinates


@dataclass(frozen=True)
class _Point:
    limb: Limb
    hold: str
    pos: np.ndarray
    jac: np.ndarray  # translational Jacobian, force maps through its transpose
    rays: np.ndarray  # world force vectors, as columns
    contact_id: int | None = None
    normal: np.ndarray | None = None
    cap: float | None = None
    outer: np.ndarray | None = None  # hand halfspaces in Cartesian force coordinates
    outer_rhs: np.ndarray | None = None


def _motor_box(m, reserve):
    root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "root")
    free = np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    joints = m.actuator_trnid[:, 0]
    if (not np.array_equal(free, [root]) or np.any(joints < 0) or m.nu == 0
            or not np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
            or not np.all(m.actuator_dyntype == mj.mjtDyn.mjDYN_NONE)
            or not np.all(m.actuator_gaintype == mj.mjtGain.mjGAIN_FIXED)
            or not np.all(m.actuator_biastype == mj.mjtBias.mjBIAS_NONE)
            or not np.all(m.actuator_gainprm[:, 0] == 1.)
            or not np.all(m.actuator_ctrllimited)
            or not np.array_equal(np.sort(joints), np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_HINGE))
            or not np.all(m.jnt_limited[joints]) or m.nv != 6 + m.nu
            or m.opt.disableflags & mj.mjtDisableBit.mjDSBL_ACTUATION
            or m.opt.disableactuator):
        raise ValueError("Expected one free root and one enabled, bounded direct motor per limited hinge")
    ctrl = m.actuator_ctrlrange.copy()
    limited = m.actuator_forcelimited.astype(bool)
    ctrl[limited, 0] = np.maximum(ctrl[limited, 0], m.actuator_forcerange[limited, 0])
    ctrl[limited, 1] = np.minimum(ctrl[limited, 1], m.actuator_forcerange[limited, 1])
    gear = m.actuator_gear[:, 0]
    box = np.sort(ctrl * gear[:, None], axis=1)
    limited = m.jnt_actfrclimited[joints].astype(bool)
    box[limited, 0] = np.maximum(box[limited, 0], m.jnt_actfrcrange[joints[limited], 0])
    box[limited, 1] = np.minimum(box[limited, 1], m.jnt_actfrcrange[joints[limited], 1])
    if (not np.isfinite(box).all() or np.any(gear == 0.) or np.any(ctrl[:, 0] > ctrl[:, 1])
            or np.any(box[:, 0] > 0.) or np.any(box[:, 1] < 0.)):
        raise ValueError("Motor torque intervals must be finite and contain zero")
    return np.arange(6) + m.jnt_dofadr[root], joints, m.jnt_dofadr[joints], box * (1. - reserve)


def _hand_point(cm, d, i, h, stamina, horizon):
    m = d.model
    eq = cm.eq_lookup[i, h]
    active = np.flatnonzero(d.eq_active & (cm.eq_hands == i))
    if not np.array_equal(active, [eq]):
        raise ValueError("retained hand does not have the requested active grip")
    rows = (d.efc_type[:d.nefc] == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:d.nefc] == eq)
    hand, hold = m.eq_obj1id[eq], m.eq_obj2id[eq]
    if (m.eq_type[eq] != mj.mjtEq.mjEQ_CONNECT or (hand, hold) != tuple(cm.eq_bodies[eq])
            or rows.sum() != 3 or m.body_dofnum[hold] != 0 or m.body_rootid[hold] == m.body_rootid[hand]):
        raise ValueError("missing assembled hand-to-static-hold connect")
    anchor = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ m.eq_data[eq, :3]
    geom = cm.hold_geoms[h]
    gap = mj.mj_geomDistance(m, d, cm.limb_geoms[i], geom, 1., None)
    if (not np.isfinite(anchor).all() or not -cm.rules.max_penetration_m < gap <= MAX_HELD_SURFACE_DISTANCE
            or not np.linalg.norm(d.efc_pos[:d.nefc][rows]) <= MAX_HELD_SURFACE_DISTANCE):
        raise ValueError("grip anchor or palm gap is outside the held-contact limits")

    # Native's pull cone measures hand-on-hold. The LP uses the opposite force.
    axis = -(d.geom_xmat[geom].reshape(3, 3) @ cm.pull_local[h])
    cosine, base, rate = cm.cone_cos[h], cm.capacity[h], cm.rules.fatigue_rate
    threshold = cm.rules.cone_min_load
    if (not np.isclose(np.linalg.norm(axis), 1.) or not 0. < cosine <= 1.
            or not np.isfinite([base, rate, threshold]).all() or base <= 0. or min(rate, threshold) < 0.):
        raise ValueError("expected a unit pull axis, acute cone and valid grip capacity/fatigue")
    # D <= base * (stamina - horizon * rate * (D/base)**2) for constant demand D.
    cap = float(base * (2. * stamina / (1. + np.sqrt(1. + 4. * horizon * rate * stamina))))
    if not np.isfinite(cap):
        raise ValueError("nonfinite fatigue-adjusted capacity")
    t1 = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(axis, t1)
    azimuth = 2. * np.pi * np.arange(_SIDES) / _SIDES
    ring = np.cos(azimuth)[:, None] * t1 + np.sin(azimuth)[:, None] * t2
    theta = np.arccos(cosine)
    unit = np.vstack([axis, *(np.cos(a) * axis + np.sin(a) * ring for a in theta * np.array([1/3, 2/3, 1.]))])
    # Convex hull of the sampled unit forces and zero: inner to both cone and cap.
    # The outer LP permits Native's sub-threshold off-axis load, via relaxed planes.
    cone_planes = cosine * ring - np.sin(theta) * axis
    outer = np.vstack((unit, np.eye(3), -np.eye(3), cone_planes))
    outer_rhs = np.r_[np.full(len(unit) + 6, cap), np.full(_SIDES, min(cap, threshold))]
    jac = np.empty((3, m.nv))
    mj.mj_jac(m, d, jac, None, anchor, hand)
    return _Point(_LIMBS[i], cm.hold_ids[h], anchor, jac, unit.T, cap=cap, outer=outer, outer_rhs=outer_rhs)


def _foot_points(cm, d, i, h):
    m, out, measured_normal = d.model, [], 0.
    shoe, hold = cm.collision_geoms[i], cm.hold_geoms[h]
    body, other = cm.limb_bodies[i], m.geom_bodyid[hold]
    if m.body_dofnum[other] or m.body_rootid[other] == m.body_rootid[body]:
        raise ValueError("retained foot tread must be static")
    sole = d.geom_xmat[cm.limb_geoms[i]].reshape(3, 3)[:, 2]
    wrench = np.zeros(6)
    for k, row in enumerate(d.contact):
        if {row.geom1, row.geom2} != {shoe, hold} or not NativeContactEnv._assembled(d, k, row):
            continue
        mj.mj_contactForce(m, d, k, wrench)
        if not np.isfinite(wrench).all():
            raise ValueError("nonfinite Toe-v1 contact load")
        if np.linalg.norm(wrench[:3]) <= FORCE_TOLERANCE:
            continue
        n, t1, t2 = row.frame.reshape(3, 3) * (1. if row.geom2 == shoe else -1.)
        mu = row.friction[:2]
        pos = row.pos.copy()
        if (row.dim != 3 or not np.isfinite(np.r_[row.frame, pos, mu]).all()
                or np.any(mu <= 0.) or wrench[0] <= FORCE_TOLERANCE
                or not -cm.rules.max_penetration_m < row.dist <= 0.
                or min(sole @ n, cm.foot_normals[h] @ n) < MIN_NORMAL_ALIGNMENT
                or np.sum(np.abs(wrench[1:3]) / mu) > wrench[0] + FORCE_TOLERANCE):
            raise ValueError("loaded Toe-v1 row is outside the tread geometry/friction gates")
        jac = np.empty((3, m.nv))
        mj.mj_jac(m, d, jac, None, pos, body)
        velocity = jac @ d.qvel  # static hold
        if not np.linalg.norm(velocity - n * (n @ velocity)) <= MAX_SLIP_SPEED:
            raise ValueError("loaded Toe-v1 row exceeds the slip gate")
        # Native pyramidal sliding friction uses the four axis-aligned edge rays.
        rays = np.stack((n + mu[0]*t1, n - mu[0]*t1, n + mu[1]*t2, n - mu[1]*t2), axis=1)
        out.append(_Point(_LIMBS[i], cm.hold_ids[h], pos, jac, rays, k, n))
        measured_normal += wrench[0]
    if measured_normal <= MIN_FOOT_LOAD:
        raise ValueError("no loaded Toe-v1 tread patch above the minimum foot load")
    return out


def _allocate(linprog, points, load, root, motors, box, *, outer):
    bases = [np.eye(3) if outer and p.limb.is_hand else p.rays for p in points]
    offsets = np.cumsum([0, *(b.shape[1] for b in bases)])
    columns = np.column_stack([p.jac.T @ b for p, b in zip(points, bases)])
    n = columns.shape[1]
    # Last variable scales the full asymmetric hinge box; minimize peak motor effort.
    upper = [np.column_stack((-columns[motors], -box[:, 1])),
             np.column_stack((columns[motors], box[:, 0]))]
    rhs = [-load[motors], load[motors]]
    bounds = [(0., None)] * n + [(0., 1.)]
    for p, lo, hi in zip(points, offsets[:-1], offsets[1:]):
        if p.limb.is_hand:
            rows = np.zeros((len(p.outer) if outer else 1, n + 1))
            rows[:, lo:hi] = p.outer if outer else 1.
            upper.append(rows)
            rhs.append(p.outer_rhs if outer else [p.cap])
            if outer:
                bounds[lo:hi] = [(None, None)] * 3
    for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
        row = np.zeros((1, n + 1))
        for p, lo, hi in zip(points, offsets[:-1], offsets[1:]):
            if p.limb == limb:
                row[:, lo:hi] = -1.  # each ray contributes one newton of compression
        if row.any():
            upper.append(row)
            rhs.append([-MIN_FOOT_LOAD if outer else -(MIN_FOOT_LOAD + 10. * _TOL)])
    aub, bub = np.vstack(upper), np.concatenate(rhs)
    aeq = np.column_stack((columns[root], np.zeros(6)))
    result = linprog(np.r_[np.zeros(n), 1.], A_ub=aub, b_ub=bub, A_eq=aeq, b_eq=load[root], bounds=bounds,
                     method="highs", options={"primal_feasibility_tolerance": 1e-8})
    if result.status != 0 or outer:
        return result, None
    x = result.x
    if (not np.isfinite(x).all() or x.min() < -_TOL or x[-1] > 1. + _TOL
            or np.max(aub @ x - bub) > _TOL or np.max(np.abs(aeq @ x - load[root])) > _TOL):
        return result, None
    forces = [b @ x[lo:hi] for b, lo, hi in zip(bases, offsets[:-1], offsets[1:])]
    return result, (forces, load - columns @ x[:-1])


def solve_release_equilibrium(
    cm: ContactModel, data: mj.MjData, retained: Mapping[Limb | int, str | int] | None = None, *,
    stamina=None, motor_reserve_fraction: float = .1, fatigue_horizon_s: float | None = None,
) -> ReleaseEquilibrium:
    """Screen three or four specified supports (default: ``cm.source``).

    ``retained`` accepts Limb keys or LH/RH/LF/RF indices, with hold IDs or
    indices. Omit the moving limb for a release counterfactual; other contact
    forces are never credited. Uses ``data.model`` for the runtime-patched
    anchors. Supply current ``stamina=(LH, RH)`` or use the Native wrapper.
    Fatigue defaults to one physics tick at constant predicted load.

    The hand is one resultant point force at its own connect anchor, with
    no separate palm collision force/couple. The inner LP enforces direction
    even below Native's low-load bypass. A negative LP result only excludes
    the relaxed *fixed-pose point model* (not other poses, contact points, or
    a native rollout). Missing evidence and inner-only misses are inconclusive.
    Needs SciPy/HiGHS on CPU; does not write to live data or model.
    """
    m = data.model
    if (cm.variant != Variant.DIRECTIONAL or cm.shoe != "toe-v1"
            or m.opt.cone != mj.mjtCone.mjCONE_PYRAMIDAL):
        return ReleaseEquilibrium("inconclusive", "unsupported_model", "Requires Native C / Toe-v1 pyramidal contacts")
    colliders = cm.collision_geoms
    if (m.neq != len(cm.eq_hands) or m.ngeom != cm.native.ngeom
            or any(m.geom(int(g)).name != cm.native.geom(int(g)).name for g in np.r_[colliders, cm.hold_geoms])):
        return ReleaseEquilibrium("inconclusive", "model_mismatch", "Contact map does not match data.model")
    try:
        if retained is None:
            retained = {i: h for i, h in enumerate(cm.source) if h >= 0}
        selected = {}
        if not isinstance(retained, Mapping):
            raise ValueError
        for limb, hold in retained.items():
            i = (int(limb) if isinstance(limb, (int, np.integer)) and not isinstance(limb, bool)
                 else _LIMBS.index(Limb(limb)))
            h = (int(hold) if isinstance(hold, (int, np.integer)) and not isinstance(hold, bool)
                 else cm.hold_ids.index(hold))
            if (not 0 <= i < 4 or not 0 <= h < len(cm.hold_ids) or i in selected
                    or not (cm.eq_lookup[i, h] >= 0 if i < 2 else cm.stepable[h])):
                raise ValueError
            selected[i] = h
        if len(selected) not in (3, 4) or len(set(selected.values())) != len(selected):
            raise ValueError
    except (TypeError, ValueError):
        return ReleaseEquilibrium("inconclusive", "invalid_retained_map", "Expected three or four distinct valid limb/hold pairs")
    try:
        horizon = m.opt.timestep if fatigue_horizon_s is None else float(fatigue_horizon_s)
        motor_reserve_fraction = float(motor_reserve_fraction)
        stamina = np.asarray(stamina, dtype=float)
        if (stamina.shape != (2,) or not np.isfinite(stamina).all() or np.any((stamina < 0.) | (stamina > 1.))
                or not np.isfinite(horizon) or horizon < 0. or not 0. <= motor_reserve_fraction < 1.):
            raise ValueError
    except (TypeError, ValueError):
        return ReleaseEquilibrium("inconclusive", "invalid_limits", "Supply current LH/RH stamina and valid fatigue horizon/motor reserve")
    try:
        root, joints, motors, box = _motor_box(m, motor_reserve_fraction)
    except ValueError as exc:
        return ReleaseEquilibrium("inconclusive", "unsupported_actuation", str(exc))
    if not all(np.isfinite(a).all() for a in (data.qpos, data.qvel, data.ctrl, data.qacc_warmstart)):
        return ReleaseEquilibrium("inconclusive", "invalid_state", "Nonfinite Native state")
    root_qadr = m.jnt_qposadr[m.jnt_dofadr == root[0]][0]
    if not np.isclose(np.linalg.norm(data.qpos[root_qadr+3:root_qadr+7]), 1., atol=1e-8, rtol=0.):
        return ReleaseEquilibrium("inconclusive", "invalid_state", "Free-root quaternion must be unit length")
    angles = data.qpos[m.jnt_qposadr[joints]]
    outside = joints[(angles < m.jnt_range[joints, 0]) | (angles > m.jnt_range[joints, 1])]
    if outside.size:
        names = ", ".join(m.joint(j).name for j in outside)
        return ReleaseEquilibrium("negative", "rom_violation", f"Outside compiled hinge ROM: {names}")
    if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
        return ReleaseEquilibrium("inconclusive", "external_forces", "Cannot establish loaded contacts under motor-only conditions")

    d = mj.MjData(m)
    mj.mj_copyData(d, m, data)
    warnings = d.warning.number.copy()
    mj.mj_forward(m, d)
    if np.any(d.warning.number != warnings) or not np.isfinite(d.qacc).all():
        return ReleaseEquilibrium("inconclusive", "invalid_native_solve", "Could not refresh contact evidence on scratch data")
    points = []
    for i, h in sorted(selected.items()):
        try:
            if i < 2:
                points.append(_hand_point(cm, d, i, h, stamina[i], horizon))
            else:
                points.extend(_foot_points(cm, d, i, h))
        except ValueError as exc:
            return ReleaseEquilibrium("inconclusive", "hand_evidence" if i < 2 else "foot_evidence",
                                      f"{_LIMBS[i].value}/{cm.hold_ids[h]}: {exc}")

    # Zero-velocity, zero-acceleration balance. Never borrow joint stops,
    # applied forces, live actuators or MuJoCo's realized constraint reactions.
    d.qvel[:] = 0.
    mj.mj_fwdVelocity(m, d)
    load = d.qfrc_bias - d.qfrc_passive
    if not np.isfinite(load).all() or any(not np.isfinite(p.jac).all() for p in points):
        return ReleaseEquilibrium("inconclusive", "invalid_state", "Nonfinite equilibrium coefficients")
    try:
        from scipy.optimize import linprog
    except ImportError:
        return ReleaseEquilibrium("inconclusive", "solver_unavailable", "Install SciPy for the CPU HiGHS LP")
    try:
        result, witness = _allocate(linprog, points, load, root, motors, box, outer=False)
        if result.status == 2:
            relaxed, _ = _allocate(linprog, points, load, root, motors, box, outer=True)
    except (ValueError, RuntimeError) as exc:
        return ReleaseEquilibrium("inconclusive", "solver_failure", str(exc))
    if witness is None:
        if result.status != 2:
            return ReleaseEquilibrium("inconclusive", "solver_failure", f"No verified LP witness: {result.message}")
        if relaxed.status == 2:
            return ReleaseEquilibrium("negative", "relaxed_lp_infeasible",
                                      "Even relaxed hand forces cannot balance this pose within the foot and motor limits")
        if relaxed.status == 0:
            return ReleaseEquilibrium("inconclusive", "inner_lp_infeasible",
                                      "No conservative witness; the relaxed point model was not excluded")
        return ReleaseEquilibrium("inconclusive", "solver_failure", f"Relaxed LP unresolved: {relaxed.message}")

    forces, residual = witness
    torque = tuple(map(float, residual[motors]))
    reactions = tuple(Reaction(p.limb, p.hold, tuple(map(float, p.pos)), tuple(map(float, f)), p.contact_id,
                               None if p.normal is None else float(p.normal @ f), p.cap)
                      for p, f in zip(points, forces))
    return ReleaseEquilibrium("feasible", "static_witness", "Fixed-pose motor target; not a release or rollout verdict",
                              torque, {m.joint(j).name: t for j, t in zip(joints, torque)},
                              reactions, tuple(map(float, residual[root])))


def solve_native_release_equilibrium(env: NativeContactEnv, retained=None, **options) -> ReleaseEquilibrium:
    """Use the Native owner's live data and LH/RH fatigue state."""
    return solve_release_equilibrium(env.contact_model, env.data, retained, stamina=env.stamina, **options)
