"""CPU-only, source-supported reset seeds for a detached hand reach."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import mujoco
import numpy as np

from .contact import CAPTURE_DISTANCE
from .geometry_preflight import contact_pairs, inspect_pose_geometry
from .schema import Limb
from .support import MAX_SLIP_SPEED
from .unified_contact import ContactModel
from .unified_learning_seed import LandingSeed, _motor_kind
from .unified_native import NativeContactEnv

__all__ = ["ReachSeed", "prepare_reach_seed"]

_HANDS = (Limb.LEFT_HAND, Limb.RIGHT_HAND)
# Hold geom axes are right, into the hold, projected up.
_RAYS = {"normal": (0., -1., 0.), "left": (-1., -1., 0.), "right": (1., -1., 0.),
         "up": (0., -1., 1.), "down": (0., -1., -1.)}
_MIN_GAP = CAPTURE_DISTANCE + .00025
_GAP_TOL = .00005


@dataclass(frozen=True)
class ReachSeed:
    """Reset at rest, then step once with ``admit_*`` before starting the reach.

    ``start_gap_m`` is the signed destination collider gap at reset, not after
    admission. ``admit_control`` is normalized; ``torque_ff`` is the unchanged
    landing feedforward in Nm. Only the source hand is requested at admission.
    """

    qpos: tuple[float, ...]
    admit_control: tuple[float, ...]
    start_gap_m: float
    torque_ff: tuple[float, ...]
    admit_intent: tuple[int, int]
    admit_target: tuple[int, int]


def _offset_pose(model, qpos, arm_qadr, limits, site, geoms, ray_local, distance, tilt):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    origin = data.site_xpos[site].copy()
    frame = data.geom_xmat[geoms[1]].reshape(3, 3).copy()
    ray = frame @ ray_local
    c, s = math.cos(tilt), math.sin(tilt)
    rotation = frame @ np.array([[1., 0., 0.], [0., c, -s], [0., s, c]]) @ frame.T
    goal_rot = rotation @ data.site_xmat[site].reshape(3, 3)
    landing_gap = mujoco.mj_geomDistance(model, data, *geoms, 1., None)

    def error(x):
        data.qpos[arm_qadr] = x[:-1]
        mujoco.mj_kinematics(model, data)
        pos_err = data.site_xpos[site] - (origin + x[-1] * ray)
        gap = mujoco.mj_geomDistance(model, data, *geoms, 1., None)
        rel_rot = goal_rot @ data.site_xmat[site].reshape(3, 3).T
        quat, rot_err = np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(quat, rel_rot.ravel())
        mujoco.mju_quat2Vel(rot_err, quat if quat[0] >= 0 else -quat, 1.)
        return np.r_[pos_err, gap - distance, .025 * rot_err]

    # Joint bounds are real ROM; the extra variable is the length of the site
    # offset along the ray. Its value is fitted, since it is not the collider gap.
    lo, hi = np.r_[limits[:, 0], 0.], np.r_[limits[:, 1], 1.]
    x = np.clip(np.r_[qpos[arm_qadr], (distance - landing_gap) / -ray_local[1]], lo, hi)
    for _ in range(24):
        residual = error(x)
        if (np.linalg.norm(residual[:3]) <= .0001 and abs(residual[3]) <= _GAP_TOL
                and np.linalg.norm(residual[4:]) <= .025 * math.radians(.5)):
            pose = qpos.copy()
            pose[arm_qadr] = x[:-1]
            return pose
        jac = np.column_stack([(error(x + dx) - error(x - dx)) / 2e-5
                               for dx in 1e-5 * np.eye(x.size)])
        delta = np.linalg.lstsq(np.vstack((jac, .0003 * np.eye(x.size))),
                                np.r_[-residual, np.zeros(x.size)], rcond=None)[0]
        delta *= min(1., .15 / max(np.max(np.abs(delta)), 1e-12))
        for scale in (1., .5, .25, .125):
            proposal = np.clip(x + scale * delta, lo, hi)
            if np.linalg.norm(error(proposal)) < np.linalg.norm(residual):
                x = proposal
                break
        else:
            break
    raise ValueError("reach pose could not match the requested gap and direction within arm ROM")


def prepare_reach_seed(cm: ContactModel, landing: LandingSeed, moving: Limb | str | int,
                       distance_m: float, direction: str, orientation_deg: float = 0) -> ReachSeed:
    """Move only selected arm hinges from a prepared landing and verify admission.

    ``distance_m`` is the requested signed collider clearance (within 0.05 mm).
    Offsets are relative to the landing hand site: ``normal`` goes outward;
    ``left/right/up/down`` have equal outward and named hold-local components.
    ``orientation_deg`` tilts the landing frame about hold-local +X (right).
    Raises ValueError if the bounded pose/admission search cannot find a seed.
    This verifies one source-only motor tick, not a trajectory back to landing.
    """
    if isinstance(moving, Integral) and not isinstance(moving, bool) and moving in (0, 1):
        moving = _HANDS[moving]
    if moving not in _HANDS:
        raise ValueError("moving must select LEFT_HAND (0) or RIGHT_HAND (1)")
    hand = _HANDS.index(moving)
    if not isinstance(direction, str) or direction not in _RAYS:
        raise ValueError(f"direction must be one of {', '.join(_RAYS)}")
    if (isinstance(distance_m, bool) or not isinstance(distance_m, Real)
            or not math.isfinite(distance_m) or distance_m < _MIN_GAP + _GAP_TOL):
        raise ValueError(f"distance_m must be finite and at least {_MIN_GAP + _GAP_TOL:g} m")
    if (isinstance(orientation_deg, bool) or not isinstance(orientation_deg, Real)
            or not math.isfinite(orientation_deg) or abs(orientation_deg) > 180.):
        raise ValueError("orientation_deg must be finite and in [-180, 180]")

    if np.any(cm.source < 0) or np.any(cm.source >= len(cm.hold_ids)):
        raise ValueError("reach requires four declared source contacts")
    old, target = int(cm.source[hand]), int(cm.destinations[hand])
    if not 0 <= target < len(cm.hold_ids) or old == target:
        raise ValueError("moving hand needs a distinct compiled destination")
    other = 1 - hand
    holders = tuple(int(cm.source[i]) if i != hand else -1 for i in range(2))
    intent = tuple(int(i == other) for i in range(2))
    if (landing.admit_intent != intent or landing.admit_target != holders
            or landing.capture_target[hand] != target):
        raise ValueError("landing must use the same moving hand, source support and destination")

    env = NativeContactEnv(cm, landing.qpos)
    model, data = env.model, env.data
    q0 = data.qpos.copy()
    joints = model.actuator_trnid[:, 0]
    side = ("left_", "right_")[hand]
    arm = np.array([i for i, j in enumerate(joints) if model.joint(j).name.startswith(side)
                    and _motor_kind(model.joint(j).name) in ("shoulder", "elbow", "forearm", "wrist")
                    and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_limited[j]], dtype=int)
    if not arm.size:
        raise ValueError("reach requires selected-hand hinge motors")
    arm_joints = joints[arm]
    limited_hinges = model.jnt_limited.astype(bool) & (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    qadr = model.jnt_qposadr[limited_hinges]
    lo_q, hi_q = model.jnt_range[limited_hinges].T

    def in_rom(q):
        return ((lo_q - 1e-8 <= q[qadr]) & (q[qadr] <= hi_q + 1e-8)).all()

    hand_geom, dest_geom, old_geom = map(int, (cm.limb_geoms[hand], cm.hold_geoms[target], cm.hold_geoms[old]))

    def gaps():
        return tuple(mujoco.mj_geomDistance(model, data, hand_geom, hold, 1., None)
                     for hold in (dest_geom, old_geom))

    ray = np.asarray(_RAYS[direction])
    pose = _offset_pose(model, q0, model.jnt_qposadr[arm_joints], model.jnt_range[arm_joints],
                        int(cm.capture_sites[hand]), (hand_geom, dest_geom), ray / np.linalg.norm(ray),
                        distance_m, math.radians(orientation_deg))
    landing_bias = data.qfrc_bias.copy()
    env.reset(pose)
    start_gap, old_gap = gaps()
    if not (start_gap >= _MIN_GAP and abs(start_gap - distance_m) <= _GAP_TOL and old_gap >= _MIN_GAP):
        raise ValueError(f"reach reset clearance rejected (target={start_gap:g} m, old source={old_gap:g} m)")
    pairs = contact_pairs(model, {limb: cm.hold_ids[int(cm.source[i])]
                                  for i, limb in enumerate(Limb) if i != hand})
    geometry = inspect_pose_geometry(model, pose, pairs, intended_penetration_m=cm.rules.max_penetration_m)
    if not in_rom(pose) or not geometry.feasible:
        raise ValueError(f"reach reset ROM/geometry rejected: {geometry.reason}")

    allowed = {frozenset((model.geom(a).id, model.geom(b).id)) for a, b in pairs}
    feet = (np.arange(2), cm.source[2:])
    foot_contacts = (np.arange(2, 4), cm.source[2:])
    gear = model.actuator_gear[:, 0]
    lo, hi = model.actuator_ctrlrange.T
    base = np.clip(np.asarray(landing.torque_ff) / gear, lo, hi)
    arm_vadr = model.jnt_dofadr[arm_joints]
    bias_adjusted = base.copy()
    bias_adjusted[arm] += (data.qfrc_bias[arm_vadr] - landing_bias[arm_vadr]) / gear[arm]
    bias_adjusted = np.clip(bias_adjusted, lo, hi)

    best_score, best, diagnostic = math.inf, None, "no candidate"

    def replay(control):
        nonlocal best_score, best, diagnostic
        env.reset(pose)
        step = env.step(control, intent, holders)
        epochs = (step.applied, step.endpoint, step.current)
        slip = max(float(epoch.contacts.slip_mps[foot_contacts].max()) for epoch in epochs)
        velocity = data.qvel[arm_vadr].copy()
        end_gaps = gaps()
        if (tuple(step.acquired) == tuple(map(bool, intent)) and not step.trial_reason.any()
                and not step.release_reason.any() and not step.violation_s.any() and in_rom(data.qpos)
                and all(gap >= _MIN_GAP for gap in end_gaps) and all(
                    tuple(epoch.hand_hold) == holders and epoch.grip_valid[other]
                    and epoch.foot_support[feet].all() and not (epoch.loaded_pairs - allowed) for epoch in epochs)):
            # Prefer low motion and some slack to the loaded-foot slip limit.
            score = slip / MAX_SLIP_SPEED + np.linalg.norm(velocity) / .5
            if score < best_score:
                best_score, best = score, control.copy()
        else:
            diagnostic = (f"trial={step.trial_reason.tolist()}, release={step.release_reason.tolist()}, "
                          f"endpoint feet={step.endpoint.foot_support[feet].tolist()}, peak slip={slip:g} m/s, "
                          f"endpoint gaps={end_gaps}")
        return velocity

    v = replay(bias_adjusted)
    replay(base)
    replay(np.clip(landing.admit_control, lo, hi))
    # Fit a low-drift trial using selected-arm motors only. Model bias and a
    # finite difference are proposals; every selected control must pass Native.
    columns = []
    for i in arm:
        probe = bias_adjusted.copy()
        eps = .002 if probe[i] + .002 <= hi[i] else -.002
        probe[i] += eps
        columns.append((replay(probe) - v) / eps)
    response = np.column_stack(columns)
    delta = np.linalg.lstsq(np.vstack((response, .05 * np.eye(arm.size))),
                            np.r_[-v, np.zeros(arm.size)], rcond=None)[0]
    for scale in (.5, 1.):
        control = bias_adjusted.copy()
        control[arm] += scale * np.clip(delta, -.12, .12)
        replay(np.clip(control, lo, hi))
    if best is None:
        raise ValueError(f"reach source-only admission rejected: {diagnostic}")
    return ReachSeed(tuple(map(float, pose)), tuple(map(float, best)), float(start_gap),
                     landing.torque_ff, intent, holders)
