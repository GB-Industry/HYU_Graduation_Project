"""CPU-prepared, detached near-touch starts for learning hand capture."""
from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral

import mujoco
import numpy as np

from .contact import CAPTURE_DISTANCE
from .geometry_preflight import contact_pairs, inspect_pose_geometry
from .runtime import IMPEDANCE_GAINS
from .schema import Limb
from .unified_body import Variant
from .unified_contact import ContactModel
from .unified_native import NativeContactEnv
from .unified_preparation import prepare_unified_source

__all__ = ["LandingSeed", "prepare_landing"]

_HANDS = (Limb.LEFT_HAND, Limb.RIGHT_HAND)
_STABLE_S = .5


@dataclass(frozen=True)
class LandingSeed:
    """A zero-velocity reset pose and a nominal Native capture witness.

    Vectors are in compiled order; ``torque_ff`` is in Nm and both controls
    are normalized motor inputs. Intent/target pairs are in LH/RH order.
    Reset with ``qpos``, then step once with the ``admit_*`` fields. At that
    point the selected hand is still detached and the learner can take over.
    The ``capture_*`` fields are a positive control, not part of reset.
    """

    qpos: tuple[float, ...]
    torque_ff: tuple[float, ...]
    admit_control: tuple[float, ...]
    admit_intent: tuple[int, int]
    admit_target: tuple[int, int]
    capture_control: tuple[float, ...]
    capture_intent: tuple[int, int]
    capture_target: tuple[int, int]

    def hold_control(self, cm: ContactModel, qpos, qvel) -> np.ndarray:
        """Normalized motor-only joint impedance for the post-capture witness."""
        return _hold_controller(cm.native, self.qpos, self.torque_ff)(qpos, qvel)


def _motor_kind(name):
    return name.removeprefix("left_").removeprefix("right_").split("_")[0]


def _hold_controller(model, qpos, torque_ff):
    joints = model.actuator_trnid[:, 0]
    qadr, vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    kp, kd = np.array([IMPEDANCE_GAINS.get(_motor_kind(model.joint(j).name), (18., 1.5))
                       for j in joints]).T
    reference = np.asarray(qpos)[qadr]
    gear = model.actuator_gear[:, 0]
    lo, hi = model.actuator_ctrlrange.T

    def control(q, v):
        tau = torque_ff + kp * (reference - np.asarray(q)[qadr]) - kd * np.asarray(v)[vadr]
        return np.clip(tau / gear, lo, hi)

    return control


def prepare_landing(cm: ContactModel, moving: Limb | str | int) -> LandingSeed:
    """Prepare and replay a nominal detached-first hand capture on scratch Native.

    ``moving`` is a hand Limb, its value, or 0 (left) / 1 (right). Only the IK
    support declaration changes: all colliders, including the departed hold,
    remain in the supplied model and in its unmodified Native XML. No live
    state is changed. Raises ValueError if the pose, admission, target capture
    or 0.5 s supported hold cannot be verified by the bounded search. This is
    not a transfer from the source pose or evidence of perturbation robustness.
    """
    if isinstance(moving, Integral) and not isinstance(moving, bool) and moving in (0, 1):
        moving = _HANDS[moving]
    if moving not in _HANDS:
        raise ValueError("moving must select LEFT_HAND (0) or RIGHT_HAND (1)")
    moving = Limb(moving)
    hand = _HANDS.index(moving)
    scene = cm.layout.scene
    starts = scene.start_configuration
    if set(starts) != set(Limb):
        raise ValueError("landing requires four declared source contacts")
    destination = cm.layout.destinations.get(moving)
    if destination not in cm.hold_ids or destination == starts[moving]:
        raise ValueError("moving hand needs a distinct compiled destination")

    intent = {**starts, moving: destination}
    layout = replace(cm.layout, scene=replace(scene, start_configuration=intent))
    source = prepare_unified_source(replace(cm, layout=layout))
    if source.failure_reason is not None or source.qpos is None or source.torque_ff is None:
        raise ValueError(f"landing pose rejected: {source.failure_reason}")
    qpos, torque = source.qpos, source.torque_ff
    pairs = contact_pairs(cm.native, intent)
    geometry = inspect_pose_geometry(cm.native, qpos, pairs, intended_penetration_m=cm.rules.max_penetration_m)
    if not geometry.feasible:
        raise ValueError(f"landing geometry rejected: {geometry.reason}")

    landing = tuple(cm.hold_ids.index(intent[limb]) for limb in Limb)
    admit_intent = (0, 1) if hand == 0 else (1, 0)
    capture_intent = (1, 0) if hand == 0 else (0, 1)
    admit_target = (-1, landing[1]) if hand == 0 else (landing[0], -1)
    capture_target = (landing[0], -1) if hand == 0 else (-1, landing[1])
    allowed = {frozenset((cm.limb_geoms[i], cm.hold_geoms[h])) for i, h in enumerate(landing)}
    env = NativeContactEnv(cm, qpos)
    model, data = env.model, env.data
    base = np.asarray(torque) / model.actuator_gear[:, 0]
    lo, hi = model.actuator_ctrlrange.T
    hold_control = _hold_controller(model, qpos, torque)
    directional = Variant(cm.variant) is Variant.DIRECTIONAL

    def supported(step, hands):
        return not step.release_reason.any() and all(
            tuple(epoch.hand_hold) == hands and epoch.grip_valid[epoch.hand_hold >= 0].all()
            and epoch.foot_support[0, landing[2]] and epoch.foot_support[1, landing[3]]
            and not (epoch.loaded_pairs - allowed)
            for epoch in (step.applied, step.endpoint, step.current)
        )

    # Independent positive control: admit both hands from a fully detached reset.
    positive = env.step(base, (1, 1), landing[:2])
    candidate = positive.candidate[hand]
    if candidate is None or not candidate.eligible or (
        directional and not -cm.rules.max_penetration_m < candidate.distance_m < 0.
        or not directional and not (abs(candidate.distance_m) < CAPTURE_DISTANCE
                                    and candidate.site_gap_m < CAPTURE_DISTANCE)
    ):
        raise ValueError("landing pose is not an eligible actual destination near-touch")
    if not positive.acquired.all() or not supported(positive, landing[:2]):
        raise ValueError(f"landing positive control rejected (trial={positive.trial_reason.tolist()}, "
                         f"release={positive.release_reason.tolist()})")

    env.reset(qpos)
    body = int(cm.limb_bodies[hand])
    local = data.xmat[body].reshape(3, 3).T @ (candidate.point_world - data.xpos[body])
    jac = np.empty((3, model.nv))
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(j).name for j in joints]
    side = ("left_", "right_")[hand]
    arm = [i for i, name in enumerate(names) if name.startswith(side)
           and _motor_kind(name) in ("shoulder", "elbow", "forearm", "wrist")]
    if not arm:
        raise ValueError("landing requires selected-hand arm motors")

    def admit(ctrl):
        env.reset(qpos)
        step = env.step(ctrl, admit_intent, admit_target)
        point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ local
        mujoco.mj_jac(model, data, jac, None, point, body)
        return step, jac @ data.qvel

    qadr, vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    ranges = model.jnt_range[joints]
    min_ticks, max_ticks = round(_STABLE_S / env.dt), round(.8 / env.dt)

    def holds():
        run = 0
        for _ in range(max_ticks):
            step = env.step(hold_control(data.qpos, data.qvel), (0, 0), (-1, -1))
            if step.release_reason.any():
                return False
            q, v = data.qpos[qadr], data.qvel
            ready = (np.linalg.norm(v[:3]) <= .02 and np.linalg.norm(v[3:6]) <= .05
                     and np.max(np.abs(v[vadr])) <= .1
                     and np.max(np.maximum(ranges[:, 0] - q, q - ranges[:, 1])) <= 1e-6)
            run = run + 1 if ready and supported(step, landing[:2]) else 0
            if run >= min_ticks:
                return True
        return False

    # Fit the detached hand's velocity after one real tick using arm motors only.
    # A small inward velocity leaves margin for C's non-separating contact guard.
    status = "source-only admission"
    for speed in (.008, .002, .016):
        admit_control = base.copy()
        for _ in range(3):
            _, velocity = admit(admit_control)
            columns = []
            for j in arm:
                probe = admit_control.copy()
                eps = .002 if probe[j] + .002 <= hi[j] else -.002
                probe[j] += eps
                columns.append((admit(probe)[1] - velocity) / eps)
            delta = np.linalg.lstsq(np.column_stack(columns), -speed * candidate.normal_world - velocity,
                                    rcond=None)[0]
            admit_control[arm] = np.clip(admit_control[arm] + delta, .9 * lo[arm], .9 * hi[arm])

        # C's capture trial also scores the direction of the loaded hand. Try
        # a small blend of the admission torque before reverting to impedance.
        for blend in ((0., .25, .5) if directional else (0.,)):
            start, _ = admit(admit_control)
            if tuple(start.acquired) != tuple(map(bool, admit_intent)) or not supported(start, admit_target):
                break
            control = hold_control(data.qpos, data.qvel)
            capture_control = (1. - blend) * control + blend * admit_control
            capture = env.step(capture_control, capture_intent, capture_target)
            if not capture.acquired[hand] or not supported(capture, landing[:2]):
                status = f"target capture (trial={capture.trial_reason.tolist()}, release={capture.release_reason.tolist()})"
                continue
            if holds():
                return LandingSeed(qpos, torque, tuple(map(float, admit_control)), admit_intent, admit_target,
                                   tuple(map(float, capture_control)), capture_intent, capture_target)
            status = "0.5 s supported hold"
    raise ValueError(f"landing witness failed: {status}")
