"""Macro 2 preparatory motor-skill ABI. No stepping, controller or RL training.

Reference feasibility is not contact feasibility. A future native owner must
retain applied/endpoint checks, interval fatigue and measured task completion.
This module does not authorize execution or implement a Gym environment.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType

import numpy as np

from .schema import ClimberProfile, _finite_real


ACTION_SIZE = 26  # Actuator-order motor rates, then designated-hand grip request.
OBSERVATION_SHAPES = MappingProxyType(dict(
    joint_position=(25,), joint_velocity=(25,), root_orientation_6d=(6,), root_velocity=(6,),
    gravity_body=(3,), reference_position=(25,), reference_velocity=(25,),
    motor_limits=(25,), joint_ranges=(25, 2), capabilities=(13,),
    target_relative=(3,), target_rotation=(3, 3), goal_limb=(4,), phase=(6,),
    hand_state=(2, 4), foot_state=(2, 4), contact_state=(4, 4),
    contact_frames_relative=(4, 12), end_effector_relative=(4, 3),
    required_support=(4,), contact_timers=(4, 2),
    measurement_valid=(4,), previous_action=(ACTION_SIZE,), clocks=(3,)))
CAPABILITY_FIELDS = ("torso_length", "shoulder_width", "hip_width", "upper_arm_length", "forearm_length",
    "thigh_length", "shin_length", "mass_scale", "rom_scale", "strength_scale", "grip_capacity",
    "grip_fatigue_rate", "grip_recovery_rate")


def _array(value, shape, label, dtype=float):
    array = np.asarray(value)
    if array.dtype.kind not in "fi" or array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} requires finite real data with shape {shape}")
    try:
        with np.errstate(over="raise", invalid="raise"):
            converted = array.astype(dtype, copy=True)
    except FloatingPointError as error:
        raise ValueError(f"{label} is not representable as finite {np.dtype(dtype)}") from error
    if not np.isfinite(converted).all():
        raise ValueError(f"{label} conversion is not finite")
    return converted


@dataclass(frozen=True)
class MotorSkillSpec:
    timestep_s: float = .002
    policy_period_s: float = .02
    episode_s: float = 60.
    discount_per_policy_step: float = .999

    def __post_init__(self):
        values = {name: _finite_real(getattr(self, name), name) for name in self.__dataclass_fields__}
        if values["timestep_s"] not in (.001, .002):
            raise ValueError("Motor skills use the qualified 1/2 ms native clocks")
        if not 0 < values["discount_per_policy_step"] <= 1:
            raise ValueError("Discount must be in (0, 1]")
        for name, maximum in (("policy_period_s", .1), ("episode_s", 120.)):
            value = values[name]
            ticks = value / values["timestep_s"]
            if not 0 < value <= maximum or abs(ticks - round(ticks)) > 1e-8:
                raise ValueError(f"{name} must contain bounded integral native intervals")
        if self.episode_s < self.policy_period_s:
            raise ValueError("Episode must include at least one policy interval")

    @property
    def frame_skip(self):
        return round(self.policy_period_s / self.timestep_s)

    @property
    def episode_ticks(self):
        return round(self.episode_s / self.timestep_s)

    def discount(self, elapsed_s):
        elapsed_s = _finite_real(elapsed_s, "elapsed_s")
        if not 0 < elapsed_s <= self.policy_period_s + 1e-12:
            raise ValueError("Discount requires the actual positive completed action duration")
        return self.discount_per_policy_step ** (elapsed_s / self.policy_period_s)


@dataclass(frozen=True)
class MotorKnot:
    q_ref: tuple[float, ...]
    qd_ref: tuple[float, ...]
    grip_request: str
    projected_rate_rms_rad_s: float


def motor_knot(model, q_ref, qd_ref, action, *, dt):
    """Bound one reference interval, retaining nonmotor values and real history.

    No task-space IK, QP, force allocation, root command or live MjData is used.
    The returned grip request is intent only; GraspManager remains authoritative.
    Commit this reference only when its native interval actually completes.
    """
    from .reference_control import next_motor_bounds, validate_motor_knot
    if model.nu != 25 or dt not in (.001, .002) or isinstance(dt, bool):
        raise ValueError("Require 25 motors and an explicit 1/2 ms interval")
    if not math.isclose(float(model.opt.timestep), dt, rel_tol=0., abs_tol=1e-12):
        raise ValueError("Motor interval must match the compiled native clock")
    value = _array(action, (ACTION_SIZE,), "action")
    if np.any(np.abs(value) > 1.):
        raise ValueError("Actions must be in [-1, 1]; do not silently clip policy outputs")
    lo, hi = next_motor_bounds(model, q_ref, qd_ref, dt)
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    previous = np.asarray(q_ref, dtype=float)
    wanted = previous.copy()
    requested = .5 * value[:25]
    wanted[qi] = np.clip(previous[qi] + dt * requested, lo, hi)
    _, issued, rates = validate_motor_knot(model, wanted, previous, qd_ref, dt)
    actual = (issued[qi] - previous[qi]) / dt
    grip = "release" if value[-1] < -.5 else "capture" if value[-1] > .5 else "hold"
    return MotorKnot(tuple(issued), tuple(rates), grip, float(np.sqrt(np.mean((actual - requested) ** 2))))


def direct_motor_knot(model,q_ref,qd_ref,action,*,dt):
    """Same bounded RATE interval without a rate->stopping-goal->rate round trip.

    This is a separate owner version, not a physical-ROM tolerance or endpoint
    patch. It matches the device rate representation and preserves root/history.
    """
    from .reference_control import _history,_braking_speed
    from .runtime import validate_reference_pose
    if model.nu!=25 or isinstance(dt,bool) or dt not in (.001,.002) or not math.isclose(float(model.opt.timestep),dt,rel_tol=0,abs_tol=1e-12):
        raise ValueError("Require 25 motors on the compiled Native clock")
    value=_array(action,(ACTION_SIZE,),"action")
    if np.any(np.abs(value)>1.):raise ValueError("Actions must be bounded")
    previous,velocity,dt,joints,qi,vi,_=_history(model,q_ref,qd_ref,dt)
    ranges=model.jnt_range[joints];requested=.5*value[:25]
    lo=np.maximum(np.maximum(-.5,velocity[vi]-2.*dt),-_braking_speed(np.maximum(0.,previous[qi]-ranges[:,0]),dt))
    hi=np.minimum(np.minimum(.5,velocity[vi]+2.*dt),_braking_speed(np.maximum(0.,ranges[:,1]-previous[qi]),dt))
    if np.any(lo>hi+1e-10):raise ValueError("No next bounded motor-rate interval")
    rate=np.clip(requested,np.minimum(lo,hi),hi);wanted=previous.copy();raw=previous[qi]+dt*rate
    inward=np.clip(raw,ranges[:,0],ranges[:,1])
    if np.any(np.abs(raw-inward)>8*np.finfo(float).eps*np.maximum(1.,np.abs(previous[qi]))):
        raise ValueError("Rate interval escaped compiled ROM beyond representable rounding")
    wanted[qi]=inward;validate_reference_pose(model,wanted)
    rates=np.zeros(model.nv);rates[vi]=(wanted[qi]-previous[qi])/dt
    if np.any(np.abs(rates[vi])>.5+1e-10) or np.any(np.abs(rates[vi]-np.asarray(qd_ref)[vi])>2.*dt+1e-10):
        raise ValueError("Direct interval violates original rate/acceleration bounds")
    grip="release" if value[-1]<-.5 else "capture" if value[-1]>.5 else "hold"
    return MotorKnot(tuple(wanted),tuple(rates),grip,float(np.sqrt(np.mean((rates[vi]-requested)**2))))


def capability_vector(profile):
    """Physical inputs only. Reserved power_scale and profile labels are excluded."""
    if not isinstance(profile, ClimberProfile):
        raise ValueError("Require a validated ClimberProfile")
    return _array([getattr(profile, name) for name in CAPABILITY_FIELDS], (13,), "capabilities", np.float32)


def profile_group(profile):
    """Keep aliases and reserved metadata in the same train/validation/test group."""
    if not isinstance(profile, ClimberProfile):
        raise ValueError("Require a validated ClimberProfile")
    value = {name: float(getattr(profile, name)) for name in CAPABILITY_FIELDS}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def observation(values):
    """Validate/copy measurements supplied by an owner, never synthesize missing data.

    Availability is not contact state: a measured detached hand is valid data.
    This partially observed ABI is not a complete native restart/checkpoint.
    """
    if set(values) != set(OBSERVATION_SHAPES):
        raise ValueError("Missing/extra motor-skill observation fields")
    result = {key: _array(values[key], shape, key) for key, shape in OBSERVATION_SHAPES.items()}
    for key in ("measurement_valid", "goal_limb", "phase", "required_support"):
        if not np.isin(result[key], (0., 1.)).all():
            raise ValueError(f"{key} must contain literal 0/1 flags")
    if result["goal_limb"].sum() != 1. or result["phase"].sum() != 1.:
        raise ValueError("Goal limb and phase must be one-hot")
    rotations = (result["target_rotation"], *result["contact_frames_relative"][:, 3:].reshape(4, 3, 3))
    for rotation in rotations:
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0.) or not math.isclose(np.linalg.det(rotation), 1., abs_tol=1e-6):
            raise ValueError("Target/contact frame rotation must be SO(3)")
    if np.any(result["motor_limits"] <= 0.) or np.any(result["joint_ranges"][:, 0] >= result["joint_ranges"][:, 1]):
        raise ValueError("Require positive motor limits and valid compiled joint ranges")
    if np.any(result["clocks"] < 0.) or np.any(result["contact_timers"] < 0.):
        raise ValueError("Native task/budget clocks cannot be negative")
    return {key: _array(value, value.shape, key, np.float32) for key, value in result.items()}


def reward_terms(spec, *, elapsed_s, previous_distance_m, distance_m, work_absolute_J=0.,
                 acceleration_sq_integral=0., action_change_sq=0., slip_exposure_s=0.,
                 fatigue_risk_integral=0., physical_success=False, physical_failure=False):
    """Measured-only reward accounting, not a success detector.

    The future owner supplies independently proven terminal outcomes. Proximity
    never awards a capture/landing bonus. External truncation retains the next
    potential and must bootstrap; operational abort is not an RL transition.
    Acceleration is a declared physical-time-filtered native signal; raw jerk is
    retained separately for evaluation, not silently relabeled as smoothness.
    """
    if not isinstance(spec, MotorSkillSpec):
        raise ValueError("Require MotorSkillSpec")
    if type(physical_success) is not bool or type(physical_failure) is not bool or physical_success and physical_failure:
        raise ValueError("Require mutually exclusive proven success/failure flags")
    discount = spec.discount(elapsed_s)
    previous = _finite_real(previous_distance_m, "previous_distance_m")
    current = _finite_real(distance_m, "distance_m")
    if not 0 <= previous <= 2. or not 0 <= current <= 2.:
        raise ValueError("Reward distances must lie in the declared two-metre task envelope")
    costs = dict(work=work_absolute_J, acceleration=acceleration_sq_integral,
        action_change=action_change_sq, slip=slip_exposure_s, fatigue=fatigue_risk_integral)
    costs = {name: _finite_real(value, name) for name, value in costs.items()}
    if any(value < 0. for value in costs.values()):
        raise ValueError("Measured cost integrals cannot be negative")
    next_potential = 0. if physical_success or physical_failure else -current
    terms = dict(progress=.25 * (discount * next_potential + previous),
        time=-.05 * elapsed_s, work=-.001 * costs["work"],
        acceleration=-.001 * costs["acceleration"], action_change=-.005 * costs["action_change"],
        slip=-costs["slip"], fatigue=-costs["fatigue"],
        outcome=5. if physical_success else -5. if physical_failure else 0.)
    if not math.isfinite(sum(terms.values())):
        raise ValueError("Reward total is not finite")
    return terms
