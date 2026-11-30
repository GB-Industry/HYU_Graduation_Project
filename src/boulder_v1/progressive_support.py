"""CPU-only motor preload for the compact B detached-hand reach."""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from .contact import CAPTURE_DISTANCE
from .progressive_seed import ReachSeed
from .support import MAX_SLIP_SPEED
from .unified_contact import ContactModel
from .unified_learning_seed import _hold_controller
from .unified_native import NativeContactEnv

__all__ = ["ThreeContactSupport", "prepare_three_contact_support"]


@dataclass(frozen=True)
class ThreeContactSupport:
    """Preload for this exact reach pose, separate from the four-contact landing torque.

    Use ``admit_control`` with the reach seed's source-only intent and target.
    ``torque_ff`` is in Nm; ``admit_control`` and the impedance output are
    normalized motor inputs. Evidence is nominal and finite-horizon, not a
    stationary equilibrium, perturbation qualification or capture witness.
    """

    qpos: tuple[float, ...]
    torque_ff: tuple[float, ...]
    admit_control: tuple[float, ...]
    verified_hold_s: float
    peak_foot_slip_mps: float

    def hold_controller(self, cm: ContactModel):
        """Return the normalized impedance controller used for detached validation."""
        return _hold_controller(cm.native, self.qpos, self.torque_ff)


def _fit_constant_control(env, reach, base, feet, *, ticks, regularization, reserve, iterations):
    """Fit one motor vector, not per-tick commands. Every probe starts at rest."""
    m, d = env.model, env.data
    lo, hi = (1. - reserve) * m.actuator_ctrlrange.T
    ctrl = np.clip(base, lo, hi)
    gear = m.actuator_gear[:, 0]
    one_tick = ticks == 1
    weight = (np.r_[10., 10., 10., 4., 4., 4., np.ones(m.nv - 6)] if one_tick
              else np.r_[8., 8., 8., 2., 2., 2., np.full(m.nv - 6, .25)])
    samples = {0, ticks // 4 - 1, ticks // 2 - 1, ticks - 1}

    def observe(c):
        env.reset(reach.qpos)
        control = _hold_controller(m, reach.qpos, c * gear)
        step = env.step(c if one_tick else control(d.qpos, d.qvel), reach.admit_intent, reach.admit_target)
        if one_tick:
            return weight * d.qvel
        values = [weight * d.qvel, 18. * step.endpoint.contacts.slip_mps[feet]]
        for i in range(1, ticks):
            step = env.step(control(d.qpos, d.qvel), (0, 0), (-1, -1))
            if i in samples:
                values.extend((weight * d.qvel, 18. * step.endpoint.contacts.slip_mps[feet]))
        return np.concatenate(values)

    identity = np.eye(m.nu)
    value = observe(ctrl)
    for _ in range(iterations):
        eps = np.where(hi - ctrl >= .001, .001, -.001)
        jac = np.column_stack([(observe(ctrl + h*u) - value) / h for h, u in zip(eps, identity)])
        delta = np.linalg.lstsq(np.vstack((jac, regularization * identity)),
                                np.r_[-value, np.zeros(m.nu)], rcond=None)[0]
        if not one_tick:
            delta *= min(1., .25 / max(np.max(np.abs(delta)), 1e-12))
        for scale in (1., .5, .25):
            proposal = np.clip(ctrl + scale * delta, lo, hi)
            outcome = observe(proposal)
            if np.linalg.norm(outcome) < np.linalg.norm(value):
                ctrl, value = proposal, outcome
                break
        else:
            break
    return ctrl


def prepare_three_contact_support(cm: ContactModel, reach: ReachSeed) -> ThreeContactSupport:
    """Fit and replay a detached preload on unmodified, independently compiled Native.

    Intended for normal reaches on compact B; a candidate that does not pass
    200 ms of source-only support with slip headroom raises ValueError. Keep
    the reach pose unchanged and begin the approach immediately after admission:
    an uneventful hold does not imply the moving hand stays near the target.
    Cache offline per pose rather than fitting on the rollout hot path.
    """
    if reach.admit_intent not in ((0, 1), (1, 0)):
        raise ValueError("preload requires exactly one source hand")
    hand = reach.admit_intent.index(0)
    other = 1 - hand
    if (np.any(cm.source < 0) or np.any(cm.source >= len(cm.hold_ids))
            or not 0 <= cm.destinations[hand] < len(cm.hold_ids)
            or cm.destinations[hand] == cm.source[hand]
            or reach.admit_target != tuple(-1 if i == hand else int(cm.source[i]) for i in range(2))):
        raise ValueError("preload requires the original source hand and feet plus a distinct destination")

    env = NativeContactEnv(cm, reach.qpos)
    m, d = env.model, env.data
    gear = m.actuator_gear[:, 0]
    landing_tau = np.asarray(reach.torque_ff)
    if landing_tau.shape != (m.nu,) or not np.isfinite(landing_tau).all():
        raise ValueError("invalid landing feedforward")
    foot_holds = cm.source[2:]
    feet = ([2, 3], foot_holds)
    allowed = {frozenset((int(cm.limb_geoms[i]), int(cm.hold_geoms[h])))
               for i, h in enumerate(cm.source) if i != hand}
    limited = m.jnt_limited.astype(bool) & (m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    qa = m.jnt_qposadr[limited]
    lo, hi = m.jnt_range[limited].T

    def clearance():
        geom = int(cm.limb_geoms[hand])
        dest, old = (mujoco.mj_geomDistance(m, d, geom, int(cm.hold_geoms[h]), 1., None)
                     for h in (cm.destinations[hand], cm.source[hand]))
        # Aim to keep the neutral hold away from acquisition for the entire
        # qualification window without imposing a new runtime contact guard.
        return dest >= min(.004, reach.start_gap_m - .0001) and old >= CAPTURE_DISTANCE + .00025

    if not clearance():
        raise ValueError("preload lacks detached destination or old-hold clearance")

    # The first pass removes the initial motor imbalance; the 50 ms probe
    # scores residual velocity and observed foot slip after compliance settles.
    base = _fit_constant_control(env, reach, landing_tau / gear, feet, ticks=1,
                                 regularization=.025, reserve=.05, iterations=6)
    fitted = _fit_constant_control(env, reach, base, feet, ticks=max(4, round(.05 / env.dt)),
                                   regularization=.16, reserve=.1, iterations=5)

    torque = fitted * gear
    control = _hold_controller(m, reach.qpos, torque)
    env.reset(reach.qpos)
    peak_slip = 0.
    for i in range(math.ceil(.2 / env.dt)):
        step = env.step(fitted if i == 0 else control(d.qpos, d.qvel),
                        reach.admit_intent if i == 0 else (0, 0),
                        reach.admit_target if i == 0 else (-1, -1))
        epochs = (step.applied, step.endpoint, step.current)
        peak_slip = max(peak_slip, *(float(e.contacts.slip_mps[feet].max()) for e in epochs))
        if (step.trial_reason.any() or step.release_reason.any() or step.violation_s.any()
                or not np.array_equal(step.acquired, reach.admit_intent if i == 0 else (0, 0))
                or not clearance() or np.any(d.qpos[qa] < lo - 1e-6) or np.any(d.qpos[qa] > hi + 1e-6)
                or peak_slip > .9 * MAX_SLIP_SPEED
                or any(tuple(e.hand_hold) != reach.admit_target or not e.grip_valid[other]
                       or not e.foot_support[[0, 1], foot_holds].all() or e.loaded_pairs - allowed for e in epochs)):
            raise ValueError(f"detached preload failed at {d.time:.3f} s "
                             f"(peak slip {peak_slip:.5f} m/s, trial {step.trial_reason.tolist()}, "
                             f"release {step.release_reason.tolist()})")
    return ThreeContactSupport(reach.qpos, tuple(map(float, torque)), tuple(map(float, fitted)),
                               float(d.time), peak_slip)
