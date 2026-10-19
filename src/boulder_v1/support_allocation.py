"""Opt-in quasi-static force estimates, never native reactions or applied forces."""
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import math
from numbers import Integral, Real

import numpy as np


_allocation_mode = ContextVar("boulder_support_allocation", default="legacy")


def current_allocation_mode() -> str:
    return _allocation_mode.get()


@contextmanager
def support_allocation_scope(mode):
    """Explicit, nested execution-local policy; exceptions always restore it."""
    if not isinstance(mode, str) or mode not in ("legacy", "constrained"):
        raise ValueError("allocation_mode must be 'legacy' or 'constrained'")
    token = _allocation_mode.set(mode)
    try:
        yield
    finally:
        _allocation_mode.reset(token)


def allocate_support_forces(root, root_bias, nominal, *, foot_constraints, hand_capacities,
                            motor_rows, motor_bias, motor_limits, max_iterations=2000):
    """Return (force, diagnostics) for a bounded minimum-change balance estimate.

    Force is a flat world-XYZ vector, one block per contact. ``root`` has six
    rows. Foot constraints map block indices to (world-from-surface rotation,
    already bounded friction); hand capacities map the other indices to Newtons.
    Motor torque is ``motor_bias - motor_rows @ force``, in Nm. All inputs are
    read-only; each call starts afresh, including after fatigue changes.

    A numerically admissible legacy projection is returned bit-for-bit. Derived
    quantities must be finite; zero capacity requires an exactly zero force.
    Otherwise Dykstra projects onto root balance,
    L1 foot pyramids, hand balls and motor slabs, with tiny INWARD buffers. The
    buffers and iteration budget can leave marginal problems unresolved; failure
    is not a global infeasibility certificate. Neither native feasibility nor
    predictor/impedance-feedback headroom is certified.
    """
    root, root_bias, nominal, motor_rows, motor_bias, motor_limits = (
        np.asarray(value, dtype=float) for value in
        (root, root_bias, nominal, motor_rows, motor_bias, motor_limits))
    if (nominal.ndim != 1 or nominal.size == 0 or nominal.size % 3
            or root.shape != (6, nominal.size) or root_bias.shape != (6,)
            or motor_rows.ndim != 2 or motor_rows.shape[1] != nominal.size
            or motor_bias.shape != (len(motor_rows),) or motor_limits.shape != motor_bias.shape
            or any(not np.isfinite(value).all() for value in
                   (root, root_bias, nominal, motor_rows, motor_bias, motor_limits))
            or np.any(motor_limits <= 0)):
        raise ValueError("Invalid finite support balance/motor arrays")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not isinstance(foot_constraints, Mapping) or not isinstance(hand_capacities, Mapping):
        raise ValueError("Foot constraints and hand capacities must be contact-index mappings")
    indices = (*foot_constraints, *hand_capacities)
    if (any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices)
            or set(foot_constraints) & set(hand_capacities)
            or set(indices) != set(range(nominal.size // 3))):
        raise ValueError("Every contact block must have exactly one foot or hand bound")
    feet, hands = [], []
    for index in sorted(foot_constraints):
        rotation, mu = foot_constraints[index]
        rotation = np.asarray(rotation, dtype=float)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-8)
                or np.linalg.det(rotation) <= 0 or isinstance(mu, bool) or not isinstance(mu, Real)
                or not np.isfinite(mu) or not 0 < mu <= 1.8):
            raise ValueError("Foot bounds require a rotation and bounded positive friction")
        feet.append((index, rotation, float(mu)))
    for index in sorted(hand_capacities):
        capacity = hand_capacities[index]
        if (isinstance(capacity, bool) or not isinstance(capacity, Real)
                or not np.isfinite(capacity) or capacity < 0):
            raise ValueError("Hand capacities must be finite nonnegative Newtons")
        hands.append((index, float(capacity)))

    def require_finite(*values):
        if any(not np.isfinite(value).all() for value in values):
            raise ValueError("ALLOCATION_UNRESOLVED: nonfinite support arithmetic; not a global infeasibility certificate")

    def assess(force, friction_tolerance=1e-8):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            root_force, motor_force = root @ force, motor_rows @ force
            balance, torque = root_force - root_bias, motor_bias - motor_force
            displacement = force - nominal
            utilization = float(np.max(np.abs(torque) / motor_limits, initial=0.))
        require_finite(force, root_force, motor_force, balance, torque, displacement, utilization)
        residual = float(np.max(np.abs(balance)))
        distance = math.hypot(*displacement)
        motor_margins = motor_limits - np.abs(torque)
        require_finite(distance, motor_margins)
        motor_margin = float(np.min(motor_margins)) if len(torque) else None
        admitted = bool(residual <= 1e-8 and np.all(np.abs(torque) <= motor_limits))
        foot_margins, hand_margins = {}, {}
        for index, rotation, mu in feet:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                local = rotation.T @ force[3 * index:3 * index + 3]
                tangent = float(np.abs(local[:2]).sum())
            normal = float(local[2])
            friction_bound = mu * normal
            margin, normal_margin = friction_bound - tangent, normal - 5.
            require_finite(local, tangent, friction_bound, margin, normal_margin)
            admitted &= normal > 5. and tangent <= friction_bound + friction_tolerance
            foot_margins[index] = {"normal_N": normal, "normal_margin_N": normal_margin,
                                   "l1_friction_margin_N": margin}
        for index, capacity in hands:
            block = force[3 * index:3 * index + 3]
            load = math.hypot(*block)
            margin = capacity - load
            require_finite(load, margin)
            admitted &= bool(np.all(block == 0.)) if capacity == 0. else load <= capacity
            hand_margins[index] = {"load_N": load, "capacity_N": capacity, "margin_N": margin}
        return admitted, {"mode": "constrained", "root_balance_residual": residual,
            "feet": foot_margins, "hands": hand_margins,
            "motor_utilization_max": utilization, "motor_margin_min_Nm": motor_margin,
            "distance_from_nominal_N": distance,
            "native_feasibility_certified": False, "predictor_feedback_headroom_certified": False,
            "scope": "quasi-static estimated reactions; only derived hinge feedforward torque may be applied"}

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            force = nominal + np.linalg.lstsq(root, root_bias - root @ nominal, rcond=None)[0]
            balance = root @ force - root_bias
        require_finite(force, balance)
        if np.max(np.abs(balance)) > 1e-8:
            raise ValueError("ALLOCATION_UNRESOLVED: root balance inconsistent or numerically unresolved")
        admitted, diagnostics = assess(force)
        if admitted:
            diagnostics.update(status="LEGACY_CANDIDATE_ADMITTED", iterations=0)
            return force, diagnostics
        pinv = np.linalg.pinv(root)
        require_finite(pinv)
    except np.linalg.LinAlgError as error:
        raise ValueError("ALLOCATION_UNRESOLVED: root projection did not converge") from error
    except FloatingPointError as error:
        raise ValueError("ALLOCATION_UNRESOLVED: nonfinite root projection") from error

    projectors = [lambda f: f + pinv @ (root_bias - root @ f)]
    for index, rotation, mu in feet:
        for local in ((0., 0., -1.), (1., 1., -mu), (1., -1., -mu), (-1., 1., -mu), (-1., -1., -mu)):
            normal = np.zeros(nominal.size)
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                normal[3 * index:3 * index + 3] = rotation @ local
                norm_sq = float(normal @ normal)
            require_finite(normal, norm_sq)
            bound = -5. - 1e-9 if local == (0., 0., -1.) else -1e-9
            projectors.append(lambda f, a=normal, b=bound, aa=norm_sq:
                              f - max(0., float(a @ f) - b) / aa * a)
    for index, capacity in hands:
        radius = capacity - min(1e-9, capacity / 2.)

        def ball(f, index=index, radius=radius):
            result = f.copy()
            block = result[3 * index:3 * index + 3]
            if radius == 0.:
                block[:] = 0.
            else:
                norm = math.hypot(*block)
                require_finite(norm)
                if norm > radius:
                    block[:] = (block / norm) * radius
            return result

        projectors.append(ball)
    for row, bias, ceiling in zip(motor_rows, motor_bias, motor_limits):
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            norm_sq = float(row @ row)
        require_finite(norm_sq)
        if norm_sq == 0.:
            if np.any(row) or abs(bias) > ceiling:
                raise ValueError("ALLOCATION_UNRESOLVED: constant or degenerate motor row")
            continue
        buffer = min(1e-9, ceiling / 2.)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            lo, hi = bias - ceiling + buffer, bias + ceiling - buffer
        require_finite(lo, hi)
        projectors.append(lambda f, a=row, aa=norm_sq, lo=lo, hi=hi:
                          f + (np.clip(a @ f, lo, hi) - a @ f) / aa * a)

    # Projecting the affine projection instead of nominal has the same minimizer
    # on their intersection. Corrections are per-call, never fatigue-state caches.
    corrections = np.zeros((len(projectors), nominal.size))
    for iteration in range(1, max_iterations + 1):
        previous = force.copy()
        change = 0.
        for index, projector in enumerate(projectors):
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                    trial = force + corrections[index]
                    require_finite(trial)
                    force = projector(trial)
                    correction = trial - force
                    delta = correction - corrections[index]
                require_finite(force, correction, delta)
                change = max(change, float(np.max(np.abs(delta))))
                corrections[index] = correction
            except FloatingPointError as error:
                raise ValueError("ALLOCATION_UNRESOLVED: nonfinite bounded projection") from error
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            step = force - previous
        require_finite(step)
        if change <= 1e-10 and np.max(np.abs(step)) <= 1e-10:
            admitted, diagnostics = assess(force, friction_tolerance=0.)
            if admitted:
                diagnostics.update(status="CONSTRAINED_CANDIDATE_ADMITTED", iterations=iteration,
                                   inward_buffer_max=1e-9)
                return force, diagnostics
    raise ValueError(f"ALLOCATION_UNRESOLVED: bounded projection exhausted {max_iterations} iterations; "
                     "not a global infeasibility certificate")
