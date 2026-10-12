"""Phenomenological per-hand endurance, not a trained physiological model."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from .schema import Limb, _finite_real


@dataclass(frozen=True)
class HandFatigueState:
    stamina: float = 1.
    attached: bool = False
    region_id: str | None = None
    base_capacity: float | None = None
    base_utilization: float = 0.
    effective_capacity: float | None = None
    load: float = 0.
    step_count: int = 0
    time: float | None = None
    force_epoch: str = "no_completed_native_interval"
    interval_start_time: float | None = None
    dt: float | None = None


def advance_stamina(stamina, *, attached, load, base_capacity, fatigue_rate, recovery_rate, dt):
    """Integrate one interval; recovery is exact and fatigue uses base, not S*Cbase."""
    values = {name: _finite_real(value, name) for name, value in
              (("stamina", stamina), ("load", load), ("fatigue_rate", fatigue_rate),
               ("recovery_rate", recovery_rate), ("dt", dt))}
    stamina, load, fatigue_rate, recovery_rate, dt = values.values()
    if not 0 <= stamina <= 1 or min(load, fatigue_rate, recovery_rate) < 0 or dt <= 0:
        raise ValueError("Invalid fatigue interval")
    if not isinstance(attached, bool):
        raise ValueError("attached must be a bool")
    if not attached:
        return min(1., stamina + (1. - stamina) * -math.expm1(-recovery_rate * dt))
    capacity = _finite_real(base_capacity, "base_capacity")
    if capacity <= 0:
        raise ValueError("base_capacity must be positive")
    utilization = load / capacity
    if not math.isfinite(utilization):
        raise ValueError("Nonfinite base utilization")
    if fatigue_rate == 0 or utilization == 0:
        return stamina
    # Multiplication (rather than **2) saturates extreme finite loads safely.
    return max(0., stamina - fatigue_rate * utilization * utilization * dt)


def bounded_capacity(base: float, limb: Limb, capacities: Mapping[Limb, float] | None) -> float:
    """Optional planning limits may reduce, never enlarge, canonical capacity."""
    if capacities is None:
        return base
    if not isinstance(capacities, Mapping) or any(not isinstance(l, Limb) or not l.is_hand for l in capacities):
        raise ValueError("grip_capacities must map hand limbs to finite nonnegative capacities")
    for value in capacities.values():
        if _finite_real(value, "grip capacity") < 0:
            raise ValueError("grip capacity must be nonnegative")
    return min(base, float(capacities.get(limb, base)))
