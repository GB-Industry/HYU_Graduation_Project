from __future__ import annotations

from dataclasses import dataclass
import math

from .schema import Affordance, ClimberProfile, ContactRegion, Limb, Vec3


def _unit(v: Vec3) -> Vec3:
    n = math.sqrt(sum(x * x for x in v))
    if n <= 1e-12:
        raise ValueError("normal vector must be non-zero")
    return tuple(x / n for x in v)  # type: ignore[return-value]


def _dot(a: Vec3, b: Vec3) -> float:
    return sum(x * y for x, y in zip(a, b))


def contact_allowed(limb: Limb, affordance: Affordance, region: ContactRegion) -> bool:
    if affordance not in region.affordances:
        return False
    if affordance in {Affordance.GRASP, Affordance.PRESS}:
        return limb.is_hand
    if affordance in {Affordance.STEP, Affordance.SMEAR}:
        return limb.is_foot
    return False


def orientation_compatibility(effector_normal: Vec3, region_normal: Vec3) -> float:
    """1 means the effector faces the surface; 0 means incompatible."""
    e = _unit(effector_normal)
    r = _unit(region_normal)
    return max(0.0, min(1.0, _dot(e, (-r[0], -r[1], -r[2]))))


def effective_grip_capacity(
    profile: ClimberProfile,
    region: ContactRegion,
    hand_normal: Vec3,
) -> float:
    orientation = orientation_compatibility(hand_normal, region.normal)
    friction_factor = max(0.15, min(1.35, region.friction / 0.9))
    return profile.grip_capacity * region.grip_quality * friction_factor * orientation


@dataclass(frozen=True)
class GripDecision:
    maintain: bool
    required_load: float
    effective_capacity: float
    utilization: float


class GripController:
    def evaluate(
        self,
        profile: ClimberProfile,
        region: ContactRegion,
        hand_normal: Vec3,
        required_load: float,
    ) -> GripDecision:
        if required_load < 0:
            raise ValueError("required load cannot be negative")
        capacity = effective_grip_capacity(profile, region, hand_normal)
        utilization = math.inf if capacity <= 1e-9 else required_load / capacity
        return GripDecision(
            maintain=required_load <= capacity,
            required_load=required_load,
            effective_capacity=capacity,
            utilization=utilization,
        )
