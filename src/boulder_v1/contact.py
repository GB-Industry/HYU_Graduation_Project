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


def can_attach(
    limb: Limb,
    region: ContactRegion,
    effector_pos: Vec3,
    effector_normal: Vec3,
    affordance: Affordance = Affordance.GRASP,
    max_distance: float = 0.15,
    min_orientation: float = 0.2,
    target_pos: Vec3 | None = None,
) -> bool:
    """Evaluate whether a limb end-effector is eligible to attach to a contact region.

    Reuses existing contact_allowed(...) and orientation_compatibility(...).
    Conditions:
    1. Limb and affordance must be compatible with the target region.
    2. End-effector must be within max_distance of the target position (defaulting to region.position).
    3. Effector normal must have compatible orientation (>= min_orientation).
    4. Target region must have positive friction and radius.
    """
    if not contact_allowed(limb, affordance, region):
        return False
    if region.friction <= 0 or region.radius <= 0:
        return False

    ref_pos = target_pos if target_pos is not None else region.position
    dx = effector_pos[0] - ref_pos[0]
    dy = effector_pos[1] - ref_pos[1]
    dz = effector_pos[2] - ref_pos[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist > max_distance:
        return False

    orient = orientation_compatibility(effector_normal, region.normal)
    if orient < min_orientation:
        return False

    return True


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
