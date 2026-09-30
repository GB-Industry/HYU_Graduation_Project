from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Iterable

Vec3 = tuple[float, float, float]


class SourceType(str, Enum):
    HOLD = "HOLD"
    WALL = "WALL"
    VOLUME = "VOLUME"
    EDGE = "EDGE"


class Affordance(str, Enum):
    GRASP = "GRASP"
    STEP = "STEP"
    SMEAR = "SMEAR"
    PRESS = "PRESS"


class Limb(str, Enum):
    LEFT_HAND = "LEFT_HAND"
    RIGHT_HAND = "RIGHT_HAND"
    LEFT_FOOT = "LEFT_FOOT"
    RIGHT_FOOT = "RIGHT_FOOT"

    @property
    def is_hand(self) -> bool:
        return self in {Limb.LEFT_HAND, Limb.RIGHT_HAND}

    @property
    def is_foot(self) -> bool:
        return self in {Limb.LEFT_FOOT, Limb.RIGHT_FOOT}


@dataclass(frozen=True)
class ClimberProfile:
    name: str
    torso_length: float = 0.55
    shoulder_width: float = 0.42
    hip_width: float = 0.30
    upper_arm_length: float = 0.31
    forearm_length: float = 0.27
    thigh_length: float = 0.42
    shin_length: float = 0.40
    mass_scale: float = 1.0
    rom_scale: float = 1.0
    strength_scale: float = 1.0
    power_scale: float = 1.0
    grip_capacity: float = 850.0

    def __post_init__(self) -> None:
        positive = {
            "torso_length": self.torso_length,
            "shoulder_width": self.shoulder_width,
            "hip_width": self.hip_width,
            "upper_arm_length": self.upper_arm_length,
            "forearm_length": self.forearm_length,
            "thigh_length": self.thigh_length,
            "shin_length": self.shin_length,
            "mass_scale": self.mass_scale,
            "rom_scale": self.rom_scale,
            "strength_scale": self.strength_scale,
            "power_scale": self.power_scale,
            "grip_capacity": self.grip_capacity,
        }
        invalid = [k for k, v in positive.items() if v <= 0]
        if invalid:
            raise ValueError(f"profile values must be positive: {', '.join(invalid)}")

    @property
    def arm_reach(self) -> float:
        return self.upper_arm_length + self.forearm_length

    @property
    def leg_reach(self) -> float:
        return self.thigh_length + self.shin_length

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WallSurface:
    id: str
    center: Vec3
    size: Vec3
    normal: Vec3 = (0.0, -1.0, 0.0)
    friction: float = 0.9

    def __post_init__(self) -> None:
        if any(v <= 0 for v in self.size):
            raise ValueError("wall size values must be positive")
        if self.friction <= 0:
            raise ValueError("wall friction must be positive")


@dataclass(frozen=True)
class ContactRegion:
    id: str
    source_type: SourceType
    position: Vec3
    normal: Vec3
    friction: float
    affordances: frozenset[Affordance]
    radius: float = 0.06
    grip_quality: float = 1.0

    def __post_init__(self) -> None:
        if self.friction <= 0:
            raise ValueError("contact friction must be positive")
        if self.radius <= 0:
            raise ValueError("contact radius must be positive")
        if self.grip_quality <= 0:
            raise ValueError("grip quality must be positive")
        if not self.affordances:
            raise ValueError("at least one affordance is required")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source_type"] = self.source_type.value
        d["affordances"] = sorted(a.value for a in self.affordances)
        return d


@dataclass(frozen=True)
class BoulderScene:
    coordinate_system: str
    scale: float
    walls: tuple[WallSurface, ...]
    contact_regions: tuple[ContactRegion, ...]
    start_configuration: dict[Limb, str] = field(default_factory=dict)
    goal_regions: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError("scene scale must be positive")
        ids = [r.id for r in self.contact_regions]
        if len(ids) != len(set(ids)):
            raise ValueError("contact region ids must be unique")
        known = set(ids)
        unknown = [rid for rid in self.start_configuration.values() if rid not in known]
        unknown += [rid for rid in self.goal_regions if rid not in known]
        if unknown:
            raise ValueError(f"unknown contact region ids: {unknown}")

    def region(self, region_id: str) -> ContactRegion:
        for region in self.contact_regions:
            if region.id == region_id:
                return region
        raise KeyError(region_id)

    def to_dict(self) -> dict:
        return {
            "coordinate_system": self.coordinate_system,
            "scale": self.scale,
            "walls": [asdict(w) for w in self.walls],
            "contact_regions": [r.to_dict() for r in self.contact_regions],
            "start_configuration": {k.value: v for k, v in self.start_configuration.items()},
            "goal_regions": list(self.goal_regions),
            "metadata": dict(self.metadata),
        }


def affordance_set(values: Iterable[Affordance]) -> frozenset[Affordance]:
    return frozenset(values)
