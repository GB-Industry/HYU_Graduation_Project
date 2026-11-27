"""High-level contact option values shared by planners and executors.

IDs are scene-local contact region IDs, not simulator handles. These records do
not select options, prescribe motion, compute reward, or certify feasibility.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Protocol

from .schema import Affordance, ClimberProfile, Limb, _finite_real, _nonempty_string, _positive_real
from .unified_body import BodyProfile

__all__ = [
    "Capability", "CurrentContacts", "ContactTarget", "UnifiedOption",
    "OptionStatus", "OptionEffort", "OptionOutcome", "OptionExecutor",
]


def _nonnegative(value: float, name: str) -> float:
    number = _finite_real(value, name)
    if number < 0.:
        raise ValueError(f"{name} must be nonnegative")
    return number


@dataclass(frozen=True)
class Capability:
    """Nominal reach and capacity, not a reachability test or fatigue snapshot.

    Scales are dimensionless multipliers relative to the declared baseline.
    Grip capacity is nominal force per hand, in newtons.
    """

    arm_reach_m: float
    leg_reach_m: float
    shoulder_width_m: float
    hip_width_m: float
    mass_scale: float
    rom_scale: float
    strength_scale: float
    grip_capacity_n: float

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, _positive_real(getattr(self, name), name))

    @classmethod
    def from_profile(cls, profile: ClimberProfile | BodyProfile) -> Capability:
        """Report link sums and mass relative to the 78.3 kg Track A reference."""
        mass = profile.total_mass / 78.3 if isinstance(profile, BodyProfile) else profile.mass_scale
        return cls(profile.upper_arm_length + profile.forearm_length,
                   profile.thigh_length + profile.shin_length, profile.shoulder_width, profile.hip_width,
                   mass, profile.rom_scale, profile.strength_scale, profile.grip_capacity)


@dataclass(frozen=True)
class CurrentContacts:
    """Observed primary region per supporting limb; omit unconfirmed contacts.

    An empty mapping reports no confirmed supports. It does not stand for an
    unavailable observation, which is represented separately by ``None``.
    """

    by_limb: Mapping[Limb, str]

    def __post_init__(self) -> None:
        if not isinstance(self.by_limb, Mapping):
            raise ValueError("by_limb must be a mapping")
        contacts = dict(self.by_limb)
        for limb, region_id in contacts.items():
            if not isinstance(limb, Limb):
                raise ValueError("Contact keys must be Limb values")
            _nonempty_string(region_id, "contact region ID")
        object.__setattr__(self, "by_limb", MappingProxyType(contacts))


@dataclass(frozen=True)
class ContactTarget:
    """Request a contact at ``hold_id`` or release that limb if it is ``None``."""

    limb: Limb
    hold_id: str | None
    affordance: Affordance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.limb, Limb):
            raise ValueError("Target limb must be a Limb")
        if self.hold_id is not None:
            _nonempty_string(self.hold_id, "target hold ID")
        if self.affordance is not None and (self.hold_id is None or not isinstance(self.affordance, Affordance)):
            raise ValueError("An affordance requires a hold and an Affordance value")


@dataclass(frozen=True)
class UnifiedOption:
    """A request at an observed source, optionally with a contact change and time limit.

    With no target, no contact change is requested (e.g. a support-maintenance
    option). No support count, controller, route order or termination test is
    implied by the request.
    """

    option_id: str
    source: CurrentContacts
    target: ContactTarget | None = None
    duration_limit_s: float | None = None

    def __post_init__(self) -> None:
        _nonempty_string(self.option_id, "option ID")
        if not isinstance(self.source, CurrentContacts):
            raise ValueError("source must be CurrentContacts")
        if self.target is not None and not isinstance(self.target, ContactTarget):
            raise ValueError("target must be ContactTarget or None")
        if self.duration_limit_s is not None:
            object.__setattr__(self, "duration_limit_s", _positive_real(self.duration_limit_s, "duration_limit_s"))


class OptionStatus(str, Enum):
    SUCCESS = "success"
    NOT_ATTAINED = "not_attained"  # Concluded without attaining the objective.
    PHYSICAL_FAILURE = "physical_failure"
    TIMEOUT = "timeout"  # Observation ended at the time limit without a detected failure.
    ABORTED = "aborted"  # Operational interruption or invalid evidence; not a physical label.


@dataclass(frozen=True)
class OptionEffort:
    """Measured totals over the execution interval; omit unavailable metrics.

    Absolute work is the integral of summed absolute actuator powers (joules).
    Normalized effort is the integral of summed squared effort-to-capacity
    ratios (seconds). Compare these only under matching measurement definitions;
    neither is a reward or an estimate of metabolic energy.
    """

    absolute_work_j: float | None = None
    normalized_effort_s: float | None = None

    def __post_init__(self) -> None:
        if self.absolute_work_j is None and self.normalized_effort_s is None:
            raise ValueError("Use None for unavailable effort")
        for name in ("absolute_work_j", "normalized_effort_s"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonnegative(value, name))


@dataclass(frozen=True)
class OptionOutcome:
    """Execution report with observed final contacts, never the intended target.

    ``duration_s`` is elapsed execution time, excluding planning or reporting
    latency. ``failure_time_s`` is elapsed time from the same origin to the
    first observed physical failure, which may precede the last sample. It is
    required exactly for ``PHYSICAL_FAILURE``. ``TIMEOUT`` is right-censored at
    ``duration_s``, not a failure at that time. ``ABORTED`` alone is not evidence
    of survival. Missing contacts or effort are not fabricated as empty/zero.
    """

    option_id: str
    status: OptionStatus
    duration_s: float
    final_contacts: CurrentContacts | None = None
    effort: OptionEffort | None = None
    failure_time_s: float | None = None
    reason: str | None = None
    grip_capacity_end_n: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _nonempty_string(self.option_id, "option ID")
        if not isinstance(self.status, OptionStatus):
            raise ValueError("status must be an OptionStatus")
        duration = _nonnegative(self.duration_s, "duration_s")
        object.__setattr__(self, "duration_s", duration)
        if (self.failure_time_s is not None) != (self.status is OptionStatus.PHYSICAL_FAILURE):
            raise ValueError("failure_time_s is required only for physical failure")
        if self.failure_time_s is not None:
            failure_time = _nonnegative(self.failure_time_s, "failure_time_s")
            if failure_time > duration:
                raise ValueError("failure_time_s cannot exceed duration_s")
            object.__setattr__(self, "failure_time_s", failure_time)
        if self.final_contacts is not None and not isinstance(self.final_contacts, CurrentContacts):
            raise ValueError("final_contacts must be CurrentContacts or None")
        if self.effort is not None and not isinstance(self.effort, OptionEffort):
            raise ValueError("effort must be OptionEffort or None")
        if self.reason is not None:
            _nonempty_string(self.reason, "outcome reason")
        if self.grip_capacity_end_n is not None:
            values = tuple(self.grip_capacity_end_n)
            if len(values) != 2:
                raise ValueError("End capacity must be a left/right pair")
            object.__setattr__(self, "grip_capacity_end_n", tuple(_nonnegative(v, "capacity") for v in values))


class OptionExecutor(Protocol):
    """Any implementation that can execute a request and report what happened."""

    def execute_option(self, option: UnifiedOption) -> OptionOutcome: ...
