"""Live C skill boundaries, separate from replay and training reset paths."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
import re
from typing import Generic, Literal, Protocol, Self, TypeVar

import jax
import jax.numpy as jp
import numpy as np

from .contact_curriculum import INTEGRATION_FIELDS
from .unified_gpu import Epoch, State, WarpContactEnv


@dataclass(frozen=True)
class ArtifactProvenance:
    """Entry origin and optional artifact digest for reporting, not authority."""

    kind: Literal["live", "replay"]
    source: str
    artifact_sha256: str | None = None

    def __post_init__(self):
        if self.kind not in ("live", "replay") or not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Live endpoint provenance requires a kind and source")
        if self.artifact_sha256 is not None and (
                not isinstance(self.artifact_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.artifact_sha256)):
            raise ValueError("Expected a lowercase SHA-256 artifact digest")


@dataclass(frozen=True, eq=False)
class LiveEndpoint:
    """In-process handoff of a full, fixed-order batch from its exact Warp owner."""

    owner: WarpContactEnv = field(repr=False)
    dynamics: State = field(repr=False)
    reference: jax.Array = field(repr=False)
    rate: jax.Array = field(repr=False)
    provenance: ArtifactProvenance
    model_sha256: str
    owner_contract_sha256: str


@dataclass(frozen=True, eq=False)
class LiveRefresh:
    endpoint: LiveEndpoint
    epoch: Epoch = field(repr=False)
    restored_fields: tuple[str, ...]


@dataclass(frozen=True)
class SkillRequest:
    kind: str
    moving_limb: str
    source_hold: str
    destination_hold: str
    retained_holds: tuple[str, ...]
    capability: str


@dataclass(frozen=True, eq=False)
class LiveOutcome:
    request: SkillRequest | None
    endpoint: LiveEndpoint
    success: jax.Array
    failure: jax.Array
    operational_abort: jax.Array
    metrics: jax.Array
    metric_names: tuple[str, ...]


class LiveEndpointError(ValueError):
    """A rejected boundary, with field-to-lane diagnostics for numeric checks."""

    def __init__(self, stage: str, message: str, *, lanes: dict[str, tuple[int, ...]] | None = None):
        self.stage = stage
        self.lanes = {} if lanes is None else lanes
        super().__init__(f"{stage}: {message}" + (f"; lanes={self.lanes}" if self.lanes else ""))


def capture_live_endpoint(owner: WarpContactEnv, dynamics: State, reference: jax.Array, rate: jax.Array,
                          *, provenance: ArtifactProvenance) -> LiveEndpoint:
    """Stamp state just obtained from this owner; refresh validates it before use.

    Raw State carries no owner tag. The caller attests its origin here, not by
    reconstructing State from a snapshot, policy checkpoint, or render trace.
    """
    if not isinstance(provenance, ArtifactProvenance) or provenance.kind != "live":
        raise LiveEndpointError("provenance", "replay or unspecified origin cannot supply live state")
    return LiveEndpoint(owner, dynamics, reference, rate, provenance, owner.cm.model_sha256,
                        owner.contract["contract_sha256"])


def _field(value, name, shape, dtype):
    if not isinstance(value, jax.Array) or value.shape != shape or value.dtype != dtype:
        raise LiveEndpointError("abi", f"{name} must be a JAX array with shape {shape} and dtype {np.dtype(dtype)}")


def _check_abi(owner, endpoint):
    s, n, blank = endpoint.dynamics, owner.nworld, owner.blank
    if (not isinstance(s, State) or type(s.data) is not type(blank) or s.data.impl != blank.impl or
            getattr(blank.impl, "value", blank.impl) != "warp"):
        raise LiveEndpointError("abi", "dynamics must match the owner's Warp data implementation")
    d = s.data
    for name in (*INTEGRATION_FIELDS, "qacc"):
        sample = getattr(blank, name)
        _field(getattr(d, name, None), name, (n, *sample.shape), sample.dtype)
    for name, shape, dtype in (
        ("anchors", (n, *owner.m.eq_data.shape), owner.m.eq_data.dtype),
        ("active_eq", (n, 2), np.int32), ("bad", (n,), np.bool_),
        ("stamina", (n, 2), d.qpos.dtype), ("violation_s", (n, 2), d.qpos.dtype),
        ("cooldown_s", (n, 2), d.qpos.dtype), ("support_s", (n, 4, owner.holds.size), d.qpos.dtype),
    ):
        _field(getattr(s, name), name, shape, dtype)
    _field(endpoint.reference, "reference", d.ctrl.shape, d.ctrl.dtype)
    _field(endpoint.rate, "rate", d.ctrl.shape, d.ctrl.dtype)


def _lane_all(value):
    return value.all(axis=tuple(range(1, value.ndim)))


@partial(jax.jit, static_argnums=0)
def _input_checks(owner, s, reference, rate):
    d = s.data
    ok = {k: _lane_all(jp.isfinite(getattr(d, k))) for k in (*INTEGRATION_FIELDS, "qacc")}
    ok.update({k: _lane_all(jp.isfinite(getattr(s, k))) for k in ("anchors", "stamina", "violation_s", "cooldown_s", "support_s")})
    active = s.active_eq
    # Only the two body-local anchor points of a directional connect can change.
    fixed = slice(6 if owner.directional else 0, None)
    ok["anchors"] &= _lane_all(s.anchors[..., fixed] == owner.m.eq_data[..., fixed])
    eq_hands = jp.asarray(owner.cm.eq_hands)
    hand_by_id = jp.concatenate((eq_hands, jp.array([-1], eq_hands.dtype)))
    sides = hand_by_id[jp.where((active >= 0) & (active < eq_hands.size), active, eq_hands.size)]
    ok["active_eq"] = ((active == -1) | (sides == jp.arange(2))).all(1)
    ok["eq_active"] &= (d.eq_active == owner._flags(active)).all(1)
    ok["time"] &= d.time >= 0.
    ok["qpos"] &= jp.abs(jp.linalg.norm(d.qpos[:, 3:7], axis=1) - 1.) <= 1e-6
    ok["qfrc_applied"] &= _lane_all(d.qfrc_applied == 0.)
    ok["xfrc_applied"] &= _lane_all(d.xfrc_applied == 0.)
    ok["ctrl"] &= ((d.ctrl >= owner.lower) & (d.ctrl <= owner.upper)).all(1)
    ok["stamina"] &= ((s.stamina >= 0.) & (s.stamina <= 1.)).all(1)
    ok["support_s"] &= _lane_all(s.support_s >= 0.)
    for name, limit in (("cooldown_s", owner.cm.rules.cooldown_s),
                        ("violation_s", owner.cm.rules.directional_patience_s)):
        clock = getattr(s, name)
        ok[name] &= ((clock >= 0.) & (clock <= limit + 1e-7)).all(1)
    ok["bad"] = ~s.bad
    ok["reference"] = _lane_all(jp.isfinite(reference))
    ok["rate"] = _lane_all(jp.isfinite(rate) & (jp.abs(rate) <= .5))
    return ok


def _same_bits(a, b):
    if a.dtype.kind == "f":
        bits = np.dtype(f"u{a.dtype.itemsize}")
        a, b = a.view(bits), b.view(bits)
    return _lane_all(a == b)


@partial(jax.jit, static_argnums=0)
def _solve(owner, s):
    with jax.default_matmul_precision("highest"):
        inputs = {name: getattr(s.data, name) for name in INTEGRATION_FIELDS}
        solved = owner.forward(s.data, s.anchors)
        unchanged = {k: _same_bits(v, getattr(solved, k)) for k, v in inputs.items()}
        # Keep the fresh kinematics and contact pools, not updated integration inputs.
        data = solved.replace(**inputs)
        epoch = owner.measure(data, s.active_eq, data.qvel)
        ok = {k: _lane_all(jp.isfinite(getattr(solved, k))) for k in ("qacc", "qacc_warmstart", "history")}
        ok["epoch.bad"] = ~epoch.bad
        ok["epoch.finite"] = jp.stack([_lane_all(jp.isfinite(v)) for v in jax.tree.leaves(epoch)]).all(0)
        return s._replace(data=data), epoch, unchanged, ok


def _failed(checks):
    return {k: tuple(np.flatnonzero(~v).tolist()) for k, v in jax.device_get(checks).items() if not v.all()}


def _check_endpoint(owner, endpoint):
    if not isinstance(endpoint, LiveEndpoint) or not isinstance(endpoint.provenance, ArtifactProvenance) or (
            endpoint.provenance.kind != "live"):
        raise LiveEndpointError("provenance", "expected an in-process live endpoint, not replay")
    if endpoint.owner is not owner:
        raise LiveEndpointError("owner", "endpoint belongs to a different physics owner")
    if (owner.contract.get("backend") != "mjx-warp" or endpoint.model_sha256 != owner.cm.model_sha256 or
            endpoint.owner_contract_sha256 != owner.contract.get("contract_sha256")):
        raise LiveEndpointError("owner", "Warp backend, model or contact contract mismatch")


def refresh_live_endpoint(owner: WarpContactEnv, endpoint: LiveEndpoint) -> LiveRefresh:
    """Refresh derived fields with one jitted owner forward/measure, not a tick.

    This is a host boundary, not historical evidence for dwell or admission.
    The Warp owner's model and measurement configuration must stay fixed, as
    for the carrier's jitted step. No flags, clocks or inputs are repaired.
    """
    _check_endpoint(owner, endpoint)
    _check_abi(owner, endpoint)
    s = endpoint.dynamics
    bad = _failed(_input_checks(owner, s, endpoint.reference, endpoint.rate))
    if bad:
        raise LiveEndpointError("input", "invalid integration, grip or motor state", lanes=bad)
    fresh, epoch, unchanged, ok = _solve(owner, s)
    changed = _failed(unchanged)
    # A forward solve may update solver/history buffers, but a change to pose,
    # time, flags, etc. makes the returned solve untrustworthy even if undone.
    unexpected = {k: v for k, v in changed.items() if k not in ("qacc_warmstart", "history")}
    if unexpected:
        raise LiveEndpointError("forward", "forward changed physical inputs", lanes=unexpected)
    bad = _failed(ok)
    if bad:
        raise LiveEndpointError("solve", "invalid fresh Warp solve", lanes=bad)
    return LiveRefresh(replace(endpoint, dynamics=fresh), epoch, tuple(k for k in INTEGRATION_FIELDS if k in changed))


class _Episode(Protocol):
    dynamics: State
    reference: jax.Array
    rate: jax.Array
    done: jax.Array
    operational_abort: jax.Array

    def _replace(self, **kwargs) -> Self: ...


EpisodeT = TypeVar("EpisodeT", bound=_Episode)


class _Carrier(Protocol[EpisodeT]):
    owner: WarpContactEnv
    action_size: int

    def step(self, state: EpisodeT, action: jax.Array) -> EpisodeT: ...


class LiveSkill(Generic[EpisodeT]):
    """One bound episode. Only explicit actions advance it; no reset API."""

    def __init__(self, carrier: _Carrier[EpisodeT], episode: EpisodeT, entry: LiveRefresh, request=None):
        self._carrier = carrier
        self._episode = episode
        self._entry = entry
        self.request = request

    @property
    def episode(self) -> EpisodeT:
        return self._episode

    @property
    def entry(self) -> LiveRefresh:
        return self._entry

    @property
    def endpoint(self) -> LiveEndpoint:
        ep = self._episode
        return replace(self.entry.endpoint, dynamics=ep.dynamics, reference=ep.reference, rate=ep.rate)

    def step(self, action: jax.Array) -> EpisodeT:
        owner = self.entry.endpoint.owner
        if self._carrier.owner is not owner:
            raise LiveEndpointError("owner", "bound carrier changed physics owner")
        if np.shape(action) != (owner.nworld, self._carrier.action_size):
            raise ValueError(f"Expected actions of shape ({owner.nworld}, {self._carrier.action_size})")
        if not bool(self._episode.done.all()):
            self._episode = self._carrier.step(self._episode, action)
        return self._episode

    def outcome(self):
        ep = self.episode
        if not bool(ep.done.all()):
            raise LiveEndpointError("outcome", "skill is still active")
        # The raw terminal state is retained even on a fault; a subsequent skill
        # has to refresh and admit it independently before issuing commands.
        return LiveOutcome(self.request,self.endpoint,ep.success,ep.failure,ep.operational_abort,
                           ep.episode_metrics,tuple(self._carrier.metric_names))


def bind_live_skill(carrier: _Carrier[EpisodeT], endpoint: LiveEndpoint, *, episode: EpisodeT | None = None,
                    admit: Callable[[LiveRefresh], EpisodeT] | None = None, request: SkillRequest | None = None) -> LiveSkill[EpisodeT]:
    """Bind an existing same-carrier episode, or use the carrier's admission.

    An existing episode retains its observation, phase, metrics and clocks.
    For a new task, the trusted admission callback must check its task guards
    on the refreshed endpoint (e.g. Landing's already-dwelled hover guard) and
    carry its dynamics and motor history directly into the resulting episode.
    """
    if (episode is None) == (admit is None):
        raise ValueError("Supply exactly one existing episode or admission callback")
    owner = carrier.owner
    _check_endpoint(owner, endpoint)
    if episode is not None and (episode.dynamics is not endpoint.dynamics or
                                episode.reference is not endpoint.reference or episode.rate is not endpoint.rate):
        raise LiveEndpointError("bind", "existing episode must be the source of this endpoint")
    refreshed = refresh_live_endpoint(owner, endpoint)
    s = refreshed.endpoint
    ep = admit(refreshed) if admit is not None else episode._replace(dynamics=s.dynamics)
    if carrier.owner is not owner or ep.dynamics is not s.dynamics:
        raise LiveEndpointError("bind", "admission replaced the owner or dynamics")
    copied = {}
    for name in ("reference", "rate"):
        before, after = getattr(s, name), getattr(ep, name)
        if after is not before:
            _field(after, name, before.shape, before.dtype)
            copied[name] = before
    if copied:
        bad = _failed({k: _same_bits(v, getattr(ep, k)) for k, v in copied.items()})
        if bad:
            raise LiveEndpointError("bind", "admission changed motor history", lanes=bad)
        ep = ep._replace(**copied)
    _field(ep.operational_abort, "operational_abort", (owner.nworld,), np.bool_)
    _field(ep.done, "done", (owner.nworld,), np.bool_)
    bad = _failed({"operational_abort": ~ep.operational_abort})
    if bad:
        raise LiveEndpointError("bind", "episode has aborted lanes", lanes=bad)
    return LiveSkill(carrier,ep,refreshed,request)
