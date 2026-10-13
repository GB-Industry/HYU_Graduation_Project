"""Opt-in diagnostic policy; never cache a solve, force or action outcome."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import mujoco
import numpy as np

from .contact_geometry import canonical_geometry as _canonical_geometry
from .schema import Limb


_current = ContextVar("boulder_execution", default=None)
_measurement = ContextVar("boulder_measurement", default=None)


class ExecutionContext:
    """Resources belong to one model and one synchronous execution boundary."""

    def __init__(self, mode="audited", model=None):
        if mode not in ("audited", "training"):
            raise ValueError("execution_mode must be 'audited' or 'training'")
        self.mode, self.model = mode, model
        self._scratch = []
        self._busy = set()
        self._geometry = {}

    def scratch(self, model):
        # Only value-returning measurement scopes may borrow. General fresh_data
        # callers can retain native objects or capsule-backed views indefinitely.
        leases = _measurement.get()
        if self.mode != "training" or model is not self.model or leases is None:
            return mujoco.MjData(model)
        for index, scratch in enumerate(self._scratch):
            if index not in self._busy:
                break
        else:
            scratch = mujoco.MjData(model)
            if len(self._scratch) >= 8:
                return scratch
            index = len(self._scratch)
            self._scratch.append(scratch)
        self._busy.add(index)
        leases.append((self, index))
        return scratch


@contextmanager
def execution_scope(mode=None, model=None):
    current = _current.get()
    if current is not None and current.model is model and (mode is None or mode == current.mode):
        yield current
        return
    context = ExecutionContext("audited" if mode is None else mode, model)
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


def execution_boundary(function):
    """An explicit mode overrides an enclosing scope; legacy calls stay audited."""
    @wraps(function)
    def run(*args, **kwargs):
        owner = args[0] if args else kwargs["model"]
        model = getattr(owner, "model", owner)
        mode = kwargs.get("execution_mode", getattr(owner, "execution_mode", None))
        with execution_scope(mode, model):
            if training() and kwargs.get("observer") is not None:
                raise ValueError("Training execution does not support observers; use audited mode")
            return function(*args, **kwargs)
    return run


def scratch_measurement(function):
    """Private lease for functions whose results contain no native arrays/data.

    Nested scopes borrow different buffers until their own scope returns.
    This is deliberately NOT a decorator for fresh_data or arbitrary callbacks.
    """
    @wraps(function)
    def measure(*args, **kwargs):
        if not training():
            return function(*args, **kwargs)
        leases = []
        token = _measurement.set(leases)
        try:
            return function(*args, **kwargs)
        finally:
            for context, index in leases:
                context._busy.remove(index)
            _measurement.reset(token)
    return measure


def training():
    context = _current.get()
    return context is not None and context.mode == "training"


def scratch_data(model):
    context = _current.get()
    return mujoco.MjData(model) if context is None else context.scratch(model)


def canonical_geometry(region):
    context = _current.get()
    if context is None or context.mode != "training":
        return _canonical_geometry(region)
    # ContactRegion and every canonical Frame field are immutable value objects.
    # No compiled model arrays, identities, native measurements or forces enter.
    geometry = context._geometry.get(region)
    if geometry is None:
        geometry = _canonical_geometry(region)
        if len(context._geometry) < 256:
            context._geometry[region] = geometry
    return geometry


class NativeStats:
    """Streaming summaries of already-required endpoint measurements."""

    def __init__(self, model):
        self.hinges = model.jnt_dofadr[model.actuator_trnid[:, 0]].copy()
        self.count = self.three_count = self.saturated = self.utilization_count = 0
        self.utilization_max = self.utilization_sum = 0.
        self.three_max = np.zeros(3)
        self.hands = {l.value: 0. for l in Limb if l.is_hand}
        self.feet = {l.value: {"support": 0, "slip": 0, "normal_min": None,
                             "normal_sum": 0., "tangential_max": None, "slip_max": 0.}
                     for l in Limb if l.is_foot}

    def sample(self, data, command, snapshot, phase, decisions=None):
        self.count += 1
        if phase in ("THREE_POINT", "REACH", "CAPTURE", "LANDING"):
            self.three_count += 1
            hinges = data.qvel[self.hinges]
            self.three_max = np.maximum(self.three_max, (
                np.linalg.norm(data.qvel[:3]), np.linalg.norm(data.qvel[3:6]),
                np.max(np.abs(hinges), initial=0.)))
        if command is not None:
            self.utilization_max = max(self.utilization_max, max(command.utilization))
            self.utilization_sum += sum(command.utilization)
            self.utilization_count += len(command.utilization)
            self.saturated += int(any(command.saturated))
        for limb, hand in snapshot.hands.items():
            decision = (decisions or {}).get(limb)
            self.hands[limb.value] = max(self.hands[limb.value], hand.load,
                                       decision.required_load if decision is not None else 0.)
        for limb, foot in snapshot.feet.items():
            values = self.feet[limb.value]
            values["support"] += int(foot.supporting)
            values["slip"] += int(foot.slipping)
            values["normal_sum"] += foot.normal_force
            values["normal_min"] = (foot.normal_force if values["normal_min"] is None else
                                    min(values["normal_min"], foot.normal_force))
            values["tangential_max"] = (foot.tangential_force if values["tangential_max"] is None else
                                        max(values["tangential_max"], foot.tangential_force))
            values["slip_max"] = max(values["slip_max"], foot.tangential_speed)

    def transfer_fields(self, dt):
        return {"three_point": {"duration_s": self.three_count * dt,
                                "root_linear_max_m_s": float(self.three_max[0]),
                                "root_angular_max_rad_s": float(self.three_max[1]),
                                "joint_max_rad_s": float(self.three_max[2])},
                "actuator_utilization_max": self.utilization_max,
                "foot_slip_max_m_s": {l: f["slip_max"] for l, f in self.feet.items()},
                "max_tracking_error_m": None,
                "diagnostics": {"mode": "training", "per_tick_rows": False,
                                "tracking_error_collected": False}}
