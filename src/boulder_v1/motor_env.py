"""Experimental 20 ms motor owner, NOT a qualified climbing controller.

An injected, live budget is mandatory. It implements ``charge(name, amount=1)``
and exposes ``native_guard_installed is True`` only while the supervisor's GLOBAL
``mujoco.mj_step`` wrapper is installed. That wrapper charges native_intervals
BEFORE every step, including source settling, and must never raise AFTER a
completed interval: fatigue bookkeeping must finish first. This environment
charges episodes and policy_decisions, NEVER native_intervals. There is no local
unmetered fallback, step alias, resource-stop transition, retry or autoreset.

Construction builds geometry/scratch only. reset performs explicit source
admission and the baseline 2 s preloaded hold, with fatigue enabled. HOLD then
requires a NEW 0.5 s native readiness window and reports hold_success, not a
climb. Route mode requires LF/RH/RF/LH, 0.1 s persistent foot acquisition, 2 s
uninterrupted foot loading and 0.5 s actual readiness at EACH transfer. Motor
history is retained rather than requiring the legacy stopped-reference seam.
Opt-in move interrupts end a held action at the actual handoff endpoint; decisions
then last at most 20 ms, with event-interrupted partial decisions declared in info.
This is not physical qualification of continuous handoff. Episode deadlines are
intrinsic task failures, not TimeLimit truncations. Route potential uses all four fixed goals
and pelvis rise, so advancing a skill cannot introduce a potential jump.

Only direct motor impedance and designated-hand events run inside step. Fresh
endpoint solves are never adopted into live state. External recorders can wrap
the global step entry; optional interval rows contain copied value evidence only.
"""
from dataclasses import asdict
import math

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import mujoco
import numpy as np

from .contact_geometry import ContactMode
from .execution import ExecutionContext, canonical_geometry, execution_scope
from .geometry_preflight import contact_pairs, inspect_pose_geometry
from .grasp import AttachmentStateError
from .locomotion import _supported_hold_geometry
from .motor_skill import (ACTION_SIZE, OBSERVATION_SHAPES, MotorSkillSpec,
                          capability_vector, motor_knot, observation, reward_terms)
from .motion_support import estimate_support_torques
from .natural_climbing import make_natural_fixture, visible_wall_clearance
from .runtime import compute_pose_control
from .schema import Affordance, ClimberProfile, Limb, SourceType
from .static_control import StaticStartupSpec, execute_static_hold
from .static_state import (FEET, HANDS, ReadinessTracker, _finite_state,
                           _integration_state, _unexpected_loaded_contacts,
                           initialize_static_reference)
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, fresh_data
from .support_allocation import support_allocation_scope


ROUTE = ((Limb.LEFT_FOOT, "foot_target"), (Limb.RIGHT_HAND, "reach_target"),
         (Limb.RIGHT_FOOT, "right_foot_target"), (Limb.LEFT_HAND, "left_reach_target"))
PHASES = ("HOLD", "SOURCE", "SOURCE_PEEL", "FREE", "LOAD", "READY")


class MotorInitializationError(ValueError):
    """A charged source attempt failed; summary retains the failed admission."""

    def __init__(self, summary):
        self.summary = summary
        super().__init__(summary["reason"])


class _PhysicalFailure(ValueError):
    pass


class MotorEnv(gym.Env):
    """Direct, budget-gated motor Gymnasium environment; default task is HOLD.

    ``budget`` has no default and remains supervisor-owned. Merely passing a
    budget does not install its global native meter. Flag/charge exceptions are
    operational aborts: they propagate, leave the owner stopped and cannot be
    used as RL transitions. ``spec`` must retain the 20 ms maximum policy period.
    ``interrupt_on_move=True`` returns after a native move-index change, before
    the held old action can request the next segment's feedforward or grip.

    The observation ABI requires a one-hot goal even for HOLD. Its LEFT_HAND
    slot is an explicit placeholder in that mode; info['goal'] is None and all
    four source supports remain required. Grip intent is ignored in HOLD and
    during foot skills. It cannot detach a stance hand or create a foot weld.

    ``route=None`` retains the exact legacy ROUTE, including first_foot's other
    observation goals. An explicit route has four distinct limbs in route mode,
    or one foot in first_foot mode; unmoved limbs keep their source goals.
    ``single`` requires one explicit limb/target pair, with the same native
    transfer contract but no whole-route pelvis-rise criterion.
    ``fixture_factory`` is construction-only and uses make_natural_fixture's ABI.
    Neither override admits a source or authorizes integration.
    """

    metadata = {"render_modes": []}

    def __init__(self, *, budget, profile=None, spec=None, mode="hold",
                  execution_mode="training", record_intervals=False, feedforward_provider=None,
                  interrupt_on_move=False, route=None, fixture_factory=None,direct_motor_rates=False):
        super().__init__()
        if budget is None or not callable(getattr(budget, "charge", None)):
            raise TypeError("A live budget with charge(counter, amount=1) is required")
        if profile is not None and not isinstance(profile, ClimberProfile):
            raise TypeError("profile must be a ClimberProfile")
        spec = MotorSkillSpec() if spec is None else spec
        if not isinstance(spec, MotorSkillSpec) or spec.policy_period_s != .02:
            raise ValueError("MotorEnv requires MotorSkillSpec with a 50 Hz policy clock")
        if mode not in ("hold", "route", "first_foot", "single"):
            raise ValueError("mode must be hold, route, first_foot or single")
        if mode == "single" and route is None:
            raise ValueError("single requires one explicit limb/target route")
        if feedforward_provider is not None and not callable(feedforward_provider):
            raise ValueError("Motor feedforward provider must be callable")
        if type(record_intervals) is not bool:
            raise TypeError("record_intervals must be boolean")
        if type(interrupt_on_move) is not bool:
            raise TypeError("interrupt_on_move must be boolean")
        if type(direct_motor_rates) is not bool:raise TypeError("Explicit motor owner version required")
        self.direct_motor_rates=direct_motor_rates
        if fixture_factory is not None and not callable(fixture_factory):
            raise TypeError("fixture_factory must be callable")
        if route is not None:
            if (mode == "hold" or not isinstance(route, (tuple, list))
                    or len(route) != (1 if mode in ("first_foot", "single") else 4)
                    or any(not isinstance(move, (tuple, list)) or len(move) != 2
                        or not isinstance(move[0], Limb) or not isinstance(move[1], str)
                        or not move[1].strip() for move in route)):
                raise ValueError("Explicit route requires limb/target pairs for the moving task")
            route = tuple(tuple(move) for move in route)
            if len({l for l, _ in route}) != len(route) or mode == "first_foot" and not route[0][0].is_foot:
                raise ValueError("Explicit route requires distinct limbs, or one first_foot limb")
        ExecutionContext(execution_mode)
        self.budget, self.spec, self.mode = budget, spec, mode
        self.execution_mode, self.record_intervals = execution_mode, record_intervals
        self.feedforward_provider = feedforward_provider
        self.interrupt_on_move = interrupt_on_move
        self._task_moves = 1 if mode in ("first_foot", "single") else 4
        self.route = ROUTE if route is None else route
        factory = make_natural_fixture if fixture_factory is None else fixture_factory
        self.model, self.data, self.scene, self.profile, self._seed, self.fixture_inputs = factory(
            profile, spec.timestep_s, fixture="high_reach")
        if route is not None:
            contacts = dict(self.scene.start_configuration)
            if set(contacts) != set(Limb) or len(set(contacts.values())) != 4:
                raise ValueError("Explicit route requires four distinct physical source contacts")
            for limb, hold in (*contacts.items(), *route):
                try:
                    region = self.scene.region(hold)
                except KeyError:
                    raise ValueError("Unknown physical route/source hold: " + hold) from None
                affordance = Affordance.GRASP if limb.is_hand else Affordance.STEP
                if region.source_type != SourceType.HOLD or affordance not in region.affordances:
                    raise ValueError("Physical route/source requires " + affordance.value + ": " + hold)
                contact_pairs(self.model, {limb: hold})
                self.model.site(("site_" if limb.is_hand else "site_step_") + hold)
            for limb, target in route:
                if target == contacts[limb]:
                    raise ValueError("Route target must differ from the moving limb's source")
                if target in contacts.values():
                    raise ValueError("Route target is occupied by another limb")
                contacts[limb] = target
        self.limbs = tuple(Limb)
        self._joints = self.model.actuator_trnid[:, 0].copy()
        self._qi = self.model.jnt_qposadr[self._joints].copy()
        self._vi = self.model.jnt_dofadr[self._joints].copy()
        self._names = tuple(self.model.joint(int(j)).name for j in self._joints)
        if self.model.nu != 25 or set(self._vi) != set(range(6, self.model.nv)):
            raise ValueError("Require exactly 25 hinge motors and an unactuated six-DoF root")
        self._limits = self.model.actuator_gear[:, 0] * np.minimum(
            -self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self._binding = (self.model, self.data, self.scene, self.profile)
        self._model_buffer = np.empty(mujoco.mj_sizeModel(self.model), dtype=np.uint8)
        self._model_identity = self._model_bytes()
        self.action_space = spaces.Box(-1., 1., shape=(ACTION_SIZE,), dtype=np.float32)
        self.observation_space = spaces.Dict({name: spaces.Box(
            -np.inf, np.inf, shape=shape, dtype=np.float32) for name, shape in OBSERVATION_SHAPES.items()})
        self.manager = self.reference = None
        self.q_ref = self.qd_ref = None
        self.initial_static = self.last_initialization = None
        self._last_observation = None
        self._done = True

    def _model_bytes(self):
        mujoco.mj_saveModel(self.model, buffer=self._model_buffer)
        return self._model_buffer.tobytes()

    def _native_guard(self):
        if getattr(self.budget, "native_guard_installed", False) is not True:
            raise RuntimeError("Supervisor's global native step budget guard must be installed")

    @property
    def goal(self):
        return None if self.mode == "hold" else self.route[min(getattr(self, "_move_index", 0), self._task_moves - 1)]

    @property
    def contact_intent(self):
        """Copied current intent, never an alias of the admitted source reference."""
        if hasattr(self, "_contacts"):
            return dict(self._contacts)
        return dict(self.reference.contact_intent if self.reference is not None else self.scene.start_configuration)

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("No implicit curriculum/reset-state options are supported")
        self._done = True
        self._native_guard()
        self.budget.charge("episodes")
        super().reset(seed=seed)
        self.last_initialization = dict(success=False, status="INITIALIZATION_FAILURE", reason="Source attempt started")
        self.initial_static = None
        self._last_observation = None
        try:
            with execution_scope(self.execution_mode, self.model), support_allocation_scope("constrained"):
                if self._model_bytes() != self._model_identity:
                    raise _PhysicalFailure("Compiled model changed before source admission")
                geometry = inspect_pose_geometry(self.model, self._seed, contact_pairs(self.model, self.scene.start_configuration))
                self.last_initialization["geometry"] = geometry.to_dict()
                if not geometry.feasible:
                    raise _PhysicalFailure("Source geometry rejected: " + geometry.reason)
                self.reference, self.manager = initialize_static_reference(
                    self.model, self.data, self.scene, self.profile, self._seed, self.scene.start_configuration)
                self._contacts = dict(self.reference.contact_intent)
                self.manager.enable_fatigue()
                self._native_guard()
                self.initial_static = execute_static_hold(
                    self.model, self.data, self.scene, self.profile, self.reference, self.manager,
                    duration=2., settle=1., score_window=.5, startup=StaticStartupSpec(),
                    keep_samples=False, execution_mode=self.execution_mode)
                self.last_initialization["source"] = self.initial_static
                if not self.initial_static["success"]:
                    raise _PhysicalFailure("Preloaded source hold failed: " + self.initial_static["reason"])
                # Preserve the source CONTROL reference, not the settled measured pose.
                self.q_ref = tuple(self.reference.qpos)
                self.qd_ref = tuple(np.zeros(self.model.nv))
                self._contacts = dict(self.reference.contact_intent)
                self._sources = dict(self.reference.contact_intent)
                self._targets = dict(self._sources)
                if self.mode != "hold":
                    self._targets.update(self.route)
                self._move_index = self._ticks = self._decisions = 0
                self._phase_time = float(self.data.time)
                self.phase = "HOLD" if self.mode == "hold" else "SOURCE"
                self._released = self._separated = self._acquired = False
                self._separated_limbs = set()
                self._separation_times = {l: None for l in Limb}
                self._support_times = {l: None for l in Limb}
                self._release_time = None
                self._touchdown_time = None
                self._previous_action = np.zeros(ACTION_SIZE)
                self._filtered_acceleration = np.zeros(25)
                self._previous_acceleration = None
                self._feedforward = {}
                self._ff_signature = None
                self._ff_contact_epoch = None
                self._ff_hand_loads = {}
                self._tracker = ReadinessTracker(self.model, self.data, self.manager)
                self.events = []
                self._warnings = tuple(int(w.number) for w in self.data.warning)
                self._fatigue_start = self.manager._fatigue_step_count
                endpoint = fresh_data(self.model, self.data)
                self._initial_pelvis = endpoint.body("pelvis").xpos.copy()
                self._guard_physics(endpoint)
                self._audit_contacts(self.data, endpoint, self._allowed_pairs())
                obs = self._observe(endpoint)
                self._distance = self._task_distance(endpoint)
                self._boundary = _integration_state(self.model, self.data).tobytes()
        except (ValueError, FloatingPointError, AttachmentStateError, mujoco.FatalError) as error:
            self.last_initialization.update(reason=str(error))
            # Budget exceptions, including ValueError subclasses, must not become
            # training transitions. reset always raises, never retries admission.
            raise MotorInitializationError(self.last_initialization) from error
        except Exception as error:
            self.last_initialization.update(status="OPERATIONAL_ABORT", reason=str(error))
            raise
        self.last_initialization.update(success=True, status="SUCCESS", reason="Explicit preloaded source admitted")
        self._last_observation = {k: v.copy() for k, v in obs.items()}
        self._done = False
        return obs, self._info(observation_valid=True)

    def _enter(self, phase):
        if self.phase != phase:
            self.phase, self._phase_time = phase, float(self.data.time)

    def _required_contacts(self):
        required = dict(self._contacts)
        if self.goal is not None and self._move_index < self._task_moves:
            moving, target = self.goal
            if moving.is_foot or self._released and not self.manager.is_attached(moving):
                required.pop(moving, None)
            elif self._released:
                required[moving] = target
        return required

    def _allowed_pairs(self):
        allowed = {frozenset((l.value.lower() + "_geom", "geom_" + h))
                   for l, h in self._required_contacts().items()}
        if self.goal is not None:
            moving, target = self.goal
            allowed.add(frozenset((moving.value.lower() + "_geom", "geom_" + target)))
            if not self._separated and (moving.is_foot or not self._released or
                    float(self.data.time) - self._release_time < .5 - 1e-12):
                allowed.add(frozenset((moving.value.lower() + "_geom", "geom_" + self._sources[moving])))
        return allowed

    def _guard_physics(self, endpoint=None):
        model, data = self.model, self.data
        if any(a is not b for a, b in zip((model, data, self.scene, self.profile), self._binding)):
            raise _PhysicalFailure("Native owner binding changed")
        if self._model_bytes() != self._model_identity:
            raise _PhysicalFailure("Compiled model identity changed")
        self.manager.require_session(model, data, self.scene)
        if self.manager.mode != ContactMode.PHYSICAL or not self.manager.fatigue_enabled:
            raise _PhysicalFailure("Require physical contacts and uninterrupted fatigue accounting")
        if (self.manager.profile != self.profile or self.manager._fatigue_step_count != self._fatigue_start + self._ticks
                or self.manager._fatigue_last_time != float(data.time)):
            raise _PhysicalFailure("Fatigue/profile history changed outside the native owner")
        if (not _finite_state(model, data) or np.any(data.qfrc_applied) or np.any(data.xfrc_applied)
                or np.any(data.qfrc_actuator[:6])):
            raise _PhysicalFailure("Nonfinite state or undeclared root/external force channel")
        if tuple(int(w.number) for w in data.warning) != self._warnings or any(self._warnings):
            raise _PhysicalFailure("Native numerical warning/recovery")
        if (np.linalg.norm(data.qvel[:3]) > .1 or np.linalg.norm(data.qvel[3:6]) > .5
                or np.max(np.abs(data.qvel[self._vi])) > 1.):
            raise _PhysicalFailure("Actual speed exceeds root 0.1/0.5 or motor 1 rad/s limits")
        actual = data.qpos[self._qi]
        ranges = model.jnt_range[self._joints]
        if np.any(actual < ranges[:, 0] - 1e-8) or np.any(actual > ranges[:, 1] + 1e-8):
            raise _PhysicalFailure("Actual motor ROM exceeded (1e-8 rad tolerance)")
        if not math.isclose(math.hypot(*data.qpos[3:7]), 1., rel_tol=0., abs_tol=1e-8):
            raise _PhysicalFailure("Invalid actual root quaternion")
        if np.any(np.abs(data.ctrl * model.actuator_gear[:, 0]) > self._limits + 1e-8):
            raise _PhysicalFailure("Motor capability exceeded")
        if np.any(np.abs(data.qfrc_actuator[self._vi]) > self._limits + 1e-8):
            raise _PhysicalFailure("Applied motor torque exceeded compiled capability")
        active = self.manager.active_attachments()
        if set(np.flatnonzero(data.eq_active)) != {a.eq_id for a in active.values()}:
            raise _PhysicalFailure("Undeclared active equality (feet cannot be welded)")
        if endpoint is not None and visible_wall_clearance(model, endpoint, self.scene) < 0.:
            raise _PhysicalFailure("Visible rig crossed the wall")

    def _pair_count(self, data, limb, hold):
        pair = {self.model.geom(limb.value.lower() + "_geom").id, self.model.geom("geom_" + hold).id}
        return sum({int(c.geom1), int(c.geom2)} == pair for c in data.contact)

    def _gap(self, endpoint, limb, hold):
        gap = float(mujoco.mj_geomDistance(self.model, endpoint,
            self.model.geom(limb.value.lower() + "_geom").id,
            self.model.geom("geom_" + hold).id, math.inf, None))
        if not math.isfinite(gap):
            raise _PhysicalFailure("Unavailable signed source separation")
        return gap

    def _valid_foot(self, foot, hold):
        return bool(foot.measurement_valid and foot.supporting and not foot.slipping
            and foot.normal_force > MIN_FOOT_LOAD and foot.tangential_speed <= MAX_SLIP_SPEED
            and foot.support_regions == (hold,) and _supported_hold_geometry(foot, hold)
            and not any(c.normal_force > FORCE_TOLERANCE and not c.admissible for c in foot.contacts))

    def _audit_contacts(self, applied, endpoint, allowed):
        required = self._required_contacts()
        for epoch, sample in (("applied", applied), ("endpoint", endpoint)):
            unexpected = _unexpected_loaded_contacts(self.model, sample, allowed)
            if unexpected:
                raise _PhysicalFailure("Unexpected loaded contact in " + epoch + " native solve: " + repr(unexpected))
            feet = self.manager.foot_sensor.measure(self.model, sample, self.scene, fresh=False)
            for limb, foot in feet.items():
                if not foot.measurement_valid or foot.slipping or any(
                        c.normal_force > FORCE_TOLERANCE and not c.admissible for c in foot.contacts):
                    raise _PhysicalFailure(limb.value + ": invalid native foot/friction/slip in " + epoch)
                if limb in required and not self._valid_foot(foot, required[limb]):
                    raise _PhysicalFailure(limb.value + ": required native foot support lost in " + epoch)
            for limb, hold in required.items():
                if not limb.is_hand:
                    continue
                att = self.manager.active_attachment(limb)
                if att is None or att.id != hold:
                    raise _PhysicalFailure(limb.value + ": required hand identity lost")
                if math.hypot(*self.manager._reaction(limb, sample)) > self.manager.grip_capacity(limb, att):
                    raise _PhysicalFailure(limb.value + ": " + epoch + " hand capacity exceeded")
            for limb in self._separated_limbs:
                if self._pair_count(sample, limb, self._sources[limb]):
                    raise _PhysicalFailure("Moving limb recontacted source after measured separation")
        for limb in self._separated_limbs:
            if self._gap(endpoint, limb, self._sources[limb]) <= 0.:
                raise _PhysicalFailure("Moving limb lost its positive source geometry gap")

    def _set_feedforward(self, endpoint):
        if self.feedforward_provider is not None:
            before = _integration_state(self.model, self.data).tobytes()
            history = self.q_ref, self.qd_ref
            values = self.feedforward_provider(self, endpoint)
            if before != _integration_state(self.model, self.data).tobytes() or history != (self.q_ref, self.qd_ref):
                raise _PhysicalFailure("Motor prior changed native state/reference history")
            if set(values) != set(self._names) or not np.isfinite(list(values.values())).all():
                raise _PhysicalFailure("Motor prior must supply complete finite hinge torques")
            if np.any(np.abs([values[n] for n in self._names]) > self._limits + 1e-8):
                raise _PhysicalFailure("Motor prior exceeds compiled capabilities")
            self._feedforward = dict(values)
            self._ff_signature = tuple(self._required_contacts().items())
            self._ff_hand_loads = {}
            self._ff_contact_epoch = self._contact_epoch(endpoint)
            return
        contacts = self._required_contacts()
        feet = self.manager.foot_sensor.measure(self.model, endpoint, self.scene, fresh=False)
        points = {}
        for limb, hold in contacts.items():
            if limb.is_foot:
                own = [c.point for c in feet[limb].contacts if c.admissible and c.region_id == hold]
                if not own or not self._valid_foot(feet[limb], hold):
                    raise _PhysicalFailure("Feedforward requires actual supporting sole points")
                points[limb] = np.mean(own, axis=0)
        allocation = estimate_support_torques(self.model, self.scene, self.profile, endpoint.qpos, contacts,
            foot_points=points, **self.manager._capacity_kwargs(contacts), allocation_mode="constrained")
        self._feedforward = allocation["torques_Nm"]
        self._ff_signature = tuple(contacts.items())
        self._ff_contact_epoch = self._contact_epoch(endpoint)
        ordered = tuple(l for l in FEET if l in contacts) + tuple(l for l in HANDS if l in contacts)
        self._ff_hand_loads = {l: (contacts[l], float(np.linalg.norm(force)))
            for l, force in zip(ordered, allocation["forces_world_N"]) if l.is_hand}

    def _contact_epoch(self, endpoint):
        return (tuple(np.flatnonzero(endpoint.eq_active)),
                frozenset(frozenset((int(c.geom1), int(c.geom2))) for c in endpoint.contact))

    def _grip_intent(self, request):
        if self.goal is None or not self.goal[0].is_hand:
            return
        moving, target = self.goal
        if request == "release" and not self._released:
            if not self.manager.detach(moving):
                raise _PhysicalFailure("Designated source hand could not detach")
            self._released, self._release_time = True, float(self.data.time)
            self._enter("SOURCE_PEEL")
            self.events.append(dict(event="RELEASED", limb=moving.value, time_s=float(self.data.time)))
        elif request == "capture" and self._separated and not self.manager.is_attached(moving):
            if self.manager.attach(moving, self.scene.region(target)):
                self._acquired = True
                self._contacts[moving] = target
                self._enter("LOAD")
                self._tracker = ReadinessTracker(self.model, self.data, self.manager)
                self.events.append(dict(event="CAPTURED", limb=moving.value, target=target, time_s=float(self.data.time)))

    def _sample_events(self, before, endpoint):
        now = float(self.data.time)
        feet = self.manager.foot_sensor.measure(self.model, endpoint, self.scene, fresh=False)
        applied_feet = self.manager.foot_sensor.measure(self.model, self.data, self.scene, fresh=False)
        for limb in Limb:
            source, target = self._sources[limb], self._targets[limb]
            att = self.manager.active_attachment(limb) if limb.is_hand else None
            separated = (self._pair_count(self.data, limb, source) == 0
                and self._pair_count(endpoint, limb, source) == 0 and self._gap(endpoint, limb, source) > .0002
                and (att is None or att.id != source))
            self._separation_times[limb] = (now if self._separation_times[limb] is None else
                self._separation_times[limb]) if separated else None
            valid_target = (att is not None and att.id == target) if limb.is_hand else (
                (target == source or separated) and self._valid_foot(feet[limb], target)
                and self._valid_foot(applied_feet[limb], target))
            self._support_times[limb] = (now if self._support_times[limb] is None else
                self._support_times[limb]) if valid_target else None
        if self.goal is None:
            return bool(self._tracker.sample_after_step(before).ready)
        if self._move_index == self._task_moves:
            return bool(self._tracker.sample_after_step(before).ready
                and (self.mode in ("first_foot", "single") or endpoint.body("pelvis").xpos[2] - self._initial_pelvis[2] >= .08))
        moving, target = self.goal
        if not self._separated and self._separation_times[moving] is not None:
            if moving.is_hand and not self._released:
                raise _PhysicalFailure("Attached hand separated without its designated release")
            self._separated = True
            self._separated_limbs.add(moving)
            self._enter("FREE")
            self.events.append(dict(event="SOURCE_SEPARATED", limb=moving.value, time_s=now,
                applied_contact_count=0, endpoint_gap_m=self._gap(endpoint, moving, self._sources[moving])))
        if moving.is_hand and self._released and not self._separated and now - self._release_time >= .5 - 1e-12:
            raise _PhysicalFailure("SOURCE_PEEL exceeded its declared 0.5 s separation deadline")
        since = self._support_times[moving]
        if moving.is_foot:
            if self._separated and self._touchdown_time is None and any(
                    c.region_id == target and c.admissible for c in feet[moving].contacts):
                self._touchdown_time = now
                self.events.append(dict(event="TOUCHDOWN", limb=moving.value, target=target, time_s=now,
                    native_step=self._ticks, endpoint_normal_force_N=feet[moving].normal_force))
            if self._separated and since == now:
                self.events.append(dict(event="NATIVE_SUPPORT", limb=moving.value, target=target, time_s=now,
                    native_step=self._ticks, endpoint_normal_force_N=feet[moving].normal_force,
                    applied_normal_force_N=applied_feet[moving].normal_force))
            acquired = self._separated and since is not None and now - since >= .1 - 1e-12
            if acquired and not self._acquired:
                self.events.append(dict(event="ACQUIRED", limb=moving.value, target=target, time_s=now))
            self._acquired = acquired
            if since is not None and self._separated:
                self._enter("LOAD")
            elif self._separated:
                self._enter("FREE")
        loaded = self._acquired and (moving.is_hand or since is not None and now - since >= 2. - 1e-12)
        evidence = self._tracker.sample_after_step(before)
        if not loaded or not evidence.ready:
            return False
        self._contacts[moving] = target
        if moving.is_foot:
            self.events.append(dict(event="LOAD_COMPLETE", limb=moving.value, target=target, time_s=now,
                native_step=self._ticks, duration_s=now - since, first_support_time_s=since))
        self.events.append(dict(event="MOVE_READY", move_index=self._move_index, limb=moving.value, target=target, time_s=now))
        self._move_index += 1
        if self._move_index == self._task_moves:
            self._enter("READY")
            return bool(self.mode in ("first_foot", "single") or endpoint.body("pelvis").xpos[2] - self._initial_pelvis[2] >= .08)
        self._released = self._separated = self._acquired = False
        self._release_time = None
        self._touchdown_time = None
        self._enter("SOURCE")
        self._tracker = ReadinessTracker(self.model, self.data, self.manager)
        return False

    def _task_distance(self, endpoint):
        pelvis = endpoint.body("pelvis").xpos
        if self.mode == "hold":
            distance = float(np.linalg.norm(pelvis - self._initial_pelvis))
        elif self.mode in ("first_foot", "single"):
            limb, target = self.goal
            distance = float(np.linalg.norm(endpoint.site(limb.value.lower() + "_site").xpos -
                endpoint.site(("site_" if limb.is_hand else "site_step_") + target).xpos))
        else:
            distance = sum(float(np.linalg.norm(endpoint.site(l.value.lower() + "_site").xpos -
                endpoint.site(("site_" if l.is_hand else "site_step_") + h).xpos)) for l, h in self.route) / 4.
            distance += max(0., .08 - float(pelvis[2] - self._initial_pelvis[2]))
        if not math.isfinite(distance) or not 0. <= distance <= 2.:
            raise _PhysicalFailure("Measured task distance left the declared 2 m reward envelope")
        return distance

    def _observe(self, endpoint):
        if (any(a is not b for a, b in zip((self.model, self.data, self.scene, self.profile), self._binding))
                or self._model_bytes() != self._model_identity):
            raise _PhysicalFailure("Cannot report valid observations after native model/binding drift")
        root = endpoint.body("climber_root")
        rotation, origin = root.xmat.reshape(3, 3), root.xpos
        snapshot = self.manager.contact_snapshot()
        frames, effectors, states, timers, available = [], [], [], [], []
        for limb in Limb:
            hold = self._contacts[limb]
            anchor = endpoint.site(("site_" if limb.is_hand else "site_step_") + hold)
            frames.append(np.r_[rotation.T @ (anchor.xpos - origin), (rotation.T @ anchor.xmat.reshape(3, 3)).ravel()])
            effectors.append(rotation.T @ (endpoint.site(limb.value.lower() + "_site").xpos - origin))
            hand = snapshot.hands[limb] if limb.is_hand else None
            foot = snapshot.feet[limb] if limb.is_foot else None
            valid = hand.measurement_valid if limb.is_hand else foot.measurement_valid
            if not valid:
                raise _PhysicalFailure(limb.value + ": required contact measurement unavailable")
            attached = hand.active and hand.valid if limb.is_hand else foot.supporting and not foot.slipping
            source, target = self._sources[limb], self._targets[limb]
            source_contact = bool(self._pair_count(endpoint, limb, source) or
                limb.is_hand and hand.active and hand.region_id == source)
            target_contact = bool(self._pair_count(endpoint, limb, target) or
                limb.is_hand and hand.active and hand.region_id == target)
            separated = (not source_contact and self._gap(endpoint, limb, source) > .0002)
            states.append(tuple(float(flag) for flag in (source_contact, target_contact, attached, separated)))
            timers.append(tuple(0. if t is None else max(0., float(self.data.time) - t)
                for t in (self._separation_times[limb], self._support_times[limb])))
            available.append(float(valid))
        goal_limb = Limb.LEFT_HAND if self.goal is None else self.goal[0]
        target = self._targets[goal_limb]
        target_site = endpoint.site(("site_" if goal_limb.is_hand else "site_step_") + target)
        hand_states = [(snapshot.hands[l].load,
            self.manager.grip_capacity(l, self.scene.region(snapshot.hands[l].region_id or self._targets[l])),
            self.manager.stamina[l], float(snapshot.hands[l].active and snapshot.hands[l].valid)) for l in HANDS]
        foot_states = []
        for limb in FEET:
            foot = snapshot.feet[limb]
            normal = np.asarray(canonical_geometry(self.scene.region(self._contacts[limb])).foot_surface_frame.normal)
            sole = float(endpoint.geom(limb.value.lower() + "_geom").xmat.reshape(3, 3)[:, 2] @ normal)
            foot_states.append((foot.normal_force, foot.tangential_speed, foot.friction_utilization, sole))
        return observation(dict(joint_position=endpoint.qpos[self._qi], joint_velocity=endpoint.qvel[self._vi],
            root_orientation_6d=rotation[:, :2].T.ravel(), root_velocity=endpoint.qvel[:6],
            gravity_body=rotation.T @ self.model.opt.gravity, reference_position=np.asarray(self.q_ref)[self._qi],
            reference_velocity=np.asarray(self.qd_ref)[self._vi], motor_limits=self._limits,
            joint_ranges=self.model.jnt_range[self._joints], capabilities=capability_vector(self.profile),
            target_relative=rotation.T @ (target_site.xpos - origin), target_rotation=rotation.T @ target_site.xmat.reshape(3, 3),
            goal_limb=[float(l == goal_limb) for l in Limb], phase=[float(p == self.phase) for p in PHASES],
            hand_state=hand_states, foot_state=foot_states, contact_state=states,
            contact_frames_relative=frames, end_effector_relative=effectors,
            required_support=[float(l in self._required_contacts()) for l in Limb], contact_timers=timers,
            measurement_valid=available, previous_action=self._previous_action,
            clocks=(self._ticks * self.spec.timestep_s, max(0., float(self.data.time) - self._phase_time),
                    max(0., self.spec.episode_s - self._ticks * self.spec.timestep_s))))

    def _info(self, *, observation_valid, success=False, failure=None):
        info = dict(mode=self.mode, goal=self.goal, phase=self.phase, completed_moves=self._move_index,
            physical_success=bool(success), hold_success=bool(success and self.mode == "hold"),
            foot_success=bool(success and self.mode == "first_foot" and self._move_index == 1),
            climb_success=bool(success and self.mode == "route" and self._move_index == 4),
            physical_failure=failure is not None, error=failure, observation_valid=observation_valid,
            native_intervals=self._ticks, policy_decisions=self._decisions,
            fatigue_intervals=self.manager._fatigue_step_count - self._fatigue_start,
            fatigue_accounting_valid=self.manager._fatigue_step_count - self._fatigue_start == self._ticks,
            native_time_s=float(self.data.time), source_summary={
                "success": self.last_initialization["success"], "status": self.last_initialization["status"],
                "reason": self.last_initialization["reason"], "native_intervals": self.initial_static["steps"],
                "duration_s": self.initial_static["duration_s"], "fatigue_intervals": self._fatigue_start},
            handoff_protocol="motor_event_handoff_actual_readiness_0.5s_reference_history_retained", controller_qualified=False,
            interrupt_on_move=self.interrupt_on_move, policy_period_max_s=self.spec.policy_period_s,
            policy_timing="max20ms_event_interrupted_partial_decisions" if self.interrupt_on_move else "fixed20ms_except_terminal",
            terminal_reference_speed_max_rad_s=float(np.max(np.abs(np.asarray(self.qd_ref)[self._vi]))),
            readiness=asdict(self._tracker.evidence),
            native_budget_owner="external_global_mj_step_guard", bootstrap=not (success or failure is not None),
            feedforward_scope=getattr(getattr(self.feedforward_provider, "__self__", None), "scope", "external bounded motor prior")
                if self.feedforward_provider is not None else "cadenced measured-posture support estimate")
        if self.mode == "single":
            info["single_success"] = bool(success and self._move_index == 1)
        return info

    def step(self, action):
        if self._done:
            raise ResetNeeded("reset must admit a fresh source before step; terminal owners are sticky")
        # Malformed commands raise before resource charges, event intents or physics.
        value = np.asarray(action)
        if (value.shape != (ACTION_SIZE,) or value.dtype.kind not in "fi"
                or not np.isfinite(value).all() or np.any(np.abs(value) > 1.)):
            raise ValueError("action requires 26 finite real channels in [-1, 1]")
        value = value.astype(float, copy=True)
        start_ticks, previous_distance = self._ticks, self._distance
        decision_move = self._move_index
        decision_goal = self.goal
        previous_action = self._previous_action.copy()
        costs = dict(work_absolute_J=0., acceleration_sq_integral=0., slip_exposure_s=0., fatigue_risk_integral=0.)
        rows, projections = [], []
        failure = None
        success = False
        measurement_error = None
        cost_measurement_valid = True
        cost_ticks = 0
        event_start = len(self.events)
        self._done = True  # Unexpected/operational exceptions also stop this owner.
        try:
            self._native_guard()
            self.budget.charge("policy_decisions")
            self._decisions += 1
            self._previous_action = value.copy()
            with execution_scope(self.execution_mode, self.model):
                try:
                    if _integration_state(self.model, self.data).tobytes() != self._boundary:
                        raise _PhysicalFailure("Live state changed outside the native owner")
                    endpoint = fresh_data(self.model, self.data)
                    self._guard_physics(endpoint)
                except (ValueError, FloatingPointError, AttachmentStateError, mujoco.FatalError) as error:
                    raise _PhysicalFailure(str(error)) from error
                for interval in range(min(self.spec.frame_skip, self.spec.episode_ticks - self._ticks)):
                    self._native_guard()
                    try:
                        self._guard_physics()
                        if self.direct_motor_rates:
                            from .motor_skill import direct_motor_knot
                            knot=direct_motor_knot(self.model,self.q_ref,self.qd_ref,value,dt=self.spec.timestep_s)
                        else:knot = motor_knot(self.model, self.q_ref, self.qd_ref, value, dt=self.spec.timestep_s)
                        # A held foot-skill grip bit must not release the NEXT
                        # skill's hand before the policy has observed that goal.
                        if self.goal == decision_goal:
                            self._grip_intent(knot.grip_request)
                        if interval == 0 or self.feedforward_provider is not None:
                            # One allocation per decision, AFTER its initial hand
                            # event, using real sole points and remaining capacity.
                            self._set_feedforward(fresh_data(self.model, self.data))
                        signature = tuple(self._required_contacts().items())
                        if signature != self._ff_signature or any(load > self.manager.grip_capacity(l, self.scene.region(h))
                                for l, (h, load) in self._ff_hand_loads.items()):
                            self._feedforward = {}  # Never carry an allocation across a contact/capacity change.
                        q, qd = np.asarray(knot.q_ref), np.asarray(knot.qd_ref)
                        command = compute_pose_control(self.model, self.data, dict(zip(self._names, q[self._qi])),
                            target_velocity=dict(zip(self._names, qd[self._vi])), feedforward=self._feedforward)
                        decisions = self.manager.evaluate_and_update()
                        if any(not d.maintain for d in decisions.values()):
                            raise _PhysicalFailure("Pre-step native grasp guard failed")
                        endpoint = fresh_data(self.model, self.data)
                        allowed = self._allowed_pairs()
                        self._audit_contacts(endpoint, endpoint, allowed)
                    except (ValueError, FloatingPointError, AttachmentStateError, mujoco.FatalError) as error:
                        raise _PhysicalFailure(str(error)) from error
                    before, velocity = float(self.data.time), self.data.qvel[self._vi].copy()
                    position = self.data.qpos[self._qi].copy()
                    # Do not catch a budget exception as a physical failure. The
                    # global wrapper charges BEFORE entry, not after integration.
                    try:
                        mujoco.mj_step(self.model, self.data)
                    except mujoco.FatalError as error:
                        raise _PhysicalFailure("Native integration failed: " + str(error)) from error
                    finally:
                        completed = math.isclose(float(self.data.time) - before, self.spec.timestep_s,
                                                 rel_tol=0., abs_tol=1e-12)
                        if completed:
                            self.q_ref, self.qd_ref = knot.q_ref, knot.qd_ref
                            self._ticks += 1
                            try:
                                self.manager.completed_native_step(before, applied_data=self.data)
                            except (ValueError, AttachmentStateError) as error:
                                raise _PhysicalFailure("Native fatigue bookkeeping failed: " + str(error)) from error
                    try:
                        if not completed:
                            raise _PhysicalFailure("Discontinuous native integration clock")
                        dt = self.spec.timestep_s
                        if not np.isfinite(self.data.qvel).all():
                            cost_measurement_valid = False
                            raise _PhysicalFailure("Nonfinite native velocity; interval cost unavailable")
                        acceleration = (self.data.qvel[self._vi] - velocity) / dt
                        self._filtered_acceleration += (1. - math.exp(-dt / .05)) * (acceleration - self._filtered_acceleration)
                        costs["work_absolute_J"] += float(np.sum(np.abs(self.data.qfrc_actuator[self._vi] *
                            (self.data.qpos[self._qi] - position))))
                        costs["acceleration_sq_integral"] += float(self._filtered_acceleration @ self._filtered_acceleration) * dt
                        raw_jerk = None if self._previous_acceleration is None else tuple((acceleration - self._previous_acceleration) / dt)
                        self._previous_acceleration = acceleration.copy()
                        projections.append(knot.projected_rate_rms_rad_s)
                        self._guard_physics()
                        if not np.allclose(self.data.qfrc_actuator[self._vi], command.commanded_Nm, rtol=0., atol=1e-8):
                            raise _PhysicalFailure("Applied native motor torque differs from issued impedance command")
                        if _unexpected_loaded_contacts(self.model, self.data, allowed):
                            raise _PhysicalFailure("Unexpected loaded contact in applied native solve")
                        decisions = self.manager.evaluate_and_update(applied_data=self.data)
                        if any(not d.maintain for d in decisions.values()):
                            raise _PhysicalFailure("Applied/endpoint native grasp guard failed")
                        endpoint = fresh_data(self.model, self.data)
                        if self.feedforward_provider is None and self._contact_epoch(endpoint) != self._ff_contact_epoch:
                            self._feedforward = {}
                        self._guard_physics(endpoint)
                        self._audit_contacts(self.data, endpoint, allowed)
                        snapshot = self.manager.contact_snapshot()
                        costs["slip_exposure_s"] += dt * sum(bool(f.slipping) for f in snapshot.feet.values())
                        costs["fatigue_risk_integral"] += dt * sum((1. - s) ** 2 for s in self.manager.stamina.values())
                        cost_ticks += 1
                        success = self._sample_events(before, endpoint)
                        if self.record_intervals:
                            rows.append(dict(time_s=float(self.data.time), q_ref=self.q_ref, qd_ref=self.qd_ref,
                                torque_Nm=command.commanded_Nm, raw_acceleration=tuple(acceleration), raw_jerk=raw_jerk,
                                phase=self.phase, fatigue={l.value: asdict(f) for l, f in self.manager.fatigue_snapshot().items()}))
                        if success or self.interrupt_on_move and self._move_index != decision_move:
                            break
                    except (ValueError, FloatingPointError, AttachmentStateError, mujoco.FatalError) as error:
                        raise _PhysicalFailure(str(error)) from error
                if not success and self._ticks >= self.spec.episode_ticks:
                    raise _PhysicalFailure("Intrinsic motor task deadline expired")
        except _PhysicalFailure as error:
            failure = str(error)
        # Only physical outcomes get transitions. Resource/recorder/programming
        # exceptions above propagate, with no fabricated terminal reward.
        try:
            with execution_scope(self.execution_mode, self.model):
                endpoint = fresh_data(self.model, self.data)
                obs = self._observe(endpoint)
            self._last_observation = {k: v.copy() for k, v in obs.items()}
            valid = True
        except (ValueError, FloatingPointError, AttachmentStateError, mujoco.FatalError) as error:
            measurement_error = str(error)
            failure = failure or "Terminal measurement unavailable: " + measurement_error
            success = False
            obs = {k: v.copy() for k, v in self._last_observation.items()}
            obs["measurement_valid"][:] = 0.
            valid = False
        distance, distance_valid = previous_distance, False
        if valid:
            try:
                distance = self._task_distance(endpoint)
                distance_valid = True
            except (ValueError, FloatingPointError, mujoco.FatalError) as error:
                measurement_error = str(error)
                failure = failure or measurement_error
                success = False
        elapsed = (self._ticks - start_ticks) * self.spec.timestep_s
        cost_measurement_valid = cost_measurement_valid and cost_ticks == self._ticks - start_ticks
        if not all(math.isfinite(v) and v >= 0. for v in costs.values()):
            # The physical failure is still terminal, but no nonfinite cost is
            # advertised as measured data or allowed to poison an RL rollout.
            cost_measurement_valid = False
            failure = failure or "Native interval cost measurement overflowed"
            success = False
        terms = reward_terms(self.spec, elapsed_s=elapsed, previous_distance_m=previous_distance, distance_m=distance,
            **costs, action_change_sq=float(np.sum((value - previous_action) ** 2)),
            physical_success=bool(success), physical_failure=failure is not None) if elapsed and cost_measurement_valid else {"outcome": -5.}
        self._distance = distance
        self._done = bool(success or failure is not None)
        self._boundary = _integration_state(self.model, self.data).tobytes()
        info = self._info(observation_valid=valid, success=success, failure=failure)
        info.update(elapsed_s=elapsed, reward_terms=terms, measurement_error=measurement_error,
            reward_measurement_valid=distance_valid and cost_measurement_valid, cost_measurement_valid=cost_measurement_valid,
            distance_measurement_valid=distance_valid,
            measured_costs={k: v if math.isfinite(v) else None for k, v in costs.items()},
            requested_action=tuple(value), events=tuple(dict(e) for e in self.events[event_start:]),
            requested_grip_goal=decision_goal,
            move_interrupted=bool(self.interrupt_on_move and self._move_index != decision_move),
            partial_decision=elapsed < self.spec.policy_period_s - 1e-12,
            projected_rate_rms_rad_s=tuple(projections), issued_q_ref=self.q_ref, issued_qd_ref=self.qd_ref,
            observation_time_s=float(self.data.time) if valid else None)
        if self.record_intervals:
            info["intervals"] = tuple(rows)
        return obs, float(sum(terms.values())), self._done, False, info
