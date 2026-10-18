"""High-level Gymnasium contacts over one authoritative native MuJoCo episode.

Action ``limb_index * len(hold_ids) + hold_index`` requests a contact transfer;
``wait_action`` holds all four current contacts for one physical second. REST and
RELEASE are unsupported: a detached three-point rest has no maintained primitive
with its own safe recapture reference. WAIT is attached work, not recovery.

Masks encode structure only, never distance, ROM, support estimates, candidate
admission or predicted success. Failed local reference selection consumes an
action but no native time. Failure after native execution is terminal; no reset,
teleport, replay, scratch-state adoption or force injection repairs an episode.

Fatigue is opt-in at manager level and enabled here by default. Source settling
is included in fatigue evolution; episode time budgets start after that settling.
Observations use float32, morphology/force-normalized physical measurements, and
unbounded Boxes where failure can exceed nominal ranges. They are not clipped.
Schema 2 also exposes the CURRENT admitted control reference and native solver
warmstart. Reference root coordinates are virtual metadata, not root actuation;
neither addition exposes a future goal reference, candidate outcome or success
label. This reduces controller-state aliasing without claiming strict Markov
completeness; existing structural hold geometry remains visible.
Numerical corruption returns the last finite observation with observation_valid
zero and an all-zero mask, explicitly NOT a current physical measurement.
"""
from dataclasses import asdict, replace
import math

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import mujoco
import numpy as np

from .ascending_sequence import foot_motion
from .execution import ExecutionContext, canonical_geometry, execution_boundary
from .foot_transfer import FootRequest
from .locomotion import get_state_summary
from .motion_support import estimate_support_torques
from .reference_candidates import choose_hand_reference
from .rl_fixture import GOAL_RISE_M, UPPER_HAND_TARGETS, UPPER_STEP_TARGETS, make_rl_fixture
from .runtime import compute_pose_control
from .schema import Affordance, ClimberProfile, Limb, SourceType
from .static_control import execute_static_hold
from .static_state import (FEET, HANDS, ReadinessTracker, _finite_state, _integration_state,
                           _unexpected_loaded_contacts, initialize_static_reference)
from .support import fresh_data
from .transfers import TransferRequest, execute_transfer


class BoulderEnv(gym.Env):
    """Bounded contact task with deterministic reset and action-boundary budgets.

    ``profile`` is immutable for the lifetime of an environment. All structurally
    eligible holds, including difficult diagnostic targets, remain agent-visible.
    ``last_transfer`` retains native primitive evidence for external audits;
    optional samples are never used to drive the simulation. No renderer or Gym
    registration side effects are provided by this experimental module.

    ``execution_mode='training'`` reuses private scratch allocations and omits
    per-tick diagnostic rows unless ``record_samples`` is requested. All native
    safety/admission/fatigue work remains enabled; the default is ``'audited'``.

    ``foot_reference_mode='bounded'`` opts into local foot-reference selection
    only. The default ``'stock'`` retains the original controller; neither mode
    changes compiled physics, observations, masks, rewards or the short task goal.
    """

    metadata = {"render_modes": []}

    def __init__(self, profile=None, *, fatigue_enabled=True, timestep=.002,
                  max_actions=12, max_time_s=120., record_samples=False, execution_mode="audited", task=None,
                  foot_reference_mode="stock"):
        super().__init__()
        if not isinstance(foot_reference_mode, str) or foot_reference_mode not in ("stock", "bounded"):
            raise ValueError("foot_reference_mode must be 'stock' or 'bounded'")
        self.foot_reference_mode = foot_reference_mode
        ExecutionContext(execution_mode)
        self.execution_mode = execution_mode
        if profile is not None and not isinstance(profile, ClimberProfile):
            raise TypeError("profile must be a ClimberProfile")
        if not isinstance(fatigue_enabled, bool) or not isinstance(record_samples, bool):
            raise TypeError("fatigue_enabled and record_samples must be bools")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        if (isinstance(max_time_s, bool) or not isinstance(max_time_s, (int, float))
                or not math.isfinite(max_time_s) or max_time_s <= 0):
            raise ValueError("max_time_s must be finite and positive")
        if (isinstance(timestep, bool) or not isinstance(timestep, (int, float))
                or not math.isfinite(timestep) or timestep <= 0
                or any(abs(s / timestep - round(s / timestep)) > 1e-8 for s in (.2, .5, 1., 2., 3., 4.))):
            raise ValueError("timestep must divide maintained native phase durations")
        self.fatigue_enabled, self.record_samples = fatigue_enabled, record_samples
        self.max_actions, self.max_time_s, self.timestep = max_actions, float(max_time_s), float(timestep)
        self.model, self.data, self.scene, self.profile, self._seed, self.fixture_inputs = make_rl_fixture(
            profile, timestep, task=task)
        self.limbs = tuple(Limb)
        self.hold_ids = tuple(r.id for r in self.scene.contact_regions if r.source_type == SourceType.HOLD)
        self.wait_action = len(self.limbs) * len(self.hold_ids)
        self.action_space = spaces.Discrete(self.wait_action + 1)
        box = lambda shape: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
        self.observation_space = spaces.Dict({
            "profile": spaces.Box(0., np.inf, shape=(14,), dtype=np.float32),
            "qpos": box((self.model.nq,)), "qvel": box((self.model.nv,)),
            "control_reference": box((self.model.nq,)), "warmstart": box((self.model.nv,)),
            "motor_limits": spaces.Box(0., np.inf, shape=(self.model.nu,), dtype=np.float32),
            "control": spaces.Box(-1., 1., shape=(self.model.nu,), dtype=np.float32),
            "contacts": spaces.MultiBinary((4, len(self.hold_ids) + 1)),
            "hands": spaces.Box(0., np.inf, shape=(2, 6), dtype=np.float32),
            "feet": box((2, 5)), "holds": box((len(self.hold_ids), 12)),
            "progress": box((4,)), "action_mask": spaces.MultiBinary(self.wait_action + 1),
            "observation_valid": spaces.MultiBinary(1),
        })
        self.manager = self.reference = None
        self.last_transfer = self.last_selection = None
        self.last_foot_selection = None
        self._done = True
        self._last_observation = None

    def action_index(self, limb, target):
        """Encode an actual Limb and canonical hold id; WAIT uses wait_action."""
        if not isinstance(limb, Limb):
            raise TypeError("limb must be a Limb")
        return self.limbs.index(limb) * len(self.hold_ids) + self.hold_ids.index(target)

    def action_masks(self):
        """Fresh structural mask, without scratch reference generation."""
        mask = np.zeros(self.action_space.n, dtype=bool)
        if self.manager is None or self._done or not self._observation_source_valid():
            return mask
        contacts = self.manager.contact_configuration()
        intent = dict(self.reference.contact_intent)
        # The maintained executor requires an actual, complete source, not an
        # inferred missing-foot intent or an unowned detached-hand configuration.
        if set(contacts) != set(Limb) or contacts != intent:
            return mask
        occupied = set(contacts.values())
        for limb in self.limbs:
            for target in self.hold_ids:
                region = self.scene.region(target)
                affordance = Affordance.GRASP if limb.is_hand else Affordance.STEP
                if affordance not in region.affordances or target in occupied:
                    continue
                if limb.is_hand:
                    self.manager.registered_attachment(limb, region)
                mask[self.action_index(limb, target)] = True
        mask[self.wait_action] = True
        return mask

    @execution_boundary
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Reset options are unsupported; configure profile and budgets in the constructor")
        # A new native data object and manager prevent fatigue/event carryover.
        self.data = mujoco.MjData(self.model)
        self.reference, self.manager = initialize_static_reference(
            self.model, self.data, self.scene, self.profile, self._seed, self.scene.start_configuration)
        if self.fatigue_enabled:
            self.manager.enable_fatigue()
        self.initial_static = execute_static_hold(
            self.model, self.data, self.scene, self.profile, self.reference, self.manager,
            duration=2., settle=1., score_window=.5, keep_samples=False)
        if not self.initial_static["success"]:
            self._done = True
            raise RuntimeError("Native source initialization failed: " + self.initial_static["reason"])
        self._start_time = float(self.data.time)
        self._initial_root = self.data.qpos[:3].copy()
        self._initial_z = self._pelvis_z()
        self._highwater_z = self._initial_z
        self._actions = 0
        self._elapsed = 0.
        self._done = False
        self.last_transfer = self.last_selection = None
        self.last_foot_selection = None
        self._readiness = dict(self.initial_static["readiness"])
        observation = self._observation()
        return observation, self._info("RESET", "Native source settled; settling contributes to fatigue", 0.)

    def _pelvis_z(self):
        # Derived live xpos can precede integration. Measure a fresh endpoint,
        # never copy that forward solve back into the authoritative data.
        return float(fresh_data(self.model, self.data).body("pelvis").xpos[2])

    def _wait(self):
        """One second of unchanged-reference work with owner-sampled readiness."""
        model, data, manager = self.model, self.data, self.manager
        manager.require_session(model, data, self.scene)
        intent = dict(self.reference.contact_intent)
        if manager.contact_configuration() != intent or set(intent) != set(Limb):
            return False, "CONTACT_LOSS", "WAIT requires all four actual source contacts"
        tracker = ReadinessTracker(model, data, manager)
        allowed = {frozenset((f"{l.value.lower()}_geom", f"geom_{h}")) for l, h in intent.items()}
        warnings = tuple(int(w.number) for w in data.warning)
        saturation_s = 0.
        for _ in range(round(1. / self.timestep)):
            before = float(data.time)
            if not _finite_state(model, data) or data.qfrc_applied.any() or data.xfrc_applied.any():
                return False, "NONFINITE_STATE", "Invalid live state or undeclared force"
            snapshot = manager.contact_snapshot()
            points = {}
            for limb in FEET:
                foot = snapshot.feet[limb]
                loaded = [c for c in foot.contacts if c.admissible and c.region_id == intent[limb]]
                if not foot.supporting or foot.slipping or not loaded:
                    return False, "CONTACT_LOSS", "WAIT lost intended native foot support"
                points[limb] = tuple(np.average([c.point for c in loaded], axis=0,
                                                weights=[c.normal_force for c in loaded]))
            try:
                allocation = estimate_support_torques(model, self.scene, self.profile, data.qpos, intent,
                                                      foot_points=points, grip_capacities={
                                                          l: manager.grip_capacity(l, self.scene.region(intent[l]))
                                                          for l in HANDS})
                command = compute_pose_control(model, data, self.reference.target_pose,
                                               feedforward=allocation["torques_Nm"])
                decisions = manager.evaluate_and_update()
                if any(not d.maintain for d in decisions.values()) or any(not manager.is_attached(l) for l in HANDS):
                    return False, "GRASP_OVERLOAD", "WAIT hand guard failed before integration"
                mujoco.mj_step(model, data)
                manager.completed_native_step(before, applied_data=data)
                if (abs(data.time - before - self.timestep) > 1e-12
                        or tuple(int(w.number) for w in data.warning) != warnings or not _finite_state(model, data)):
                    manager.synchronize_from_live()
                    return False, "NONFINITE_STATE", "Numerical recovery or discontinuous native clock"
                decisions = manager.evaluate_and_update(applied_data=data)
                if any(not d.maintain for d in decisions.values()):
                    return False, "GRASP_OVERLOAD", "WAIT hand guard failed over native interval"
                snapshot = manager.contact_snapshot()
                if (snapshot.configuration != intent
                        or any(not h.active or not h.valid for h in snapshot.hands.values())
                        or any(not f.supporting or f.slipping for f in snapshot.feet.values())
                        or _unexpected_loaded_contacts(model, data, allowed)
                        or _unexpected_loaded_contacts(model, fresh_data(model, data), allowed)):
                    return False, "CONTACT_LOSS", "WAIT native contact/slip/geometry guard failed"
                self._readiness = asdict(tracker.sample_after_step(before))
                saturation_s = saturation_s + self.timestep if any(command.saturated) else 0.
                if saturation_s >= .5:
                    return False, "TORQUE_LIMITED", "WAIT saturation persisted for 0.5 seconds"
            except (ValueError, FloatingPointError) as error:
                return False, "CONTROL_FAILURE", str(error)
        self._readiness = asdict(tracker.evidence)
        return (True, "SUCCESS", "Native attached WAIT with sustained readiness") if tracker.evidence.ready else (
            False, "STABILIZATION_TIMEOUT", tracker.evidence.reason)

    @execution_boundary
    def step(self, action):
        if self.manager is None or self._done:
            raise ResetNeeded("Call reset before stepping a new or completed episode")
        before_time = float(self.data.time)
        before_state = _integration_state(self.model, self.data).copy()
        before_fatigue = self.manager.fatigue_snapshot()
        self._actions += 1
        self.last_transfer = self.last_selection = None
        self.last_foot_selection = None
        success, failure, transfer = False, False, False
        if (not self._observation_source_valid() or self.data.qfrc_applied.any()
                or self.data.xfrc_applied.any() or self.manager.contact_configuration() != dict(self.reference.contact_intent)):
            status, reason, failure = "PHYSICAL_FAILURE", "Source lost native/controller validity or contains undeclared forces", True
        elif isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action) or not self.action_masks()[int(action)]:
            status, reason = "INVALID_ACTION", "Action violates structural contact/affordance/occupancy constraints"
        elif int(action) == self.wait_action:
            success, status, reason = self._wait()
            failure = not success
        else:
            transfer = True
            limb = self.limbs[int(action) // len(self.hold_ids)]
            target = self.hold_ids[int(action) % len(self.hold_ids)]
            contacts = self.manager.contact_configuration()
            foot = None
            if limb.is_foot:
                source_frame = canonical_geometry(self.scene.region(contacts[limb])).foot_frame
                goal_frame = canonical_geometry(self.scene.region(target)).foot_frame
                foot = FootRequest(limb, contacts[limb], target,
                                   lift_m=max(0., goal_frame.position[2] - source_frame.position[2]) + .02,
                                   airborne_pitch_rad=-.25)
                if self.foot_reference_mode == "bounded":
                    foot = replace(foot, lift_s=3., separation_m=.01, separation_s=.3)
            request = TransferRequest(limb, contacts[limb], target, contacts,
                                      support_contacts={l: h for l, h in contacts.items() if l != limb},
                                      hand_reach_s=3., foot_request=foot)
            if limb.is_hand:
                self.last_selection = choose_hand_reference(
                    self.model, self.data, self.scene, self.profile, self.reference, self.manager, request, prepare_s=2.)
                motion = self.last_selection.motion
                status, reason = self.last_selection.classification, self.last_selection.reason
            elif self.foot_reference_mode == "bounded":
                from .foot_reference_candidates import choose_foot_reference
                self.last_foot_selection = choose_foot_reference(
                    self.model, self.data, self.scene, self.profile, self.reference, self.manager, request, prepare_s=4.)
                motion = self.last_foot_selection.motion
                status, reason = self.last_foot_selection.classification, self.last_foot_selection.reason
            else:
                motion = foot_motion(self.model, self.data, self.scene, self.profile, request, 4.)
            if (not np.array_equal(before_state, _integration_state(self.model, self.data))
                    or before_fatigue != self.manager.fatigue_snapshot()):
                raise RuntimeError("Reference generation mutated authoritative native state or fatigue")
            if motion is not None:
                self.last_transfer = execute_transfer(
                    self.model, self.data, self.scene, self.profile, self.reference, self.manager,
                    replace(request, whole_body=motion), keep_samples=self.record_samples)
                result = self.last_transfer
                success, status, reason = result["success"], result["status"], result["reason"]
                self._readiness = dict(result["readiness"])
                if success:
                    self.reference = result["final_reference"]
                else:
                    # Only an atomic pre-integration rejection can be retried.
                    failure = (result["released"] or result["steps"] > 0
                               or not np.array_equal(before_state, _integration_state(self.model, self.data)))
        finite = self._observation_source_valid()
        failure = failure or not finite
        elapsed = max(0., float(self.data.time) - before_time) if math.isfinite(self.data.time) else 0.
        if math.isfinite(self.data.time):
            self._elapsed = max(self._elapsed, float(self.data.time) - self._start_time)
        z = self._pelvis_z() if finite else self._highwater_z
        failure = failure or z < self._initial_z - .15
        if failure:
            self._readiness.update(ready=False, duration=0., reason=reason, time=float(self.data.time))
        gain = max(0., z - self._highwater_z) if success and not failure else 0.
        self._highwater_z += gain
        snapshot = self.manager.contact_snapshot() if finite else None
        goal = bool(success and not failure and self._readiness.get("ready", False)
                    and snapshot.configuration == dict(self.reference.contact_intent)
                    and all(h.active and h.valid for h in snapshot.hands.values())
                    and all(f.supporting and not f.slipping for f in snapshot.feet.values())
                    and z >= self._initial_z + GOAL_RISE_M
                    and all(snapshot.configuration.get(l) in holds for l, holds in UPPER_HAND_TARGETS.items())
                    and any(snapshot.configuration.get(l) in UPPER_STEP_TARGETS for l in FEET))
        terminated = bool(failure or goal)
        truncated = bool(not terminated and (self._actions >= self.max_actions or self._elapsed >= self.max_time_s))
        self._done = terminated or truncated
        terms = {"vertical_highwater": 10. * gain, "elapsed_time": -.05 * elapsed,
                 "physical_failure": 0., "goal": 0., "invalid_action": 0.,
                 "rejected_transfer": 0., "valid_transfer": 0., "fatigue_risk": 0.}
        if failure:
            terms["physical_failure"] = -5. if not finite or z < self._initial_z - .15 else -3.
        elif goal:
            terms["goal"] = 5.
        elif status == "INVALID_ACTION":
            terms["invalid_action"] = -.5
        elif not success:
            terms["rejected_transfer"] = -1.
        if success and transfer:
            terms["valid_transfer"] = .25
        if self.manager.fatigue_enabled:
            risk = max((s.load / max(s.effective_capacity, 1e-12)
                        for s in self.manager.fatigue_snapshot().values() if s.attached), default=0.)
            terms["fatigue_risk"] = -.1 * elapsed * max(0., risk - .5) ** 2
        reward = sum(terms.values())
        observation = self._observation()
        info = self._info(status, reason, elapsed)
        info.update(goal_reached=goal, physical_failure=bool(failure), transfer_success=bool(success and transfer),
                    reward_terms=terms,
                    termination_reason="GOAL" if goal else "PHYSICAL_FAILURE" if failure else
                    "ACTION_BUDGET" if truncated and self._actions >= self.max_actions else
                    "TIME_BUDGET" if truncated else None)
        return observation, float(reward), terminated, truncated, info

    def _observation_source_valid(self):
        """Check current measurements and the admitted qpos/hinge-target contract."""
        if not _finite_state(self.model, self.data) or self.reference is None:
            return False
        try:
            qpos = np.asarray(self.reference.qpos, dtype=float)
            intent = dict(self.reference.contact_intent)
            joints = self.model.actuator_trnid[:, 0]
            targets = np.array([self.reference.target_pose[self.model.joint(int(j)).name]
                                for j in joints], dtype=float)
            return bool(qpos.shape == (self.model.nq,) and np.isfinite(qpos).all()
                        and set(intent) == set(Limb) and all(isinstance(limb, Limb) for limb in intent)
                        and all(h in self.hold_ids for h in intent.values())
                        and np.array_equal(qpos[self.model.jnt_qposadr[joints]], targets))
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            return False

    def _observation(self):
        if not self._observation_source_valid():
            if self._last_observation is None:
                raise RuntimeError("No finite native source observation")
            observation = {k: v.copy() for k, v in self._last_observation.items()}
            observation["observation_valid"][:] = 0
            observation["action_mask"][:] = 0
            return observation
        p, model, data = self.profile, self.model, self.data
        snapshot = self.manager.contact_snapshot()
        endpoint = fresh_data(model, data)
        root = endpoint.body("pelvis").xpos.copy()
        joints = model.actuator_trnid[:, 0]
        qi = model.jnt_qposadr[joints]
        qpos, qvel = data.qpos.copy(), data.qvel.copy()
        control_reference = np.array(self.reference.qpos, dtype=float)
        warmstart = data.qacc_warmstart.copy()
        ranges = model.jnt_range[joints]
        for pose in (qpos, control_reference):
            pose[:3] = (pose[:3] - self._initial_root) / p.leg_reach
            pose[qi] = (pose[qi] - ranges.mean(axis=1)) / ((ranges[:, 1] - ranges[:, 0]) / 2.)
        qvel[:3] /= p.leg_reach
        # Root linear acceleration is reach/s^2; other entries remain rad/s^2.
        warmstart[:3] /= p.leg_reach
        contacts = np.zeros((4, len(self.hold_ids) + 1), dtype=np.int8)
        for i, limb in enumerate(self.limbs):
            hold = snapshot.configuration.get(limb)
            contacts[i, self.hold_ids.index(hold) if hold in self.hold_ids else -1] = 1
        hands = []
        for limb in HANDS:
            h = snapshot.hands[limb]
            stamina = self.manager.stamina[limb]
            capacity = h.capacity if h.capacity is not None else p.grip_capacity * stamina
            utilization = h.load / max(capacity, 1e-12)
            hands.append((stamina, h.load / p.grip_capacity, capacity / p.grip_capacity,
                          utilization, float(h.active), float(h.valid)))
        weight = float(model.body_subtreemass[model.body("climber_root").id] * np.linalg.norm(model.opt.gravity))
        feet = [(f.normal_force / weight, f.tangential_force / weight, f.tangential_speed / .01,
                 float(f.supporting), float(f.slipping)) for f in snapshot.feet.values()]
        holds = []
        for hold in self.hold_ids:
            r = self.scene.region(hold)
            holds.append((*((np.array(r.position) - root) / p.arm_reach), *r.normal,
                          r.radius / p.arm_reach, r.grip_quality, r.friction,
                          float(Affordance.GRASP in r.affordances), float(Affordance.STEP in r.affordances),
                          float(r.half_size[0] / p.leg_reach) if r.half_size else 0.))
        observation = {
            "profile": np.array((p.torso_length, p.shoulder_width, p.hip_width, p.upper_arm_length,
                                 p.forearm_length, p.thigh_length, p.shin_length, p.mass_scale, p.rom_scale,
                                 p.strength_scale, p.power_scale, p.grip_capacity / 1000.,
                                 p.grip_fatigue_rate / .1, p.grip_recovery_rate / .1), dtype=np.float32),
            "qpos": qpos.astype(np.float32), "qvel": qvel.astype(np.float32),
            "control_reference": control_reference.astype(np.float32), "warmstart": warmstart.astype(np.float32),
            "motor_limits": (model.actuator_gear[:, 0] / 100.).astype(np.float32),
            "control": data.ctrl.astype(np.float32), "contacts": contacts,
            "hands": np.array(hands, dtype=np.float32), "feet": np.array(feet, dtype=np.float32),
            "holds": np.array(holds, dtype=np.float32),
            "progress": np.array(((root[2] - self._initial_z) / p.leg_reach,
                                  (self._highwater_z - self._initial_z) / p.leg_reach,
                                  self._elapsed / self.max_time_s,
                                  max(0., 1. - self._actions / self.max_actions)), dtype=np.float32),
            "action_mask": self.action_masks().astype(np.int8), "observation_valid": np.ones(1, dtype=np.int8),
        }
        if not all(np.isfinite(v).all() for v in observation.values()) or not self.observation_space.contains(observation):
            raise RuntimeError("Native measurements cannot be represented by the declared observation space")
        self._last_observation = {k: v.copy() for k, v in observation.items()}
        return observation

    def _info(self, status, reason, action_elapsed):
        return {"observation_schema_version": 2,
                "status": status, "reason": reason, "native_state": get_state_summary(self.model, self.data, self.manager),
                "native_time_s": float(self.data.time), "episode_time_s": self._elapsed,
                "action_duration_s": action_elapsed, "actions_taken": self._actions,
                "fatigue_enabled": self.manager.fatigue_enabled, "fatigue": dict(self.manager.fatigue_snapshot()),
                "readiness": dict(self._readiness), "pelvis_highwater_gain_m": self._highwater_z - self._initial_z,
                "observation_valid": self._observation_source_valid()}
