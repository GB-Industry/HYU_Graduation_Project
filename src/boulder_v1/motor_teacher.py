"""Cached command-guide teacher; labels exist only after its actual execution.

Legacy reference/torque arrays are control priors, not actions or native restart
states. This teacher emits a new max-20 ms rate request and bounded motor-only prior.
No IK, contact-force injection, state adoption or training happens here.
Opt-in event guidance adds per-move reference seams, a 2 s native-time contact
gate at recorded foot LOAD/hand capture, and local released-arm peel feedback.
Guide time never certifies native loading/readiness; this route candidate is
unqualified, and the rest of each segment remains a recorded schedule.
"""
from copy import deepcopy
import hashlib
import json
from numbers import Real
from pathlib import Path

import numpy as np


FOOT_TRANSIT_VERSION = "sole_overflight_v1"
NOMINAL_MOVES = (("LEFT_FOOT", "foot_target"), ("RIGHT_HAND", "reach_target"),
                 ("RIGHT_FOOT", "right_foot_target"), ("LEFT_HAND", "left_reach_target"))


def _validate_foot_transit(clearance, limit):
    for name, value in (("foot_transit_lift_limit_m", limit), ("foot_transit_clearance_m", clearance)):
        if value is None and name == "foot_transit_clearance_m":
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(name + " must be a finite positive real")
        try:
            valid = np.isfinite(float(value)) and 0. < float(value) <= .04
        except (OverflowError, ValueError):
            valid = False
        if not valid:
            raise ValueError(name + " must be in (0, 0.04] metres")
    if clearance is not None and clearance >= limit:
        raise ValueError("foot_transit_clearance_m must be below foot_transit_lift_limit_m")


def rate_request(position, velocity, target, *, dt, steps):
    """Fit a held rate through the acceleration ramp; ROM projection stays owned.

    Bisection predicts a constant requested velocity, not instantaneous adoption
    of the future guide pose. motor_knot remains authoritative at every tick.
    """
    position, velocity, target = (np.asarray(v, dtype=float) for v in (position, velocity, target))
    if any(v.shape != (25,) or not np.isfinite(v).all() for v in (position, velocity, target)):
        raise ValueError("Require finite actuator-order guide/history vectors")
    if dt not in (.001, .002) or type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("Require a bounded native-clock action horizon")
    lo, hi = np.full(25, -.5), np.full(25, .5)
    for _ in range(18):
        desired = (lo + hi) / 2.
        q, v = position.copy(), velocity.copy()
        for _ in range(steps):
            v = np.clip(desired, v - 2. * dt, v + 2. * dt)
            q += dt * v
        below = q < target
        lo, hi = np.where(below, desired, lo), np.where(below, hi, desired)
    return np.r_[np.clip((lo + hi), -1., 1.), 0.]


class CommandGuide:
    """Pinned motor prior with optional Cartesian nominal target IDs in move order.

    ``nominal_target_ids=None`` preserves same-ID world shifts. Explicit IDs name
    sites in the pinned BASE guide model, not in the selected world's target set.
    This changes only swing-reference goals; all issued motor/contact limits stay
    with their existing owners.
    """

    def __init__(self, directory, *, expected_sha256, tempo=1., support_feedback=False,
                 cartesian_feedback=False, expected_bundle=None, landing_load=False, event_guidance=False,
                 refine_hand=False, refine_tail=False, nominal_target_ids=None,
                 foot_transit_clearance_m=None, foot_transit_lift_limit_m=.04,
                 nominal_move_indices=None):
        if type(event_guidance) is not bool:
            raise TypeError("event_guidance must be boolean")
        if type(refine_hand) is not bool:
            raise TypeError("refine_hand must be boolean")
        if type(refine_tail) is not bool:
            raise TypeError("refine_tail must be boolean")
        if refine_tail and not cartesian_feedback:
            raise ValueError("Tail refinement requires cartesian_feedback")
        if nominal_move_indices is not None:
            if (not isinstance(nominal_move_indices, (tuple, list)) or len(nominal_move_indices) != 1
                    or type(nominal_move_indices[0]) is not int or not 0 <= nominal_move_indices[0] < 4):
                raise ValueError("nominal_move_indices supports exactly one historical index in [0, 3]")
            nominal_move_indices = tuple(nominal_move_indices)
        self.nominal_move_indices = nominal_move_indices
        self._rebased_source = None
        if nominal_target_ids is not None:
            if (not cartesian_feedback or not isinstance(nominal_target_ids, (tuple, list))
                    or len(nominal_target_ids) != 4
                    or any(not isinstance(t, str) or not t.strip() for t in nominal_target_ids)):
                raise ValueError("nominal_target_ids requires four Cartesian guide target IDs in move order")
            nominal_target_ids = tuple(nominal_target_ids)
        self.nominal_target_ids = nominal_target_ids
        _validate_foot_transit(foot_transit_clearance_m, foot_transit_lift_limit_m)
        if foot_transit_clearance_m is not None and not cartesian_feedback:
            raise ValueError("Foot transit clearance requires Cartesian feedback")
        self.foot_transit_clearance_m = foot_transit_clearance_m
        self.foot_transit_lift_limit_m = foot_transit_lift_limit_m
        self._foot_transit = None
        directory = Path(directory)
        path = directory / "dense_command_guide.npz"
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError("Guide bytes changed")
        if expected_bundle is not None:
            for name, digest in expected_bundle.items():
                with (directory / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError("Guide bundle identity changed: " + name)
        result = json.loads((directory / "result.json").read_text())
        if result.get("physical_success") is not True or len(result["moves"]) != 4:
            raise ValueError("Require a successful fresh baseline guide")
        if type(tempo) not in (float, int) or not 0.5 <= tempo <= 1.5:
            raise ValueError("Require explicit bounded guide tempo")
        with np.load(path, allow_pickle=False) as arrays:
            self.times = arrays["time_s"].copy()
            self.positions = arrays["target_position"].copy()
            self.ff = arrays["feedforward_Nm"].copy()
        if (self.times.ndim != 1 or len(self.times) < 2 or self.positions.shape != (len(self.times), 25)
                or self.ff.shape != self.positions.shape or np.any(np.diff(self.times) <= 0)
                or not all(np.isfinite(v).all() for v in (self.times, self.positions, self.ff))):
            raise ValueError("Invalid dense guide")
        self.windows = [(m["initial_integration_state"][0], m["final_integration_state"][0]) for m in result["moves"]]
        self.releases = [m.get("release_time_s") for m in result["moves"]]
        self.events = [m["events"] for m in result["moves"]]
        self.captures = [m.get("capture_time_s") for m in result["moves"]]
        self.tempo = float(tempo)
        self.support_feedback = support_feedback
        self.cartesian_feedback = cartesian_feedback
        self.landing_load = landing_load
        self.event_guidance = event_guidance
        self.refine_hand = refine_hand
        self.refine_tail = refine_tail
        self.source_clearance = 0.
        self._touch_start, self._touch_index = None, None
        if cartesian_feedback:
            if expected_bundle is None:
                raise ValueError("Cartesian teacher requires a pinned full guide bundle")
            import mujoco
            self.base_model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
            self.base_data = mujoco.MjData(self.base_model)
            if nominal_target_ids is not None:
                for prefix, target_id in zip(("site_step_", "site_", "site_step_", "site_"), nominal_target_ids):
                    self.base_model.site(prefix + target_id)
            with np.load(directory / "legacy_command_guide.npz", allow_pickle=False) as arrays:
                self.full_pose = arrays["reference"].copy()
                full_times = arrays["time_s"].copy()
            if self.full_pose.shape != (len(self.times), self.base_model.nq) or not np.array_equal(full_times, self.times):
                raise ValueError("Inconsistent full legacy reference guide")
            if not np.isfinite(self.full_pose).all():
                raise ValueError("Nonfinite guide pose")
        self.scope = ("current native-pose support torque estimate with explicit unload/load blending"
            if support_feedback else "cached motor torque prior, NOT measured contact forces")
        if cartesian_feedback:
            self.scope += "; detached-hand reference clearance 15mm near source, fading over 40..80mm tangential distance"
        self.scope += "; free-hand reference servo 4/s with unchanged native rate/acceleration bounds"
        if refine_hand:
            self.scope += "; one hand Jacobian step from accepted moving reference, not restarted nominal pose"
        if refine_tail:
            self.scope += ("; unqualified later separated-foot refinement: one Jacobian step from accepted moving-leg reference,"
                " 4/s moving-leg servo and retained completed-leg correction in subsequent stance; unchanged native bounds, loading/acquisition/readiness and cached world path")
        self._index, self._start = None, None
        self._source_offset = None
        self._tail_stance_offset = np.zeros(25)
        self._owner = self._source_reference = None
        if event_guidance:
            self.scope += "; unqualified event-guided route: 0.5..2s quintic motor seam, 2s native contact gate, released-arm peel only"
        if foot_transit_clearance_m is not None:
            self.scope += "; unqualified sampled sole overflight, measured full-footprint exit before bounded fade"
        if nominal_move_indices is not None:
            # Keep every schedule lookup in LIVE move order, including Cartesian
            # shifts, release/capture, support blending and optional foot transit.
            for name in ("windows", "releases", "events", "captures"):
                values = getattr(self, name)
                setattr(self, name, [values[i] for i in nominal_move_indices])
            ids = nominal_target_ids or tuple(target for _, target in NOMINAL_MOVES)
            self.nominal_target_ids = tuple(ids[i] for i in nominal_move_indices)
            self.scope += "; unqualified single historical segment, explicit admitted-source motor-delta rebase required"
        for array in (self.times, self.positions, self.ff):
            array.flags.writeable = False

    def rebase_at_admitted_source(self, env):
        """Anchor segment motor DELTAS to accepted C0, never write native/history.

        Only an untouched admitted single-option source with zero accepted qd_ref
        is eligible. This cannot reset a moving handoff or borrow its history.
        """
        from .static_state import _integration_state
        mapping = self.nominal_move_indices
        if (mapping is None or env.mode != "single" or env._task_moves != 1
                or env.goal[0].value != NOMINAL_MOVES[mapping[0]][0]):
            raise ValueError("Mapped single option must match the nominal moving limb")
        if (self._rebased_source is not None or env._done or env.reference is None or env.manager is None
                or not env.last_initialization or env.last_initialization.get("success") is not True
                or env._move_index != 0 or env._ticks != 0 or env._decisions != 0
                or env.phase != "SOURCE" or env._released or env._separated or env._acquired
                or not np.isfinite(env.q_ref).all() or not np.isfinite(env.qd_ref).all()
                or np.any(env.qd_ref) or tuple(env.q_ref) != tuple(env.reference.qpos)
                or env.contact_intent != dict(env.scene.start_configuration)
                or dict(env.reference.contact_intent) != dict(env.scene.start_configuration)
                or _integration_state(env.model, env.data).tobytes() != env._boundary):
            raise ValueError("Rebase requires the untouched admitted C0 with zero reference velocity")
        begin = self.windows[0][0]
        self._source_offset = np.asarray(env.q_ref)[env._qi] - self.sample(self.positions, begin)
        self._owner, self._source_reference = env, env.reference
        self._index = None if self.event_guidance else 0
        self._start = float(env.data.time)
        self._rebased_source = (env, env.model, env.data, env.scene, env.profile, env.manager, env.reference,
            env.goal, tuple(env.q_ref), tuple(env.qd_ref), env._boundary)
        return dict(nominal_move_index=self.nominal_move_indices[0], nominal_start_time_s=begin,
            admitted_time_s=self._start, accepted_q_ref=tuple(env.q_ref), accepted_qd_ref=tuple(env.qd_ref),
            motor_offset_rad=tuple(float(v) for v in self._source_offset), native_state_adoption=False)

    def _require_rebased_source(self, env):
        if getattr(self, "nominal_move_indices", None) is None:
            return
        from .static_state import _integration_state
        bound = self._rebased_source
        if bound is None:
            raise ValueError("Call rebase_at_admitted_source(env) after reset, before mapped guide use")
        current = (env, env.model, env.data, env.scene, env.profile, env.manager, env.reference)
        if (any(a is not b for a, b in zip(current, bound[:7])) or env.goal != bound[7]
                or (env._ticks == 0 and (tuple(env.q_ref) != bound[8] or tuple(env.qd_ref) != bound[9]
                    or _integration_state(env.model, env.data).tobytes() != bound[10]))):
            raise ValueError("Mapped guide owner/source reference history changed")

    def time(self, env, future=0.):
        self._require_rebased_source(env)
        index = min(env._move_index, env._task_moves - 1)
        if self.refine_tail and self._index is not None and index != self._index:
            completed = next((e for e in reversed(env.events) if e.get("event") == "MOVE_READY"
                and e.get("move_index") == index - 1), None)
            if completed is not None and completed["limb"].endswith("FOOT") and index > 1:
                side = "left_" if completed["limb"].startswith("LEFT") else "right_"
                joints = [i for i, name in enumerate(env._names) if name.startswith(side)
                    and any(part in name for part in ("hip", "knee", "ankle"))]
                nominal = self.sample(self.positions, self.windows[index][0]) + self._source_offset
                # Retain the accepted moving-leg correction when it becomes a
                # stance leg; follow subsequent body-guide DELTAS from that seam.
                self._tail_stance_offset[joints] = np.asarray(env.q_ref)[env._qi][joints] - nominal[joints]
        if self.event_guidance:
            if env.goal is None:
                raise ValueError("Event guidance requires a moving-limb task")
            now = float(env.data.time)
            new_source = self._owner is not env or self._source_reference is not env.reference
            if new_source or self._index != index:
                if new_source:
                    self._source_offset = np.asarray(env.reference.qpos)[env._qi] - self.positions[0]
                    self._owner, self._source_reference = env, env.reference
                self._index, self._start = index, now
                begin, end = self.windows[index]
                self._guide_time, self._last_native_time = begin, now
                initial = self.sample(self.positions, begin) + self._source_offset
                rate = (self.sample(self.positions, begin + self.tempo * env.spec.timestep_s)
                    + self._source_offset - initial) / env.spec.timestep_s
                self._seam_position = np.asarray(env.q_ref)[env._qi] - initial
                self._seam_velocity = np.asarray(env.qd_ref)[env._vi] - rate
                self._seam_duration = min(2., max(.5, 4. * np.max(np.abs(self._seam_position)),
                    2. * np.max(np.abs(self._seam_velocity))))
                self._touch_start, self._touch_index = None, None
                moving = env.goal[0]
                self._gate = (self.captures[index] if moving.is_hand else
                    next(e["time_s"] for e in self.events[index] if e.get("phase") == "LOAD"))
                if self._gate is None or not begin <= self._gate <= end:
                    raise ValueError("Event guidance requires a recorded landing/capture inside each move")
                self._gate_wait_start, self._gate_passed = None, False
            elapsed = now - self._last_native_time
            if elapsed < -1e-12:
                raise ValueError("Event guide native clock moved backwards")
            self._last_native_time = now
            proposed = self._guide_time + self.tempo * max(0., elapsed)
            if not self._gate_passed:
                moving, target = env.goal
                contact = (env._acquired and env.manager.is_attached(moving)
                    and env.contact_intent[moving] == target) if moving.is_hand else (
                    env._separated and env._support_times[moving] is not None)
                if self._gate_wait_start is not None and now - self._gate_wait_start > 2. + 1e-12:
                    raise ValueError("Guide contact gate exceeded its declared 2 s native-time deadline")
                if proposed >= self._gate:
                    if contact:
                        # Never retroactively advance by time spent waiting.
                        self._gate_passed = True
                        proposed = self._gate
                    else:
                        if self._gate_wait_start is None:
                            self._gate_wait_start = now
                        proposed = self._gate
            begin, end = self.windows[index]
            self._guide_time = min(end - env.spec.timestep_s, proposed)
            return min(end - env.spec.timestep_s,
                self._guide_time + self.tempo * future if self._gate_passed else
                min(self._gate, self._guide_time + self.tempo * future))
        if self._index != index:
            self._index, self._start = index, float(env.data.time)
        begin, end = self.windows[index]
        return min(end - env.spec.timestep_s, begin + self.tempo * (float(env.data.time) - self._start + future))

    def sample(self, values, time):
        right = min(len(self.times) - 1, max(1, int(np.searchsorted(self.times, time, side="right"))))
        left = right - 1
        b = np.clip((time - self.times[left]) / (self.times[right] - self.times[left]), 0., 1.)
        return (1. - b) * values[left] + b * values[right]

    def _target(self, env, future=0.):
        time = self.time(env, future)
        target = self.sample(self.positions, time)
        if self._source_offset is None:
            self._source_offset = np.asarray(env.reference.qpos)[env._qi] - self.positions[0]
        target = target + self._source_offset
        if self.refine_tail:
            target = target + self._tail_stance_offset
        if self.event_guidance:
            s = np.clip((float(env.data.time) - self._start + future) / self._seam_duration, 0., 1.)
            # Quintic Hermite offset: accepted incoming position/rate at s=0,
            # zero correction/rate/acceleration at s=1. Only targets change;
            # motor_knot still bounds every issued native reference interval.
            target += ((1. - 10. * s ** 3 + 15. * s ** 4 - 6. * s ** 5) * self._seam_position
                + self._seam_duration * (s - 6. * s ** 3 + 8. * s ** 4 - 3. * s ** 5) * self._seam_velocity)
        return target, time

    def action(self, env):
        target, time = self._target(env, env.spec.policy_period_s)
        peel = (self.event_guidance and env.goal is not None and env.goal[0].is_hand
            and env._released and not env._separated)
        if self.cartesian_feedback or peel:
            target = self.correct_world_targets(env, target, time)
        action = rate_request(np.asarray(env.q_ref)[env._qi], np.asarray(env.qd_ref)[env._vi], target,
            dt=env.spec.timestep_s, steps=env.spec.frame_skip)
        if env.goal is not None and (env.goal[0].is_hand and env._released and not env._acquired
                or self.refine_tail and env.goal[0].is_foot and env._move_index > 0 and env._separated):
            side = "left_" if env.goal[0].value.startswith("LEFT") else "right_"
            parts = ("shoulder", "elbow", "wrist") if env.goal[0].is_hand else ("hip", "knee", "ankle")
            indices = [i for i, name in enumerate(env._names) if name.startswith(side)
                and any(part in name for part in parts)]
            # Endpoint fitting drives tiny Cartesian corrections at full rate,
            # then cannot brake the accepted history before overshooting.
            error = target[indices] - np.asarray(env.q_ref)[env._qi][indices]
            action[indices] = np.clip(8. * error, -1., 1.)
        if env.goal is not None and env.goal[0].is_hand:
            release = self.releases[self._index]
            if release is not None and self.time(env) >= release:
                action[-1] = 1. if env._released else -1.
        return action.astype(np.float32)

    def nominal_action(self, env):
        """Cheap guide velocity only. No world Jacobian or pose-error teacher."""
        if self.event_guidance:
            now, _ = self._target(env)
            future, _ = self._target(env, env.spec.policy_period_s)
            return np.r_[np.clip(2. * (future - now) / env.spec.policy_period_s, -1., 1.), 0.].astype(np.float32)
        now = self.time(env)
        future = self.time(env, env.spec.policy_period_s)
        rate = (self.sample(self.positions, future) - self.sample(self.positions, now)) / env.spec.policy_period_s
        return np.r_[np.clip(2. * rate, -1., 1.), 0.].astype(np.float32)

    @property
    def foot_transit_diagnostics(self):
        plan = getattr(self, "_foot_transit", None)
        return None if plan is None else deepcopy(plan["diagnostics"])

    def prepare_foot_transit(self, env):
        """Cache ONE scalar lift, using scratch FK only, never source admission.

        Only world-fixed STEP boxes with horizontal tops are supported. Sampled
        swept projected boxes are conservative in the hold plane, but are not a
        continuous rotation/tracking certificate. Guide arrays and the landing
        endpoint are never modified.
        """
        import mujoco
        from .contact_geometry import canonical_geometry
        from .foot_realism import shoe_plane_clearance
        from .schema import Affordance, SourceType
        from .single_hand import minimum_jerk
        if self.foot_transit_clearance_m is None or env.goal is None or not env.goal[0].is_foot:
            return None
        _validate_foot_transit(self.foot_transit_clearance_m, self.foot_transit_lift_limit_m)
        moving, target = env.goal
        source = getattr(env, "_sources", env.scene.start_configuration)[moving]
        index = min(getattr(env, "_move_index", 0), env._task_moves - 1)
        phases = {e["phase"]: e["time_s"] for e in self.events[index] if "phase" in e}
        try:
            lift, raised, landing, load = (float(phases[p]) for p in ("LIFT", "THREE_POINT", "LANDING", "LOAD"))
        except (KeyError, TypeError, ValueError):
            raise ValueError("Foot transit requires recorded LIFT/THREE_POINT/LANDING/LOAD phases") from None
        if not np.isfinite((lift, raised, landing, load)).all() or not lift < raised < landing < load:
            raise ValueError("Foot transit phase order is unresolved")
        if load - lift > 40.:
            raise ValueError("Foot transit corridor exceeds 4096-sample construction bound")
        count = int(np.ceil((load - lift) / .01)) + 1
        if not 2 <= count <= 4093:
            raise ValueError("Foot transit corridor exceeds 4096-sample construction bound")
        times = np.unique(np.r_[np.linspace(lift, load, count), raised, landing])
        model, name = env.model, moving.value.lower()
        world, base = mujoco.MjData(model), mujoco.MjData(self.base_model)
        mujoco.mj_kinematics(model, world)
        shoe = model.geom(name + "_geom").id
        if model.geom_type[shoe] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Foot transit requires a rigid box shoe")
        size = model.geom_size[shoe].copy()
        offset = world.geom_xmat[shoe].reshape(3, 3).T @ (world.geom_xpos[shoe] - world.site(name + "_site").xpos)
        nominal = target if self.nominal_target_ids is None else self.nominal_target_ids[index]
        mujoco.mj_kinematics(self.base_model, base)
        shift = world.site("site_step_" + target).xpos - base.site("site_step_" + nominal).xpos
        source_frame = canonical_geometry(env.scene.region(source))
        centers, rotations = [], []
        for t in times:
            pose = self.sample(self.full_pose, t)
            norm = np.linalg.norm(pose[3:7])
            if not np.isfinite(norm) or norm <= 1e-12:
                raise ValueError("Foot transit guide quaternion is unresolved")
            pose[3:7] /= norm
            base.qpos[:] = pose
            mujoco.mj_kinematics(self.base_model, base)
            position = base.site(name + "_site").xpos.copy()
            rotation = base.geom(name + "_geom").xmat.reshape(3, 3).copy()
            if self.source_clearance > 0.:
                normal = np.asarray(source_frame.foot_surface_frame.normal)
                height = float(normal @ (position - source_frame.foot_frame.position))
                position += max(0., self.source_clearance - height) * normal
            blend, _ = minimum_jerk(t - lift, load - lift)
            centers.append(position + blend * shift + rotation @ offset)
            rotations.append(rotation)
        centers, rotations = np.asarray(centers), np.asarray(rotations)
        if not np.isfinite(centers).all() or not np.isfinite(rotations).all():
            raise ValueError("Foot transit guide geometry is nonfinite")
        rise = np.array([minimum_jerk(t - lift, raised - lift)[0] for t in times])
        clearance = float(self.foot_transit_clearance_m)
        peak, obstacles, rows, constraints = 0., [], [], []
        for region in env.scene.contact_regions:
            if region.id in (source, target) or Affordance.STEP not in region.affordances:
                continue
            if region.source_type != SourceType.HOLD:
                raise ValueError("Foot transit supports physical STEP boxes only")
            geom = model.geom("geom_" + region.id).id
            rotation = world.geom_xmat[geom].reshape(3, 3)
            center, half = world.geom_xpos[geom].copy(), model.geom_size[geom].copy()
            if (model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX
                    or model.body_weldid[model.geom_bodyid[geom]] != 0
                    or not np.allclose(rotation[:, 2], (0., 0., 1.), rtol=0., atol=1e-10)):
                raise ValueError("Foot transit supports fixed STEP boxes with horizontal tops only")
            local = (centers - center) @ rotation
            extent = np.abs(np.einsum("ij,njk->nik", rotation.T, rotations)) @ size
            low, high = local - extent, local + extent
            crossed = np.all(np.minimum(low[:-1, :2], low[1:, :2]) <= half[:2] + clearance, axis=1) & np.all(
                np.maximum(high[:-1, :2], high[1:, :2]) >= -half[:2] - clearance, axis=1)
            mask = np.r_[crossed, False] | np.r_[False, crossed]
            if not mask.any():
                continue
            gap = shoe_plane_clearance(centers, rotations, size, center + half[2] * rotation[:, 2], rotation[:, 2])
            deficit = np.maximum(0., clearance - gap[mask])
            if np.any((rise[mask] <= 1e-12) & (deficit > 0.)):
                raise ValueError("Foot transit needs lift before its recorded lift phase")
            peak = max(peak, float(np.max(deficit / np.maximum(rise[mask], 1e-12))))
            displacement = local[-1, :2] - local[0, :2]
            axes = [a for a in range(2) if abs(displacement[a]) > 1e-9 and
                np.sign(displacement[a]) * local[-1, a] - extent[-1, a] > half[a] + clearance]
            if not axes:
                raise ValueError("Foot transit cannot pass the full shoe beyond an intervening STEP box")
            axis = max(axes, key=lambda a: abs(displacement[a]))
            direction = np.sign(displacement[axis]) * rotation[:, axis]
            obstacles.append(dict(direction=direction, far_edge=float(direction @ center + half[axis])))
            constraints.append((gap[mask], rise[mask]))
            rows.append(dict(id=region.id, crossing_start_s=float(times[mask][0]),
                crossing_end_s=float(times[mask][-1]), minimum_unlifted_clearance_m=float(np.min(gap[mask])),
                exit_direction_xyz=direction.tolist()))
        if peak > self.foot_transit_lift_limit_m:
            raise ValueError("Foot transit required lift exceeds foot_transit_lift_limit_m")
        for row, (gap, weight) in zip(rows, constraints):
            row["minimum_planned_clearance_m"] = float(np.min(gap + peak * weight))
        earliest = max([raised] + [r["crossing_end_s"] + self.tempo * env.spec.policy_period_s for r in rows])
        latest = landing - max(load - landing, 2. * self.tempo * env.spec.policy_period_s)
        if peak > 0. and earliest > latest:
            raise ValueError("Foot transit has no measured-exit fade window before LANDING")
        diagnostics = dict(source_version=FOOT_TRANSIT_VERSION, limb=moving.value, source_id=source, target_id=target,
            clearance_m=clearance,
            lift_limit_m=float(self.foot_transit_lift_limit_m), peak_lift_m=peak, sample_count=len(times),
            sample_period_max_s=.01, continuous_certified=False, obstacles=rows,
            phase_times_s=dict(lift=lift, raised=raised, landing=landing, load=load),
            fade_not_before_s=earliest, latest_fade_start_s=latest,
            fade_start_s=None, measured_passed=False, last_lift_m=0.)
        self._foot_transit = dict(owner=env, model=model, scene=env.scene, goal=env.goal, index=index,
            source=source, reference=env.reference, shoe=shoe, size=size, peak=peak, obstacles=obstacles,
            lift=lift, raised=raised, landing=landing, earliest=earliest, latest=latest,
            fade_start=None, last_time=None, diagnostics=diagnostics)
        return self.foot_transit_diagnostics

    def _foot_transit_lift(self, env, time):
        import mujoco
        from .single_hand import minimum_jerk
        plan = self._foot_transit
        index = min(getattr(env, "_move_index", 0), env._task_moves - 1)
        if (plan is None or plan["owner"] is not env or plan["model"] is not env.model
                or plan["scene"] is not env.scene or plan["goal"] != env.goal or plan["index"] != index):
            self.prepare_foot_transit(env)
            plan = self._foot_transit
        if plan["reference"] is not env.reference:
            plan.update(reference=env.reference, fade_start=None, last_time=None)
            plan["diagnostics"].update(fade_start_s=None, measured_passed=False, last_lift_m=0.)
        if plan["peak"] == 0.:
            return 0.
        now = self.time(env)
        if plan["last_time"] is not None and now < plan["last_time"] - 1e-12:
            raise ValueError("Foot transit guide clock moved backwards")
        plan["last_time"] = now
        # Only actual qpos supplies exit evidence, never the future goal, accepted
        # reference or scratch candidate used by the Cartesian correction.
        measured = mujoco.MjData(env.model)
        measured.qpos[:] = env.data.qpos
        mujoco.mj_kinematics(env.model, measured)
        center = measured.geom_xpos[plan["shoe"]]
        rotation = measured.geom_xmat[plan["shoe"]].reshape(3, 3)
        passed = all(float(o["direction"] @ center - np.abs(o["direction"] @ rotation) @ plan["size"])
            > o["far_edge"] + self.foot_transit_clearance_m for o in plan["obstacles"])
        plan["diagnostics"]["measured_passed"] = passed
        if plan["fade_start"] is None:
            if now > plan["latest"] + 1e-12:
                raise ValueError("Measured full shoe missed the foot transit fade deadline")
            if passed and now >= plan["earliest"]:
                plan["fade_start"] = now
                plan["diagnostics"]["fade_start_s"] = now
        elif not passed:
            raise ValueError("Measured shoe reentered a transit obstacle during descent")
        if plan["fade_start"] is None:
            weight, _ = minimum_jerk(time - plan["lift"], plan["raised"] - plan["lift"])
        else:
            weight, _ = minimum_jerk(time - plan["fade_start"], plan["landing"] - plan["fade_start"])
            weight = 1. - weight
        height = plan["peak"] * weight
        plan["diagnostics"]["last_lift_m"] = height
        return height

    def correct_world_targets(self, env, target, time):
        """One local Jacobian correction, NOT IK admission or root actuation.

        Guide world tasks use the BASE model, so a changed morphology does not
        relocate holds or scale world goals. Both FK states are owned scratch.
        The native root, joints, fatigue and accepted reference are untouched.
        """
        self._require_rebased_source(env)
        import mujoco
        from .contact_ik import _rotation_error
        from .contact_geometry import canonical_geometry
        from .single_hand import minimum_jerk
        # The support body's nominal extension is already coupled to both
        # planted limbs. Correcting it at the measured root cancels the push.
        # Only the swing limb, or the actually detached arm still needing peel.
        peel = (self.event_guidance and env.goal is not None and env.goal[0].is_hand
            and env._released and not env._separated and not env.manager.is_attached(env.goal[0]))
        if env.goal is None or not env._separated and not peel:
            return target.copy()
        model = env.model
        if not peel:
            desired = self.sample(self.full_pose, time)
            desired[3:7] /= np.linalg.norm(desired[3:7])
            self.base_data.qpos[:] = desired
            self.base_data.eq_active[:] = False
            mujoco.mj_forward(self.base_model, self.base_data)
        candidate = mujoco.MjData(model)
        candidate.qpos[:] = env.data.qpos
        candidate.qpos[env._qi] = target
        for name in ("waist_yaw", "waist_pitch", "waist_roll"):
            q = int(model.joint(name).qposadr[0])
            candidate.qpos[q] = env.data.qpos[q]
        candidate.eq_active[:] = False
        tasks = [env.goal[0]]
        joint_ids = []
        errors, jacobians = [], []
        for limb in tasks:
            side = "left" if limb.value.startswith("LEFT") else "right"
            suffixes = (("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist") if limb.is_hand
                else ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
            joint_ids.extend(model.joint(side + "_" + suffix).id for suffix in suffixes)
        vi, qi = model.jnt_dofadr[joint_ids], model.jnt_qposadr[joint_ids]
        refining = (self.refine_hand and env.goal[0].is_hand
            or self.refine_tail and env.goal[0].is_foot and env._move_index > 0 and env._separated)
        if refining:
            candidate.qpos[qi] = np.asarray(env.q_ref)[qi]
        mujoco.mj_forward(model, candidate)
        for limb in tasks:
            name = limb.value.lower()
            site = candidate.site(name + "_site")
            rotation = (site.xmat if limb.is_hand else candidate.geom(name + "_geom").xmat).reshape(3, 3)
            if peel:
                source = canonical_geometry(env.scene.region(env._sources[limb])).hand_frame
                goal_position = np.asarray(source.position) + .01 * np.asarray(source.normal)
                goal_rotation = np.asarray(source.rotation)
            else:
                goal_site = self.base_data.site(name + "_site")
                goal_rotation = (goal_site.xmat if limb.is_hand else self.base_data.geom(name + "_geom").xmat).reshape(3, 3)
                goal_position = goal_site.xpos.copy()
            if limb.is_foot and self.source_clearance > 0.:
                source = canonical_geometry(env.scene.region(env._sources[limb]))
                normal = np.asarray(source.foot_surface_frame.normal)
                height = float(normal @ (goal_position - source.foot_frame.position))
                goal_position += max(0., self.source_clearance - height) * normal
            if limb.is_foot and self.landing_load:
                load_start = next(e["time_s"] for e in self.events[self._index] if e.get("phase") == "LOAD")
                b, _ = minimum_jerk(time - load_start, .2)
                normal = canonical_geometry(env.scene.region(env.goal[1])).foot_surface_frame.normal
                goal_position -= .0004 * b * np.asarray(normal)
            if not peel:
                prefix = "site_" if limb.is_hand else "site_step_"
                nominal_ids = getattr(self, "nominal_target_ids", None)
                nominal_id = env.goal[1] if nominal_ids is None else nominal_ids[self._index]
                # The pinned guide model need not contain the newly selected ID.
                world_shift = candidate.site(prefix + env.goal[1]).xpos - self.base_data.site(prefix + nominal_id).xpos
                if np.any(world_shift):
                    begin = self.releases[self._index] if limb.is_hand else next(
                        e["time_s"] for e in self.events[self._index] if e.get("phase") == "LIFT")
                    end = self.captures[self._index] if limb.is_hand else next(
                        e["time_s"] for e in self.events[self._index] if e.get("phase") == "LOAD")
                    blend, _ = minimum_jerk(time - begin, max(end - begin, .02))
                    goal_position += blend * world_shift
            if limb.is_foot and getattr(self, "foot_transit_clearance_m", None) is not None:
                height = self._foot_transit_lift(env, time)
                if height > 0.:
                    goal_position[2] += height
            if limb.is_hand and not peel:
                capture = self.captures[self._index]
                if capture is not None:
                    b, _ = minimum_jerk(time - (capture - .4), .4)
                    canonical = canonical_geometry(env.scene.region(env.goal[1])).hand_frame
                    goal_position = (1. - b) * goal_position + b * np.asarray(canonical.position)
                    if b >= 1.:
                        goal_rotation = np.asarray(canonical.rotation)
                if env._separated and not env._acquired:
                    # Keep a newly free palm out of the old source surface.
                    # Fade before the new hold: its strict capture gate is unchanged.
                    source = canonical_geometry(env.scene.region(env._sources[limb])).hand_frame
                    normal = np.asarray(source.normal)
                    delta = goal_position - source.position
                    height = float(normal @ delta)
                    measured = mujoco.MjData(model)
                    measured.qpos[:] = env.data.qpos
                    mujoco.mj_kinematics(model, measured)
                    actual_delta = measured.site(name + "_site").xpos - source.position
                    tangent = float(np.linalg.norm(actual_delta - float(normal @ actual_delta) * normal))
                    margin, fade_start, fade_end = .015, .04, .08
                    if self.refine_hand:
                        proxy = model.geom(name + "_geom").id
                        proxy_rotation = measured.geom_xmat[proxy].reshape(3, 3)
                        extent = float(np.abs(normal @ proxy_rotation) @ model.geom_size[proxy])
                        behind = float(normal @ (measured.site(name + "_site").xpos - measured.geom_xpos[proxy])) + extent
                        margin += max(0., behind)
                        target_delta = np.asarray(canonical_geometry(env.scene.region(env.goal[1])).hand_frame.position) - source.position
                        target_tangent = float(np.linalg.norm(target_delta - float(normal @ target_delta) * normal))
                        source_proxy = model.geom("geom_" + env._sources[limb]).id
                        safe_span = float(model.geom_rbound[proxy] + model.geom_rbound[source_proxy])
                        fade_start = min(safe_span, max(0., target_tangent - .02))
                        fade_end = max(fade_start + .005, target_tangent - .005)
                    fade, _ = minimum_jerk(tangent - fade_start, fade_end - fade_start)
                    goal_position += max(0., margin * (1. - fade) - height) * normal
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, candidate, jp, jr, model.site(name + "_site").id)
            basis = rotation[:, :2].T if limb.is_hand else np.eye(3)
            errors.extend((goal_position - site.xpos, .12 * basis @ _rotation_error(rotation, goal_rotation, limb.is_hand)))
            jacobians.extend((jp[:, vi], .12 * basis @ jr[:, vi]))
        matrix, error = np.vstack(jacobians), np.concatenate(errors)
        delta = np.linalg.solve(matrix.T @ matrix + 1e-6 * np.eye(len(vi)), matrix.T @ error)
        delta *= min(1., .10 / max(np.max(np.abs(delta)), 1e-12))
        corrected = target.copy()
        motor_indices = {int(q): i for i, q in enumerate(env._qi)}
        for q, change in zip(qi, delta):
            if refining:
                corrected[motor_indices[int(q)]] = candidate.qpos[q] + change
            else:
                corrected[motor_indices[int(q)]] += change
        return corrected

    def feedforward(self, env, endpoint):
        if self.support_feedback:
            return self.feedback(env, endpoint)
        values = self.sample(self.ff, self.time(env))
        return dict(zip(env._names, values))

    def feedback(self, env, endpoint):
        from .motion_support import estimate_support_torques
        from .single_hand import minimum_jerk
        moving, target = env.goal
        time = self.time(env)
        snapshot = env.manager.foot_sensor.measure(env.model, endpoint, env.scene, fresh=False)
        actual = {l: h for l, h in env.manager.contact_configuration().items() if l.is_hand}
        for limb, hold in env._contacts.items():
            if limb.is_foot and limb != moving and env._valid_foot(snapshot[limb], hold):
                actual[limb] = hold
        base = {l: h for l, h in actual.items() if l != moving}
        def estimate(contacts):
            points = {l: np.mean([c.point for c in snapshot[l].contacts if c.admissible and c.region_id == h], axis=0)
                for l, h in contacts.items() if l.is_foot}
            return estimate_support_torques(env.model, env.scene, env.profile, endpoint.qpos, contacts,
                foot_points=points, **env.manager._capacity_kwargs(contacts), allocation_mode="constrained")["torques_Nm"]
        if moving.is_foot:
            source = env._sources[moving]
            if not env._separated and env._valid_foot(snapshot[moving], source):
                phases = {e["phase"]: e["time_s"] for e in self.events[self._index] if "phase" in e}
                b, _ = minimum_jerk(time - phases["UNLOAD"], phases["LIFT"] - phases["UNLOAD"])
                four = {**base, moving: source}
            elif env._separated and (env._valid_foot(snapshot[moving], target) or self.landing_load and any(
                    c.region_id == target and c.admissible for c in snapshot[moving].contacts)):
                # A real low-force touchdown may request loading. It is NOT
                # credited as >5 N support/acquisition by the native owner.
                if self._touch_index != env._move_index:
                    self._touch_index, self._touch_start = env._move_index, float(env.data.time)
                since = self._touch_start if self.landing_load else env._support_times[moving]
                load = 0. if since is None else max(0., float(env.data.time) - since)
                b, _ = minimum_jerk(load, 2.)
                four = {**base, moving: target}
                low = estimate(base)
                if b <= 0.:
                    return low
                high = estimate(four)
                return {n: (1. - b) * low[n] + b * high[n] for n in env._names}
            else:
                self._touch_start, self._touch_index = None, None
                return estimate(base)
        else:
            if not env.manager.is_attached(moving):
                return estimate(base)
            four = {**base, moving: actual[moving]}
            if env._released:
                return estimate(four)
            phases = {e["phase"]: e["time_s"] for e in self.events[self._index] if "phase" in e}
            b, _ = minimum_jerk(time - phases["LOAD_TRANSFER"], phases["RELEASE_CLEARANCE"] - phases["LOAD_TRANSFER"])
        if b <= 0.:
            return estimate(four)
        low = estimate(base)
        if b >= 1.:
            return low
        high = estimate(four)
        return {n: (1. - b) * high[n] + b * low[n] for n in env._names}
