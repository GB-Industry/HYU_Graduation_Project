"""CPU MuJoCo reference for explicit, guarded hand grips and unilateral feet."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import mujoco
import numpy as np

from .contact import CAPTURE_DISTANCE
from .grasp import MAX_HELD_SURFACE_DISTANCE
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from .unified_body import Variant
from .unified_contact import ContactModel, ContactSample, forefoot_bands, grip_update

__all__ = ["CaptureCandidate", "ContactEpoch", "NativeContactEnv", "NativeContactStep", "ReleaseReason"]

_EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
_SITE = int(mujoco.mjtObj.mjOBJ_SITE)
_CONTACT_ROWS = {
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
    int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC),
}


class ReleaseReason(IntEnum):
    NONE = 0
    COMMAND = 1
    STRUCTURAL = 2
    CAPACITY = 3
    DIRECTION = 4


@dataclass(frozen=True)
class CaptureCandidate:
    """Geometry of the requested pair before activation (metres, m/s)."""

    distance_m: float
    site_gap_m: float | None
    point_world: np.ndarray
    normal_world: np.ndarray
    relative_velocity_world: np.ndarray
    alignment: float
    eligible: bool


@dataclass(frozen=True)
class ContactEpoch:
    """Detached measurement of one solve. Limb order is LH, RH, LF, RF.

    ``contacts`` is indexed by [limb, hold] (toe/heel/inside/outside last for
    ``regions_N``). Points are normal-force-weighted centroids; frame rows are
    from the strongest admissible point, with row 0 pointing toward the limb.
    ``collision_world`` sums all assembled collision forces on each limb for
    that pair, even rows that fail the physical sample guards. ``equality_world``
    acts on the hand, whereas ``load_world`` acts on its bound hold.
    """

    time_s: float
    contacts: ContactSample
    collision_world: np.ndarray
    foot_support: np.ndarray
    hand_hold: np.ndarray
    equality_world: np.ndarray
    load_world: np.ndarray
    pull_world: np.ndarray
    force_aligned_N: np.ndarray
    grip_valid: np.ndarray
    loaded_pairs: frozenset[frozenset[int]]
    manifold_count: np.ndarray

    @property
    def equality_N(self) -> np.ndarray:
        return np.linalg.norm(self.equality_world, axis=-1)


@dataclass(frozen=True)
class NativeContactStep:
    """One physics interval and its decisions, in left/right hand order.

    ``endpoint`` measures the same links as ``applied`` before automatic
    release. ``current`` is the endpoint with all releases applied. Candidate
    geometry is None when not evaluated; rejected trials are not releases.
    """

    applied: ContactEpoch
    endpoint: ContactEpoch
    current: ContactEpoch
    candidate: tuple[CaptureCandidate | None, CaptureCandidate | None]
    acquired: np.ndarray
    trial_reason: np.ndarray
    release_reason: np.ndarray
    stamina: np.ndarray
    violation_s: np.ndarray
    cooldown_s: np.ndarray


class NativeContactEnv:
    """One independently compiled CPU session; call ``step`` to advance it.

    Reset uses XML defaults for omitted qpos/qvel and starts detached, with
    full stamina. It does not attach the layout's declared start contacts.
    Do not step the live ``data`` externally or write its equality flags.
    """

    def __init__(self, contact_model: ContactModel, qpos=None, qvel=None):
        self.contact_model = contact_model
        self.model = mujoco.MjModel.from_xml_string(contact_model.xml)
        self.data = mujoco.MjData(self.model)
        self._trial = mujoco.MjData(self.model)
        self._initial_eq_data = self.model.eq_data.copy()
        self.rules = contact_model.rules
        self.dt = float(self.model.opt.timestep)
        self._directional = Variant(contact_model.variant) is Variant.DIRECTIONAL
        self._n_holds = len(contact_model.hold_ids)
        # Row attribution uses physical colliders, which can differ from the
        # anatomical limb frames used below. Legacy rigs use one geom for both.
        colliders = getattr(contact_model, "collision_geoms", contact_model.limb_geoms)
        self._limbs = {int(geom): i for i, geom in enumerate(colliders)}
        self._holds = {int(geom): i for i, geom in enumerate(contact_model.hold_geoms) if geom >= 0}
        self.reset(qpos, qvel)

    @staticmethod
    def _vector(value, size, name):
        result = np.array(value, dtype=float, copy=True)
        if result.shape != (size,) or not np.isfinite(result).all():
            raise ValueError(f"{name} must contain {size} finite values")
        return result

    def reset(self, qpos=None, qvel=None) -> ContactEpoch:
        """Clear anchors, controls, solver history and grip clocks; return the initial solve."""
        m, d = self.model, self.data
        pos = self._vector(qpos, m.nq, "qpos") if qpos is not None else None
        vel = self._vector(qvel, m.nv, "qvel") if qvel is not None else None
        if pos is not None:
            for joint in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
                i = m.jnt_qposadr[joint]
                if not np.isclose(np.linalg.norm(pos[i+3:i+7]), 1., rtol=0., atol=1e-6):
                    raise ValueError("free-root quaternions must be unit length")
        mujoco.mj_resetData(m, d)
        if pos is not None:
            d.qpos[:] = pos
        if vel is not None:
            d.qvel[:] = vel
        m.eq_data[:] = self._initial_eq_data
        d.eq_active[:] = False
        self._active_eq = np.full(2, -1, dtype=int)
        self.stamina = np.ones(2)
        self.violation_s = np.zeros(2)
        self.cooldown_s = np.zeros(2)
        self.release_reason = np.zeros(2, dtype=int)
        self.last_step = None
        self._forward()
        self.telemetry = self._measure(d, d.time, self._active_eq, d.qvel)
        return self.telemetry

    def _forward(self):
        d = self.data
        warnings = d.warning.number.copy()
        mujoco.mj_forward(self.model, d)
        if np.any(d.warning.number != warnings) or not np.isfinite(d.qacc).all():
            raise RuntimeError("Invalid MuJoCo forward solve; reset the session")

    def _pair_velocity(self, d, limb, hold, point, qvel, other_point=None):
        cm = self.contact_model
        a, b = np.empty((2, 3, self.model.nv))
        mujoco.mj_jac(self.model, d, a, None, point, int(cm.limb_bodies[limb]))
        other = int(self.model.geom_bodyid[cm.hold_geoms[hold]])
        mujoco.mj_jac(self.model, d, b, None, point if other_point is None else other_point, other)
        return (a - b) @ qvel

    def _distance(self, d, hand, hold):
        cm = self.contact_model
        return mujoco.mj_geomDistance(self.model, d, int(cm.limb_geoms[hand]),
                                      int(cm.hold_geoms[hold]), 1., None)

    @staticmethod
    def _assembled(d, contact_id, contact):
        row = contact.efc_address
        return (0 <= row < d.nefc and d.efc_id[row] == contact_id
                and d.efc_type[row] in _CONTACT_ROWS)

    def _candidate(self, d, hand, hold):
        cm, r = self.contact_model, self.rules
        distance = self._distance(d, hand, hold)
        site_gap = None
        if self._directional:
            geoms = {int(cm.limb_geoms[hand]), int(cm.hold_geoms[hold])}
            matching = [c for i, c in enumerate(d.contact)
                        if {int(c.geom1), int(c.geom2)} == geoms and c.dist <= 0.
                        and self._assembled(d, i, c)]
            if not matching:
                return None
            contact = min(matching, key=lambda c: c.dist)
            point = contact.pos.copy()
            normal = contact.frame[:3].copy()
            if contact.geom1 == cm.limb_geoms[hand]:
                normal *= -1.
            facing = d.site_xmat[cm.capture_sites[hand]].reshape(3, 3)[:, 2]
            velocity = self._pair_velocity(d, hand, hold, point, d.qvel)
            geometry_ok = (-r.max_penetration_m < contact.dist <= 0.
                           and distance <= 0. and velocity @ normal <= 1e-12)
        else:
            site, goal = cm.limb_sites[hand], cm.hold_sites[hand, hold]
            if site < 0 or goal < 0:
                return None
            point = d.site_xpos[site].copy()
            target = d.site_xpos[goal]
            site_gap = float(np.linalg.norm(point - target))
            normal = d.site_xmat[goal].reshape(3, 3)[:, 2].copy()
            facing = -d.site_xmat[site].reshape(3, 3)[:, 2]
            velocity = self._pair_velocity(d, hand, hold, point, d.qvel, target)
            geometry_ok = site_gap <= CAPTURE_DISTANCE + 1e-12 and distance <= CAPTURE_DISTANCE + 1e-12
        alignment = float(-facing @ normal)
        eligible = (geometry_ok and distance > -r.max_penetration_m
                    and alignment >= r.approach_cos
                    and np.linalg.norm(velocity) <= r.approach_speed_mps + 1e-12
                    and np.isfinite([distance, alignment, *point, *normal, *velocity]).all())
        return CaptureCandidate(float(distance), site_gap, point, normal, velocity, alignment, bool(eligible))

    def _measure(self, d, time_s, active_eq, qvel):
        cm, m = self.contact_model, self.model
        shape = (4, self._n_holds)
        point, local, normal, force, collision = np.zeros((5, *shape, 3))
        frame = np.zeros((*shape, 3, 3))
        fn, ft, slip, peak, loaded_slip = np.zeros((5, *shape))
        count = np.zeros(shape, dtype=np.int32)
        manifold = np.zeros(shape, dtype=np.int32)
        regions = np.zeros((*shape, 4))
        forefoot = np.zeros((*shape, 3)) if getattr(cm, "shoe", "stock") == "toe-v1" else None
        pair_valid = np.ones(shape, dtype=bool)
        support_load = np.zeros(shape)
        loaded_pairs = set()
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
            limb, hold = self._limbs.get(c.geom1), self._holds.get(c.geom2)
            sign = -1.
            if limb is None or hold is None:
                limb, hold = self._limbs.get(c.geom2), self._holds.get(c.geom1)
                sign = 1.
            if limb is not None and hold is not None:
                manifold[limb, hold] += 1
            if not self._assembled(d, i, c):
                continue
            mujoco.mj_contactForce(m, d, i, wrench)
            if not np.isfinite(wrench).all():
                raise RuntimeError("Nonfinite contact wrench")
            if np.linalg.norm(wrench[:3]) > FORCE_TOLERANCE:
                loaded_pairs.add(frozenset((int(c.geom1), int(c.geom2))))
            if limb is None or hold is None:
                continue
            key = limb, hold
            basis = c.frame.reshape(3, 3)
            f_world = sign * (basis.T @ wrench[:3])
            f_normal, f_tangent = wrench[0], np.linalg.norm(wrench[1:3])
            if (not np.isfinite([*wrench, *c.frame, *c.pos, c.dist, *f_world]).all()
                    or f_normal < -FORCE_TOLERANCE):
                pair_valid[key] = False
                continue
            collision[key] += f_world
            if f_normal <= 0.:
                continue
            n = sign * basis[0]
            frame_geom = cm.limb_geoms[limb]
            rotation = d.geom_xmat[frame_geom].reshape(3, 3)
            p_local = rotation.T @ (c.pos - d.geom_xpos[frame_geom])
            velocity = self._pair_velocity(d, limb, hold, c.pos, qvel)
            speed = np.linalg.norm(velocity - (velocity @ n) * n)
            if not np.isfinite([speed, *p_local]).all():
                pair_valid[key] = False
                continue
            loaded_slip[key] = max(loaded_slip[key], speed)
            if not -self.rules.max_penetration_m < c.dist <= 0.:
                continue
            if limb >= 2:
                mu = float(min(c.friction[:2]))
                friction_ok = f_tangent <= mu * f_normal + FORCE_TOLERANCE
                if self._directional:
                    friction_ok = (np.sum(np.abs(wrench[1:3]) / np.maximum(c.friction[:2], 1e-12))
                                   <= f_normal + FORCE_TOLERANCE)
                if (cm.stepable[hold] and np.isfinite(c.friction[:2]).all()
                        and rotation[:, 2] @ n >= MIN_NORMAL_ALIGNMENT
                        and cm.foot_normals[hold] @ n >= MIN_NORMAL_ALIGNMENT and friction_ok):
                    support_load[key] += f_normal
                    if forefoot is not None:
                        x, y = p_local[:2] / m.geom_size[frame_geom, :2]
                        forefoot[key] += f_normal * forefoot_bands(np, y, x if limb == 2 else -x)
                x, y, z = p_local / m.geom_size[frame_geom]
                if z <= -.8:
                    medial = x if limb == 2 else -x
                    regions[key] += f_normal * np.array([y >= .6, y <= -.6, medial >= .6, medial <= -.6])
            count[key] += 1
            fn[key] += f_normal
            ft[key] += f_tangent
            slip[key] = max(slip[key], speed)
            force[key] += f_world
            point[key] += f_normal * c.pos
            local[key] += f_normal * p_local
            if f_normal > peak[key]:
                peak[key] = f_normal
                frame[key] = basis * np.array([sign, 1., sign])[:, None]
                normal[key] = n
        denom = np.where(fn > 0., fn, 1.)[..., None]
        sample = ContactSample(point_world=point / denom, normal_world=normal, frame_world=frame,
                               force_world=force, normal_N=fn, tangent_N=ft, slip_mps=slip,
                               local_pos=local / denom, count=count, regions_N=regions, forefoot_N=forefoot)
        foot_support = (pair_valid[2:] & (support_load[2:] > MIN_FOOT_LOAD) & (loaded_slip[2:] <= MAX_SLIP_SPEED))

        hand_hold = np.full(2, -1, dtype=int)
        equality, load, pull = np.zeros((3, 2, 3))
        valid = np.zeros(2, dtype=bool)
        for hand, eq in enumerate(active_eq):
            if eq < 0:
                continue
            hold = hand_hold[hand] = int(cm.eq_holds[eq])
            rows = np.flatnonzero((d.efc_type[:d.nefc] == _EQ) & (d.efc_id[:d.nefc] == eq))
            if (not d.eq_active[eq] or rows.size != 3 or rows[-1] - rows[0] != 2
                    or not np.isfinite(d.efc_force[rows]).all() or not np.isfinite(d.efc_pos[rows]).all()):
                continue
            obj1 = m.eq_obj1id[eq]
            body1 = m.site_bodyid[obj1] if m.eq_objtype[eq] == _SITE else obj1
            equality[hand] = d.efc_force[rows] * (1. if body1 == cm.limb_bodies[hand] else -1.)
            load[hand] = -(equality[hand] + collision[hand, hold])
            pull[hand] = d.geom_xmat[cm.hold_geoms[hold]].reshape(3, 3) @ cm.pull_local[hold]
            gap = self._distance(d, hand, hold)
            valid[hand] = (pair_valid[hand, hold] and -self.rules.max_penetration_m < gap <= MAX_HELD_SURFACE_DISTANCE
                           and np.isfinite([*load[hand], *pull[hand]]).all()
                           and (not self._directional or np.linalg.norm(d.efc_pos[rows]) <= MAX_HELD_SURFACE_DISTANCE))
        return ContactEpoch(float(time_s), sample, collision, foot_support, hand_hold, equality, load,
                            pull, np.sum(load * pull, axis=-1), valid, frozenset(loaded_pairs), manifold)

    def _law_inputs(self, epoch):
        cm = self.contact_model
        active = epoch.hand_hold >= 0
        base = np.zeros(2)
        cone = np.full(2, -1.)
        base[active] = cm.capacity[epoch.hand_hold[active]]
        if self._directional:
            cone[active] = cm.cone_cos[epoch.hand_hold[active]]
            load, pull = epoch.load_world, epoch.pull_world
        else:
            load, pull = -epoch.equality_world, np.zeros((2, 3))
        return active, base, epoch.equality_N, load, pull, cone, epoch.grip_valid

    def _try_acquire(self, hand, eq, candidate, acquired):
        m, d, trial = self.model, self.data, self._trial
        proposed = self._active_eq.copy()
        proposed[hand] = eq
        anchors = m.eq_data[eq].copy()
        committed = False
        try:
            if self._directional:
                for i, body in enumerate((m.eq_obj1id[eq], m.eq_obj2id[eq])):
                    rotation = d.xmat[body].reshape(3, 3)
                    m.eq_data[eq, 3*i:3*i+3] = rotation.T @ (candidate.point_world - d.xpos[body])
            mujoco.mj_copyData(trial, m, d)
            trial.eq_active[eq] = True
            mujoco.mj_forward(m, trial)
            sample = self._measure(trial, d.time, proposed, trial.qvel)
            active, base, equality, load, pull, cone, valid = self._law_inputs(sample)
            if (np.any(trial.warning.number != d.warning.number)
                    or not np.isfinite(trial.qacc).all() or np.any(active & ~valid)):
                return ReleaseReason.STRUCTURAL
            magnitude = np.linalg.norm(load, axis=-1)
            if np.any(active & (np.maximum(equality, magnitude) > base * self.stamina)):
                return ReleaseReason.CAPACITY
            if self._directional:
                fresh = acquired.copy()
                fresh[hand] = True
                if np.any(fresh & (magnitude > self.rules.cone_min_load)
                          & (sample.force_aligned_N < cone * magnitude)):
                    return ReleaseReason.DIRECTION
            d.eq_active[eq] = True
            self._active_eq[hand] = eq
            committed = True
            return ReleaseReason.NONE
        finally:
            if not committed:
                m.eq_data[eq] = anchors

    def step(self, control, intent, target) -> NativeContactStep:
        """Apply one tick of motor controls and explicit hand intents.

        ``control`` is a finite vector in actuator order (limited controls are
        clipped to their compiled ranges). ``intent`` and ``target`` are integer
        pairs: -1/0/+1 means release/maintain/acquire, and target is a zero-based
        index into ``hold_ids`` or -1 for no target. An attached hand cannot
        switch grips in one tick. Trials are ordered left then right.
        """
        m, d, cm = self.model, self.data, self.contact_model
        ctrl = self._vector(control, m.nu, "control")
        intent, target = np.asarray(intent), np.asarray(target)
        for name, values, lo, hi in (("intent", intent, -1, 1), ("target", target, -1, self._n_holds - 1)):
            if (values.shape != (2,) or values.dtype.kind not in "iu"
                    or np.any(values < lo) or np.any(values > hi)):
                raise ValueError(f"{name} must be an integer pair in [{lo}, {hi}]")
        if not (np.isfinite(d.time) and all(np.isfinite(v).all() for v in
                (d.qpos, d.qvel, d.qacc_warmstart, d.qfrc_applied, d.xfrc_applied))):
            raise ValueError("Cannot step nonfinite native state; reset the session")
        if not np.array_equal(np.flatnonzero(d.eq_active), np.sort(self._active_eq[self._active_eq >= 0])):
            raise ValueError("Equality flags are session-owned; reset the session")

        limited = m.actuator_ctrllimited.astype(bool)
        d.ctrl[:] = ctrl
        d.ctrl[limited] = np.clip(ctrl[limited], *m.actuator_ctrlrange[limited].T)
        release = np.zeros(2, dtype=int)
        manual = (intent == -1) & (self._active_eq >= 0)
        d.eq_active[self._active_eq[manual]] = False
        self._active_eq[manual] = -1
        self.cooldown_s[manual] = self.rules.cooldown_s
        self.violation_s[manual] = 0.
        release[manual] = ReleaseReason.COMMAND

        candidates = [None, None]
        trial_reason = np.zeros(2, dtype=int)
        acquired = np.zeros(2, dtype=bool)
        request = (intent == 1) & (target >= 0) & (self._active_eq < 0) & (self.cooldown_s <= 1e-12)
        if request.any():
            self._forward()
            for hand in np.flatnonzero(request):
                hold = target[hand]
                eq = int(cm.eq_lookup[hand, hold])
                if eq < 0:
                    continue
                candidates[hand] = candidate = self._candidate(d, hand, hold)
                if candidate is None or not candidate.eligible:
                    continue
                trial_reason[hand] = self._try_acquire(hand, eq, candidate, acquired)
                acquired[hand] = trial_reason[hand] == ReleaseReason.NONE

        # mj_step leaves its applied forces and kinematics in data until the
        # next forward. Preserve the matching time and velocity as well.
        time_s, qvel, warnings = float(d.time), d.qvel.copy(), d.warning.number.copy()
        mujoco.mj_step(m, d)
        if (not np.isclose(d.time, time_s + self.dt, rtol=0., atol=1e-12)
                or np.any(d.warning.number != warnings)):
            raise RuntimeError("MuJoCo did not complete the expected tick; reset the session")
        applied = self._measure(d, time_s, self._active_eq, qvel)
        self._forward()
        endpoint = self._measure(d, d.time, self._active_eq, d.qvel)

        # Inspect both epochs from the SAME input clocks. Only the applied
        # reaction spends stamina; either epoch can break a grip or mark this
        # one interval directionally bad. Do not add the two timer updates.
        def inspect(epoch):
            return grip_update(np, self.rules, self.dt, self.stamina, self.violation_s,
                               self.cooldown_s, *self._law_inputs(epoch))

        stamina, a_violation, a_cooldown, a_reason, _ = inspect(applied)
        _, e_violation, e_cooldown, e_reason, _ = inspect(endpoint)
        automatic = np.minimum(np.where(a_reason > 0, a_reason, 5), np.where(e_reason > 0, e_reason, 5))
        broken = automatic < 5
        release[broken] = automatic[broken]
        self.stamina = stamina
        self.violation_s = np.where(broken, 0., np.maximum(a_violation, e_violation))
        self.cooldown_s = np.maximum(a_cooldown, e_cooldown)
        self.release_reason = release
        self.telemetry = endpoint
        if broken.any():
            d.eq_active[self._active_eq[broken]] = False
            self._active_eq[broken] = -1
            self._forward()
            self.telemetry = self._measure(d, d.time, self._active_eq, d.qvel)
        self.last_step = NativeContactStep(applied, endpoint, self.telemetry, tuple(candidates), acquired,
                                           trial_reason, release.copy(), self.stamina.copy(),
                                           self.violation_s.copy(), self.cooldown_s.copy())
        return self.last_step
