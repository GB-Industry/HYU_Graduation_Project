"""Batched unified contact research environment on MJX-Warp, no host hot path."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco.mjx.warp.types import GraphMode
import numpy as np

from .gpu_env import box_gap, sphere_box_gap
from .grasp import MAX_HELD_SURFACE_DISTANCE
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from .unified_body import Variant
from .unified_contact import ContactSample, decode_continuous, forefoot_bands, grip_update


class State(NamedTuple):
    data: object
    anchors: object
    active_eq: object
    stamina: object
    violation_s: object
    cooldown_s: object
    support_s: object
    bad: object


class Epoch(NamedTuple):
    contacts: ContactSample
    collision_world: object
    foot_support: object
    hand_hold: object
    equality_world: object
    load_world: object
    pull_world: object
    grip_valid: object
    bad: object
    loaded_other: object
    manifold_count: object
    landing: object = None
    tread_kinematics: object = None


class Step(NamedTuple):
    applied: Epoch
    endpoint: Epoch
    current: Epoch
    eligible: object
    acquired: object
    trial_reason: object
    release_reason: object


class WarpContactEnv:
    """Fixed-size worlds sharing geometry, never anchors or grip state.

    Inputs: actuator-ordered normalized controls [W,nu], two hand intents
    [W,2], and target hold indices [W,2] (-1 for none). This research owner
    does not claim compatibility with the legacy 25-motor reference mapper.
    """

    _SNAP_PHYSICS = ("qpos", "qvel", "ctrl", "time", "qacc_warmstart", "qfrc_applied", "xfrc_applied")
    _SNAP_CONTACT = ("anchors", "active_eq", "stamina", "violation_s", "cooldown_s", "support_s", "bad")

    def __init__(self, cm, nworld, *, graph_mode="warp", naconmax=None, njmax=128):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Unified Warp experiments require a GPU")
        if not isinstance(nworld, int) or not 1 <= nworld <= 4096:
            raise ValueError("world count must be 1..4096")
        if graph_mode not in ("warp", "staged"):
            raise ValueError("unknown Warp graph mode")
        self.cm, self.nworld, self.dt = cm, nworld, float(cm.native.opt.timestep)
        self.directional = cm.variant is Variant.DIRECTIONAL
        m = cm.native
        self.m = mjx.put_model(m, impl="warp", graph_mode=(GraphMode.WARP if graph_mode == "warp" else GraphMode.WARP_STAGED))
        pool = max(512, 48 * nworld) if naconmax is None else naconmax
        self.blank = mjx.make_data(m, impl="warp", naconmax=pool, njmax=njmax)
        if self.directional:
            self.forward = jax.vmap(lambda d, a: mjx.forward(self.m.replace(eq_data=a), d))
            self.physics = jax.vmap(lambda d, a: mjx.step(self.m.replace(eq_data=a), d))
        else:
            self.forward = jax.vmap(lambda d, _: mjx.forward(self.m, d))
            self.physics = jax.vmap(lambda d, _: mjx.step(self.m, d))
        self.world = jp.arange(nworld)[:, None]
        self.sizes, self.types = jp.asarray(m.geom_size), jp.asarray(m.geom_type)
        self.root = jp.asarray(m.body_rootid)
        self.body = jp.asarray(m.geom_bodyid)
        ancestors = np.zeros((m.nbody, m.nv), np.float32)
        for b in range(m.nbody):
            p = b
            while p:
                ancestors[b, m.dof_bodyid == p] = 1.
                p = int(m.body_parentid[p])
        self.ancestors = jp.asarray(ancestors)
        self.eff, self.holds = jp.asarray(cm.limb_geoms), jp.asarray(cm.hold_geoms)
        self.colliders = jp.asarray(cm.collision_geoms)
        self.lookup, self.eq_holds = jp.asarray(cm.eq_lookup), jp.asarray(cm.eq_holds)
        self.capacity, self.pull, self.cone = map(jp.asarray, (cm.capacity, cm.pull_local, cm.cone_cos))
        self.lower, self.upper = jp.asarray(m.actuator_ctrlrange).T
        self.contract = dict(abi="unified-contact-v1", model_sha256=cm.model_sha256,
                             variant=cm.variant.value, layout=cm.layout.name, profile=asdict(cm.profile),
                             dt=self.dt, rules=asdict(cm.rules), backend="mjx-warp", graph_mode=graph_mode,
                             matmul_precision="highest", pools=[pool, njmax], worlds=nworld,
                             hold_ids=list(cm.hold_ids), pull_local=cm.pull_local.tolist(), cone_cos=cm.cone_cos.tolist(),
                             source=cm.source.tolist(), destination=cm.destinations.tolist(), capacity=cm.capacity.tolist(),
                             mujoco=mujoco.__version__, jax=jax.__version__)
        self.contract["contract_sha256"] = hashlib.sha256(json.dumps(self.contract, sort_keys=True).encode()).hexdigest()
        self.step = jax.jit(self._step, static_argnames=("mode",))
        self._reset = jax.jit(self._reset)
        self._restore = jax.jit(self._restore)

    def save_snapshot(self, path, state):
        """Export a numeric physics snapshot; never overwrite an existing file."""
        arrays = {name: np.asarray(getattr(state.data, name)) for name in self._SNAP_PHYSICS}
        arrays.update({name: np.asarray(getattr(state, name)) for name in self._SNAP_CONTACT})
        if np.any(arrays["bad"]) or not all(np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("Cannot save invalid physics state")
        with open(path, "xb") as f:
            np.savez_compressed(f, contract_sha256=np.asarray(self.contract["contract_sha256"]), **arrays)

    def load_snapshot(self, path):
        """Reconstruct a fresh endpoint solve from a matching physics snapshot.

        This is not an optimizer checkpoint or a promise of bit-exact
        continuation across different GPUs, drivers, or solver builds.
        """
        n, m = self.nworld, self.cm.native
        spec = dict(qpos=(n, m.nq), qvel=(n, m.nv), ctrl=(n, m.nu), time=(n,),
                    qacc_warmstart=(n, m.nv), qfrc_applied=(n, m.nv), xfrc_applied=(n, m.nbody, 6),
                    anchors=(n, m.neq, 11), active_eq=(n, 2), stamina=(n, 2), violation_s=(n, 2),
                    cooldown_s=(n, 2), support_s=(n, 4, self.holds.size), bad=(n,))
        with np.load(path, allow_pickle=False) as f:
            if (set(f.files) != set(spec) | {"contract_sha256"} or f["contract_sha256"].shape != ()
                    or f["contract_sha256"].item() != self.contract["contract_sha256"]):
                raise ValueError("Unified physics snapshot contract mismatch")
            arrays = {name: f[name] for name in spec}
        for name, value in arrays.items():
            dtype = bool if name == "bad" else np.int32 if name == "active_eq" else np.float32
            if value.shape != spec[name] or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f"Invalid snapshot field: {name}")
        active = arrays["active_eq"]
        safe = np.clip(active, 0, m.neq - 1)
        if (np.any(active < -1) or np.any(active >= m.neq) or np.any(arrays["bad"])
                or np.any((active >= 0) & (self.cm.eq_hands[safe] != np.arange(2)))
                or not np.allclose(np.linalg.norm(arrays["qpos"][:, 3:7], axis=-1), 1., atol=1e-6, rtol=0.)
                or np.any((arrays["stamina"] < 0.) | (arrays["stamina"] > 1.))
                or any(np.any(arrays[k] < 0.) for k in ("time", "support_s", "violation_s", "cooldown_s"))
                or np.any(arrays["cooldown_s"] > self.cm.rules.cooldown_s + 1e-7)
                or np.any(arrays["violation_s"] > self.cm.rules.directional_patience_s + 1e-7)
                or np.any(arrays["ctrl"] < m.actuator_ctrlrange[:, 0]) or np.any(arrays["ctrl"] > m.actuator_ctrlrange[:, 1])):
            raise ValueError("Invalid persisted grip or integration state")
        return self._restore({name: jp.asarray(value) for name, value in arrays.items()})

    def _restore(self, arrays):
        with jax.default_matmul_precision("highest"):
            d = jax.vmap(lambda _: self.blank)(jp.arange(self.nworld))
            d = d.replace(eq_active=self._flags(arrays["active_eq"]),
                          **{name: arrays[name] for name in self._SNAP_PHYSICS})
            d = self.forward(d, arrays["anchors"])
            return State(d, *(arrays[name] for name in self._SNAP_CONTACT[:-1]), self._bad_solve(d))

    def reset(self, qpos=None, qvel=None):
        m = self.cm.native
        values = []
        for val, default in ((qpos, m.qpos0), (qvel, np.zeros(m.nv))):
            a = np.asarray(default if val is None else val, dtype=np.float32)
            if a.shape == default.shape:
                a = np.broadcast_to(a, (self.nworld, len(default)))
            if a.shape != (self.nworld, len(default)) or not np.isfinite(a).all():
                raise ValueError("reset requires finite coordinates in the compiled ABI")
            values.append(a)
        if not np.allclose(np.linalg.norm(values[0][:, 3:7], axis=1), 1., atol=1e-6, rtol=0.):
            raise ValueError("free-root quaternions must be unit length")
        return self._reset(*map(jp.asarray, values))

    def _reset(self, qpos, qvel):
        with jax.default_matmul_precision("highest"):
            eq = jp.full((self.nworld, 2), -1, jp.int32)
            anchors = jp.broadcast_to(self.m.eq_data, (self.nworld, *self.m.eq_data.shape))
            d = jax.vmap(lambda _: self.blank)(jp.arange(self.nworld)).replace(qpos=qpos, qvel=qvel)
            d = self.forward(d, anchors)
            return State(d, anchors, eq, jp.ones(eq.shape), jp.zeros(eq.shape), jp.zeros(eq.shape),
                         jp.zeros((self.nworld, 4, self.holds.size)), self._bad_solve(d))

    def gap(self, d, target, limbs):
        a, b = self.eff[limbs], self.holds[jp.maximum(target, 0)]
        c1, r1 = d.geom_xpos[:, a], d.geom_xmat[:, a]
        c2, r2 = d.geom_xpos[self.world, b], d.geom_xmat[self.world, b]
        sphere = sphere_box_gap(c1, r1, self.sizes[a], c2, self.sizes[b, 0])
        box = box_gap(c1, r1, self.sizes[a], c2, r2, self.sizes[b])
        return jp.where(target >= 0, jp.where(self.types[b] == 2, sphere, box), jp.inf)

    def _bad_solve(self, d):
        return (jp.any(d._impl.overflow != 0) | ~jp.isfinite(d.qpos).all(axis=1)
                | ~jp.isfinite(d.qvel).all(axis=1) | ~jp.isfinite(d.qacc).all(axis=1))

    def _rows(self, d):
        p = d._impl
        geom = jp.maximum(p.contact__geom, 0)
        w = jp.clip(p.contact__worldid, 0, self.nworld - 1)
        row = p.contact__efc_address[:, 0]
        valid = (jp.arange(len(w)) < p.nacon.reshape(-1)[0]) & (row >= 0) & (row < p.nefc[w])
        sign = jp.where(geom[:, 1, None] == self.colliders, 1., -1.)
        match = (geom[:, 0, None] == self.colliders) | (sign > 0.)
        other = jp.where(sign > 0., geom[:, 0, None], geom[:, 1, None])
        return p, w, row, valid, sign, match, other

    def _velocity(self, d, qvel, w, body1, body2, p1, p2):
        spatial = jp.einsum("bd,wdc,wd->wbc", self.ancestors, d.cdof, qvel)

        def point(body, p):
            s = spatial[w, body]
            return s[..., 3:] + jp.cross(s[..., :3], p - d.subtree_com[w, self.root[body]])

        return point(body1, p1) - point(body2, p2)

    def _candidate(self, d, target):
        hands = jp.arange(2)
        geom = self.holds[jp.maximum(target, 0)]
        hbody = jp.asarray(self.cm.limb_bodies[:2])
        distance = self.gap(d, target, hands)
        if self.directional:
            p, w, _, valid, sign, match, other = self._rows(d)
            index = jp.arange(len(w))[:, None]
            dist = p.contact__dist[:, None]
            mask = valid[:, None] & match[:, :2] & (other[:, :2] == geom[w]) & (dist <= 0.)
            deepest = jp.full((self.nworld, 2), jp.inf).at[w].min(jp.where(mask, dist, jp.inf))
            picked = jp.full((self.nworld, 2), len(w)).at[w].min(jp.where(mask & (dist == deepest[w]), index, len(w)))
            safe = jp.minimum(picked, len(w) - 1)
            point = p.contact__pos[safe]
            normal = p.contact__frame[safe, 0, :] * sign[safe, hands, None]
            facing = d.site_xmat[:, self.cm.capture_sites][..., 2]
            vel = self._velocity(d, d.qvel, self.world, hbody, self.body[geom], point, point)
            near = (picked < len(w)) & (deepest > -self.cm.rules.max_penetration_m) & (distance <= 0.)
            # FP32 cancellation at a still point is bounded independently of speed.
            near &= jp.sum(vel * normal, axis=-1) <= 1e-7
        else:
            goal = jp.asarray(self.cm.hold_sites[:2])[hands, jp.maximum(target, 0)]
            point = d.site_xpos[:, self.cm.limb_sites[:2]]
            target_pos = d.site_xpos[self.world, jp.maximum(goal, 0)]
            normal = d.site_xmat[self.world, jp.maximum(goal, 0), :, 2]
            facing = -d.site_xmat[:, self.cm.limb_sites[:2]][..., 2]
            vel = self._velocity(d, d.qvel, self.world, hbody, self.body[geom], point, target_pos)
            near = (goal >= 0) & (jp.linalg.norm(point - target_pos, axis=-1) <= .001) & (distance <= .001)
        eligible = (near & (target >= 0) & (distance > -self.cm.rules.max_penetration_m)
                    & (jp.sum(-facing * normal, axis=-1) >= self.cm.rules.approach_cos)
                    & (jp.linalg.norm(vel, axis=-1) <= self.cm.rules.approach_speed_mps))
        return point, eligible

    def measure(self, d, active_eq, qvel, *, preimpact=None):
        p, w, row, valid, sign, match, other = self._rows(d)
        shape = (self.nworld, 4, self.holds.size)
        dim = p.contact__dim
        ix = jp.clip(row[:, None] + jp.arange(4), 0, p.efc__force.shape[1] - 1)
        f = p.efc__force[w[:, None], ix]
        fn = jp.where(dim == 1, f[:, 0], f.sum(axis=-1))
        mu = p.contact__friction[:, :2]
        ft = jp.where((dim == 3)[:, None], mu * (f[:, ::2] - f[:, 1::2]), 0.)
        ftmag = jp.linalg.norm(ft, axis=-1)
        finite = (jp.isfinite(fn) & jp.isfinite(ftmag) & jp.isfinite(mu).all(axis=1)
                  & jp.isfinite(p.contact__frame).all(axis=(1, 2)) & jp.isfinite(p.contact__pos).all(axis=1)
                  & jp.isfinite(p.contact__dist))
        badrow = valid & (~finite | ((dim != 1) & (dim != 3)) | (fn < -FORCE_TOLERANCE)
                          | ((dim == 3) & (row + 3 >= p.nefc[w])))
        matched = match[:, :, None] & (other[:, :, None] == self.holds)
        manifold = (jp.arange(len(w)) < p.nacon.reshape(-1)[0])[:, None, None] & matched
        manifold_count = jp.zeros(shape, jp.int32).at[w].add(manifold.astype(jp.int32))
        pair = valid[:, None, None] & ~badrow[:, None, None] & matched
        loaded_other = valid & (fn > FORCE_TOLERANCE) & ~jp.any(pair, axis=(1, 2))
        frame = p.contact__frame[:, None, :, :] * jp.stack((sign, jp.ones_like(sign), sign), axis=-1)[..., None]
        normal = frame[:, :, 0]
        vectors = sign[..., None] * (fn[:, None] * p.contact__frame[:, 0]
                                    + jp.einsum("ci,cij->cj", ft, p.contact__frame[:, 1:]))[:, None, :]
        point = p.contact__pos[:, None, :]
        rot = d.geom_xmat[w[:, None], self.eff]
        local = jp.einsum("clji,clj->cli", rot, point - d.geom_xpos[w[:, None], self.eff])
        region = local / self.sizes[self.eff]
        velocity = self._velocity(d, qvel, w[:, None], self.body[self.eff], self.body[other], point, point)
        slip = jp.linalg.norm(velocity - jp.sum(velocity * normal, axis=-1, keepdims=True) * normal, axis=-1)
        invalid_slip = ~jp.isfinite(slip) | ~jp.isfinite(local).all(axis=-1)
        badrow |= jp.any(pair & invalid_slip[..., None], axis=(1, 2))
        touch = (p.contact__dist <= 0.) & (p.contact__dist > -self.cm.rules.max_penetration_m) & (fn > 0.)
        physical = pair & touch[:, None, None] & ~invalid_slip[..., None]
        cone_ok = ftmag <= mu.min(axis=-1) * fn + FORCE_TOLERANCE
        if self.directional:
            cone_ok = jp.sum(jp.abs(ft) / jp.maximum(mu, 1e-12), axis=-1) <= fn + FORCE_TOLERANCE
        foot = (jp.sum(rot[:, 2:, :, 2] * normal[:, 2:], axis=-1) >= MIN_NORMAL_ALIGNMENT)[..., None]
        foot &= (jp.einsum("cfi,hi->cfh", normal[:, 2:], jp.asarray(self.cm.foot_normals)) >= MIN_NORMAL_ALIGNMENT)
        foot &= jp.asarray(self.cm.stepable) & cone_ok[:, None, None]
        support_load = jp.zeros((self.nworld, 2, self.holds.size)).at[w].add(
            jp.where(physical[:, 2:] & foot, fn[:, None, None], 0.))

        def sum_scalar(values, mask=physical):
            return jp.zeros(shape).at[w].add(jp.where(mask, values, 0.))

        def sum_vector(values, mask=physical):
            return jp.zeros((*shape, values.shape[-1])).at[w].add(jp.where(mask[..., None], values, 0.))

        force = sum_vector(vectors[:, :, None, :])
        collision = sum_vector(vectors[:, :, None, :], pair)
        load = sum_scalar(fn[:, None, None])
        weights = fn[:, None, None, None]
        denom = jp.maximum(load[..., None], 1e-12)
        cent = sum_vector(weights * point[:, :, None, :]) / denom
        loc = sum_vector(weights * local[:, :, None, :]) / denom
        peak = jp.zeros(shape).at[w].max(jp.where(physical, fn[:, None, None], 0.))
        i = jp.arange(len(w))[:, None, None]
        i = jp.full(shape, len(w)).at[w].min(jp.where(physical & (fn[:, None, None] == peak[w]), i, len(w)))
        picked = frame[jp.minimum(i, len(w) - 1), jp.arange(4)[None, :, None]]
        picked = jp.where((i < len(w))[..., None, None], picked, 0.)
        medial = region[..., 0] * jp.asarray([0., 0., 1., -1.])
        y = region[..., 1]
        bands = jp.stack((y >= .6, y <= -.6, medial >= .6, medial <= -.6), axis=-1)
        patches = sum_vector(weights * bands[:, :, None], physical & (region[..., 2:] <= -.8)
                             & (jp.arange(4)[None, :, None] >= 2))
        forefoot = None
        if self.cm.shoe == "toe-v1":
            eligible = physical & jp.pad(foot, ((0, 0), (2, 0), (0, 0)))
            # Tread admission already rejects side normals, including on the bevel.
            forefoot = sum_vector(weights * forefoot_bands(jp, y, medial)[:, :, None], eligible)
        speed = jp.zeros(shape).at[w].max(jp.where(physical, slip[..., None], 0.))
        loaded_speed = jp.zeros(shape).at[w].max(jp.where(pair & (fn[:, None, None] > 0.), slip[..., None], 0.))
        count = jp.zeros(shape, jp.int32).at[w].add(physical.astype(jp.int32))
        support = (support_load > MIN_FOOT_LOAD) & (loaded_speed[:, 2:] <= MAX_SLIP_SPEED)
        contacts = ContactSample(cent, picked[..., 0, :], picked, force, load, sum_scalar(ftmag[:, None, None]),
                                 speed, loc, count, patches, forefoot)

        r = jp.arange(p.efc__force.shape[1])
        rows = (r < p.nefc[:, None]) & (p.efc__type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
        match_eq = rows[:, None, :] & (p.efc__id[:, None, :] == active_eq[..., None]) & (active_eq[..., None] >= 0)
        xyz = jp.minimum(match_eq.argmax(axis=-1)[..., None] + jp.arange(3), len(r) - 1)
        w3 = self.world[..., None]
        contiguous = jp.take_along_axis(match_eq, xyz, axis=-1).all(axis=-1)
        eq_force = jp.where(contiguous[..., None], p.efc__force[w3, xyz], 0.)
        eq_pos = p.efc__pos[w3, xyz]
        hold = jp.where(active_eq >= 0, self.eq_holds[jp.maximum(active_eq, 0)], -1)
        net = -(eq_force + collision[self.world, jp.arange(2), jp.maximum(hold, 0)])
        net = jp.where((hold >= 0)[..., None], net, 0.)
        pull = jp.einsum("whij,whj->whi", d.geom_xmat[self.world, self.holds[jp.maximum(hold, 0)]], self.pull[jp.maximum(hold, 0)])
        gap = self.gap(d, hold, jp.arange(2))
        grip_valid = (contiguous & (match_eq.sum(axis=-1) == 3) & jp.isfinite(eq_force).all(axis=-1)
                      & jp.isfinite(eq_pos).all(axis=-1) & (gap > -self.cm.rules.max_penetration_m)
                      & (gap <= MAX_HELD_SURFACE_DISTANCE))
        if self.directional:
            grip_valid &= jp.linalg.norm(eq_pos, axis=-1) <= MAX_HELD_SURFACE_DISTANCE
        bad = self._bad_solve(d) | (jp.zeros(self.nworld, jp.int32).at[w].max(badrow.astype(jp.int32)) != 0)
        landing = None
        tread_kinematics = None
        if getattr(self, "landing_pair", None) is not None:
            limb, dest = self.landing_pair
            rows = pair[:, limb, dest]
            loaded = rows & (fn > 0.)
            normal_v = jp.sum(velocity[:, limb] * normal[:, limb], axis=-1)
            reduce_max = lambda x: jp.zeros(self.nworld).at[w].max(x)
            bad_tread = loaded & (~foot[:, limb-2, dest] | ~touch | (slip[:, limb] > MAX_SLIP_SPEED))
            origin, tread, offset = self.landing_frame
            shoe = self.eff[limb]
            sole = d.geom_xmat[:, shoe]
            center = d.geom_xpos[:, shoe] - self.sizes[shoe, 2]*sole[:, :, 2]
            relative = (center-origin) @ tread
            # ||R-G||_F = 2 sqrt(2) sin(theta/2), including tread yaw.
            angle = 2.*jp.arcsin(jp.clip(jp.linalg.norm(sole-tread, axis=(1,2))/jp.sqrt(8.), 0., 1.))
            center_error = jp.linalg.norm(relative[:, :2]-offset, axis=1)
            vc = self._velocity(d, qvel, self.world[:,0], self.body[shoe], self.body[self.holds[dest]], center, center)
            landing = jp.stack((reduce_max(bad_tread.astype(jp.float32)),
                reduce_max(jp.where(rows, -normal_v, 0.)),
                reduce_max(jp.where(rows, slip[:, limb], 0.)),
                reduce_max(jp.where(loaded, slip[:, limb], 0.)), angle, center_error,
                 jp.linalg.norm(vc,axis=1)), axis=1)
            if getattr(self, "free_limb_geoms", None) is not None:
                geoms = p.contact__geom
                present = jp.arange(len(w)) < p.nacon.reshape(-1)[0]
                moving = (geoms[..., None] == self.free_limb_geoms).any(axis=(1, 2))
                landing = jp.concatenate((landing, reduce_max((present & moving).astype(jp.float32))[:, None]), axis=1)
        if getattr(self, "release_pairs", None) is not None:
            limb, holds = self.release_pairs
            leg = (p.contact__geom[..., None] == self.free_limb_geoms).any(axis=(1, 2))
            present = jp.arange(len(w)) < p.nacon.reshape(-1)[0]
            recognized = matched[:, limb, holds]
            rows = pair[:, limb, holds] & (fn[:, None] > 0.)
            reduce = lambda x: jp.zeros((self.nworld, x.shape[1])).at[w].max(x)
            slip_rf = jp.where(rows, slip[:, limb, None], 0.)
            bad_rf = rows & (~foot[:, limb-2, holds] | ~touch[:, None] | (slip_rf > MAX_SLIP_SPEED))
            gap = self.gap(d, jp.broadcast_to(holds, (self.nworld, 2)), jp.array([limb, limb]))
            center = d.geom_xpos[:, self.eff[limb]]-self.sizes[self.eff[limb],2]*d.geom_xmat[:,self.eff[limb],:,2]
            vc = self._velocity(d,qvel,self.world[:,0],self.body[self.eff[limb]],0,center,center)
            release_measure = jp.concatenate((jp.zeros((self.nworld,2)).at[w].add(jp.where(rows,fn[:,None],0.)),
                gap, reduce(bad_rf.astype(jp.float32)), reduce(slip_rf),
                reduce((present & leg & ~recognized.any(1))[:,None].astype(jp.float32)),
                reduce(jp.where(rows, -jp.sum(velocity[:,limb]*normal[:,limb],1)[:,None],0.)),
                 jp.linalg.norm(vc,axis=1)[:,None]),axis=1)
            if landing is None or not getattr(self, "measure_tread_kinematics", False):
                landing = release_measure
            if getattr(self, "measure_tread_kinematics", False):
                from .c_contact_acceptance import TreadKinematics, point_speeds

                geometric = present[:,None] & recognized
                touching = geometric & ((p.contact__dist <= 0.)[:,None] | rows)
                # On endpoint/current, project the pre-step rigid-body velocity
                # field at the new contact point, rather than a post-impact qvel.
                v = velocity[:,limb] if preimpact is None else self._velocity(
                    preimpact,preimpact.qvel,w,self.body[self.eff[limb]],self.body[other[:,limb]],
                    p.contact__pos,p.contact__pos)
                n = normal[:,limb]
                closing, tangent = point_speeds(jp,v,n)
                valid_motion = (jp.isfinite(p.contact__dist)&jp.isfinite(p.contact__pos).all(1)&
                                jp.isfinite(n).all(1)&(jp.abs(jp.linalg.norm(n,axis=1)-1.)<=.002)&
                                jp.isfinite(v).all(1))
                tread_kinematics = TreadKinematics(reduce(geometric.astype(jp.float32))>0.,
                    reduce(touching.astype(jp.float32))>0.,reduce((geometric&~valid_motion[:,None]).astype(jp.float32))>0.,
                    reduce(jp.where(touching&valid_motion[:,None],closing[:,None],0.)),
                    reduce(jp.where(touching&valid_motion[:,None],tangent[:,None],0.)),
                    center,d.geom_xmat[:,self.eff[limb]],release_measure[:,:2])
        return Epoch(contacts, collision, support, hold, eq_force, net, pull, grip_valid, bad,
                     jp.zeros(self.nworld, jp.int32).at[w].max(loaded_other.astype(jp.int32)) != 0, manifold_count,
                     landing,tread_kinematics)

    def _flags(self, active):
        return jp.any(active[..., None] == jp.arange(self.cm.native.neq), axis=1)

    def _law(self, epoch):
        hold = jp.maximum(epoch.hand_hold, 0)
        return (epoch.hand_hold >= 0, self.capacity[hold], jp.linalg.norm(epoch.equality_world, axis=-1),
                epoch.load_world if self.directional else -epoch.equality_world,
                epoch.pull_world, self.cone[hold], epoch.grip_valid & ~epoch.bad[:, None])

    def _step(self, state, control, intent, target, *, mode="hybrid"):
        if (control.shape != (self.nworld, self.cm.native.nu) or intent.shape != (self.nworld, 2)
                or target.shape != intent.shape or target.dtype.kind not in "iu"):
            raise ValueError("invalid unified batched inputs")
        if mode not in ("continuous", "hybrid") or (mode == "hybrid" and intent.dtype.kind not in "iu"):
            raise ValueError("use integer hybrid intents or finite continuous intents")
        with jax.default_matmul_precision("highest"):
            return self._step_impl(state, control, intent, target, mode)

    def _step_impl(self, s, control, intent, target, mode):
        dt, rules = self.dt, self.cm.rules
        invalid = (~jp.isfinite(control).all(axis=1) | ~jp.isfinite(intent).all(axis=1)
                   | ((target < -1) | (target >= self.holds.size)).any(axis=1))
        if mode == "continuous":
            invalid |= (jp.abs(intent) > 1.).any(axis=1)
            intent = decode_continuous(jp, intent)
        else:
            invalid |= ((intent < -1) | (intent > 1)).any(axis=1)
        bad = s.bad | invalid
        target = jp.clip(target, -1, self.holds.size - 1)
        manual = (intent == -1) & (s.active_eq >= 0)
        active = jp.where(manual, -1, s.active_eq)
        cooldown = jp.where(manual, rules.cooldown_s, s.cooldown_s)
        violation = jp.where(manual, 0., s.violation_s)
        d = s.data.replace(ctrl=jp.where(bad[:, None], 0., jp.clip(control, self.lower, self.upper)), eq_active=self._flags(active))
        eq = self.lookup[jp.arange(2), jp.maximum(target, 0)]
        request = (intent == 1) & (target >= 0) & (eq >= 0) & (active < 0) & (cooldown <= 1e-8) & ~bad[:, None]

        def acquire(_):
            point, eligible = self._candidate(d, target)
            eligible &= request

            def trial(_):
                proposed = jp.where(eligible, eq, active)
                anchors = s.anchors
                if self.directional:
                    bodies = jp.asarray(self.cm.eq_bodies)[jp.maximum(eq, 0)]
                    xpos = d.xpos[self.world[..., None], bodies]
                    xmat = d.xmat[self.world[..., None], bodies]
                    pos = jp.einsum("whbji,whbj->whbi", xmat, point[:, :, None] - xpos).reshape(self.nworld, 2, 6)
                    # Unique equation IDs for the two hands; masked deltas do not write
                    # to other worlds or overwrite an unrelated equation on sentinel -1.
                    delta = pos - anchors[self.world, jp.maximum(eq, 0), :6]
                    anchors = anchors.at[self.world, jp.maximum(eq, 0), :6].add(jp.where(eligible[..., None], delta, 0.))
                trial_d = self.forward(d.replace(eq_active=self._flags(proposed)), anchors)
                sample = self.measure(trial_d, proposed, d.qvel)
                attached, base, eq_load, net, pull, cone, valid = self._law(sample)
                mag = jp.linalg.norm(net, axis=-1)
                structural = (attached & ~valid).any(axis=1) | sample.bad
                capacity = (attached & (jp.maximum(eq_load, mag) > base * s.stamina)).any(axis=1)
                wrong = (eligible & (mag > rules.cone_min_load) & (jp.sum(net * pull, axis=-1) < cone * mag)).any(axis=1)
                reason = jp.where(structural, 2, jp.where(capacity, 3, jp.where(wrong, 4, 0)))
                ok = reason == 0
                return (jp.where(ok[:, None], proposed, active), jp.where(ok[:, None, None], anchors, s.anchors),
                        eligible, eligible & ok[:, None], jp.where(eligible, reason[:, None], 0))

            return jax.lax.cond(eligible.any(), trial, no_trial, operand=None)

        def no_trial(_):
            zero = jp.zeros_like(request)
            return active, s.anchors, zero, zero, jp.zeros_like(active)

        active, anchors, eligible, acquired, trial_reason = jax.lax.cond(request.any(), acquire, no_trial, operand=None)
        advanced = self.physics(d.replace(eq_active=self._flags(active)), anchors)
        applied = self.measure(advanced, active, d.qvel)
        end = self.forward(advanced, anchors)
        def measure_endpoint(data, active):
            if getattr(self, "measure_tread_kinematics", False):
                return self.measure(data, active, data.qvel, preimpact=d)
            return self.measure(data, active, data.qvel)
        endpoint = measure_endpoint(end, active)
        stamina, a_time, a_cd, a_reason, _ = grip_update(jp, rules, dt, s.stamina, violation, cooldown, active >= 0, *self._law(applied)[1:])
        _, e_time, e_cd, e_reason, _ = grip_update(jp, rules, dt, s.stamina, violation, cooldown, active >= 0, *self._law(endpoint)[1:])
        reason = jp.minimum(jp.where(a_reason > 0, a_reason, 5), jp.where(e_reason > 0, e_reason, 5))
        broken = reason < 5
        reason = jp.where(broken, reason, manual.astype(reason.dtype))
        active = jp.where(broken, -1, active)

        def detached(_):
            updated = self.forward(end.replace(eq_active=self._flags(active)), anchors)
            return updated, measure_endpoint(updated, active)

        # Opt-in probe sees the original solves, not kinematics reconstructed later.
        inspect = getattr(self, "_inspect_step", None)
        if inspect is not None:
            inspect("applied", advanced, applied)
            inspect("endpoint", end, endpoint)
        end, current = jax.lax.cond(broken.any(), detached, lambda _: (end, endpoint), operand=None)
        if inspect is not None:
            inspect("current", end, current)
        supported = jp.zeros_like(s.support_s, dtype=bool).at[:, 2:].set(applied.foot_support & current.foot_support)
        hand = self._flags(active)[:, None, :] & (jp.asarray(self.cm.eq_hands)[None, None, :] == jp.arange(2)[None, :, None])
        hand &= endpoint.grip_valid[..., None] & applied.grip_valid[..., None]
        hand = (hand[..., None] & (self.eq_holds[:, None] == jp.arange(self.holds.size))).any(axis=2)
        supported = supported.at[:, :2].set(hand)
        state = State(end, anchors, active, stamina, jp.where(broken, 0., jp.maximum(a_time, e_time)),
                      jp.maximum(a_cd, e_cd), jp.where(supported, s.support_s + dt, 0.),
                      bad | applied.bad | endpoint.bad | current.bad)
        return state, Step(applied, endpoint, current, eligible, acquired, trial_reason, reason)
