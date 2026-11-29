"""Body-aware batched attachment curriculum; not the historical H8 task ABI."""
from __future__ import annotations

import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .contact_geometry import canonical_geometry
from .gpu_env import motor_reference
from .gpu_fast_rollout import _mask_integration_fields, allocate_batch_fast
from .gpu_support import point_jacobians
from .runtime import IMPEDANCE_GAINS
from .unified_gpu import WarpContactEnv
from .unified_learning_seed import prepare_landing


class Episode(NamedTuple):
    dynamics: object
    reference: object
    rate: object
    joints_at_reset: object
    obs: object
    ticks: object
    stable_ticks: object
    episode_metrics: object
    reward: object
    elapsed: object
    done: object
    success: object
    failure: object
    operational_abort: object
    terminated: object


def _lanes(mask, updated, old):
    return jnp.where(mask.reshape(mask.shape + (1,) * (updated.ndim - 1)), updated, old)


class UnifiedLearningEnv:
    """Detached near-touch reset, learned capture and measured stabilization.

    Decisions dispatch a bounded pose correction around the prepared reference.
    0:3 translate the selected hand, 3:6 rotate it (both in hold axes), 6 adds
    null-space arm posture, 7 biases support allocation, 8 is grip intent, and
    9 modulates arm impedance. No free-root controls or injected contact forces.
    """

    action_size = 26
    active_actions = 10
    horizon_steps = 16
    metric_names = ("reached", "attached", "stable_s", "release_events", "trial_rejections",
                    "absolute_work_j", "peak_foot_slip_mps", "invalid_intervals", "allocation_used")

    def __init__(self, cm, nworld, moving=0):
        if moving not in (0, 1):
            raise ValueError("Select one hand")
        self.cm, self.n, self.hand = cm, nworld, moving
        self.owner = WarpContactEnv(cm, nworld)
        self.dt = self.owner.dt
        self.substeps = round(.10 / self.dt)
        self.decision_dt = self.substeps * self.dt
        self.max_ticks = self.substeps * self.horizon_steps
        self.stable_ticks = round(.5 / self.dt) + 1
        m = cm.native
        j = m.actuator_trnid[:, 0]
        self.names = tuple(m.joint(i).name for i in j)
        kind = lambda name: name.removeprefix("left_").removeprefix("right_").split("_")[0]
        side = ("left_", "right_")[moving]
        self.arm = np.array([i for i, name in enumerate(self.names) if name.startswith(side)
                             and kind(name) in ("shoulder", "elbow", "forearm", "wrist")])
        self.twist = next((i for i, x in enumerate(self.arm) if self.names[x].endswith("forearm_twist")), None)
        self.qadr, self.vadr = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.ranges, self.gear = jnp.asarray(m.jnt_range[j]), jnp.asarray(m.actuator_gear[:, 0])
        self.kp, self.kd = jnp.asarray([IMPEDANCE_GAINS.get(kind(name), (18., 1.5)) for name in self.names]).T
        self.seed = prepare_landing(cm, moving)
        self.base = jnp.asarray(self.seed.qpos)[self.qadr]
        self.ff = jnp.asarray(self.seed.torque_ff)
        self.targets = cm.source.copy()
        self.targets[moving] = cm.destinations[moving]
        self.target_id = int(self.targets[moving])
        self.src_id = int(cm.source[moving])
        self.required_hand = 1 - moving
        self.permitted = jnp.asarray(np.eye(len(cm.hold_ids), dtype=bool)[self.targets])
        self.arm_body = int(cm.limb_bodies[moving])
        self.hand_site = int(cm.limb_sites[moving])
        self.target_site = int(cm.hold_sites[moving, self.target_id])
        self.frame_geom = int(cm.hold_geoms[self.target_id])
        self.foot_rot = jnp.asarray([canonical_geometry(cm.layout.scene.region(cm.hold_ids[h])).foot_surface_frame.rotation
                                      for h in self.targets[2:]])
        self.friction = jnp.asarray([min(1.8, cm.layout.scene.region(cm.hold_ids[h]).friction) for h in self.targets[2:]])
        self.target = jnp.broadcast_to(jnp.asarray(self.seed.capture_target, dtype=jnp.int32), (nworld, 2))
        self.idle = jnp.zeros((nworld, 2), dtype=jnp.int32)
        self.positive_action = jnp.zeros(26).at[8].set(1.)
        # qpos/qvel, reference error/rate, palm pose/goal, load, support and clocks.
        self.observation_size = m.nq + m.nv + 2 * m.nu + 3 + 6 + 4*3 + 2 + 2 + 2 + 1 + 1 + 3 + 1
        self.contracts = dict(
            model_abi=dict(nq=m.nq, nv=m.nv, nu=m.nu, names=list(self.names), xml_sha256=cm.model_sha256),
            observation=dict(id="unified_attach_observation_v1", size=self.observation_size),
            action=dict(id="unified_attachment_task_space_v1", size=26, active=10),
            profile="baseline", environment=dict(variant=cm.variant.value, layout=cm.layout.name,
                moving=moving, task="near_touch_attachment_v1", dt=self.dt, cadence=self.decision_dt,
                seed_sha256=hashlib.sha256(np.asarray(self.seed.qpos, dtype="<f8").tobytes()).hexdigest(),
                contact=self.owner.contract["contract_sha256"],
                initialization="Native verified, Warp stepped source-only admission; no policy labels or BC"),
            GPU_source_preparation_intervals=0)
        self._initial = None
        self._step_jit = jax.jit(self._step)

    def _pose(self, s):
        d = s.data
        rotation = d.geom_xmat[:, self.frame_geom]
        delta = jnp.einsum("wji,wj->wi", rotation, d.site_xpos[:, self.target_site] - d.site_xpos[:, self.hand_site])
        return rotation, delta

    def _observe(self, s, ref, rate, epoch, ticks, stable):
        d = s.data
        rotation, delta = self._pose(s)
        orientation = jnp.einsum("wji,wjk->wik", rotation, d.site_xmat[:, self.hand_site])
        force = epoch.collision_world[:, jnp.arange(4), self.targets]
        force = force.at[:, :2].set(-epoch.load_world)
        feet = epoch.foot_support[:, jnp.arange(2), self.targets[2:]]
        attached = epoch.hand_hold >= 0
        pull = jnp.broadcast_to(jnp.asarray(self.cm.pull_local[self.target_id]), (self.n, 3))
        return jnp.concatenate((d.qpos, d.qvel, ref - d.qpos[:, self.qadr], rate, 50.*delta,
            orientation[:, :, :2].reshape(self.n, 6), force.reshape(self.n, 12) / 850.,
            s.stamina, attached.astype(jnp.float32), feet.astype(jnp.float32),
            (ticks / self.max_ticks)[:, None], (stable / self.stable_ticks)[:, None], pull,
            jnp.full((self.n, 1), self.cm.cone_cos[self.target_id])), axis=1)

    def _map(self, s, action):
        d = s.data
        rotation, _ = self._pose(s)
        columns = self.vadr[self.arm]
        point = d.site_xpos[:, self.hand_site]
        cdof = d.cdof[:, columns]
        lever = point - d.subtree_com[:, self.owner.root[self.arm_body]]
        linear = cdof[..., 3:] + jnp.cross(cdof[..., :3], lever[:, None])
        # Rotation is weighted in equivalent metres to condition the 6D solve.
        jac = jnp.swapaxes(jnp.concatenate((linear, .15 * cdof[..., :3]), axis=-1), 1, 2)
        translation = jnp.einsum("wij,wj->wi", rotation, .0015 * action[:, :3])
        angular = jnp.einsum("wij,wj->wi", rotation, .15 * .032 * action[:, 3:6])
        task = jnp.concatenate((translation, angular), axis=-1)
        posture = jnp.zeros((self.n, len(self.arm)), dtype=task.dtype)
        if self.twist is not None:
            posture = posture.at[:, self.twist].set(.075 * action[:, 6])
        else:
            posture = posture.at[:, -1].set(.04 * action[:, 6])
        jt = jnp.swapaxes(jac, 1, 2)
        solve = jnp.linalg.solve(jac @ jt + .00045 * jnp.eye(6), (task - (jac @ posture[..., None])[..., 0])[..., None])
        offset = jnp.clip(posture + (jt @ solve)[..., 0], -.12, .12)
        ref = jnp.broadcast_to(self.base, (self.n, self.gear.size)).at[:, self.arm].add(offset)
        return jnp.clip(ref, self.ranges[:, 0], self.ranges[:, 1])

    def _allocate(self, s, epoch, action, enabled):
        """Reuse the fused solver on measured supports; command only motor torque.

        The pose-bound preload is the nominal controller. A resolved estimate
        contributes a bounded correction; unresolved estimates are not applied.
        Directional cones remain enforced by the contact owner, not this estimate.
        """
        d = s.data
        require = jnp.asarray([2, 3, 0, 1])
        active = jnp.concatenate((epoch.foot_support[:, jnp.arange(2), self.targets[2:]], epoch.hand_hold >= 0), axis=1)
        bodies = jnp.asarray(self.cm.limb_bodies)[require]
        hand_pts = d.site_xpos[:, self.cm.limb_sites[:2]]
        feet = epoch.contacts.point_world[:, jnp.arange(2, 4), self.targets[2:]]
        pts = jnp.concatenate((feet, hand_pts), axis=1)
        jac = point_jacobians(self.owner.ancestors[None, bodies], d.cdof, pts, d.subtree_com[:, self.owner.root[bodies]])
        rows = jac.reshape(self.n, 12, self.cm.native.nv).transpose((0, 2, 1))
        weight = -self.cm.native.body_subtreemass[self.cm.native.body("climber_root").id] * jnp.asarray(self.cm.native.opt.gravity)
        feet_share = .8 + .10 * action[:, 7:8]
        shares = jnp.concatenate((feet_share * .5 * jnp.ones((self.n, 2)),
                                  (1. - feet_share) * active[:, 2:] / jnp.maximum(active[:, 2:].sum(1, keepdims=True), 1)), axis=1)
        nominal = (shares[..., None] * weight).reshape(self.n, 12)
        caps = self.owner.capacity[jnp.maximum(epoch.hand_hold, 0)] * s.stamina
        ff, valid, _, _, _ = allocate_batch_fast(rows[:, :6], d.qfrc_bias[:, :6], nominal,
            jnp.broadcast_to(self.foot_rot, (self.n, 2, 3, 3)), jnp.broadcast_to(self.friction, (self.n, 2)),
            caps, rows[:, self.vadr], d.qfrc_bias[:, self.vadr], jnp.broadcast_to(.9*self.gear, (self.n, self.gear.size)),
            active, enabled & (active.sum(axis=1) >= 3), max_iterations=48, disabled_valid=False,
            roll_motors=True, unroll_block=1)
        return jnp.where(valid[:, None], .10 * jnp.abs(action[:, 7:8]) * jnp.clip(ff-self.ff, -12., 12.), 0.), valid

    def _guards(self, s, receipt):
        own, before, after = self.owner, receipt.applied, receipt.current
        ep = receipt.endpoint
        rights = jnp.arange(2)
        correct = jnp.asarray(self.targets[:2])
        hands = jnp.ones((self.n, 2), dtype=bool)
        feet = jnp.ones((self.n, 2), dtype=bool)
        outside = jnp.zeros(self.n, bool)
        separated = jnp.ones(self.n, bool)
        for e in (before, ep, after):
            hands &= (e.hand_hold == correct) & e.grip_valid
            feet &= e.foot_support[:, rights, self.targets[2:]]
            outside |= e.loaded_other | jnp.any((jnp.linalg.norm(e.collision_world, axis=-1) > 1e-6) & ~self.permitted, axis=(1, 2))
            separated &= (e.manifold_count[:, self.hand, self.src_id] == 0)
        src_gap = own.gap(s.data, jnp.full((self.n, 1), self.src_id), jnp.array([self.hand]))[:, 0]
        support = hands[:, self.required_hand] & feet.all(axis=1) & ~outside & separated & (src_gap > .0002)
        d = s.data
        rom = jnp.any((d.qpos[:, self.qadr] < self.ranges[:, 0]-1e-6) | (d.qpos[:, self.qadr] > self.ranges[:, 1]+1e-6), axis=1)
        ready = ((jnp.linalg.norm(d.qvel[:, :3], axis=1) <= .02) & (jnp.linalg.norm(d.qvel[:, 3:6], axis=1) <= .05)
                 & (jnp.abs(d.qvel[:, self.vadr]).max(axis=1) <= .1) & ~rom)
        return support, hands[:, self.hand], ready, outside, rom

    def _step(self, episode, action, *, allocate=True):
        with jax.default_matmul_precision("highest"):
            return self._advance(episode, action, allocate=allocate)

    def _advance(self, episode, action, *, allocate):
        s0 = episode.dynamics
        valid_action = jnp.isfinite(action).all(axis=1) & (jnp.abs(action) <= 1.).all(axis=1) & (action[:, 10:] == 0.).all(axis=1)
        bad_action = ~episode.done & ~valid_action
        action = jnp.where(valid_action[:, None], action, 0.)
        wanted = self._map(s0, action)
        correction, used = jnp.zeros_like(wanted), jnp.zeros(self.n, bool)
        if allocate:
            enabled = (jnp.abs(action[:, 7]) > .25) & ~episode.done
            def refresh():
                pre = self.owner.measure(s0.data, s0.active_eq, s0.data.qvel)
                return self._allocate(s0, pre, action, enabled)
            correction, used = jax.lax.cond(enabled.any(), refresh, lambda: (correction, used))
        intent = jnp.zeros((self.n, 2)).at[:, self.hand].set(action[:, 8])
        gain = jnp.ones_like(wanted).at[:, self.arm].set(1. + .15*action[:, 9:10])
        episode = episode._replace(elapsed=jnp.zeros(self.n), reward=jnp.zeros(self.n),
            done=episode.done | bad_action, operational_abort=episode.operational_abort | bad_action)

        def tick(_, e):
            def advance():
                freeze = e.done
                ref, rate, invalid = motor_reference(e.reference, e.rate, jnp.clip(8.*(wanted-e.reference), -1., 1.), self.ranges, self.dt)
                d = e.dynamics.data
                ctrl = (self.ff + correction + gain*self.kp*(ref-d.qpos[:, self.qadr]) - self.kd*d.qvel[:, self.vadr]) / self.gear
                # The admitted first-capture witness's control is also used for
                # this single near-touch tick, independently of the grip action.
                first = e.ticks == 0
                ctrl = jnp.where(first[:, None], jnp.asarray(self.seed.capture_control), ctrl)
                ctrl = jnp.clip(ctrl, -1., 1.)
                new, r = self.owner._step_impl(e.dynamics, ctrl, jnp.where(freeze[:, None], 0., intent), self.target, "continuous")
                support, attached, ready, outside, rom = self._guards(new, r)
                stable = jnp.where(support & attached & ready, e.stable_ticks+1, 0)
                ticks = e.ticks + 1
                work = jnp.sum(jnp.abs(ctrl * self.gear * d.qvel[:, self.vadr]), axis=1) * self.dt
                slip = jnp.maximum(r.applied.contacts.slip_mps[:, jnp.arange(2,4), self.targets[2:]],
                                   r.current.contacts.slip_mps[:, jnp.arange(2,4), self.targets[2:]]).max(axis=1)
                new_attach = r.acquired[:, self.hand]
                source_lost = ~support
                reason = jnp.where(outside, 2, jnp.where(rom | invalid, 3, jnp.where(source_lost, 1, 0)))
                operational = new.bad
                success = (stable >= self.stable_ticks) & (reason == 0) & ~operational
                terminal = success | (reason != 0)
                done = terminal | operational | (ticks >= self.max_ticks)
                # Positive score accrues only while physically attached and stable.
                first_attach = new_attach & (e.episode_metrics[:, 1] == 0.)
                reward = 0.10*first_attach + .6*self.dt*(stable > 0) + 1.*success - .75*(reason != 0) - .002*work - .02*self.dt
                metrics = e.episode_metrics.at[:, 0].max(r.eligible[:, self.hand].astype(jnp.float32))
                metrics = metrics.at[:, 1].max(new_attach.astype(jnp.float32)).at[:, 2].max(jnp.maximum(stable-1,0)*self.dt)
                metrics = metrics.at[:, 3].add((r.release_reason[:, self.hand] != 0).astype(jnp.float32))
                metrics = metrics.at[:, 4].add((r.trial_reason[:, self.hand] != 0).astype(jnp.float32))
                metrics = metrics.at[:, 5].add(work).at[:, 6].max(slip).at[:, 7].add((reason != 0).astype(jnp.float32))
                metrics = metrics.at[:, 8].max(used.astype(jnp.float32))
                obs = self._observe(new, ref, rate, r.current, ticks, stable)
                old = e.dynamics
                merged = new._replace(data=_mask_integration_fields(new.data, old.data, freeze),
                    **{name: _lanes(~freeze, getattr(new, name), getattr(old, name)) for name in new._fields[1:]})
                next_e = Episode(merged, ref, rate, e.joints_at_reset, obs, ticks, stable, metrics,
                                 e.reward+reward, e.elapsed+self.dt, done, success, reason, operational, terminal)
                return Episode(merged, *(_lanes(~freeze, a, b) for a,b in zip(next_e[1:],e[1:])))

            return jax.lax.cond(e.done.all(), lambda: e, advance)

        e = jax.lax.fori_loop(0, self.substeps, tick, episode)
        return e

    def _reset_done(self, e):
        def reset():
            seed = self._initial
            old, new = e.dynamics, seed.dynamics
            anchors = _lanes(e.done, new.anchors, old.anchors)
            d = _mask_integration_fields(old.data, new.data, e.done)
            active = _lanes(e.done, new.active_eq, old.active_eq)
            d = self.owner.forward(d.replace(eq_active=self.owner._flags(active)), anchors)
            dynamics = type(old)(d, anchors, active, *(_lanes(e.done, a,b) for a,b in zip(new[3:],old[3:])))
            dynamics = dynamics._replace(bad=dynamics.bad | self.owner._bad_solve(d))
            merged = Episode(dynamics, *(_lanes(e.done, a,b) for a,b in zip(seed[1:],e[1:])))
            return merged._replace(operational_abort=merged.operational_abort | dynamics.bad)
        return jax.lax.cond(e.done.any(), reset, lambda: e)

    def reset_done(self, state):
        with jax.default_matmul_precision("highest"):
            return self._reset_done(state)

    def step(self, state, action):
        return self._step_jit(state, action)

    def initial(self):
        if self._initial is not None:
            return self._initial
        own = self.owner
        s = own.reset(self.seed.qpos)
        bcast = lambda v, dtype: jnp.broadcast_to(jnp.asarray(v, dtype=dtype), (self.n, len(v)))
        s, r = own.step(s, bcast(self.seed.admit_control, jnp.float32), bcast(self.seed.admit_intent, jnp.int32),
                        bcast(self.seed.admit_target, jnp.int32))
        support, attached, _, _, rom = self._guards(s, r)
        if not bool(jnp.all(support & ~attached & ~rom & ~s.bad & (s.active_eq[:, self.hand] < 0))):
            raise ValueError("Warp source-only admission failed")
        i, z, b = jnp.zeros(self.n,jnp.int32), jnp.zeros(self.n), jnp.zeros(self.n,bool)
        ref = bcast(self.base,jnp.float32)
        obs = self._observe(s, ref, jnp.zeros_like(ref), r.current, i, i)
        initial = Episode(s, ref, jnp.zeros_like(ref), ref, obs, i, i, jnp.zeros((self.n,len(self.metric_names))), z,z,b,b,i,b,b)

        actions = bcast(self.positive_action, jnp.float32)
        witness = jax.jit(lambda e, a: self._step(e, a, allocate=False))
        end = initial
        for _ in range(8):
            end = witness(end, actions)
        if not bool(jnp.all(end.success & ~end.operational_abort)):
            raise ValueError(f"Warp landed positive failed: success={np.asarray(end.success)}, "
                             f"fail={np.asarray(end.failure)}, metrics={np.asarray(end.episode_metrics)}")
        negative = witness(initial, jnp.zeros_like(actions))
        if bool(jnp.any(negative.episode_metrics[:, 1] > 0.)):
            raise ValueError("Maintain-only command acquired an attachment")
        self.contracts["GPU_source_preparation_intervals"] = int(self.n + np.asarray(end.ticks).sum() + np.asarray(negative.ticks).sum())
        self._initial = initial
        return self._initial
