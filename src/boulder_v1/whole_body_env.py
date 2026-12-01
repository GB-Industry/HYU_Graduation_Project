"""Guarded four-contact tasks with motor-only, named hinge residuals."""
from __future__ import annotations

import hashlib
import json

import jax
import jax.numpy as jp
import numpy as np

from .contact_geometry import canonical_geometry
from .gpu_env import motor_reference
from .gpu_fast_rollout import _mask_integration_fields
from .runtime import IMPEDANCE_GAINS
from .stance_coordination import coordination_matrix, physical_to_policy
from .unified_gpu import WarpContactEnv
from .unified_learning_env import Episode, UnifiedLearningEnv, _lanes
from .unified_preparation import prepare_unified_source


TASKS = ("shift", "unload", "edge", "hold")
SHIFT_M = .015
BODY_TARGET_M = {"shift": SHIFT_M, "traverse": .05, "excursion": .10}
LARGE_TASKS = ("traverse", "excursion")
UNLOAD_FRACTION = .20

# Each (waist-roll magnitude, bilateral hip pitch) pair generates two mirrored
# starts, first toward the task side and then away. The two banks share no case.
_RESET_BANKS = {"perturbed": ((1.90, .50), (2.50, 1.15)),
                "heldout": ((2.20, -.90), (2.55, -.45))}
_SOURCE_SETTLE_S, _BANK_RAMP_S, _BANK_SETTLE_S, _BANK_CALM_S = .60, .60, .80, .20
_MIN_BANK_LATERAL_M, _MAX_BANK_ROOT_M, _MAX_BANK_JOINT_DEG = .005, .020, 5.


def _normalize_reset_bank(value):
    bank = value.strip().lower() if isinstance(value, str) else None
    if bank not in ("nominal", *_RESET_BANKS):
        raise ValueError("reset_bank must be nominal, perturbed, or heldout")
    return bank


def _reset_bank_cases(bank, names, nworld, sign):
    offsets = np.zeros((2 * len(_RESET_BANKS[bank]), len(names)))
    cols = [names.index(n) for n in ("waist_roll", "left_hip_pitch", "right_hip_pitch")]
    for i, (roll, pitch) in enumerate(_RESET_BANKS[bank]):
        offsets[2*i:2*i+2, cols] = ((-sign*roll, pitch, pitch), (sign*roll, pitch, pitch))
    return offsets, np.arange(nworld) % len(offsets)


def residual_ranges(names):
    """Excursions in radians about the admitted source reference, in motor order."""
    scales = dict(waist=.28, shoulder=.24, elbow=.28, wrist=.28, forearm=.35,
                  hip=.28, knee=.28, ankle=.42)
    kind = [n.removeprefix("left_").removeprefix("right_").split("_")[0] for n in names]
    return np.asarray([scales[k] for k in kind]), np.asarray([IMPEDANCE_GAINS.get(k, (18., 1.5)) for k in kind])


class WholeBodyEnv:
    """Independent residual setpoint per motor, two grip intents, and allocator bias.

    'locked' is an ablation on the same stance task: only the selected arm
    receives pose residuals. No artificial root force or foot attachment.
    Opt-in reset banks precondition the source with motor references before
    policy control, identically for residual and locked controllers.
    """

    action_size = active_actions = 30
    elapsed_clock_index = -31
    horizon_steps = 30
    metric_names = ("root_dx_m", "peak_root_displacement_m", "peak_com_displacement_m",
                    "peak_left_hand_m", "peak_right_hand_m", "peak_left_shoe_m", "peak_right_shoe_m",
                    "peak_waist_rad", "peak_hip_rad", "peak_ankle_rad", "peak_joint_rad",
                    "absolute_work_j", "arm_work_j", "leg_work_j", "peak_foot_slip_mps",
                    "selected_foot_n", "peak_unload_fraction", "selected_toe_n", "selected_inside_n",
                    "selected_outside_n", "selected_tangent_n", "selected_sole_tilt_deg",
                    "longest_task_window_s", "left_foot_failed", "right_foot_failed", "grip_failed",
                    "allocation_used")

    _allocate = UnifiedLearningEnv._allocate
    _reset_done = UnifiedLearningEnv._reset_done
    reset_done = UnifiedLearningEnv.reset_done
    step = UnifiedLearningEnv.step

    def __init__(self, cm, nworld, *, task="shift", side="right", controller="residual", schedule="standard",
                 exploration="independent", reset_bank="nominal"):
        self.reset_bank = _normalize_reset_bank(reset_bank)
        if (task not in (*TASKS, *LARGE_TASKS) or side not in ("left", "right") or controller not in ("residual", "locked")
                or schedule not in ("standard", "coherent", "persistent") or exploration not in ("independent", "coordinated")):
            raise ValueError("Invalid whole-body stance condition")
        if task in LARGE_TASKS and exploration != "independent":
            raise ValueError("The large-movement witness is outside the coordinated action image; use independent coordinates")
        self.cm, self.n, self.task, self.side, self.controller = cm, nworld, task, side, controller
        self.owner = WarpContactEnv(cm, nworld)
        self.dt = self.owner.dt
        self.coherent = schedule != "standard"
        cadence = {"standard": .10, "coherent": .30, "persistent": .60}[schedule]
        self.substeps = round(cadence / self.dt)
        self.decision_dt = self.substeps * self.dt
        self.horizon_steps = round((6. if task in LARGE_TASKS else 3.) / cadence)
        self.max_ticks = self.horizon_steps * self.substeps
        self.hold_ticks = round(.50 / self.dt) + 1
        self.foot = int(side == "right")
        self.sign = 1. if self.foot else -1.
        m = cm.native
        self.root_body = m.body("climber_root").id
        j = m.actuator_trnid[:, 0]
        self.names = tuple(m.joint(int(i)).name for i in j)
        if m.nu != 27:
            raise ValueError("Whole-body v1 requires the named 27-motor B/C ABI")
        self.qadr, self.vadr = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.ranges, self.gear = jp.asarray(m.jnt_range[j]), jp.asarray(m.actuator_gear[:, 0])
        self.lo, self.hi = jp.asarray(m.actuator_ctrlrange).T
        scale, gains = residual_ranges(self.names)
        self.movement_goal = BODY_TARGET_M.get(task, SHIFT_M)
        self.coordinated = exploration == "coordinated"
        matrix = coordination_matrix(self.names, mode="coordinated" if self.coordinated else "identity")
        self.action_map = jp.asarray(matrix, dtype=jp.float32)
        if task in LARGE_TASKS:
            # Expose the measured motion range, not a root target or an injected force.
            for name, gain in (("waist_roll", 1.30), ("left_elbow", 1.70), ("right_elbow", 1.70)):
                scale[self.names.index(name)] *= gain
        self.kp, self.kd = jp.asarray(gains).T
        idx = lambda *words: np.asarray([k for k, n in enumerate(self.names) if any(w in n for w in words)], dtype=int)
        self.arms = idx("shoulder", "elbow", "wrist", "forearm")
        self.legs = idx("hip", "knee", "ankle")
        self.waist, self.hips, self.ankles = idx("waist"), idx("hip"), idx("ankle")
        active = np.ones(m.nu, bool)
        if controller == "locked":
            active[:] = False
            active[[i for i in self.arms if self.names[i].startswith(side + "_")]] = True
        self.span = jp.asarray(np.where(active, scale, 0.))
        self.targets = cm.source.copy()
        seed = prepare_unified_source(cm)
        if seed.failure_reason or seed.qpos is None or seed.torque_ff is None:
            raise ValueError(f"Whole-body source preparation failed: {seed.failure_reason}")
        self.qpos = np.asarray(seed.qpos)
        self.base = jp.asarray(self.qpos)[self.qadr]
        self.ff = jp.asarray(seed.torque_ff)
        self.permitted = jp.asarray(np.eye(len(cm.hold_ids), dtype=bool)[self.targets])
        self.foot_rot = jp.asarray([canonical_geometry(cm.layout.scene.region(cm.hold_ids[h])).foot_surface_frame.rotation
                                    for h in self.targets[2:]])
        self.friction = jp.asarray([min(1.8, cm.layout.scene.region(cm.hold_ids[h]).friction) for h in self.targets[2:]])
        self.ledge_up = jp.asarray(cm.foot_normals[self.targets[2:]])
        self.bw = float(m.body_subtreemass[self.root_body] * np.linalg.norm(m.opt.gravity))
        positive = np.zeros(self.action_size)
        if task in ("shift", "edge"):
            positive[self.names.index(f"{side}_ankle_roll")] = -self.sign
        elif task == "unload":
            positive[self.names.index(f"{side}_hip_pitch")] = .75
            positive[self.names.index(f"{side}_knee")] = .60
        elif task in LARGE_TASKS:
            amp = .75 if task == "traverse" else 1.
            for name, value in (("waist_roll", -self.sign * 1.10/1.30), (f"{side}_elbow", 1.45/1.70),
                                (f"{side}_knee", .82), (f"{side}_hip_pitch", .50)):
                positive[self.names.index(name)] = amp * value
        self.positive_action = jp.asarray(physical_to_policy(positive, matrix), dtype=jp.float32)
        self.observation_size = m.nq + m.nv + 2*m.nu + 12 + 36 + 8 + 6 + 2 + 2 + 2 + 4 + 2 + 9 + 20
        version = "whole_body_joint_residual_v1" if controller == "residual" else "whole_body_selected_arm_ablation_v1"
        self.contracts = dict(
            model_abi=dict(nq=m.nq, nv=m.nv, nu=m.nu, names=list(self.names), xml_sha256=cm.model_sha256),
            observation=dict(id="whole_body_stance_obs_v1", size=self.observation_size),
            action=dict(id=version, size=30, active=30, coordinates=[*self.names, "left_grip", "right_grip", "allocator_bias"],
                        span_rad=np.asarray(self.span).tolist()), profile="baseline",
            environment=dict(variant=cm.variant.value, layout=cm.layout.name, task="whole_body_stance_v1",
                             goal=task, side=side, dt=self.dt, cadence=self.decision_dt,
                             seed_sha256=hashlib.sha256(np.asarray([*seed.qpos, *seed.torque_ff], dtype="<f8").tobytes()).hexdigest(),
                             contact=self.owner.contract["contract_sha256"]), GPU_source_preparation_intervals=0)
        if self.coherent:
            self.contracts["environment"]["reward"] = "sustained_signed_goal_v1"
        if self.coordinated:
            self.contracts["action"].update(id="whole_body_coordinated_residual_v1", physical_from_policy=matrix.tolist())
        if task in LARGE_TASKS:
            self.contracts["environment"].update(excursion_goal_m=self.movement_goal, episode_seconds=6., witness_ramp_s=2.1)
        self.reset_bank_report = None
        if self.reset_bank == "nominal":
            self.episode_base = jp.broadcast_to(self.base, (self.n, 27))
        else:
            self._configure_reset_bank()
        self._initial = None
        self._step_jit = jax.jit(self._step)

    def _configure_reset_bank(self):
        offsets, lanes = _reset_bank_cases(self.reset_bank, self.names, self.n, self.sign)
        base = np.asarray(self.base)
        refs = (base + np.deg2rad(offsets)).astype(base.dtype)
        # Do not clip a requested case into another case or into the nominal start.
        limits = np.asarray(self.ranges)
        if np.any((offsets != 0.) & ((refs < limits[:, 0]) | (refs > limits[:, 1]))):
            raise ValueError(f"Whole-body reset_bank={self.reset_bank} reference outside joint ROM")
        self.episode_base = jp.asarray(refs[lanes])
        self._bank_directions = self.sign * np.where(lanes % 2 == 0, 1., -1.)
        self._bank_ticks = tuple(round(s / self.dt) for s in (_BANK_RAMP_S, _BANK_SETTLE_S, _BANK_CALM_S))
        ramp_s = self._bank_ticks[0] * self.dt
        max_offset = np.max(np.abs(refs - base))
        if (ramp_s <= 0. or 1.5 * max_offset > .5 * ramp_s or 6. * max_offset > 2. * ramp_s**2
                or not 0 < self._bank_ticks[2] <= self._bank_ticks[1]):
            raise ValueError("Whole-body reset bank violates reference rate/acceleration or settle limits")
        # Keep recipe identity stable across repeated solves. Actual loads and
        # displacements are evidence, not bit-exact checkpoint compatibility.
        environment = self.contracts["environment"]
        bank = dict(id=self.reset_bank, version="waist_hip_precondition_v1", side=self.side,
                    source_settle_ticks=round(_SOURCE_SETTLE_S / self.dt), ramp_ticks=self._bank_ticks[0],
                    settle_ticks=self._bank_ticks[1], calm_ticks=self._bank_ticks[2],
                    min_lateral_m=_MIN_BANK_LATERAL_M, max_root_m=_MAX_BANK_ROOT_M, max_joint_deg=_MAX_BANK_JOINT_DEG,
                    offsets_deg=offsets.tolist(), motor_reference_rad=refs.tolist(), lane_cases=lanes.tolist())
        key = dict(bank=bank, source=environment["seed_sha256"], model=self.cm.model_sha256, dt=self.dt)
        bank["bank_sha256"] = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()
        environment["reset_bank"] = bank

    def demonstration_action(self, step):
        """Physically replayed motor witness, never called when sampling a policy."""
        if self.task not in LARGE_TASKS:
            return self.positive_action
        progress = jp.clip(step * self.decision_dt / 2.1, 0., 1.)
        return self.positive_action * (progress * progress * (3. - 2.*progress))

    def _samples(self, s, epoch):
        foot = (slice(None), jp.arange(2, 4), self.targets[2:])
        c, d = epoch.contacts, s.data
        force = epoch.collision_world[:, jp.arange(4), self.targets].at[:, :2].set(-epoch.load_world)
        loads, patches = c.normal_N[foot], c.regions_N[foot]
        slip, tangent = c.slip_mps[foot], c.tangent_N[foot]
        soles = d.geom_xmat[:, self.cm.limb_geoms[2:]]
        tilt = jp.rad2deg(jp.arcsin(jp.clip(-jp.sum(soles[:, :, :, 0] * self.ledge_up, axis=-1)
                                           * jp.array([1., -1.]), -1., 1.)))
        return force, loads, patches, slip, tangent, tilt

    def _observe(self, s, ref, rate, epoch, tick, stable):
        d = s.data
        force, load, patches, slip, tang, tilt = self._samples(s, epoch)
        goal = jp.array([float(("shift" if self.task in LARGE_TASKS else self.task) == t) for t in TASKS] +
                        [self.sign, self.movement_goal, UNLOAD_FRACTION, .65, .15])
        l = d.geom_xpos[:, self.cm.limb_geoms]
        frames = d.geom_xmat[:, self.cm.limb_geoms]
        pull = self.cm.pull_local[self.targets[:2]].reshape(6)
        cap = self.cm.capacity[self.targets[:2]] / self.bw
        cone = self.cm.cone_cos[self.targets[:2]]
        return jp.concatenate((d.qpos, d.qvel, ref - d.qpos[:, self.qadr], rate,
            (l-self.limb_at_start).reshape(self.n, 12)*20., frames.reshape(self.n, 36),
            patches.reshape(self.n, 8)/self.bw, jp.broadcast_to(pull, (self.n, 6)),
            jp.broadcast_to(cap, (self.n, 2)), jp.broadcast_to(cone, (self.n, 2)), s.stamina,
            jp.concatenate((epoch.grip_valid, epoch.foot_support[:, jp.arange(2), self.targets[2:]]), axis=1),
            jp.stack((tick/self.max_ticks, stable/self.hold_ticks), axis=1), jp.broadcast_to(goal, (self.n, 9)),
            force.reshape(self.n, 12)/self.bw, load/self.bw, slip*100., tang/self.bw, tilt/45.), axis=1)

    def _guard(self, s, r):
        feet = jp.ones((self.n, 2), bool)
        hands = jp.ones_like(feet)
        outside = jp.zeros(self.n, bool)
        for epoch in (r.applied, r.endpoint, r.current):
            feet &= epoch.foot_support[:, jp.arange(2), self.targets[2:]]
            hands &= (epoch.hand_hold == self.targets[:2]) & epoch.grip_valid
            outside |= epoch.loaded_other | jp.any((jp.linalg.norm(epoch.collision_world, axis=-1) > 1e-6)
                                                    & ~self.permitted, axis=(1, 2))
        d = s.data
        rom = jp.any((d.qpos[:, self.qadr] < self.ranges[:, 0]-1e-6) |
                     (d.qpos[:, self.qadr] > self.ranges[:, 1]+1e-6), axis=1)
        return feet, hands, outside, rom

    def _calm(self, d):
        return ((jp.linalg.norm(d.qvel[:, :3], axis=1) <= .02) &
                (jp.linalg.norm(d.qvel[:, 3:6], axis=1) <= .05) &
                (jp.abs(d.qvel[:, self.vadr]).max(1) <= .10))

    def _goal(self, s, load, patches, tilt):
        d, f = s.data, self.foot
        shift = self.sign * (d.qpos[:, 0] - self.root_at_start[:, 0])
        unload = 1. - load[:, f] / jp.maximum(self.load_at_start[:, f], 5.)
        if self.task in BODY_TARGET_M:
            return shift / self.movement_goal, shift >= self.movement_goal
        if self.task == "unload":
            return unload / UNLOAD_FRACTION, unload >= UNLOAD_FRACTION
        if self.task == "edge":
            fraction = patches[:, f, 2] / jp.maximum(load[:, f], 1.)
            progress = jp.minimum(fraction/.65, tilt[:, f]/3.)
            return progress, (fraction >= .65) & (tilt[:, f] >= 3.) & (load[:, f] >= .15*self.bw)
        return jp.zeros(self.n), jp.ones(self.n, bool)

    def _step(self, e, action):
        with jax.default_matmul_precision("highest"):
            return self._advance(e, action)

    def _advance(self, e, action):
        valid = jp.isfinite(action).all(axis=1) & (jp.abs(action) <= 1.).all(axis=1)
        reject = ~valid & ~e.done
        action = jp.where(valid[:, None], action, 0.)
        if self.coordinated:
            action = action @ self.action_map.T
        base = self.base if self.reset_bank == "nominal" else e.joints_at_reset
        wanted = jp.clip(base + action[:, :27]*self.span, self.ranges[:, 0], self.ranges[:, 1])
        intent = action[:, 27:29]
        bias = action[:, 29]
        enabled = (jp.abs(bias) > .25) & ~e.done
        d0 = e.dynamics.data
        correction, used = jax.lax.cond(enabled.any(), lambda: self._allocate(e.dynamics,
            self.owner.measure(d0, e.dynamics.active_eq, d0.qvel), jp.zeros((self.n, 10)).at[:, 7].set(bias), enabled),
            lambda: (jp.zeros_like(wanted), jp.zeros(self.n, bool)))
        target = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))
        e = e._replace(reward=jp.zeros(self.n), elapsed=jp.zeros(self.n), done=e.done | reject,
                       operational_abort=e.operational_abort | reject)

        def tick(_, current):
            def live():
                freeze = current.done
                ref, rate, invalid = motor_reference(current.reference, current.rate,
                    jp.clip(8.*(wanted-current.reference), -1., 1.), self.ranges, self.dt)
                d = current.dynamics.data
                ctrl = jp.clip((self.ff + correction + self.kp*(ref - d.qpos[:, self.qadr]) - self.kd*d.qvel[:, self.vadr])
                               / self.gear, self.lo, self.hi)
                new, receipt = self.owner._step_impl(current.dynamics, ctrl, jp.where(freeze[:, None], 0., intent), target, "continuous")
                feet, hands, outside, rom = self._guard(new, receipt)
                reason = jp.where(outside, 2, jp.where(rom | invalid, 3, jp.where(feet.all(1) & hands.all(1), 0, 1)))
                post = new.data
                force, loads, patches, slip, tangent, tilt = self._samples(new, receipt.current)
                del force
                score, at_goal = self._goal(new, loads, patches, tilt)
                if self.task in ("unload", "edge"):
                    foot = (slice(None), jp.arange(2, 4), self.targets[2:])
                    for epoch in (receipt.applied, receipt.endpoint):
                        _, ok = self._goal(new, epoch.contacts.normal_N[foot], epoch.contacts.regions_N[foot], tilt)
                        at_goal &= ok
                old_tail = current.obs[:, -8:]
                # Last eight observation values: load, slip, shear, tilt (two each).
                old_score, _ = self._goal(current.dynamics, old_tail[:, :2]*self.bw,
                                          current.obs[:, self._patch_start:self._patch_start+8].reshape(self.n,2,4)*self.bw,
                                          old_tail[:, -2:]*45.)
                calm = self._calm(post)
                stable = jp.where(at_goal & calm & (reason == 0) & ~new.bad, current.stable_ticks+1, 0)
                success = stable >= self.hold_ticks
                terminal = success | (reason != 0)
                ticks = current.ticks + 1
                done = terminal | new.bad | (ticks >= self.max_ticks)
                work = jp.abs(ctrl * self.gear * d.qvel[:, self.vadr]) * self.dt
                delta = jp.clip(score, -.5, 1.25) - jp.clip(old_score, -.5, 1.25)
                reward = jp.where(reason == 0, .32*delta + .1*self.dt*(stable > 0), -.75)
                if self.coherent:
                    reward += .8 * self.dt * jp.where(reason == 0, jp.clip(score, -1., 1.), 0.)
                reward += success - .0007*work.sum(1) - .015*self.dt
                p = current.episode_metrics
                root = post.qpos[:, :3] - self.root_at_start
                com = post.subtree_com[:, self.root_body] - self.com_at_start
                limbs = post.geom_xpos[:, self.cm.limb_geoms] - self.limb_at_start
                joints = jp.abs(post.qpos[:, self.qadr]-self.joint_at_start)
                f = self.foot
                foot = (slice(None), jp.arange(2,4), self.targets[2:])
                slip_peak = jp.maximum(slip, jp.maximum(receipt.endpoint.contacts.slip_mps[foot], receipt.applied.contacts.slip_mps[foot]))
                p = p.at[:, 0].set(root[:, 0]).at[:, 1].max(jp.linalg.norm(root, axis=1)).at[:, 2].max(jp.linalg.norm(com, axis=1))
                p = p.at[:, 3:7].max(jp.linalg.norm(limbs, axis=2)).at[:, 7].max(joints[:, self.waist].max(1))
                p = p.at[:, 8].max(joints[:, self.hips].max(1)).at[:, 9].max(joints[:, self.ankles].max(1)).at[:, 10].max(joints.max(1))
                p = p.at[:, 11].add(work.sum(1)).at[:, 12].add(work[:, self.arms].sum(1)).at[:, 13].add(work[:, self.legs].sum(1))
                p = p.at[:, 14].max(slip_peak.max(1)).at[:, 15].set(loads[:, f])
                p = p.at[:, 16].max(1. - loads[:, f]/jp.maximum(self.load_at_start[:, f], 5.))
                p = p.at[:, 17:20].set(patches[:, f, jp.array([0, 2, 3])]).at[:, 20].set(tangent[:, f]).at[:, 21].set(tilt[:, f])
                p = p.at[:, 22].max(jp.maximum(stable-1,0)*self.dt).at[:, 23:25].max(~feet)
                p = p.at[:, 25].max(~hands.all(1)).at[:, 26].max(used)
                obs = self._observe(new, ref, rate, receipt.current, ticks, stable)
                old = current.dynamics
                dynamics = new._replace(data=_mask_integration_fields(new.data, old.data, freeze),
                    **{k: _lanes(~freeze, getattr(new,k),getattr(old,k)) for k in new._fields[1:]})
                nxt = Episode(dynamics, ref, rate, current.joints_at_reset, obs, ticks, stable, p,
                              current.reward+reward, current.elapsed+self.dt, done, success, reason, new.bad, terminal)
                return Episode(dynamics, *(_lanes(~freeze, a, b) for a,b in zip(nxt[1:], current[1:])))
            return jax.lax.cond(current.done.all(), lambda: current, live)
        return jax.lax.fori_loop(0, self.substeps, tick, e)

    def _precondition(self, nominal, nominal_epoch, targets):
        ramp_ticks, settle_ticks, calm_ticks = self._bank_ticks
        ref = self.episode_base
        idle = jp.zeros((self.n, 2), jp.int32)

        @jax.jit
        def prepare(dyn, epoch):
            def more(carry):
                tick, _, _, failure, _ = carry
                return (tick < ramp_ticks + settle_ticks) & ~failure.any()

            def advance(carry):
                tick, state, _, _, calm = carry
                d = state.data
                # Zero endpoint slopes; no pose, velocity or contact-state writes.
                u = jp.minimum((tick + 1) / ramp_ticks, 1.)
                blend = u*u*(3. - 2.*u)
                command = jp.where(tick < ramp_ticks, self.base + blend * (ref - self.base), ref)
                ctrl = jp.clip((self.ff + self.kp*(command - d.qpos[:, self.qadr]) - self.kd*d.qvel[:, self.vadr])
                               / self.gear, self.lo, self.hi)
                state, receipt = self.owner._step_impl(state, ctrl, idle, targets, "hybrid")
                feet, hands, outside, rom = self._guard(state, receipt)
                reason = jp.where(state.bad, 4, jp.where(outside, 2,
                                  jp.where(rom, 3, jp.where(feet.all(1) & hands.all(1), 0, 1))))
                calm = jp.where((tick >= ramp_ticks) & (reason == 0) & self._calm(d) & self._calm(state.data),
                                calm + 1, 0)
                return tick + 1, state, receipt.current, reason.astype(jp.int32), calm

            zero = jp.zeros(self.n, jp.int32)
            return jax.lax.while_loop(more, advance, (jp.int32(0), dyn, epoch, zero, zero))

        with jax.default_matmul_precision("highest"):
            ticks, state, epoch, failure, calm = prepare(nominal, nominal_epoch)
        if bool(failure.any()) or bool((calm < calm_ticks).any()):
            # Reasons mirror the rollout (1 support, 2 unexpected load, 3 ROM),
            # plus 4 invalid solve. Nothing falls back to the nominal state.
            raise ValueError(f"Whole-body reset_bank={self.reset_bank} failed Warp settling at bank tick {int(ticks)}: "
                             f"reasons={np.asarray(failure)}, calm_ticks={np.asarray(calm)}")
        return state, epoch

    def _measure_reset_bank(self, nominal, nominal_epoch, state, epoch):
        old, new = nominal.data, state.data
        root = np.asarray(new.qpos[:, :3] - old.qpos[:, :3])
        joint = np.rad2deg(np.asarray(new.qpos[:, self.qadr] - old.qpos[:, self.qadr]))
        signed = self._bank_directions * root[:, 0]
        root_m = np.linalg.norm(root, axis=1)
        joint_max = np.abs(joint).max(axis=1)
        if not ((signed >= _MIN_BANK_LATERAL_M) & (root_m <= _MAX_BANK_ROOT_M)
                & (joint_max <= _MAX_BANK_JOINT_DEG)).all():
            raise ValueError(f"Whole-body reset_bank={self.reset_bank} outside measured perturbation bounds: "
                             f"signed_x_mm={1000*signed}, root_mm={1000*root_m}, joint_deg={joint_max}")
        _, foot, _, _, tangent, _ = self._samples(state, epoch)
        foot_nominal = self._samples(nominal, nominal_epoch)[1]
        hand = jp.linalg.norm(epoch.load_world, axis=-1)
        hand_nominal = jp.linalg.norm(nominal_epoch.load_world, axis=-1)
        com = new.subtree_com[:, self.root_body] - old.subtree_com[:, self.root_body]
        measurements = dict(root_delta_m=root, com_delta_m=com, joint_delta_deg=joint,
                            foot_normal_N=foot, foot_tangent_N=tangent, hand_net_N=hand,
                            nominal_foot_normal_N=foot_nominal, nominal_hand_net_N=hand_nominal)
        measurements = {k: np.asarray(v) for k, v in measurements.items()}
        if not all(np.isfinite(v).all() for v in measurements.values()):
            raise ValueError("Whole-body reset bank produced nonfinite measurements")
        bank = self.contracts["environment"]["reset_bank"]
        return dict(id=self.reset_bank, bank_sha256=bank["bank_sha256"], lane_cases=bank["lane_cases"],
                    measured_vs="same_lane_nominal_admission", **{k: v.tolist() for k, v in measurements.items()})

    def initial(self):
        if self._initial is not None:
            return self._initial
        s = self.owner.reset(self.qpos)
        ref = jp.broadcast_to(self.base, (self.n, 27))
        targets = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))

        @jax.jit
        def admit(dyn):
            def settle(i, carry):
                state, clean, _ = carry
                d = state.data
                ctrl = jp.clip((self.ff+self.kp*(ref-d.qpos[:,self.qadr])-self.kd*d.qvel[:,self.vadr])/self.gear,
                               self.lo, self.hi)
                state, r = self.owner._step_impl(state, ctrl, jp.full((self.n,2), i == 0, dtype=jp.int32), targets, "hybrid")
                feet, hands, outside, rom = self._guard(state, r)
                return state, clean & jp.all(feet.all(1) & hands.all(1) & ~outside & ~rom & ~state.bad), r.current
            epoch = self.owner.measure(dyn.data, dyn.active_eq, dyn.data.qvel)
            return jax.lax.fori_loop(0, round(_SOURCE_SETTLE_S/self.dt), settle, (dyn, jp.asarray(True), epoch))

        with jax.default_matmul_precision("highest"):
            s, clean, epoch = admit(s)
        if not bool(clean):
            raise ValueError(f"Whole-body source failed guarded Warp admission/settling: holds={np.asarray(epoch.hand_hold)}"
                             f" feet={np.asarray(epoch.foot_support[:, jp.arange(2),self.targets[2:]])}")
        prep_ticks = round(_SOURCE_SETTLE_S/self.dt)
        if self.reset_bank != "nominal":
            prepared, prepared_epoch = self._precondition(s, epoch, targets)
            self.reset_bank_report = self._measure_reset_bank(s, epoch, prepared, prepared_epoch)
            s, epoch, ref = prepared, prepared_epoch, self.episode_base
            prep_ticks += sum(self._bank_ticks[:2])
        self.limb_at_start = s.data.geom_xpos[:, self.cm.limb_geoms]
        self.root_at_start = s.data.qpos[:, :3]
        self.com_at_start = s.data.subtree_com[:, self.root_body]
        self.joint_at_start = s.data.qpos[:, self.qadr]
        self.load_at_start = self._samples(s, epoch)[1]
        m = self.cm.native
        self._patch_start = m.nq + m.nv + 2*m.nu + 12 + 36
        i, z, b = jp.zeros(self.n, jp.int32), jp.zeros(self.n), jp.zeros(self.n,bool)
        obs = self._observe(s, ref, jp.zeros_like(ref), epoch, i, i)
        p = jp.zeros((self.n, len(self.metric_names))).at[:, 15].set(self.load_at_start[:, self.foot])
        self.contracts["GPU_source_preparation_intervals"] = self.n * prep_ticks
        self._initial = Episode(s, ref, jp.zeros_like(ref), ref, obs, i, i, p, z,z,b,b,i,b,b)
        return self._initial

    def trace_fields(self, state):
        d, o = state.dynamics.data, state.obs
        return dict(force_world_N=o[:, -20:-8].reshape(self.n,4,3)*self.bw,
                    peak_support_slip_mps=state.episode_metrics[:,14], root_displacement_m=d.qpos[:,:3]-self.root_at_start,
                    com_displacement_m=d.subtree_com[:,self.root_body]-self.com_at_start,
                    foot_bands_N=o[:,self._patch_start:self._patch_start+8].reshape(self.n,2,4)*self.bw,
                    foot_slip_mps=o[:, -6:-4]/100., sole_tilt_deg=o[:, -2:]*45.)
