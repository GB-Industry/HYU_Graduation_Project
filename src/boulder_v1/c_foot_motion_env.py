"""Guarded C reverse-hover detached foot motion with a physical feedback prior."""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np

from .c_landing_env import CLandingEnv, RF
from .gpu_fast_rollout import _mask_integration_fields
from .unified_learning_env import Episode, _lanes


class CFootMotionEnv(CLandingEnv):
    """The knee coordinate controls path progress; all hinges retain small trims.

    This is not a landing task. The destination of the motion is a free-space
    target and the shoe must stay clear of both holds for the entire episode.
    """

    metric_names = ("longest_task_window_s", "peak_limb_m", "goal_error_m", "peak_limb_speed_mps",
                    "peak_root_m", "peak_com_m", "peak_foot_slip_mps", "absolute_work_j",
                    "projection_m", "max_shoe_alignment_rad", "fatigue_loss", "allocation_used")

    def __init__(self, cm, nworld, *, task="foot_motion", motion_distance=None, motion_duration=None,
                 motion_profile="cubic", **kwargs):
        if task != "foot_motion":
            raise ValueError("Expected a detached foot-motion task")
        super().__init__(cm, nworld, _detached_motion=True, **kwargs)
        if motion_profile not in ("cubic", "quintic"):
            raise ValueError("Expected cubic or quintic motion profile")
        self.motion_profile = motion_profile
        distance = .14 if motion_distance is None else float(motion_distance)
        duration = 1.8 if motion_duration is None else float(motion_duration)
        if not (.08 <= distance <= .14 and 1.2 <= duration <= 3.):
            raise ValueError("Foot motion requires 0.08-0.14 m and 1.2-3 s")
        self.distance, self.motion_duration = distance, duration
        direction = np.array([-.113, -.055, .065])
        self.chord = jp.asarray(direction / np.linalg.norm(direction) * distance) @ self.rot.T
        model = cm.native
        leg_bodies = [model.body(name).id for name in ("right_thigh", "right_shin", "right_foot")]
        self.owner.free_limb_geoms = jp.asarray(np.flatnonzero(np.isin(model.geom_bodyid, leg_bodies)))
        self.positive_action = jp.zeros(30).at[self.drive].set(.80)
        self.observation_size += 6
        self.contracts["observation"] = dict(id="c_detached_foot_obs_v1", size=self.observation_size)
        self.contracts["action"].update(id="c_detached_foot_rate_residual_v1", progress_coordinate=self.drive)
        del self.contracts["action"]["descent_coordinate"]
        self.contracts["environment"].update(goal="foot_motion", motion_distance_m=distance, motion_duration_s=duration,
                                             clear_flight_m=.0002)
        if cm.shoe == "toe-v1":
            if np.max(np.abs(cm.foot_vertices_normalized)) > 1.00001:
                raise ValueError("Toe hull exceeds the conservative box clearance envelope")
            self.contracts["environment"].update(shoe=cm.shoe, clearance="enclosing_anatomical_box_and_actual_manifolds",
                                                 hover_offset_tread_m=[0., -.018, 0.], calibration="heelward_v1")
        if motion_profile != "cubic":
            self.contracts["environment"]["motion_profile"] = motion_profile

    def _motion_obs(self, state, epoch, ref, rate, ticks, stable, progress):
        center = self._sole(state.data)[0]
        error = self.sole_start + self.chord - center
        obs = super()._observe(state, epoch, ref, rate, ticks, stable, progress/100., jp.zeros(self.n))
        return jp.concatenate((obs, error @ self.rot * 10., jp.broadcast_to(self.chord @ self.rot * 10., (self.n, 3))), 1)

    def _episode(self, s, epoch, ref, rate):
        initial = super()._episode(s, epoch, ref, rate)
        return initial._replace(obs=self._motion_obs(s, epoch, ref, rate, initial.ticks, initial.stable_ticks, initial.elapsed))

    def _step(self, e, action):
        with jax.default_matmul_precision("highest"):
            valid = jp.isfinite(action).all(1) & (jp.abs(action) <= 1.).all(1)
            reject = ~valid & ~e.done
            action = jp.where(valid[:, None], action, 0.)
            trim = action[:, :27] * self.span
            bias = action[:, 29]
            enabled = (jp.abs(bias) > .25) & ~e.done
            d = e.dynamics.data
            correction, used = jax.lax.cond(enabled.any(), lambda: self._allocate(e.dynamics,
                self.owner.measure(d, e.dynamics.active_eq, d.qvel), jp.zeros((self.n, 10)).at[:, 7].set(bias), enabled),
                lambda: (jp.zeros_like(trim), jp.zeros(self.n, bool)))
            targets = jp.broadcast_to(jp.asarray(self.targets[:2]), (self.n, 2))
            e = e._replace(reward=jp.zeros(self.n), elapsed=jp.zeros(self.n), done=e.done | reject,
                           operational_abort=e.operational_abort | reject)

            def tick(_, cur):
                def live():
                    freeze = cur.done
                    old = cur.dynamics
                    progress = jp.clip(cur.obs[:, self.goal_start] + action[:, self.drive]*self.dt/(.8*self.motion_duration), 0., 1.)
                    blend = progress**2 * (3.-2.*progress)
                    if self.motion_profile == "quintic":
                        blend = progress**3 * (10.+progress*(-15.+6.*progress))
                    pos = self.sole_start + blend[:, None] * self.chord
                    ref, rate, invalid, ctrl = self._pose_controller(old.data, cur.reference, cur.rate, pos, jp.zeros(self.n),
                                                                     trim, self.ff + .025*correction)
                    new, r = self.owner._step_impl(old, ctrl, jp.where(freeze[:, None], 0., action[:, 27:29]), targets, "continuous")
                    reason, _, _, _, _, _, slip = self._guard(new, r, hover=True)
                    forbidden = jp.zeros(self.n, bool)
                    speed = angle = jp.zeros(self.n)
                    for epoch in (r.applied, r.endpoint, r.current):
                        forbidden |= epoch.landing[:, 7] > 0.
                        speed = jp.maximum(speed, epoch.landing[:, 6])
                        angle = jp.maximum(angle, epoch.landing[:, 4])
                    forbidden |= self._gap(new.data, self.target_id) <= .0002
                    reason = jp.where(invalid, 3, jp.where((reason == 0) & forbidden, 6, reason))
                    displacement = self._sole(new.data)[0] - self.sole_start
                    projection = displacement @ self.chord / self.distance
                    error = jp.linalg.norm(displacement - self.chord, axis=1)
                    before = jp.linalg.norm(self._sole(old.data)[0] - self.sole_start - self.chord, axis=1)
                    at_goal = (progress >= 1.) & (error <= .01) & (projection >= self.distance-.01) & (angle <= np.deg2rad(3.))
                    stable = jp.where(at_goal & (reason == 0) & ~new.bad & (speed <= .005)
                                      & self._calm(old.data) & self._calm(new.data), cur.stable_ticks+1, 0)
                    success = stable >= self.stable_count
                    terminal = success | (reason != 0)
                    ticks = cur.ticks + 1
                    done = terminal | new.bad | (ticks >= self.max_ticks)
                    work = jp.abs(ctrl*self.gear*old.data.qvel[:, self.vadr]).sum(1)*self.dt
                    reward = jp.where(reason == 0, .4*(before-error)/self.distance + .2*self.dt*(stable>0) + success
                                      -.0007*work-.015*self.dt, -.75)
                    p = cur.episode_metrics.at[:, 0].max(jp.maximum(stable-1, 0)*self.dt)
                    p = p.at[:, 1].max(jp.linalg.norm(displacement, axis=1)).at[:, 2].set(error).at[:, 3].max(speed)
                    p = p.at[:, 4].max(jp.linalg.norm(new.data.qpos[:, :3]-self.root_start, axis=1))
                    p = p.at[:, 5].max(jp.linalg.norm(new.data.subtree_com[:, self.root_body]-self.com_start, axis=1))
                    p = p.at[:, 6].max(slip).at[:, 7].add(work).at[:, 8].set(projection).at[:, 9].max(angle)
                    p = p.at[:, 10].set((self.stamina_start-new.stamina).sum(1)).at[:, 11].max(used)
                    obs = self._motion_obs(new, r.current, ref, rate, ticks, stable, progress)
                    dyn = new._replace(data=_mask_integration_fields(new.data, old.data, freeze),
                        **{k: _lanes(~freeze, getattr(new,k), getattr(old,k)) for k in new._fields[1:]})
                    nxt = Episode(dyn, ref, rate, cur.joints_at_reset, obs, ticks, stable, p,
                                  cur.reward+reward, cur.elapsed+self.dt, done, success, reason, new.bad, terminal)
                    return Episode(dyn, *(_lanes(~freeze,a,b) for a,b in zip(nxt[1:],cur[1:])))
                return jax.lax.cond(cur.done.all(), lambda: cur, live)
            return jax.lax.fori_loop(0, self.substeps, tick, e)

    def trace_fields(self, state):
        fields = super().trace_fields(state)
        fields.pop("destination_normal_N")
        fields["peak_support_slip_mps"] = state.episode_metrics[:, 6]
        return fields

    def live_outcome(self, episode):
        outcome = super().live_outcome(episode)
        return dict(outcome, work_j=episode.episode_metrics[:, 7])
