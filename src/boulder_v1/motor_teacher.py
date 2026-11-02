"""Cached command-guide teacher; labels exist only after its actual execution.

Legacy reference/torque arrays are control priors, not actions or native restart
states. This teacher emits a new 20 ms rate request and bounded motor-only prior.
No IK, contact-force injection, state adoption or training happens here.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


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
    def __init__(self, directory, *, expected_sha256, tempo=1., support_feedback=False):
        directory = Path(directory)
        path = directory / "dense_command_guide.npz"
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError("Guide bytes changed")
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
        self.tempo = float(tempo)
        self.support_feedback = support_feedback
        self.scope = ("current native-pose support torque estimate with explicit unload/load blending"
            if support_feedback else "cached motor torque prior, NOT measured contact forces")
        self._index, self._start = None, None
        for array in (self.times, self.positions, self.ff):
            array.flags.writeable = False

    def time(self, env, future=0.):
        index = min(env._move_index, env._task_moves - 1)
        if self._index != index:
            self._index, self._start = index, float(env.data.time)
        begin, end = self.windows[index]
        return min(end - env.spec.timestep_s, begin + self.tempo * (float(env.data.time) - self._start + future))

    def sample(self, values, time):
        right = min(len(self.times) - 1, max(1, int(np.searchsorted(self.times, time, side="right"))))
        left = right - 1
        b = np.clip((time - self.times[left]) / (self.times[right] - self.times[left]), 0., 1.)
        return (1. - b) * values[left] + b * values[right]

    def action(self, env):
        time = self.time(env, env.spec.policy_period_s)
        target = self.sample(self.positions, time)
        action = rate_request(np.asarray(env.q_ref)[env._qi], np.asarray(env.qd_ref)[env._vi], target,
            dt=env.spec.timestep_s, steps=env.spec.frame_skip)
        if env.goal is not None and env.goal[0].is_hand:
            release = self.releases[self._index]
            if release is not None and self.time(env) >= release:
                action[-1] = 1. if env._released else -1.
        return action.astype(np.float32)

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
            elif env._separated and env._valid_foot(snapshot[moving], target):
                since = env._support_times[moving]
                load = 0. if since is None else max(0., float(env.data.time) - since)
                b, _ = minimum_jerk(load, 2.)
                four = {**base, moving: target}
                low = estimate(base)
                if b <= 0.:
                    return low
                high = estimate(four)
                return {n: (1. - b) * low[n] + b * high[n] for n in env._names}
            else:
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
