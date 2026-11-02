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
    def __init__(self, directory, *, expected_sha256, tempo=1.):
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
        self.tempo = float(tempo)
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
        values = self.sample(self.ff, self.time(env))
        return dict(zip(env._names, values))
