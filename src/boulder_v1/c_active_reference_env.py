"""Opt-in C Toe-v1 diverse-foot carrier with a clock independent of all hinge trims."""
from __future__ import annotations

import jax.numpy as jp

from .c_diverse_env import CDiverseFootEnv


ACTION_ABI = "c_active_reference_rate_residual_v1"
OBSERVATION_ABI = "c_active_reference_obs_v1"
RATE_COORDINATE = 30
_MAX_SPEEDUP = .20


class CActiveReferenceEnv(CDiverseFootEnv):
    """Same detached-foot task and physics, with a new 31-coordinate policy ABI.

    Slots 0:27 are independent normalized reference trims in actuator order,
    including the right knee. ``span_rad`` in the action contract lists the
    half-span for each hinge: 0.0006 rad on the moving leg and 1.2% of the
    standard residual half-span elsewhere. Slots 27 and 28 are left/right
    grip intents (release below -0.5, acquire above +0.5, otherwise keep).
    Slot 29 is the inherited support allocator bias, active outside +/-0.25.

    Slot 30 modulates the cubic path clock, not motor gains or the physics
    timestep. At -1 the reference holds its current place on the path; at 0 it
    advances one full path per advertised duration; at +1 it runs at 1.2x.
    The mapping is linear between these points and never reverses. Physics,
    guards, and the episode clock keep running even when the reference pauses.
    """

    action_size = active_actions = RATE_COORDINATE + 1

    def __init__(self, cm, nworld, **kwargs):
        super().__init__(cm, nworld, **kwargs)
        # The named positive witness is the nominal active controller, not a
        # positive rate perturbation. Admission uses this exact command.
        self.positive_action = jp.zeros(self.action_size, dtype=self.span.dtype)
        self.action_map = jp.eye(self.action_size, dtype=self.action_map.dtype)
        self.contracts["observation"]["id"] = OBSERVATION_ABI
        action = self.contracts["action"]
        action.update(id=ACTION_ABI, size=self.action_size, active=self.active_actions,
                      coordinates=[*action["coordinates"], "reference_rate"], progress_coordinate=RATE_COORDINATE,
                      reference_rate=dict(mapping="piecewise_linear", normalized_knots=[-1., 0., 1.],
                                          speed_multipliers=[0., 1., 1.+_MAX_SPEEDUP],
                                          nominal="one_path_per_motion_duration_s"))

    def _advance_progress(self, progress, action, duration):
        command = action[:, RATE_COORDINATE]
        speed = 1. + jp.where(command <= 0., command, _MAX_SPEEDUP * command)
        return jp.clip(progress + speed*self.dt/duration, 0., 1.)

    def _step(self, e, action):
        if action.shape != (self.n, self.action_size):
            raise ValueError(f"Expected active-reference actions with shape {(self.n, self.action_size)}")
        return super()._step(e, action)

    def _admission_probe(self, nworld):
        return CActiveReferenceEnv(self.cm, nworld)
