from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np
import pytest

from boulder_v1 import c_landing_env, gpu_fast_rollout
from boulder_v1.c_active_reference_env import ACTION_ABI, OBSERVATION_ABI, RATE_COORDINATE, CActiveReferenceEnv
from boulder_v1.c_diverse_env import CDiverseFootEnv
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


@pytest.fixture
def model(monkeypatch):
    # Use the calibrated model and real contracts without constructing a Warp owner.
    monkeypatch.setattr(c_landing_env, "WarpContactEnv", lambda cm, n: SimpleNamespace(
        dt=cm.native.opt.timestep, contract={"contract_sha256": "cpu-test-owner"}))
    return build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL, shoe="toe-v1")


def test_active_abi_is_distinct_and_preserves_historical_channels(model):
    legacy = CDiverseFootEnv(model, 2)
    active = CActiveReferenceEnv(model, 2)
    old, new = (env.contracts["action"] for env in (legacy, active))
    assert old == dict(id="c_diverse_foot_rate_residual_v1", size=30, active=30, span_rad=legacy.span.tolist(),
                       coordinates=[*legacy.names, "left_grip", "right_grip", "allocator_bias"],
                       progress_coordinate=legacy.drive)
    assert new["id"] == ACTION_ABI
    assert new["size"] == new["active"] == active.action_size == active.active_actions == 31
    assert new["coordinates"] == old["coordinates"] + ["reference_rate"]
    assert new["span_rad"] == old["span_rad"]
    assert new["progress_coordinate"] == RATE_COORDINATE == 30
    assert new["reference_rate"]["speed_multipliers"] == [0., 1., 1.2]
    assert active.contracts["observation"] == dict(legacy.contracts["observation"], id=OBSERVATION_ABI)
    assert active.contracts["environment"] == legacy.contracts["environment"]
    np.testing.assert_array_equal(active.action_map, np.eye(31))
    np.testing.assert_array_equal(active.positive_action, jp.zeros(31))
    np.testing.assert_array_equal(legacy.positive_action, jp.zeros(30).at[legacy.drive].set(.8))
    probe = active._admission_probe(3)
    assert type(probe) is CActiveReferenceEnv and probe.n == 3
    np.testing.assert_array_equal(probe.positive_action, active.positive_action)
    assert type(legacy._admission_probe(3)) is CDiverseFootEnv


def test_reference_rates_and_clamping_match_the_advertised_duration(model):
    env = CActiveReferenceEnv(model, 7)
    action = jp.zeros((7, 31)).at[:, RATE_COORDINATE].set(jp.array([-1., -.5, 0., .5, 1., 0., 1.]))
    duration = jp.array([2., 2., 2., 2., 2., 1., 2.])
    progress = jp.array([.2, .2, .2, .2, .2, .2, .9999])
    actual = jax.jit(env._advance_progress)(progress, action, duration)
    np.testing.assert_allclose(actual, [.2, .2005, .201, .2011, .2012, .202, 1.], atol=1e-7, rtol=0.)
    legacy = CDiverseFootEnv(model, 7)
    old_action = jp.zeros((7, 30)).at[:, legacy.drive].set(jp.array([-1., -.5, 0., .5, .8, .8, 1.]))
    expected = jp.clip(progress + old_action[:, legacy.drive]*legacy.dt/(.8*duration), 0., 1.)
    np.testing.assert_array_equal(legacy._advance_progress(progress, old_action, duration), expected)


class _Data(NamedTuple):
    qpos: object
    qvel: object
    subtree_com: object
    grip: object

    def replace(self, **kwargs):
        return self._replace(**kwargs)


class _Dynamics(NamedTuple):
    data: _Data
    active_eq: object
    stamina: object
    bad: object


def test_shared_step_tracks_cubic_target_and_measured_slip(model, monkeypatch):
    env = CActiveReferenceEnv(model, 6)
    n, h = env.n, len(model.hold_ids)
    monkeypatch.setattr(gpu_fast_rollout, "INTEGRATION_FIELDS", _Data._fields)
    monkeypatch.setattr(env, "_sole", lambda d: (d.qpos[:, :3], None))
    monkeypatch.setattr(env, "_gap", lambda d, hold: jp.full(n, .01))
    monkeypatch.setattr(env, "_calm", lambda d: jp.ones(n, bool))
    monkeypatch.setattr(env, "_pose_controller", lambda d, ref, rate, pos, press, trim, ff:
                        (trim, rate, jp.zeros(n, bool), jp.zeros_like(trim).at[:, :3].set(pos)))
    monkeypatch.setattr(env, "_observe_goal", lambda s, ep, ref, rate, ticks, stable, progress, task:
                        jp.zeros((n, env.observation_size)).at[:, env.goal_start].set(progress))
    monkeypatch.setattr(env, "_allocate", lambda s, ep, cmd, enabled: (jp.zeros((n, 27)), enabled))
    env.owner.measure = lambda *args: None

    def physics(s, ctrl, grip, targets, mode):
        assert mode == "continuous"

        def sample(slip):
            return SimpleNamespace(hand_hold=targets, grip_valid=jp.ones((n, 2), bool),
                foot_support=jp.ones((n, 2, h), bool), loaded_other=jp.zeros(n, bool),
                collision_world=jp.zeros((n, 4, h, 3)), manifold_count=jp.zeros((n, 4, h)),
                landing=jp.zeros((n, 8)), contacts=SimpleNamespace(
                    normal_N=jp.zeros((n, 4, h)), slip_mps=jp.full((n, 4, h), slip)))

        d = s.data._replace(qpos=s.data.qpos.at[:, :3].set(ctrl[:, :3]), grip=grip)
        return s._replace(data=d), SimpleNamespace(applied=sample(.003), endpoint=sample(.009), current=sample(.005))

    env.owner._step_impl = physics
    d = _Data(jp.zeros((n, model.native.nq)), jp.zeros((n, model.native.nv)),
              jp.zeros((n, model.native.nbody, 3)), jp.zeros((n, 2)))
    s = _Dynamics(d, jp.zeros((n, 2)), jp.ones((n, 2)), jp.zeros(n, bool))
    duration = jp.array([2., 2., 2., 2., 2., 2.5])
    chord = jp.array([[-.1, -.05, .05]]) * jp.linspace(.8, 1.2, n)[:, None]
    e = env._new_episode(s, None, jp.zeros((n, 27)), jp.zeros((n, 27)), env.keys, jp.arange(n), chord, duration)
    e = e._replace(obs=e.obs.at[1, env.goal_start].set(.3))
    action = jp.broadcast_to(env.positive_action, (n, 31)).at[1:3, RATE_COORDINATE].set(jp.array([-1., 1.]))
    action = action.at[3, env.drive].set(1.).at[3, 27:30].set(jp.array([.4, -.4, .5]))
    action = action.at[4, RATE_COORDINATE].set(jp.nan)
    with pytest.raises(ValueError, match="Expected active-reference actions"):
        env.step(e, action[:, :30])
    nxt = env.step(e, action)

    progress = jp.array([.05, .3, .06, .05, 0., .04])
    np.testing.assert_allclose(nxt.obs[:, env.goal_start], progress, atol=2e-7)
    np.testing.assert_allclose(nxt.dynamics.data.qpos[:, :3], (progress**2*(3.-2.*progress))[:, None]*chord, atol=1e-7)
    np.testing.assert_array_equal(nxt.reference, jp.zeros_like(e.reference).at[3, env.drive].set(env.span[env.drive]))
    np.testing.assert_array_equal(nxt.dynamics.data.grip, jp.zeros((n, 2)).at[3].set(jp.array([.4, -.4])))
    np.testing.assert_array_equal(nxt.episode_metrics[:, 11], [0, 0, 0, 1, 0, 0])
    np.testing.assert_allclose(env.trace_fields(nxt)["peak_support_slip_mps"], [.009, .009, .009, .009, 0., .009])
    np.testing.assert_array_equal(nxt.ticks, [env.substeps]*4 + [0, env.substeps])
    np.testing.assert_allclose(nxt.elapsed, [env.decision_dt]*4 + [0., env.decision_dt], atol=1e-7)
    np.testing.assert_array_equal(nxt.operational_abort, [False]*4 + [True, False])
    np.testing.assert_array_equal(nxt.done, nxt.operational_abort)
