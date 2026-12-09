"""CPU-only synthetic solves for the C live boundary."""

from collections import namedtuple
from dataclasses import replace
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_connected_env import CConnectedEnv
from boulder_v1.c_landing_env import CLandingEnv
from boulder_v1.c_live_skill import (
    ArtifactProvenance, LiveEndpointError, bind_live_skill, capture_live_endpoint, refresh_live_endpoint,
)
from boulder_v1.c_release_env import CReleaseEnv, ReleaseEpisode
from boulder_v1.contact_curriculum import INTEGRATION_FIELDS
from boulder_v1.unified_gpu import Epoch, State
from boulder_v1.unified_learning_env import Episode


class Data(namedtuple("Data", (*INTEGRATION_FIELDS, "qacc", "scratch"))):
    __slots__ = ()
    impl = "warp"

    def replace(self, **kwargs):
        return self._replace(**kwargs)


class Owner:
    nworld = 2
    directional = True

    def __init__(self, error=None):
        self.error = error
        self.contract = {"backend": "mjx-warp", "contract_sha256": "b" * 64}
        self.cm = SimpleNamespace(model_sha256="a" * 64, eq_hands=np.array([0, 1, 0], np.int32),
                                  rules=SimpleNamespace(cooldown_s=.3, directional_patience_s=.02))
        self.m = SimpleNamespace(eq_data=jp.arange(33, dtype=jp.float32).reshape(3, 11))
        self.holds = jp.arange(5)
        self.lower, self.upper = -jp.ones(27), jp.ones(27)
        self.blank = Data(
            time=jp.array(0.), qpos=jp.zeros(7), qvel=jp.zeros(6), act=jp.zeros(2), history=jp.zeros(3),
            qacc_warmstart=jp.zeros(6), plugin_state=jp.zeros(0), ctrl=jp.zeros(27), qfrc_applied=jp.zeros(6),
            xfrc_applied=jp.zeros((2, 6)), eq_active=jp.zeros(3, bool), mocap_pos=jp.zeros((1, 3)),
            mocap_quat=jp.zeros((1, 4)), userdata=jp.zeros(2), qacc=jp.zeros(6), scratch=jp.array(0., jp.float32),
        )
        self.forward_traces = self.measure_traces = 0

    def _flags(self, active):
        return (active[..., None] == jp.arange(3)).any(1)

    def state(self):
        n = self.nworld
        active = jp.array([[0, 1], [2, -1]], jp.int32)
        d = jax.vmap(lambda _: self.blank)(jp.arange(n))
        d = d.replace(time=jp.array([1.2, 3.4]), qpos=d.qpos.at[:, 3].set(1.), qvel=d.qvel + .1,
                      qacc_warmstart=d.qacc_warmstart.at[:, 0].set(jp.array([-0., 8.])), ctrl=d.ctrl + .3,
                      eq_active=self._flags(active), act=d.act + .2, history=d.history + 7.,
                      userdata=d.userdata + 6., mocap_pos=d.mocap_pos + .4,
                      mocap_quat=d.mocap_quat.at[:, 0, 0].set(1.))
        anchors = jp.broadcast_to(self.m.eq_data, (n, 3, 11)).at[1, 2, 0].set(1.)
        return State(d, anchors, active, jp.full((n, 2), .7), jp.zeros((n, 2)), jp.zeros((n, 2)),
                     jp.full((n, 4, 5), .25), jp.zeros(n, bool))

    def forward(self, d, anchors):
        self.forward_traces += 1
        assert isinstance(d.qpos, jax.core.Tracer)
        assert jax.config.jax_default_matmul_precision == "highest"
        new = d.replace(qacc=d.qvel * 23., scratch=anchors[:, 2, 0],
                        history=d.history + 1., qacc_warmstart=d.qacc_warmstart + 1.)
        if self.error == "time":
            new = new.replace(time=new.time.at[1].add(.002))
        if self.error in ("qacc", "qacc_warmstart"):
            new = new.replace(**{self.error: getattr(new, self.error).at[1, 0].set(jp.nan)})
        return new

    def measure(self, d, active, qvel):
        self.measure_traces += 1
        assert isinstance(qvel, jax.core.Tracer)
        n, h = self.nworld, self.holds.size
        vec = jp.zeros((n, 2, 3))
        # Re-emit a few values so the test can distinguish a fresh solve from
        # stale contact data and confirm the warmstart was already restored.
        sample = jp.stack((d.scratch, qvel[:, 0], d.qacc_warmstart[:, 0]), axis=1)
        if self.error == "measurement":
            sample = sample.at[1, 0].set(jp.nan)
        return Epoch(sample, jp.zeros((n, 4, h, 3)), jp.ones((n, 2, h), bool), active, vec, vec, vec,
                     active >= 0, jp.array([False, self.error == "overflow"]), jp.zeros(n, bool),
                     jp.zeros((n, 4, h), jp.int32))

    def reset(self, *args):
        raise AssertionError("owner reset")

    def physics(self, *args):
        raise AssertionError("refresh advanced physics")


class LiveBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(jax.default_device(jax.devices("cpu")[0]))
        self.provenance = ArtifactProvenance("live", "motor-admitted endpoint", "c" * 64)

    def endpoint(self, owner):
        return capture_live_endpoint(owner, owner.state(), jp.full((2, 27), .2), jp.full((2, 27), -.1),
                                     provenance=self.provenance)

    def test_forward_refreshes_derived_fields_but_carries_every_integration_input(self):
        owner = Owner()
        original = self.endpoint(owner)
        result = refresh_live_endpoint(owner, original)
        refreshed = result.endpoint
        self.assertIs(refreshed.owner, owner)
        self.assertIs(refreshed.provenance, self.provenance)
        self.assertEqual(refreshed.model_sha256, "a" * 64)
        self.assertEqual(refreshed.owner_contract_sha256, "b" * 64)
        self.assertIs(refreshed.reference, original.reference)
        self.assertIs(refreshed.rate, original.rate)
        self.assertEqual(result.restored_fields, ("history", "qacc_warmstart"))
        for name in INTEGRATION_FIELDS:
            before, after = (np.asarray(getattr(p.dynamics.data, name)) for p in (original, refreshed))
            self.assertEqual((before.shape, before.dtype, before.tobytes()), (after.shape, after.dtype, after.tobytes()), name)
        for name in State._fields[1:]:
            np.testing.assert_array_equal(getattr(original.dynamics, name), getattr(refreshed.dynamics, name))
        np.testing.assert_allclose(result.epoch.contacts, [[22., .1, -0.], [1., .1, 8.]])
        np.testing.assert_allclose(refreshed.dynamics.data.qacc, 2.3)
        np.testing.assert_array_equal(original.dynamics.data.scratch, [0., 0.])
        refresh_live_endpoint(owner, refreshed)
        self.assertEqual((owner.forward_traces, owner.measure_traces), (1, 1))

    def test_replay_owner_and_contract_checks_precede_forward(self):
        owner, same_contract = Owner(), Owner()
        endpoint = self.endpoint(owner)
        replay = ArtifactProvenance("replay", "archived rollout", "d" * 64)
        with self.assertRaisesRegex(LiveEndpointError, "provenance"):
            capture_live_endpoint(owner, endpoint.dynamics, endpoint.reference, endpoint.rate, provenance=replay)
        with self.assertRaisesRegex(LiveEndpointError, "provenance"):
            bind_live_skill(SimpleNamespace(owner=owner), replace(endpoint, provenance=replay),
                            admit=lambda _: self.fail("replay reached admission"))
        with self.assertRaisesRegex(LiveEndpointError, "provenance"):
            bind_live_skill(SimpleNamespace(owner=owner), {"qpos": endpoint.dynamics.data.qpos},
                            episode=self.episode(CLandingEnv, endpoint))
        with self.assertRaisesRegex(LiveEndpointError, "different physics owner"):
            refresh_live_endpoint(same_contract, endpoint)
        with self.assertRaisesRegex(LiveEndpointError, "contract mismatch"):
            refresh_live_endpoint(owner, replace(endpoint, owner_contract_sha256="e" * 64))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ArtifactProvenance("live", "bad digest", "not-a-digest")
        self.assertEqual((owner.forward_traces, same_contract.forward_traces), (0, 0))

    def test_invalid_integration_and_grip_inputs_name_lanes_before_forward(self):
        owner = Owner()
        endpoint = self.endpoint(owner)
        s, d = endpoint.dynamics, endpoint.dynamics.data
        broken = s._replace(data=d.replace(
            qacc_warmstart=d.qacc_warmstart.at[1, 0].set(jp.inf), qacc=d.qacc.at[0, 0].set(jp.nan),
            history=d.history.at[0, 0].set(jp.nan), qfrc_applied=d.qfrc_applied.at[1, 0].set(.01),
            eq_active=d.eq_active.at[0, 0].set(False)),
            anchors=s.anchors.at[1, 0, 9].add(1.), active_eq=s.active_eq.at[0, 1].set(-2),
            stamina=s.stamina.at[1, 0].set(1.1), support_s=s.support_s.at[0, 0, 0].set(-1.))
        with self.assertRaises(LiveEndpointError) as caught:
            refresh_live_endpoint(owner, replace(endpoint, dynamics=broken, rate=endpoint.rate.at[1, 0].set(.6)))
        self.assertEqual(caught.exception.stage, "input")
        self.assertEqual(caught.exception.lanes, dict(active_eq=(0,), anchors=(1,), eq_active=(0,), history=(0,),
                                                     qacc=(0,), qacc_warmstart=(1,), qfrc_applied=(1,), rate=(1,),
                                                     stamina=(1,), support_s=(0,)))
        for wrong in (s._replace(anchors=s.anchors[:1]), s._replace(data=d.replace(eq_active=d.eq_active.astype(jp.int32)))):
            with self.assertRaisesRegex(LiveEndpointError, "abi"):
                refresh_live_endpoint(owner, replace(endpoint, dynamics=wrong))
        self.assertEqual(owner.forward_traces, 0)

    def test_forward_must_not_advance_and_bad_new_backend_solves_are_rejected(self):
        for error, stage, field in (("time", "forward", "time"), ("qacc", "solve", "qacc"),
                                    ("qacc_warmstart", "solve", "qacc_warmstart"), ("overflow", "solve", "epoch.bad"),
                                    ("measurement", "solve", "epoch.finite")):
            with self.subTest(error=error):
                owner = Owner(error)
                endpoint = self.endpoint(owner)
                with self.assertRaises(LiveEndpointError) as caught:
                    refresh_live_endpoint(owner, endpoint)
                self.assertEqual(caught.exception.stage, stage)
                self.assertEqual(caught.exception.lanes, {field: (1,)})

    def episode(self, cls, endpoint):
        n = endpoint.owner.nworld
        z, i, b = jp.zeros(n), jp.zeros(n, jp.int32), jp.zeros(n, bool)
        fields = (endpoint.dynamics, endpoint.reference, endpoint.rate, endpoint.reference, jp.ones((n, 3)),
                  i + 23, i + 7, jp.ones((n, 4)), z, z, b, b, i, b, b)
        return ReleaseEpisode(*fields, task=object()) if issubclass(cls, CReleaseEnv) else Episode(*fields)

    def test_active_carriers_use_only_explicit_step_preserving_episode_history(self):
        def forbid(*_):
            self.fail("live carrier reset")

        for cls, width in ((CConnectedEnv, 40), (CReleaseEnv, 31), (CLandingEnv, 30)):
            with self.subTest(carrier=cls.__name__):
                owner = Owner()
                endpoint = self.endpoint(owner)
                env = object.__new__(cls)
                env.owner, env.initial, env.reset_done = owner, forbid, forbid
                episode = self.episode(cls, endpoint)
                calls = []

                def step(ep, action):
                    calls.append(action)
                    d = ep.dynamics.data
                    return ep._replace(dynamics=ep.dynamics._replace(data=d.replace(time=d.time + .02)),
                                       ticks=ep.ticks + 10, done=jp.ones_like(ep.done))

                env._step_jit = step
                skill = bind_live_skill(env, endpoint, episode=episode)
                for name in episode._fields[1:]:
                    self.assertIs(getattr(skill.episode, name), getattr(episode, name), name)
                self.assertFalse(hasattr(skill, "initial"))
                self.assertFalse(hasattr(skill, "reset_done"))
                self.assertEqual(calls, [])
                with self.assertRaisesRegex(ValueError, "actions of shape"):
                    skill.step(jp.zeros((2, width - 1)))
                done = skill.step(jp.zeros((2, width)))
                self.assertIs(skill.step(jp.zeros((2, width))), done)
                self.assertEqual(len(calls), 1)
                self.assertIs(skill.endpoint.dynamics, done.dynamics)
                np.testing.assert_allclose(skill.endpoint.dynamics.data.time, endpoint.dynamics.data.time + .02)

    def test_new_admission_consumes_fresh_solve_and_cannot_change_state(self):
        owner = Owner()
        endpoint = self.endpoint(owner)
        env = SimpleNamespace(owner=owner)

        def admit(fresh):
            np.testing.assert_array_equal(fresh.epoch.contacts[:, 0], [22., 1.])
            return self.episode(CLandingEnv, fresh.endpoint)

        skill = bind_live_skill(env, endpoint, admit=admit)
        self.assertIs(skill.episode.dynamics, skill.entry.endpoint.dynamics)
        copied = bind_live_skill(env, endpoint, admit=lambda f: admit(f)._replace(rate=f.endpoint.rate.copy()))
        self.assertIs(copied.episode.rate, endpoint.rate)
        with self.assertRaisesRegex(LiveEndpointError, "replaced the owner or dynamics"):
            bind_live_skill(env, endpoint, admit=lambda f: admit(f)._replace(dynamics=endpoint.dynamics))
        with self.assertRaisesRegex(LiveEndpointError, "changed motor history"):
            bind_live_skill(env, endpoint, admit=lambda f: admit(f)._replace(rate=f.endpoint.rate * 0))
        with self.assertRaisesRegex(LiveEndpointError, "aborted lanes"):
            bind_live_skill(env, endpoint, admit=lambda f: admit(f)._replace(operational_abort=jp.array([True, False])))


if __name__ == "__main__":
    unittest.main()
