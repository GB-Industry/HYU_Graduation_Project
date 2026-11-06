"""Offline runtime/frozen-state regressions, never a campaign retry."""
from typing import NamedTuple
from unittest.mock import patch
import unittest
import numpy as np
import jax
import jax.numpy as jp
from scripts.grounded_learning import evaluation_headroom
from boulder_v1.gpu_env import GpuClimbingEnv
from boulder_v1 import gpu_learning as learning


class GroundedLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.config.jax_platforms!="cpu":raise RuntimeError("CPU-only offline tests")
        from jax._src import xla_bridge
        p=patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None);p.start();cls.addClassCleanup(p.stop)

    def test_headroom_refuses_unbounded_or_insufficient_evaluation_tail(self):
        self.assertFalse(evaluation_headroom(129.));self.assertTrue(evaluation_headroom(131.))
        self.assertFalse(evaluation_headroom(69.,30.));self.assertTrue(evaluation_headroom(71.,30.))
        self.assertFalse(evaluation_headroom(100.,float("nan")));self.assertFalse(evaluation_headroom(float("inf")))

    def test_terminal_worlds_do_not_execute_physics_or_controller(self):
        class State(NamedTuple):
            done:object;move:object;reward:object;elapsed:object;count:object
        calls=[]
        class Env:
            nworld=2;decimation=10;dt=.002
            def _native(self,s,a):
                jax.debug.callback(lambda _:calls.append(1),jp.asarray(0))
                count=s.count+1
                return s._replace(count=count,done=count>=2,reward=jp.ones(2),elapsed=jp.full(2,.002))
            def _select(self,mask,a,b):return jax.tree.map(lambda x,y:jp.where(mask,y,x),a,b)
        env=Env();z=jp.zeros(2)
        run=jax.jit(lambda s:GpuClimbingEnv._step(env,s,jp.zeros((2,26))))
        terminal=State(jp.ones(2,bool),jp.zeros(2,jp.int32),z,z,jp.zeros(2,jp.int32))
        result=run(terminal);jax.block_until_ready(result)
        self.assertEqual(calls,[]);np.testing.assert_array_equal(result.count,0.)
        mixed=terminal._replace(done=jp.array([True,False]));result=run(mixed);jax.block_until_ready(result)
        self.assertEqual(len(calls),2);np.testing.assert_array_equal(result.count,[0,2]);np.testing.assert_allclose(result.elapsed,[0,.004])

    def test_full_range_latent_does_not_change_bounded_physical_actions(self):
        learner=learning.init_learner(3);params=learner.params|dict(actor=learner.params["actor"]|dict(b=jp.full(26,4.)))
        bounded=learning.actor_critic(params,jp.zeros((1,3)),2.)[0]
        full=learning.actor_critic(params,jp.zeros((1,3)),0.)[0]
        self.assertGreater(float(jp.tanh(full[0,0])),.999)
        self.assertLess(float(jp.tanh(bounded[0,0])),.965)
        self.assertTrue(bool(jp.all(jp.abs(jp.tanh(full))<=1.)))


if __name__=="__main__":unittest.main()
