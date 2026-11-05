"""CPU-only categorical/SMDP math; no climbing episodes or GPU imports."""
import os
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch
import jax
import jax.numpy as jp
import numpy as np
import optax
from boulder_v1 import gpu_hierarchy as h


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.config.jax_platforms!="cpu": raise RuntimeError("JAX_PLATFORMS=cpu required")
        from jax._src import xla_bridge
        p=patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None); p.start(); cls.addClassCleanup(p.stop)

    def test_masked_policy_never_selects_invalid_edges_and_flags_empty_masks(self):
        p=h.init_policy(7,33); obs=jp.ones((3,7))
        mask=jp.zeros((3,33),bool).at[0,0].set(True).at[0,2].set(True).at[1,32].set(True)
        action,info=h.act(p,obs,mask,jax.random.PRNGKey(2))
        self.assertIn(int(action[0]),(0,2)); self.assertEqual(int(action[1]),32)
        np.testing.assert_array_equal(info["valid"],[True,True,False])
        self.assertTrue(np.isfinite(info["log_prob"]).all())

    def test_profile_ablation_removes_only_explicit_capabilities(self):
        env=SimpleNamespace(nworld=2,observation_layout={"profile":[1,3]},
            scene=SimpleNamespace(contact_regions=[SimpleNamespace(position=(0.,0.,1.))]),
            high_level_mask=lambda s:jp.ones((2,5),bool))
        s=SimpleNamespace(obs=jp.ones((2,6)),data=SimpleNamespace(qpos=jp.zeros((2,32))))
        full,mask=h.observe(env,s); blank,_=h.observe(env,s,profile_conditioned=False)
        np.testing.assert_array_equal(full[:,:6],1.); np.testing.assert_array_equal(blank[:,1:3],0.)
        np.testing.assert_array_equal(blank[:,3:6],1.); self.assertEqual(mask.shape,(2,5))

    def test_categorical_ppo_proposal_is_transactional(self):
        p=h.init_policy(4,3); obs=jp.arange(16,dtype=jp.float32).reshape(4,4)/10
        mask=jp.ones((4,3),bool); logp,prob,v,_,_=h.distribution(p,obs,mask)
        actions=jp.array([0,1,0,1]); selected=jp.take_along_axis(logp,actions[:,None],axis=1)[:,0]
        batch=dict(obs=obs,mask=mask,actions=actions,old_log_prob=selected,old_probabilities=prob,
            advantage=jp.array([1.,-1.,1.,-1.]),returns=v+.1)
        opt=optax.adam(1.); state=opt.init(p)
        new,new_state,m=jax.jit(lambda p,s:h.ppo_update(p,s,batch,opt,max_kl=1e-10))(p,state)
        self.assertFalse(bool(m["accepted"]))
        for a,b in zip(jax.tree.leaves((p,state)),jax.tree.leaves((new,new_state))): np.testing.assert_array_equal(a,b)
        opt=optax.adam(1e-6); state=opt.init(p)
        _,_,m=h.ppo_update(p,state,batch,opt); self.assertTrue(bool(m["accepted"]))

    def test_invalid_recorded_action_is_not_admitted_to_ppo(self):
        p=h.init_policy(2,3); obs=jp.ones((2,2)); mask=jp.array([[True,False,True]]*2)
        logp,prob,v,_,_=h.distribution(p,obs,mask)
        _,m=h.ppo_loss(p,obs,mask,jp.ones(2,jp.int32),jp.zeros(2),prob,jp.ones(2),v)
        self.assertFalse(bool(m["valid"]))

    def test_async_options_accumulate_actual_duration_and_do_not_resurrect(self):
        class State(NamedTuple):
            obs:object;reward:object;done:object;failure:object;elapsed:object;moving:object;skill_complete:object;operational_abort:object
        class Env:
            task="command"; nworld=2; holds=(0,1)
            def command_discrete(self,s,a): return s._replace(moving=jp.zeros(2,jp.int32)),jp.ones(2,bool)
            def step(self,s,a):
                count=s.obs[:,0]+1; complete=count>=jp.array([2,4])
                return s._replace(obs=count[:,None],reward=jp.ones(2),elapsed=jp.full(2,.02),
                    skill_complete=complete,moving=jp.where(complete,-1,0))
            def _select(self,mask,s,new):
                return jax.tree.map(lambda a,b:jp.where(mask.reshape((2,)+(1,)*(a.ndim-1)),b,a),s,new)
        env=Env(); z=jp.zeros(2); s=State(jp.zeros((2,1)),z,jp.zeros(2,bool),jp.zeros(2,jp.int32),z,
            jp.zeros(2,jp.int32),jp.zeros(2,bool),jp.zeros(2,bool))
        run=jax.jit(lambda s:h.option_step(env,s,jp.zeros(2,jp.int32),lambda o:jp.zeros((2,26)),max_low_decisions=5))
        after,m=run(s)
        np.testing.assert_allclose(m["duration_s"],[.04,.08]); np.testing.assert_array_equal(after.obs[:,0],[2,4])
        self.assertFalse(np.any(m["option_timeout"]))
        _,m=h.option_step(env,s,jp.zeros(2,jp.int32),lambda o:jp.zeros((2,26)),max_low_decisions=1)
        self.assertTrue(np.all(m["option_timeout"])); self.assertFalse(np.any(m["failure"]))


if __name__=="__main__": unittest.main()
