"""CPU JAX over scripted fake options only; not High-Level physical learning."""
import unittest
from unittest.mock import patch
import numpy as np
import jax
import jax.numpy as jp
import optax
from boulder_v1 import gpu_hierarchy as h
from tests.test_hybrid_options import fixture


class HybridLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.config.jax_platforms!="cpu":raise RuntimeError("CPU-only synthetic tests required")
        from jax._src import xla_bridge
        p=patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None);p.start();cls.addClassCleanup(p.stop)

    def setUp(self):
        import mujoco
        for module in (mujoco,mujoco._functions):
            for name in ("mj_step","mj_step1","mj_step2"):
                self.enterContext(patch.object(module,name,side_effect=AssertionError("No Native integration in math tests")))

    def test_native_option_interface_connects_observation_collection_and_PPO(self):
        library,session,_,_,_=fixture();state=session.reset();obs,_,_=library.observation(state)
        params=h.init_policy(len(obs),library.action_size)
        with self.assertRaises(ValueError):h.collect_hybrid_options(library,session,params,jax.random.PRNGKey(1),max_options=4)
        records,info=h.collect_hybrid_options(library,session,params,jax.random.PRNGKey(1),max_options=4,allow_chain_diagnostic=True)
        self.assertEqual(len(records),4);self.assertFalse(info["pending_or_unqualified"])
        self.assertTrue(records[-1]["terminated"])
        self.assertTrue(all(abs(r["duration_s"]-.04)<1e-10 for r in records))
        with self.assertRaises(ValueError):h.hybrid_ppo_batch(records)
        batch=h.hybrid_ppo_batch(records,allow_chain_diagnostic=True);opt=optax.adam(1e-6)
        _,_,metrics=h.ppo_update(params,opt.init(params),batch,opt)
        self.assertTrue(bool(metrics["finite"]));self.assertTrue(bool(metrics["valid"]))

    def test_SMDP_seconds_and_revalidation_are_not_unit_step_or_fake_failure(self):
        library,session,_,_,_=fixture();state=session.reset();obs,mask,_=library.observation(state)
        r=dict(obs=obs,mask=mask,actions=int(np.flatnonzero(mask)[0]),old_log_prob=0.,old_probabilities=mask/mask.sum(),
            value=0.,next_value=0.,reward=1.,duration_s=2.,terminated=False,
            receipt=dict(ppo_admissible=True,owner_token="A",start_time_s=0.,end_time_s=2.,source=("a","b","c","d"),destination=("a","b","c","d")))
        records=[r,r|dict(duration_s=4.,terminated=True,receipt=r["receipt"]|dict(start_time_s=2.,end_time_s=6.))]
        batch=h.hybrid_ppo_batch(records)
        np.testing.assert_allclose(batch["returns"],[1.+.99**2*.95**2,1.],rtol=1e-6)
        with self.assertRaises(ValueError):h.hybrid_ppo_batch([r|dict(receipt=dict(ppo_admissible=False))])
        other=records[1]|dict(reward=100.,receipt=records[1]["receipt"]|dict(owner_token="B"))
        np.testing.assert_allclose(h.hybrid_ppo_batch([r,other])["returns"],[1.,100.])
        for duration in (0.,-1.,float("nan")):
            with self.assertRaises(ValueError):h.hybrid_ppo_batch([r|dict(duration_s=duration)])

    def test_rule_uses_same_backend_but_is_not_off_policy_PPO_data(self):
        library,session,_,_,_=fixture();session.reset();receipts=h.evaluate_hybrid_rule(library,session,max_options=4)
        self.assertEqual(len(receipts),4);self.assertTrue(all(r["complete"] for r in receipts))

    def test_another_domains_fork_does_not_qualify_this_fixed_chain(self):
        from copy import deepcopy
        library,session,_,_,_=fixture();state=session.reset()
        other=deepcopy(library.witnesses["synthetic"]);other["domain"]="other"
        alternative=deepcopy(other["options"][0]);alternative["target"]="right_foot_target";other["options"].append(alternative)
        library.witnesses["other"]=other
        self.assertTrue(library.readiness()["meaningful_planning_qualified"])
        self.assertFalse(library.readiness(domain="synthetic")["meaningful_planning_qualified"])
        obs,_,_=library.observation(state);params=h.init_policy(len(obs),library.action_size)
        with self.assertRaises(ValueError):h.collect_hybrid_options(library,session,params,jax.random.PRNGKey(1))

    def test_shared_intent_and_partial_imitation_algebra_jit_on_CPU(self):
        from boulder_v1.target_control import integrate_support_intent,partial_imitation_mse
        np.testing.assert_allclose(jax.jit(lambda f:integrate_support_intent(f,jp.zeros(2),.02,xp=jp))(jp.ones(2)),1.)
        mask=jp.ones((2,26)).at[:,-1].set(0.)
        loss=jax.jit(lambda p:partial_imitation_mse(p,jp.zeros((2,26)),mask,xp=jp))(jp.zeros((2,26)).at[:,-1].set(100.))
        self.assertEqual(float(loss),0.)


if __name__=="__main__":unittest.main()
