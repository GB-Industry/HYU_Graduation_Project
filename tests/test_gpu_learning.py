"""Fresh CPU JAX math and synthetic process supervision; no physical/cloud runs."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from tests.test_active_budget import assert_cancel_launch_ordering
from tests.test_gpu_budget import assert_owned_query_exit

ROOT = Path(__file__).resolve().parents[1]
COMMON = """
import importlib.util, json, os, sys
from pathlib import Path
from typing import NamedTuple
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
import jax
# JAX 0.8.2 discovers CUDA plugins even with JAX_PLATFORMS=cpu. Prevent
# registration/device probes as well as selecting the CPU for all math fixtures.
from unittest import TestCase
from unittest.mock import patch
from jax._src import xla_bridge
patch.object(xla_bridge, 'discover_pjrt_plugins', return_value=None).start()
import jax.numpy as jp
import numpy as np
import optax
assert jax.default_backend() == 'cpu'
assert not any(n.startswith('jax_plugins.xla_cuda') for n in sys.modules)
spec=importlib.util.spec_from_file_location('gpu_learning_cpu_math', Path.cwd()/'src/boulder_v1/gpu_learning.py')
g=importlib.util.module_from_spec(spec); sys.modules[spec.name]=g; spec.loader.exec_module(g)
assert 'mujoco' not in sys.modules and 'warp' not in sys.modules and 'torch' not in sys.modules
root=Path(os.environ['GPU_LEARNING_TEST_TMP'])
contracts=dict(model_abi={'model_xml_sha256':'a'*64,'nq':32,'nv':31,'nu':25},
    observation={'id':'synthetic_math_obs_v1','size':3},
    action={'id':'normalized_reference_rates_and_grip_v1','size':26},
    profile='baseline',environment={'task':'math_fixture_only','dt':.002,'decision_dt':.02})
class Budget:
    def __init__(self): self.calls=[]
    def charge(self, counter):
        assert counter == 'optimizer_updates'
        self.calls.append(counter)
class State(NamedTuple):
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    success: jax.Array
    failure: jax.Array
    elapsed: jax.Array
    terminated: jax.Array
class MathEnv:
    action_size=26
    observation_size=3
    def reset(self):
        return State(jp.zeros((2,3)),jp.zeros(2),jp.zeros(2,bool),jp.zeros(2,bool),
            jp.zeros(2,jp.int32),jp.zeros(2),jp.zeros(2,bool))
    def step(self,state,action):
        return state._replace(obs=state.obs+.01*action[:,:3],reward=1.-jp.mean(jp.square(action),axis=-1),
            elapsed=jp.full((2,),.02))
    def reset_done(self,state):
        return state._replace(obs=jp.where(state.done[:,None],0.,state.obs),
            done=jp.zeros(2,bool),terminated=jp.zeros(2,bool))
def batch_for(learner, observations=None):
    obs=jp.ones((4,3)) if observations is None else observations
    mean,std,value=g.actor_critic(learner.params,obs)
    return g.Batch(obs,mean,g.tanh_log_prob(mean,mean,std),mean,std,value,
        jp.asarray([1.,-1.,.5,-.5]),value+.1)
def same_tree(a,b):
    for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True):
        np.testing.assert_array_equal(np.asarray(x),np.asarray(y))
def demonstrations(contracts=contracts, action_size=26):
    data=root/'demonstrations.npz'
    np.savez(data,observations=np.asarray([[0.,0.,0.],[2.,2.,2.],[100.,100.,100.]],np.float32),
        actions=np.zeros((3,action_size),np.float32),episode_id=np.asarray([0,0,1],np.int32))
    report=dict(schema='boulder_gpu_demonstration_validation_v1',accepted=True,
        data_sha256=g._sha(data),contracts=contracts,episodes={str(i):dict(physical_success=True,
        action_alignment_verified=True,no_scripted_attachments=True) for i in (0,1)})
    validation=root/'validation.json'; validation.write_text(json.dumps(report))
    manifest=dict(schema=g.DEMONSTRATION_SCHEMA,accepted=True,export_kind='validated_control_demonstrations',
        contracts=contracts,data={'file':data.name,'sha256':g._sha(data)},
        validation={'file':validation.name,'sha256':g._sha(validation)},
        split={'train_episode_ids':[0],'validation_episode_ids':[1]},
        collection_cost={'native_intervals':10,'active_seconds':.02,'usd':0})
    path=root/'demonstrations.json'; path.write_text(json.dumps(manifest))
    return path,manifest,validation,report
"""


class LearningMathTests(unittest.TestCase):
    def cpu(self, code):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(COMMON) + "\n" + textwrap.dedent(code)],
                cwd=ROOT, env=dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
                    XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                    JAX_COMPILATION_CACHE_DIR=str(Path(directory) / "jax-cache"),
                    GPU_LEARNING_TEST_TMP=directory), capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_policy_shapes_initial_std_finite_deterministic_and_residual_actions(self):
        self.cpu("""
            learner=g.init_learner(3)
            obs=jp.asarray([[0.,1.,-1.],[1e8,-1e8,0.]])
            a,z,logp,v,mean,logstd=g.policy_action(learner,obs)
            assert a.shape==(2,26) and v.shape==(2,) and logp.shape==(2,)
            assert np.isfinite(np.asarray((a,z,mean,logstd))).all()
            np.testing.assert_allclose(np.exp(logstd),.05,rtol=1e-6)
            assert np.max(np.abs(a))<=1 and np.max(np.abs(mean))<=2
            same_tree(g.policy_action(learner,obs),g.policy_action(learner,obs))
            np.testing.assert_array_equal(g.infer(learner,obs,config=g.PPOConfig()),a)
            key=jax.random.PRNGKey(8)
            same_tree(g.policy_action(learner,obs,key=key),g.policy_action(learner,obs,key=key))
            baseline=jp.full((2,26),.95)
            residual=g.policy_action(learner,obs,baseline=baseline,residual_scale=.1)[0]
            np.testing.assert_allclose(residual,jp.clip(baseline+.1*a,-1.,1.))
            np.testing.assert_array_equal(g.infer(learner,obs,config=g.PPOConfig(mode='residual'),baseline=baseline),residual)
            try: g.infer(learner,obs,config=g.PPOConfig(mode='residual'))
            except ValueError: pass
            else: raise AssertionError('Silent residual-to-scratch inference')
            for kwargs in ({'initial_std':0},{'max_kl':float('nan')},{'epochs':True},{'mode':'ppo_script'}):
                try: g.PPOConfig(**kwargs)
                except ValueError: pass
                else: raise AssertionError('Invalid config admitted')
            """)

    def test_stable_tanh_log_probability_and_gradients(self):
        self.cpu("""
            latent=jp.asarray([[-100.,-30.,0.,30.,100.]])
            mu=jp.zeros_like(latent); std=jp.full_like(latent,np.log(.05))
            result=g.tanh_log_prob(latent,mu,std)
            assert np.isfinite(np.asarray(result)).all()
            grad=jax.grad(lambda z: jp.sum(g.tanh_log_prob(z,mu,std)))(latent)
            assert np.isfinite(np.asarray(grad)).all()
            z=jp.asarray([[-2.,.2,1.3]])
            expected=jp.sum(-.5*z*z-.5*np.log(2*np.pi)-jp.log(1-jp.tanh(z)**2),axis=-1)
            np.testing.assert_allclose(g.tanh_log_prob(z,jp.zeros_like(z),jp.zeros_like(z)),expected,atol=1e-6)
            np.testing.assert_allclose(g.gaussian_kl(mu,std,mu,std),0.,atol=1e-7)
            """)

    def test_group_initial_std_preserves_config_and_active_prefix_contracts(self):
        self.cpu("""
            from dataclasses import asdict, replace
            legacy=g.PPOConfig(active_actions=10)
            assert legacy.to_manifest_config()==asdict(legacy)
            assert vars(legacy)==asdict(legacy)|{'action_size':26}
            assert 'initial_std_groups' not in vars(legacy)
            groups=[[[6,4,5],.2],[[1],.1]]
            cfg=replace(legacy,initial_std_groups=groups)
            groups[0][0].append(9)
            assert cfg!=legacy and asdict(cfg)==asdict(legacy)
            assert cfg.to_manifest_config()['initial_std_groups']==[[[1],.1],[[4,5,6],.2]]
            assert replace(cfg,learning_rate=1e-4).initial_std_groups==cfg.initial_std_groups
            assert replace(cfg,initial_std_groups=[])==legacy

            learner=g.init_learner(3,config=cfg)
            expected=np.full(26,.05); expected[1]=.1; expected[4:7]=.2
            obs=jp.zeros((2,3))
            a,z,lp,_,mu,ls=g.policy_action(learner,obs,key=learner.key,active_actions=cfg.active_actions)
            np.testing.assert_allclose(np.exp(ls[0]),expected,rtol=1e-6)
            np.testing.assert_array_equal(a[:,10:],0.)
            np.testing.assert_array_equal(g.infer(learner,obs,config=cfg)[:,10:],0.)
            np.testing.assert_allclose(lp,g.tanh_log_prob(z[:,:10],mu[:,:10],ls[:,:10]))
            with TestCase().assertRaisesRegex(ValueError,'all policy coordinates'):
                g.policy_action(learner,obs,baseline=jp.ones_like(a),active_actions=10)

            # Verify the exact action sent to an environment is zero on the inactive tail.
            class TailEnv(MathEnv):
                def step(self,state,action):
                    return state._replace(reward=jp.sum(jp.abs(action[:,10:]),axis=-1))
            env=TailEnv()
            _,_,rollout=g.collect_rollout(env,env.reset(),learner,2,cfg)
            np.testing.assert_array_equal(rollout.reward,0.)
            batch=g.rollout_batch(rollout,learner.stats,cfg)
            _,metrics=g.ppo_loss(learner.params,batch,cfg)
            np.testing.assert_allclose(metrics['latent_entropy'],
                np.sum(np.log(expected[:10])+.5*np.log(2.*np.pi*np.e)),rtol=1e-6)
            np.testing.assert_array_equal(g.gaussian_kl(mu,ls,mu.at[:,10:].add(1),ls,10),0.)

            for bad in ({}, [[[],.1]], [[[10],.1]], [[[True],.1]], [[[0,0],.1]],
                        [[[0],.1],[[0],.2]], [[[1],0.]], [[[1],1e-5]], [[[1],1.1]],
                        [[[1],True]], [[[1],float('nan')]], [[0,.1]], [[0]]):
                with TestCase().assertRaises(ValueError):
                    replace(legacy,initial_std_groups=bad)

            for width in (26,30,31,40):
                c=g.PPOConfig(action_size=width,active_actions=width,initial_std_groups=[[[width-1],.3]])
                policy=g.init_learner(3,config=c)
                np.testing.assert_allclose(np.exp(policy.params['log_std'][-1]),.3)
                assert replace(c,epochs=1).action_size==width
                # Persist the init recipe, but restore learned stds, never re-initialize them.
                policy=policy._replace(params=dict(policy.params,log_std=policy.params['log_std']+.1))
                abi=contracts|{'action':dict(contracts['action'],size=width)}
                path=root/f'group-{width}'
                manifest=g.save_checkpoint(path,policy,config=c,contracts=abi)
                assert manifest['config']==c.to_manifest_config()
                restored,rc,receipt=g.load_checkpoint(path,expected_contracts=abi)
                assert rc==c and hash(rc)==hash(c) and rc.action_size==width and receipt==manifest
                same_tree(policy,restored)
            """)

    def test_actual_duration_gae_intrinsic_terminal_truncation_and_reset_masks(self):
        self.cpu("""
            reward=jp.ones((3,1)); value=jp.asarray([[1.],[2.],[4.]])
            next_value=jp.asarray([[2.],[4.],[float('nan')]])
            duration=jp.asarray([[.01],[.02],[.04]])
            terminated=jp.asarray([[False],[False],[True]])
            reset=jp.asarray([[False],[True],[True]])
            advantage,returns=g.gae(reward,value,next_value,duration,terminated,reset,
                gamma=.81,gae_lambda=.64,discount_dt=.02)
            np.testing.assert_allclose(advantage[:,0],[3.4128,2.24,-3.],rtol=1e-6)
            np.testing.assert_allclose(returns,advantage+value)
            # Rollout end without an intrinsic done still bootstraps.
            a,_=g.gae(jp.zeros((1,1)),jp.zeros((1,1)),jp.ones((1,1))*10,
                jp.ones((1,1))*.04,jp.zeros((1,1),bool),jp.zeros((1,1),bool),gamma=.81,discount_dt=.02)
            np.testing.assert_allclose(a,[[6.561]],rtol=1e-6)
            """)

    def test_normalization_merge_and_update_snapshot_is_frozen(self):
        self.cpu("""
            learner=g.init_learner(3)
            values=jp.arange(18,dtype=jp.float32).reshape((6,3))
            one=g.update_stats(learner.stats,values)
            two=g.update_stats(g.update_stats(learner.stats,values[:2]),values[2:])
            same_tree(one,two)
            np.testing.assert_allclose(one.mean,np.asarray(values).mean(axis=0))
            np.testing.assert_allclose(one.m2,np.square(np.asarray(values)-np.asarray(values).mean(axis=0)).sum(axis=0))
            learner=learner._replace(stats=one)
            config=g.PPOConfig(learning_rate=1e-6,epochs=1,minibatches=1)
            batch=batch_for(learner)
            result,_=jax.jit(lambda s: g.ppo_minibatch(s,batch,batch,config))(learner)
            same_tree(result.stats,learner.stats)
            """)

    def test_operational_overflow_discards_rollout_before_optimizer(self):
        self.cpu("""
            from collections import namedtuple
            AbortState=namedtuple('AbortState',State._fields+('operational_abort',))
            class AbortEnv(MathEnv):
                def reset(self):
                    return AbortState(*super().reset(),jp.zeros(2,bool))
                def step(self,state,action):
                    return super().step(state,action)._replace(operational_abort=jp.ones(2,bool))
                def reset_done(self,state): return state
            env=AbortEnv(); budget=Budget()
            try: g.train(env,env.reset(),updates=1,horizon=2,budget=budget,
                config=g.PPOConfig(epochs=1,minibatches=1))
            except RuntimeError as e: assert 'Operational simulation overflow' in str(e)
            else: raise AssertionError('Resource overflow entered PPO as physical failure')
            assert not budget.calls
            """)

    def test_transactional_kl_rejects_before_parameters_or_moments_commit(self):
        self.cpu("""
            config=g.PPOConfig(learning_rate=1.,max_kl=1e-8)
            learner=g.init_learner(3,config=config); batch=batch_for(learner)
            gradient=jax.tree.map(jp.zeros_like,learner.params)
            gradient['actor']['b']=jp.ones(26)
            updated,metrics=jax.jit(lambda s: g.transactional_update(s,gradient,batch,config))(learner)
            assert not bool(metrics['accepted']) and float(metrics['proposal_kl'])>config.max_kl
            same_tree(updated.params,learner.params); same_tree(updated.opt_state,learner.opt_state)
            assert int(updated.step)==1 and int(updated.accepted)==0 and int(updated.rejected)==1
            # A zero-change proposal must still inspect every full-rollout state.
            full=batch._replace(mean=batch.mean.at[-1].add(10.))
            updated,metrics=g.transactional_update(learner,jax.tree.map(jp.zeros_like,learner.params),full,config)
            assert not bool(metrics['accepted'])
            same_tree(updated.opt_state,learner.opt_state)
            """)

    def test_frozen_identity_reject_all_preserves_effective_actions(self):
        self.cpu("""
            config=g.PPOConfig(learning_rate=1.,max_kl=1e-8,normalization=g.FROZEN_IDENTITY)
            learner=g.init_learner(3,config=config)
            raw=jp.asarray([[30.,-11.,.2],[-29.,.5,-31.],[17.,14.,-13.],[2.,-20.,4.]])
            batch=batch_for(learner,raw)
            gradient=jax.tree.map(jp.zeros_like,learner.params)
            gradient['actor']['b']=jp.ones(26)
            updated,metrics=jax.jit(lambda s: g.transactional_update(s,gradient,batch,config))(learner)
            assert not bool(metrics['accepted']) and int(updated.rejected)==1
            same_tree(updated.opt_state,learner.opt_state)
            same_tree(updated.stats,learner.stats)
            np.testing.assert_array_equal(g.infer(updated,raw,config=config),g.infer(learner,raw,config=config))
            key=jax.random.PRNGKey(44)
            np.testing.assert_array_equal(g.infer(updated,raw,config=config,key=key),
                                          g.infer(learner,raw,config=config,key=key))
            """)

    def test_transaction_accepts_small_finite_update_and_rejects_nonfinite_state(self):
        self.cpu("""
            config=g.PPOConfig(learning_rate=1e-6)
            learner=g.init_learner(3,config=config); batch=batch_for(learner)
            gradient=jax.tree.map(jp.ones_like,learner.params)
            accepted,metrics=g.transactional_update(learner,gradient,batch,config)
            assert bool(metrics['accepted']) and int(accepted.accepted)==1
            assert any(not np.array_equal(x,y) for x,y in zip(jax.tree.leaves(accepted.opt_state),jax.tree.leaves(learner.opt_state)))
            gradient['critic']['b']=jp.full((1,),jp.nan)
            rejected,metrics=g.transactional_update(accepted,gradient,batch,config)
            assert not bool(metrics['accepted']) and not bool(metrics['proposal_finite'])
            same_tree(rejected.params,accepted.params); same_tree(rejected.opt_state,accepted.opt_state)
            assert int(rejected.step)==2 and int(rejected.rejected)==1
            # Finite parameter leaves do not guarantee finite critic outputs.
            huge=g.init_learner(3,config=config)
            huge.params['hidden'][-1]={'w':jp.zeros((128,128)),'b':jp.ones(128)}
            huge.params['critic']['w']=jp.full((128,1),np.finfo(np.float32).max)
            full=batch_for(learner)._replace(obs=jp.full((4,3),10.))
            gradient=jax.tree.map(jp.zeros_like,huge.params)
            rejected,metrics=g.transactional_update(huge,gradient,full,config)
            assert not bool(metrics['accepted']) and not bool(metrics['proposal_finite'])
            """)

    def test_device_scan_bootstraps_before_selected_world_resets(self):
        self.cpu("""
            class TruncationEnv(MathEnv):
                def step(self,state,action):
                    return state._replace(obs=jp.ones((2,3))*3,reward=jp.ones(2),
                        done=jp.ones(2,bool),terminated=jp.zeros(2,bool),elapsed=jp.full((2,),.002))
            env=TruncationEnv(); learner=g.init_learner(3); config=g.PPOConfig()
            state,_,rollout=jax.jit(lambda s: g.collect_rollout(env,s,learner,2,config))(env.reset())
            expected=g.actor_critic(learner.params,g.normalize(learner.stats,jp.ones((2,3))*3))[2]
            np.testing.assert_allclose(rollout.next_value[0],expected,rtol=1e-6,atol=1e-6)
            np.testing.assert_array_equal(state.obs,np.zeros((2,3)))
            assert not np.asarray(state.done).any() and np.asarray(rollout.reset_mask).all()
            assert not np.asarray(rollout.terminated).any()
            """)

    def test_minibatch_epochs_charge_actual_adam_attempts_and_smoke_limits(self):
        self.cpu("""
            env=MathEnv(); budget=Budget(); config=g.PPOConfig(epochs=2,minibatches=2)
            state,learner,metrics=g.train(env,env.reset(),updates=1,horizon=4,budget=budget,config=config)
            assert len(budget.calls)==4 and int(metrics['optimizer_attempted'])==4
            assert int(metrics['optimizer_accepted']+metrics['optimizer_rejected'])==4
            assert int(metrics['proposal_kl_finite_count'])==4
            assert float(metrics['proposal_kl_mean'])<=float(metrics['proposal_kl_max'])
            assert int(metrics['proposal_kl_rejected_count']+metrics['proposal_nonfinite_rejected_count'])==int(metrics['optimizer_rejected'])
            assert int(learner.rollouts)==1 and int(learner.environment_transitions)==8
            np.testing.assert_allclose(learner.simulated_seconds,.16,rtol=1e-6)
            assert float(learner.stats.count)==2
            budget=Budget(); _,metrics=g.smoke_update(env,env.reset(),updates=2,horizon=2,budget=budget)
            assert len(budget.calls)==2 and int(metrics['optimizer_attempted'])==2
            assert metrics['physical_qualification'] is False
            for kwargs in ({'updates':3},{'horizon':33},{'budget':None}):
                try: g.smoke_update(env,env.reset(),**({'budget':budget}|kwargs))
                except ValueError: pass
                else: raise AssertionError('Smoke limit bypass')
            try: g.train(env,env.reset(),updates=1,horizon=2,budget=None)
            except ValueError: pass
            else: raise AssertionError('Missing budget admitted')
            """)

    def test_whole_body_scratch_uses_all_30_coordinates_in_rollout_and_ppo(self):
        self.cpu("""
            from dataclasses import replace
            assert g.ACTION_SIZE == g.PPOConfig().action_size == g.PPOConfig().active_actions == 26
            for kwargs in ({'action_size':30}, {'active_actions':30}, {'action_size':30.},
                           {'action_size':27}, {'action_size':True},
                           {'action_size':30,'active_actions':31},
                           {'action_size':30,'active_actions':30,'mode':'bc_initialized'},
                           {'action_size':30,'active_actions':30,'mode':'residual'}):
                with TestCase().assertRaises(ValueError):
                    g.PPOConfig(**kwargs)

            class WholeBodyEnv(MathEnv):
                action_size=30
                def step(self, state, action):
                    assert action.shape == (2,30)
                    return super().step(state,action)._replace(reward=action[:,-1])

            cfg=g.PPOConfig(action_size=30,active_actions=30,epochs=1,minibatches=1)
            env=WholeBodyEnv(); state=env.reset(); budget=Budget()
            learner=g.init_learner(3,config=cfg)
            assert learner.params['actor']['w'].shape == (128,30)
            a,latent,log_prob,_,mean,log_std=g.policy_action(learner,state.obs,key=learner.key)
            assert a.shape == latent.shape == mean.shape == log_std.shape == (2,30)
            assert np.all(np.asarray(a[:,26:]) != 0.)
            np.testing.assert_allclose(log_prob,g.tanh_log_prob(latent,mean,log_std,30))
            assert np.all(np.asarray(log_prob != g.tanh_log_prob(latent,mean,log_std,26)))
            np.testing.assert_array_equal(g.infer(learner,state.obs,key=learner.key,config=cfg),a)
            g.evaluate(env,state,learner,2,config=cfg)

            for wrong_env, wrong_learner, wrong_cfg in ((env,learner,g.PPOConfig()),
                    (MathEnv(),learner,cfg),(env,g.init_learner(3),cfg)):
                with TestCase().assertRaisesRegex(ValueError,'[Aa]ction'):
                    g.train(wrong_env,state,updates=1,horizon=2,budget=budget,
                        learner=wrong_learner,config=wrong_cfg)
            assert not budget.calls

            _,_,rollout=g.collect_rollout(env,state,learner,2,cfg)
            assert rollout.latent.shape == rollout.mean.shape == rollout.log_std.shape == (2,2,30)
            np.testing.assert_allclose(rollout.reward,jp.tanh(rollout.latent[...,-1]),atol=1e-7)
            batch=g.rollout_batch(rollout,learner.stats,cfg)
            grad=jax.tree.map(jp.zeros_like,learner.params)
            grad['actor']['b']=grad['actor']['b'].at[-1].set(1.)
            rejected,proposal=g.transactional_update(learner,grad,batch,replace(cfg,learning_rate=1.))
            assert not bool(proposal['accepted']) and float(proposal['proposal_kl']) > cfg.max_kl
            same_tree(rejected.params,learner.params); same_tree(rejected.opt_state,learner.opt_state)

            _,trained,metrics=g.train(env,state,updates=1,horizon=2,budget=budget,learner=learner,config=cfg)
            assert len(budget.calls)==int(metrics['optimizer_accepted'])==1
            assert trained.params['actor']['b'][-1] != learner.params['actor']['b'][-1]
            entropy=30*(np.log(cfg.initial_std)+.5*np.log(2.*np.pi*np.e))
            np.testing.assert_allclose(metrics['diagnostic_latent_entropy'],entropy,rtol=1e-6)
            """)

    def test_checkpoint_restore_exact_optimizer_rng_stats_costs_and_inference(self):
        self.cpu("""
            from dataclasses import asdict
            config=g.PPOConfig(learning_rate=1e-6)
            learner=g.init_learner(3,seed=71,config=config)
            learner=learner._replace(stats=g.update_stats(learner.stats,jp.arange(12,dtype=jp.float32).reshape((4,3))))
            batch=batch_for(learner)
            learner,_=g.ppo_minibatch(learner,batch,batch,config)
            path=root/'checkpoint-1'
            manifest=g.save_checkpoint(path,learner,config=config,contracts=contracts,
                curriculum={'stage':'stance'},external_cost_totals={'active_seconds':17,'usd':0})
            assert 'action_size' not in manifest['config'] and manifest['config']==asdict(config)
            assert manifest['contracts']==contracts
            restored,restored_config,receipt=g.load_checkpoint(path,expected_contracts=contracts)
            same_tree(learner,restored); assert restored_config==config
            assert receipt['curriculum']=={'stage':'stance'} and receipt['external_cost_totals']['active_seconds']==17
            assert receipt['dynamics_state_saved'] is False
            assert 'not_bit_exact' in receipt['resume_semantics']
            same_tree(g.policy_action(learner,jp.ones((2,3)),key=learner.key),
                g.policy_action(restored,jp.ones((2,3)),key=restored.key))
            a,_=g.ppo_minibatch(learner,batch,batch,config)
            b,_=g.ppo_minibatch(restored,batch,batch,restored_config)
            same_tree(a,b)
            try: g.save_checkpoint(path,learner,config=config,contracts=contracts)
            except FileExistsError: pass
            else: raise AssertionError('Checkpoint overwritten')
            """)

    def test_whole_body_checkpoint_binds_config_contract_and_template_width(self):
        self.cpu("""
            cfg=g.PPOConfig(action_size=30,active_actions=30)
            wide=contracts|{'action':{'id':'whole_body_joint_grip_support_v1','size':30}}
            learner=g.init_learner(3,seed=19,config=cfg)
            path=root/'checkpoint-30'
            manifest=g.save_checkpoint(path,learner,config=cfg,contracts=wide)
            assert manifest['config']['action_size']==30 and manifest['contracts']==wide
            def template_factory(template,config):
                assert config.action_size==30 and template.params['log_std'].shape==(30,)
                return template
            restored,restored_cfg,receipt=g.load_checkpoint(path,expected_contracts=wide,
                template_factory=template_factory)
            assert restored_cfg==cfg and restored_cfg.action_size==30 and receipt==manifest
            same_tree(restored,learner)
            with TestCase().assertRaisesRegex(ValueError,'Learner action width'):
                g.load_checkpoint(path,expected_contracts=wide,template_factory=lambda *_:g.init_learner(3))
            with TestCase().assertRaisesRegex(ValueError,'mismatch'):
                g.load_checkpoint(path,expected_contracts=contracts)
            with TestCase().assertRaisesRegex(ValueError,'explicit .*contracts'):
                g.save_checkpoint(root/'bad-contract',learner,config=cfg,contracts=contracts)
            with TestCase().assertRaisesRegex(ValueError,'Learner action width'):
                g.save_checkpoint(root/'bad-learner',g.init_learner(3),config=cfg,contracts=wide)

            # A historical config cannot be used to interpret an explicitly 30-wide contract.
            manifest['config'].pop('action_size')
            manifest['config']['active_actions']=26
            (path/'manifest.json').write_text(json.dumps(manifest))
            with TestCase().assertRaisesRegex(ValueError,'explicit .*contracts'):
                g.load_checkpoint(path,expected_contracts=wide)
            """)

    def test_checkpoint_hash_abi_and_incomplete_commit_fail_closed(self):
        self.cpu("""
            learner=g.init_learner(3); path=root/'checkpoint'
            g.save_checkpoint(path,learner,config=g.PPOConfig(),contracts=contracts)
            try: g.load_checkpoint(path,expected_contracts=contracts|{'profile':'longer'})
            except ValueError: pass
            else: raise AssertionError('Profile changed')
            with (path/'state.npz').open('ab') as stream: stream.write(b'changed')
            try: g.load_checkpoint(path,expected_contracts=contracts)
            except ValueError: pass
            else: raise AssertionError('Hash not checked')
            (path/'manifest.json').unlink()
            try: g.load_checkpoint(path,expected_contracts=contracts)
            except FileNotFoundError: pass
            else: raise AssertionError('Incomplete checkpoint accepted')
            """)

    def test_bc_export_hashes_contracts_splits_and_cost_validation(self):
        self.cpu("""
            path,manifest,validation,report=demonstrations()
            data=g.load_demonstrations(path,expected_contracts=contracts)
            assert data.train_obs.shape==(2,3) and data.validation_obs.shape==(1,3)
            assert data.manifest['collection_cost']['native_intervals']==10
            try: g.load_demonstrations(root/'demonstrations.npz',expected_contracts=contracts)
            except ValueError: pass
            else: raise AssertionError('Bare NPZ trajectory accepted')
            bad_cases=[manifest|{'accepted':False},manifest|{'export_kind':'random_saved_trajectory'},
                manifest|{'contracts':contracts|{'profile':'longer'}},
                manifest|{'split':{'train_episode_ids':[0],'validation_episode_ids':[0]}},
                manifest|{'data':manifest['data']|{'sha256':'0'*64}},
                manifest|{'collection_cost':{'native_intervals':0,'active_seconds':-1,'usd':0}}]
            for bad in bad_cases:
                path.write_text(json.dumps(bad))
                try: g.load_demonstrations(path,expected_contracts=contracts)
                except ValueError: pass
                else: raise AssertionError('Invalid BC contract accepted')
            report['episodes']['0']['action_alignment_verified']=False
            validation.write_text(json.dumps(report))
            manifest['validation']['sha256']=g._sha(validation)
            path.write_text(json.dumps(manifest))
            try: g.load_demonstrations(path,expected_contracts=contracts)
            except ValueError: pass
            else: raise AssertionError('Invalid action evidence accepted')
            """)

    def test_bc_initialization_is_explicit_train_only_and_charged_separately(self):
        self.cpu("""
            path,_,_,_=demonstrations(); data=g.load_demonstrations(path,expected_contracts=contracts)
            config=g.PPOConfig(mode='bc_initialized',learning_rate=1e-6,epochs=1,minibatches=1)
            learner=g.init_learner(3,config=config); budget=Budget()
            initialized,metrics=g.bc_initialize(learner,data,updates=1,budget=budget,config=config)
            assert len(budget.calls)==1 and int(metrics['optimizer_attempted'])==1
            assert int(initialized.bc_attempts)==1 and int(initialized.bc_accepted)==1 and int(initialized.bc_samples)==2
            np.testing.assert_allclose(initialized.stats.mean,[1.,1.,1.])
            assert metrics['collection_cost']==data.manifest['collection_cost']
            assert np.isfinite(float(metrics['heldout_action_mse']))
            env=MathEnv()
            for kwargs in ({'config':config},{'config':g.PPOConfig(),'demonstrations':data}):
                try: g.train(env,env.reset(),updates=1,horizon=2,budget=budget,**kwargs)
                except ValueError: pass
                else: raise AssertionError('Implicit BC/scratch fallback')
            try: g.save_checkpoint(root/'bad-bc',initialized,config=config,contracts=contracts)
            except ValueError: pass
            else: raise AssertionError('BC exporter identity missing')
            assert len(budget.calls)==1
            """)

    def test_demonstration_exporter_remains_26_wide(self):
        self.cpu("""
            wide=contracts|{'action':{'id':'whole_body_joint_grip_support_v1','size':30}}
            path,_,_,_=demonstrations(wide,30)
            with TestCase().assertRaisesRegex(ValueError,'explicit .*contracts'):
                g.load_demonstrations(path,expected_contracts=wide)
            path,_,_,_=demonstrations(action_size=30)
            with TestCase().assertRaisesRegex(ValueError,'misaligned demonstration arrays'):
                g.load_demonstrations(path,expected_contracts=contracts)
            """)


class DispatchGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("train_gpu_supervisor_tests", ROOT / "scripts/train_gpu_climbing.py")
        cls.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cli)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.auth = self.root / "synthetic-authorization.json"
        self.document = self.envelope()
        self.auth.write_text(json.dumps(self.document))
        self.supervisor = self.cli.TrainingSupervisor(self.auth)

    def envelope(self):
        return dict(schema="boulder_gpu_external_training_v1", kind="paid_gpu", grant_id="synthetic-not-a-user-grant",
            unit_test_only=True, approval=dict(by="unit_test", approved=True),
            currency="USD", allowed_gpu_models=["synthetic GPU"], selected_gpu_model="synthetic GPU",
            max_runtime_s=60, per_job_runtime_s=8, hourly_price_usd=1, max_total_cost_usd=1, storage_cost_ceiling_usd=0,
            provider="vast.ai", cloud_authorized=True, expires_at_utc="2100-01-01T00:00:00Z",
            gpu_vram_bytes=5*1024**3, gpu_capacity_reserve_bytes=1024**3, aggregate_cpu_tree_rss_bytes=4*1024**3,
            account=str(self.root / "account"), worktree=str(ROOT), python=sys.executable,
            sources=self.cli.gpu.base.sources(), requirements_sha256=self.cli.gpu.base.sha(ROOT / "requirements-gpu.lock"),
            job_config=dict(gpu_model="synthetic GPU", backend="mjx-warp", profile="baseline", task="stance",
                 mode="scratch", collision_mode="analytic_box", seed=7, nworld=2, decimation=1, updates=8, updates_per_job=2, horizon=2,
                epochs=1, minibatches=1, checkpoint_every=1, learning_rate=.0001, max_kl=.02))

    def set_job(self, job, **values):
        with self.supervisor.db() as db:
            self.supervisor._put(db, job | values)

    def execute(self, code, cap=8):
        job = self.supervisor.reserve(cap)
        return self.supervisor.execute(job, [sys.executable, "-B", "-c", code])

    def test_gpu_financial_expiry_user_approval_and_config_preflight(self):
        document = self.document
        result = self.cli.authorization_preflight(document)
        self.assertTrue(result["envelope_valid"])
        self.assertFalse(result["cryptographically_verified"])
        self.assertFalse(result["dispatch_authorized"])
        # In-memory structure check only, never write or execute a real user grant.
        approved = document | dict(unit_test_only=False, approval=dict(by="user", approved=True))
        self.assertTrue(self.cli.authorization_preflight(approved)["dispatch_authorized"])
        for bad in (document | dict(selected_gpu_model="not-approved"), document | dict(max_total_cost_usd=.001),
                document | dict(max_runtime_s=float("inf")), document | dict(cloud_authorized=False),
                document | dict(expires_at_utc="2020-01-01T00:00:00Z"), document | dict(approval={}),
                document | dict(approval=dict(by="unit_test", approved=1)),
                document | dict(account="relative"), document | dict(sources={}),
                document | dict(job_config=document["job_config"] | dict(mode="bc_initialized")),
                document | dict(job_config=document["job_config"] | dict(seed=True)),
                document | dict(job_config=document["job_config"] | dict(updates=2**31-1)),
                document | dict(gpu_capacity_reserve_bytes=0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.cli.authorization_preflight(bad, now=datetime.now(timezone.utc))

    def test_old_smoke_authority_cannot_authorize_external_training(self):
        with self.assertRaisesRegex(ValueError, "new explicit"):
            self.cli.authorization_preflight(json.loads(self.cli.gpu.AUTH.read_text()))
        for name in ("macro2", "macro2-active-v2", "macro2-followup-v1", "macro2-video-export-v1", "macro2-gpu-v1"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "separate account"):
                self.cli.authorization_preflight(self.document | dict(account=str(ROOT / "outputs" / name)))

    def test_canonical_account_and_synthetic_cli_cannot_dispatch(self):
        with self.assertRaisesRegex(ValueError, "canonical"):
            self.cli.TrainingSupervisor(self.auth, self.root / "other-account")
        result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/train_gpu_climbing.py"),
            "--authorization", str(self.auth)], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Synthetic grants cannot dispatch", result.stderr)
        self.assertFalse(self.supervisor.directory.exists())
        with self.assertRaisesRegex(RuntimeError, "Synthetic grants"):
            self.cli.run_training(self.supervisor, {}, None)

    def test_source_and_requirements_binding_before_any_reservation(self):
        with patch.object(self.cli.gpu.base, "sources", return_value={"different.py": "a"*64}), \
                self.assertRaisesRegex(RuntimeError, "hashes changed"):
            self.supervisor.reserve()
        self.assertFalse(self.supervisor.directory.exists())
        self.auth.write_text(json.dumps(self.document | dict(requirements_sha256="0"*64)))
        changed = self.cli.TrainingSupervisor(self.auth)
        with self.assertRaisesRegex(RuntimeError, "hashes changed"):
            changed.reserve()

    def test_one_worker_reservation_and_immutable_grant_ledger(self):
        job = self.supervisor.reserve()
        with self.assertRaisesRegex(RuntimeError, "already owns"):
            self.cli.TrainingSupervisor(self.auth).reserve()
        self.supervisor.cancel(job["id"])
        self.auth.write_text(json.dumps(self.document | dict(max_runtime_s=61)))
        with self.assertRaisesRegex(ValueError, "cannot change"):
            self.cli.TrainingSupervisor(self.auth).status()

    def test_cancel_and_launch_are_atomic_without_refunding_started_optimizer_quota(self):
        assert_cancel_launch_ordering(self, self.supervisor, self.supervisor.reserve)
        with self.assertRaisesRegex(RuntimeError, "no sealed checkpoint"):
            self.supervisor.reserve()

    def test_missing_ledger_cannot_reset_nonempty_account_or_adopt_old_artifacts(self):
        self.supervisor.directory.mkdir()
        sentinel = self.supervisor.directory / "ledger.json"
        sentinel.write_bytes(b"closed account sentinel, never modify")
        with self.assertRaisesRegex(ValueError, "never reset exposure"):
            self.cli.TrainingSupervisor(self.auth)
        self.assertEqual(sentinel.read_bytes(), b"closed account sentinel, never modify")
        self.assertFalse((self.supervisor.directory / "ledger.sqlite3").exists())

    def test_start_to_cleanup_accounting_idle_invariance_and_full_unknown_cap(self):
        job = self.supervisor.reserve()
        self.set_job(job, state="running", started_clock=100., actual_resources=self.cli.gpu.ZERO)
        with patch.object(self.cli.gpu.base, "clock", return_value=102.):
            final = self.supervisor.close(job["id"], "failed", verified_end=True)
        self.assertEqual(final["charged_runtime_s"], 2)
        with patch.object(self.cli.gpu.base, "clock", return_value=1e12):
            self.assertEqual(self.cli.TrainingSupervisor(self.auth).status()["completed_runtime_s"], 2)
        job = self.supervisor.reserve()
        self.set_job(job, state="launching", launch_intent_clock=self.cli.gpu.base.clock())
        final = self.supervisor.close(job["id"], "failed", verified_end=False)
        self.assertEqual(final["state"], "uncertain")
        self.assertGreaterEqual(final["charged_runtime_s"], 8)
        with self.assertRaisesRegex(RuntimeError, "halted"):
            self.supervisor.reserve()

    def test_cumulative_remaining_runtime_limits_and_invalid_caps(self):
        self.auth.write_text(json.dumps(self.document | dict(max_runtime_s=12)))
        self.supervisor = self.cli.TrainingSupervisor(self.auth)
        for cap in (float("inf"), float("nan"), True, 9):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.supervisor.reserve(cap)
        job = self.supervisor.reserve()
        self.set_job(job, state="running", started_clock=100., actual_resources=self.cli.gpu.ZERO)
        with patch.object(self.cli.gpu.base, "clock", return_value=107.):
            self.supervisor.close(job["id"], "failed", verified_end=True)
        self.assertEqual(self.cli.TrainingSupervisor(self.auth).status()["remaining_unreserved_runtime_s"], 5)
        with self.assertRaisesRegex(RuntimeError, "Insufficient cumulative"):
            self.supervisor.reserve()

    def test_missing_optimizer_report_halts_even_with_known_cleanup(self):
        job = self.supervisor.reserve()
        self.set_job(job, state="running", started_clock=self.cli.gpu.base.clock())
        self.supervisor.rules["unit_test_only"] = False
        final = self.supervisor.close(job["id"], "failed", verified_end=True)
        self.assertIn("Unknown optimizer exposure", final["details"]["reason"])
        self.assertTrue(final["details"]["hard_limit"])
        with self.assertRaisesRegex(RuntimeError, "halted"):
            self.supervisor.reserve()

    def test_resume_latest_sealed_checkpoint_same_account_and_optimizer_totals(self):
        job = self.supervisor.reserve()
        for completed in (1, 2):
            checkpoint = Path(job["output"]) / f"checkpoint-{completed:010d}"
            checkpoint.mkdir()
            (checkpoint / "state.npz").write_bytes(b"synthetic checkpoint inventory only; loader tested separately")
            (checkpoint / "manifest.json").write_text(json.dumps(dict(curriculum=dict(completed_rollouts=completed))))
        self.set_job(job, state="running", started_clock=self.cli.gpu.base.clock(), actual_resources=job["quota"])
        self.supervisor.close(job["id"], "succeeded", verified_end=True)
        resumed = self.cli.TrainingSupervisor(self.auth).reserve()
        self.assertTrue(resumed["config"]["resume"]["path"].endswith("checkpoint-0000000002"))
        self.assertEqual(resumed["quota"]["optimizer_updates"], 2)
        self.supervisor.cancel(resumed["id"])
        checkpoint = Path(resumed["config"]["resume"]["path"])
        (checkpoint / "state.npz").write_bytes(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "checkpoint changed"):
            self.supervisor.reserve()

    def test_no_silent_restart_when_optimizer_work_has_no_checkpoint(self):
        job = self.supervisor.reserve()
        self.set_job(job, state="running", started_clock=self.cli.gpu.base.clock(), actual_resources=job["quota"])
        self.supervisor.close(job["id"], "failed", verified_end=True)
        with self.assertRaisesRegex(RuntimeError, "silently restart"):
            self.supervisor.reserve()

    def test_exact_worker_and_watchdog_routing_and_launch_fence(self):
        job = self.supervisor.reserve()
        expected = [sys.executable, "-B", str(self.cli.SCRIPT), "--worker",
            str(Path(job["output"]) / "request.json"), "--authorization", str(self.auth)]
        self.assertEqual(self.supervisor.worker_command(job), expected)
        self.assertIn("--watch", self.supervisor.watcher_command(job["id"]))
        self.assertIn(str(self.supervisor.directory), self.supervisor.watcher_command(job["id"]))
        self.supervisor.rules["unit_test_only"] = False
        with self.assertRaisesRegex(ValueError, "exact training worker"):
            self.supervisor.execute(job, expected + ["--unsafe"])
        with patch.dict(sys.modules, {"jax": object()}), self.assertRaisesRegex(RuntimeError, "fresh"):
            self.supervisor.execute(job, expected)
        with patch.object(self.cli,"sys",SimpleNamespace(executable=sys.executable,modules={})), \
                patch.object(self.cli.gpu.base.Supervisor, "execute", return_value={"synthetic": True}) as execute:
            self.assertEqual(self.supervisor.execute(job, expected), {"synthetic": True})
            execute.assert_called_once()

    def test_mock_gpu_identity_exact_single_device_and_hardware_capacity(self):
        query = MagicMock(returncode=0)
        query.__enter__.return_value = query
        query.poll.return_value = 0
        with patch.object(self.cli.gpu.Supervisor, "graphics", return_value=(1024**3, 6*1024**3, 5*1024**3, 100)), \
                patch.object(self.cli.gpu.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                patch.object(self.cli.gpu.base, "process_start", return_value=123.), \
                patch.object(self.supervisor, "usage", return_value=123), \
                patch.object(self.cli.subprocess, "Popen", return_value=query) as popen, \
                patch.dict(os.environ, {"MACRO2_ACTIVE_JOB_TOKEN": "application-token"}):
            for name in ("wrong GPU", "synthetic GPU\nsynthetic GPU", ""):
                query.communicate.return_value = (name, "")
                with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "exact user-approved"):
                    self.supervisor.graphics({})
            query.communicate.return_value = ("synthetic GPU\n", "")
            self.assertEqual(self.supervisor.graphics({})[-1], 123)
            self.assertNotIn("MACRO2_ACTIVE_JOB_TOKEN", popen.call_args.kwargs["env"])
            self.supervisor.rules["gpu_vram_bytes"] = 6*1024**3
            with self.assertRaisesRegex(RuntimeError, "actual device capacity"):
                self.supervisor.graphics({})

    def test_identity_query_binds_real_owned_process_and_resolves_empty_exit(self):
        with patch.object(self.cli.gpu.Supervisor, "graphics", return_value=(0, 6*1024**3, 6*1024**3, 0)):
            result = assert_owned_query_exit(self, self.supervisor, "synthetic GPU")
        self.assertGreater(result[-1], 0)
        self.assertTrue(self.supervisor.gpu_identity_verified)

    def test_identity_query_timeout_or_failure_never_verifies_and_cleans_query(self):
        query = MagicMock(returncode=1)
        query.__enter__.return_value = query
        query.poll.return_value = 1
        query.communicate.return_value = ("synthetic GPU\n", "synthetic failure")
        with patch.object(self.cli.gpu.Supervisor, "graphics", return_value=(0, 6*1024**3, 6*1024**3, 0)), \
                patch.object(self.cli.gpu.shutil, "which", return_value="/tmp/opencode/nvidia-smi"), \
                patch.object(self.cli.gpu.base, "process_start", return_value=123.), \
                patch.object(self.cli.subprocess, "Popen", return_value=query), \
                patch.object(self.supervisor, "usage", return_value=123):
            with self.assertRaisesRegex(RuntimeError, "exact user-approved"):
                self.supervisor.graphics({})
            query.returncode, query.poll.return_value = None, None
            query.communicate.side_effect = subprocess.TimeoutExpired("CPU mock query", 2)
            with patch.object(self.cli.time, "monotonic", side_effect=[0., 3.]), \
                    self.assertRaisesRegex(RuntimeError, "identity query timeout"):
                self.supervisor.graphics({})
        self.assertFalse(getattr(self.supervisor, "gpu_identity_verified", False))
        self.assertIsNone(self.supervisor._monitor_query)
        query.kill.assert_called_once()
        query.wait.assert_called_once_with(timeout=1.)

    def test_synthetic_process_runtime_proof_and_native_guard_not_installed(self):
        job = self.supervisor.reserve()
        code = ("import json,sys; from pathlib import Path; from scripts import train_gpu_climbing as t; "
            f"s=t.TrainingSupervisor({str(self.auth)!r}); "
            f"j=json.loads(Path({str(Path(job['output']) / 'request.json')!r}).read_text()); "
            "b=t.gpu.prove_worker(j,s); assert not b.native_guard_installed; "
            "assert not any(n in sys.modules for n in ('jax','mujoco','warp','torch'))")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "succeeded", final)
        self.assertGreater(final["charged_runtime_s"], 0)
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_synthetic_deadline_and_cleanup(self):
        final = self.execute("import time; time.sleep(20)", cap=6)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("deadline", final["details"]["reason"])
        self.assertLess(final["charged_runtime_s"], 6)
        self.assertTrue(self.supervisor.status()["halt_reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_failed_synthetic_worker_seals_partial_artifacts(self):
        job = self.supervisor.reserve()
        code = (f"from pathlib import Path; p=Path({job['output']!r}); "
            "(p/'partial.txt').write_text('partial synthetic output'); "
            "(p/'failure.json').write_text('{}'); raise SystemExit(1)")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "failed", final)
        self.assertEqual(final["details"]["files"]["partial.txt"], self.cli.gpu.base.sha(Path(job["output"]) / "partial.txt"))
        self.assertIn("failure.json", final["details"]["files"])

    def test_synthetic_descendant_overflow_stops_group(self):
        final = self.execute("import os,time; os.fork(); os.fork(); time.sleep(20)")
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("process cap", final["details"]["reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_expired_watchdog_never_proves_readiness(self):
        job = self.supervisor.reserve()
        self.set_job(job, state="running", owner_pid=os.getpid(),
            owner_start=self.cli.gpu.base.process_start(os.getpid()), started_clock=self.cli.gpu.base.clock())
        with patch.object(self.supervisor, "verify_old_accounts", side_effect=ValueError("Expired grant")), \
                patch.object(self.supervisor, "cleanup", return_value=True):
            self.supervisor.watch(job["id"])
        self.assertFalse(self.supervisor.get(job["id"])["watchdog_ready"])
        self.assertIn("Expired grant", self.supervisor.status()["halt_reason"])

    def test_rss_failure_never_proves_readiness(self):
        self.auth.write_text(json.dumps(self.document | dict(aggregate_cpu_tree_rss_bytes=1)))
        self.supervisor = self.cli.TrainingSupervisor(self.auth)
        final = self.execute("import time; time.sleep(20)")
        self.assertEqual(final["state"], "failed", final)
        self.assertFalse(final["watchdog_ready"])
        self.assertIn("RSS", self.supervisor.status()["halt_reason"])

    def test_independent_watchdog_handles_dead_launcher_without_physics(self):
        job = self.supervisor.reserve()
        code = f"""
            import ctypes, os, subprocess, sys, time
            from scripts import train_gpu_climbing as t
            assert ctypes.CDLL(None).prctl(36,1)==0
            s=t.TrainingSupervisor({str(self.auth)!r})
            launch=("import sys; from scripts import train_gpu_climbing as t; "
                "s=t.TrainingSupervisor({str(self.auth)!r}); "
                "s.execute(s.get({job['id']!r}),[sys.executable,'-B','-c','import time; time.sleep(20)'])")
            parent=subprocess.Popen([sys.executable,'-B','-c',launch],cwd=t.ROOT)
            try:
                deadline=time.monotonic()+8
                while not s.get({job['id']!r}).get('watchdog_ready'):
                    assert time.monotonic()<deadline
                    time.sleep(.02)
                parent.kill(); parent.wait(timeout=2)
                while s.get({job['id']!r})['state'] not in t.gpu.base.FINAL:
                    assert time.monotonic()<deadline
                    time.sleep(.02)
                final=s.get({job['id']!r})
                assert 'Supervisor died' in final['details']['reason'],final
                assert not s.members(final,exhaustive=True)
                assert s.status()['halt_reason']
            finally:
                if parent.poll() is None: parent.kill(); parent.wait(timeout=2)
                s.cleanup(s.get({job['id']!r}))
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    try:
                        pid,_=os.waitpid(-1,os.WNOHANG)
                        if not pid: time.sleep(.02)
                    except ChildProcessError: break
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=ROOT,
            env=dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""),
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_proposal_requires_no_backend_import_and_has_no_unsafe_flag(self):
        code = ("import runpy,sys; "
            "sys.modules.update({n:None for n in ('jax','optax','mujoco','warp','torch')}); "
            "sys.argv=['train_gpu_climbing.py','--proposal']; "
            f"runpy.run_path({str(ROOT / 'scripts/train_gpu_climbing.py')!r},run_name='__main__')")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["dispatch_authorized"])
        result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/train_gpu_climbing.py"), "--unsafe"],
            cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
