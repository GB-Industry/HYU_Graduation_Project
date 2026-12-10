#!/usr/bin/env python3
"""Bounded Warp operational checks; optional one 16-decision PPO transaction."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from scripts.c_independent_demonstrations import STAGES, load_bundle


def probe(bundle, pin, output, *, ppo_smoke=False):
    import jax
    import jax.numpy as jp

    from boulder_v1 import gpu_learning as g
    from boulder_v1.c_connected_env import CConnectedEnv
    from boulder_v1.c_connected_fixture import build_connected_fixture
    from boulder_v1.c_core_connected_env import CCoreConnectedEnv
    from boulder_v1.c_independent_env import CIndependentEnv, motor_command
    from boulder_v1.c_landing_env import CLandingEnv
    from boulder_v1.contact_curriculum import INTEGRATION_FIELDS

    manifest, arrays = load_bundle(bundle,expected_sha256=pin)
    fields = {k.removeprefix("snapshot__"):a for k,a in arrays.items() if k.startswith("snapshot__")}
    source = {k:v[:,0] for k,v in fields.items()}
    fixture = build_connected_fixture()
    assert fixture.cm.model_sha256 == manifest["model_sha256"]
    assert manifest["bank"]=="train" and len(manifest["cases"])==2
    kw = dict(family=manifest["family"],eval_bank="train",source_snapshots=source)
    env = CIndependentEnv(fixture,2,**kw)
    forbidden = AssertionError("Online teacher invocation")
    with (patch.object(CCoreConnectedEnv,"initial",side_effect=forbidden),
          patch.object(CConnectedEnv,"_step",side_effect=forbidden),
          patch.object(CLandingEnv,"_pose_controller",side_effect=forbidden),
          jax.default_matmul_precision("highest")):
        ep = env.initial()
        obs_delta = float(np.max(np.abs(np.asarray(ep.obs)-arrays["obs"][:,0])))
        np.testing.assert_allclose(ep.obs,arrays["obs"][:,0],atol=2e-5,rtol=2e-5)
        zeros = jp.zeros((2,56))
        first = env.step(ep,zeros)
        other_action = zeros.at[:,27].set(.05)
        perturbed = env.step(ep,other_action)
        assert not bool((first.operational_abort|perturbed.operational_abort).any())
        assert bool((jp.abs(first.dynamics.data.ctrl[:,0]-perturbed.dynamics.data.ctrl[:,0])>1e-4).all())
        assert bool((jp.linalg.norm(first.dynamics.data.qvel-perturbed.dynamics.data.qvel,axis=1)>1e-5).all())
        expected = motor_command(ep.dynamics.data.qpos[:,env.qadr], ep.dynamics.data.qvel[:,env.vadr], zeros,
                                 env.ranges,env.kp,env.kd,env.gear,env.owner.lower,env.owner.upper)
        np.testing.assert_allclose(first.dynamics.data.ctrl,expected,atol=1e-7)

        @jax.jit
        def coast(s):
            return jax.lax.fori_loop(0,500,lambda _,p:env.step(p,zeros),s)

        coasted = coast(ep)
        assert not bool(coasted.success.any()) and not bool(coasted.operational_abort.any())
        mixed = first._replace(done=jp.array([True,False]))
        reset = jax.jit(env.reset_done)(mixed)
        assert not bool(reset.done.any()|reset.operational_abort.any()) and int(reset.ticks[0])==0
        for name in INTEGRATION_FIELDS:
            np.testing.assert_array_equal(getattr(reset.dynamics.data,name)[1],getattr(mixed.dynamics.data,name)[1])
        np.testing.assert_array_equal(reset.obs[1],mixed.obs[1])
        bad = env.step(ep,zeros.at[0,0].set(jp.nan))
        assert bool(bad.operational_abort[0]) and int(bad.ticks[0])==0 and int(bad.ticks[1])==1

        stages = {}
        for stage in STAGES:
            idx = [case["stage_ticks"][stage] for case in manifest["cases"]]
            if any(k is None for k in idx):
                stages[stage] = dict(admitted=False,reason="missing_pair",ticks=idx)
                continue
            selected = {k:v[np.arange(2),idx] for k,v in fields.items()}
            try:
                placed = env.from_snapshots(selected)
            except ValueError as exc:
                stages[stage] = dict(admitted=False,reason=str(exc),ticks=idx)
                continue
            np.testing.assert_array_equal(placed.dynamics.data.qpos,selected["qpos"])
            np.testing.assert_array_equal(placed.dynamics.data.time,selected["time"])
            assert bool(jp.isfinite(placed.obs).all())
            stages[stage] = dict(admitted=True,ticks=idx,max_obs_error=float(np.max(np.abs(
                np.asarray(placed.obs)-arrays["obs"][np.arange(2),idx]))))

        cfg = g.PPOConfig(action_size=56,active_actions=56,normalization=g.FROZEN_IDENTITY,initial_std=.02,
                          epochs=1,minibatches=1)
        learner = g.init_learner(env.observation_size,seed=37,config=cfg)
        collect = jax.jit(lambda s,p:g.collect_rollout(env,s,p,8,cfg))
        start = time.monotonic()
        jax.block_until_ready(collect(ep,learner))
        cold = time.monotonic()-start
        times = []
        for _ in range(3):
            start = time.monotonic()
            after, candidate, roll = jax.block_until_ready(collect(ep,learner))
            times.append(time.monotonic()-start)
        assert not bool(roll.operational_abort.any()|after.operational_abort.any())
        np.testing.assert_allclose(roll.duration,env.dt,rtol=1e-6)
        batch = g.rollout_batch(roll,candidate.stats,cfg)
        mean, std, _ = g.actor_critic(learner.params,batch.obs,cfg.actor_mean_bound)
        error = float(jp.max(jp.abs(g.tanh_log_prob(batch.latent,mean,std,56)-batch.log_prob)))
        assert error<3e-4
        trained = learner
        attempts = 0
        if ppo_smoke:
            class Budget:
                def charge(self,name):
                    nonlocal attempts
                    assert name=="optimizer_updates" and attempts==0
                    attempts += 1
            _,trained,metrics = g.train(env,ep,learner=learner,config=cfg,updates=1,horizon=8,budget=Budget())
            assert attempts==1 and int(trained.environment_transitions)==16 and bool(metrics["proposals_finite"])
        contract = dict(env.contracts,normalization=g.frozen_identity_contract(env.observation_size))
        checkpoint = output.parent/(output.stem+"-checkpoint")
        saved = g.save_checkpoint(checkpoint,trained,config=cfg,contracts=contract)
        manifest_pin = g.checkpoint_manifest_sha256(saved)
        restored, loaded_cfg, _ = g.load_checkpoint(checkpoint,expected_contracts=contract,
            expected_manifest_sha256=manifest_pin,expected_state_sha256=saved["state_sha256"])
        assert loaded_cfg==cfg
        np.testing.assert_array_equal(g.infer(trained,ep.obs,config=cfg),g.infer(restored,ep.obs,config=cfg))
    return dict(dataset_sha256=pin,observation_width=env.observation_size,action_width=env.action_size,
                teacher_calls=0,source_obs_max_error=obs_delta,coast=dict(ticks=np.asarray(coasted.ticks).tolist(),
                    failure=np.asarray(coasted.failure).tolist()),
                intervention_max_qvel=float(jp.abs(first.dynamics.data.qvel-perturbed.dynamics.data.qvel).max()),
                selective_reset=True,invalid_action_isolated=True,rsi=stages,ppo_decisions=int(trained.environment_transitions),
                optimizer_attempts=attempts,ppo_likelihood_max_error=error,normalization=cfg.normalization,
                cold_collect_s=cold,warm_walls_s=times,warm_decisions_per_s=48./sum(times),
                checkpoint_manifest_sha256=manifest_pin,checkpoint_state_sha256=saved["state_sha256"],
                policy_sha256=saved["policy_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle",type=Path)
    p.add_argument("--expected-sha256",required=True)
    p.add_argument("--allow-gpu",required=True,action="store_true")
    p.add_argument("--ppo-smoke-16",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.output.exists() or not a.output.parent.is_dir():
        p.error("Use a new output path in an existing directory")
    report = probe(a.bundle,a.expected_sha256,a.output,ppo_smoke=a.ppo_smoke_16)
    with a.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
