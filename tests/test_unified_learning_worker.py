import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch

from scripts import unified_learning_worker as worker


def _contract():
    return dict(model_abi=dict(nq=5, nv=4, nu=2, names=["a", "b"], xml_sha256="compact"),
                action=dict(id="progressive", size=26, active=10), observation=dict(id="obs", size=3),
                profile="baseline", environment=dict(variant="body-v1", moving=0, layout="compact",
                    seed_sha256="compact", contact="compact", reach=dict(stage=1, start_bank_sha256="a")),
                unified_worker=dict(layout="compact", model_sha256="compact"))


class WorkerContracts(unittest.TestCase):
    def test_foot_motion_frozen_override_keeps_action_abi(self):
        saved = _contract()
        saved["unified_worker"]["whole_body"] = {"task": "foot_motion", "motion_duration": 1.8}
        saved["environment"]["motion_duration_s"] = 1.8
        live = copy.deepcopy(saved)
        live["unified_worker"]["whole_body"]["motion_duration"] = 1.2
        live["environment"]["motion_duration_s"] = 1.2
        self.assertIs(worker.frozen_contract(saved, live), saved)
        self.assertNotEqual(saved, live)
        live["action"]["id"] = "different"
        with self.assertRaisesRegex(ValueError, "policy ABI"):
            worker.frozen_contract(saved, live)

    def test_stance_frozen_bank_override_does_not_relax_policy_condition(self):
        saved = _contract()
        saved["unified_worker"]["whole_body"] = {"task": "unload", "side": "right"}
        live = copy.deepcopy(saved)
        live["environment"]["reset_bank"] = {"bank_sha256": "unseen"}
        live["unified_worker"]["whole_body"]["reset_bank"] = "heldout"
        self.assertIs(worker.frozen_contract(saved, live), saved)
        self.assertNotEqual(saved, live)
        live["unified_worker"]["whole_body"]["side"] = "left"
        with self.assertRaises(ValueError):
            worker.frozen_contract(saved, live)

    def test_frozen_and_initialization_allow_new_condition_but_not_semantics(self):
        saved = _contract()
        live = copy.deepcopy(saved)
        live["environment"].update(layout="wide", seed_sha256="wide", contact="wide",
                                   reach=dict(stage=2, start_bank_sha256="b"))
        live["model_abi"]["xml_sha256"] = "wide"
        live["unified_worker"].update(layout="wide", model_sha256="wide")
        for check in (worker.frozen_contract, worker.initialization_contract):
            self.assertIs(check(saved, live), saved)
            for section, field, value in (("action", "id", "stage0"), ("observation", "id", "different"),
                                          ("model_abi", "names", ["b", "a"]), ("environment", "moving", 1)):
                with self.subTest(check=check.__name__, section=section):
                    changed = copy.deepcopy(live)
                    changed[section][field] = value
                    with self.assertRaises(ValueError):
                        check(saved, changed)

    def test_policy_sources_and_profiles(self):
        self.assertEqual(worker._policy_source(dict(initial_policy=True), "evaluate"), (None, None, "resume"))
        cfg = dict(checkpoint="source", checkpoint_state_sha256="f" * 64, checkpoint_mode="initialize")
        self.assertEqual(worker._policy_source(cfg, "train"), (Path("source"), "f" * 64, "initialize"))
        for c, op in (({}, "evaluate"), (cfg, "evaluate"), (dict(initial_policy=True), "train"),
                      (dict(cfg, initial_policy=True, checkpoint_mode="resume"), "evaluate")):
            with self.assertRaises(ValueError):
                worker._policy_source(c, op)
        random = dict(label="random-4", mode="random", seed=4)
        self.assertEqual(worker._profiles(dict(profiles=[random])), [dict(label="mean", mode="mean"), random])


class WorkerLearner(unittest.TestCase):
    def test_transfer_and_frozen_actions(self):
        import jax
        import jax.numpy as jp
        import numpy as np
        from boulder_v1 import gpu_learning as g

        cfg = g.PPOConfig(active_actions=10)
        fresh = g.init_learner(3, seed=42, config=cfg)
        source = g.init_learner(3, seed=7, config=cfg)
        source = source._replace(step=source.step + 3, stats=source.stats._replace(count=source.stats.count + 6),
                                 params=dict(source.params, log_std=jp.linspace(-8., 1., g.ACTION_SIZE)))

        def same(a, b):
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
                np.testing.assert_array_equal(x, y)

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "source"
            g.save_checkpoint(checkpoint, source, config=cfg, contracts=_contract())
            restored, _, _ = g.load_checkpoint(checkpoint, expected_contracts=_contract())
            same(restored, source)
            changed = _contract()
            changed["environment"]["reach"]["start_bank_sha256"] = "other"
            with self.assertRaises(ValueError):
                g.load_checkpoint(checkpoint, expected_contracts=changed)

        learner = worker._fresh_policy_parameters(g, fresh, restored, cfg)
        for k in ("actor", "hidden", "log_std"):
            same(learner.params[k], source.params[k])
        same(learner.params["critic"], fresh.params["critic"])
        same(learner[1:], fresh[1:])

        obs, key = jp.ones((2, 3)), jax.random.PRNGKey(11)
        act = lambda policy, mode: worker._evaluation_action(jax, jp, g, policy, obs, cfg, mode, key)
        same(act(fresh, "mean"), act(g.init_learner(3, seed=42, config=cfg), "mean"))
        np.testing.assert_array_equal(act(restored, "gaussian"), g.infer(restored, obs, config=cfg, key=key))
        std = jp.exp(jp.clip(source.params["log_std"], -7., .5))
        expected = jp.tanh(jax.random.normal(key, (2, g.ACTION_SIZE)) * std).at[:, cfg.active_actions:].set(0.)
        np.testing.assert_array_equal(act(restored, "random"), expected)

    def test_progressive_worker_rollout_and_evaluation_with_toy_carrier(self):
        import jax
        import jax.numpy as jp
        from boulder_v1 import gpu_fast_rollout as fast, unified_contact

        Data = NamedTuple("Data", [(k, object) for k in ("qpos", "qvel", "time", "eq_active")])
        Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
        State = NamedTuple("State", [(k, object) for k in ("dynamics", "obs", "episode_metrics", "reward", "elapsed",
                           "done", "success", "failure", "terminated", "operational_abort")])

        normalized = dict(stage=1, mode="fixed")

        class ToyEnv:
            action_size, active_actions, horizon_steps, observation_size, decision_dt = 26, 10, 2, 3, .1
            metric_names = ("touch",)
            positive_action = jp.zeros(26)

            def __init__(self, cm, nworld, *, moving, reach):
                self.contracts = _contract()
                self.contracts["environment"]["moving"] = moving
                self.contracts["environment"]["reach"] = reach.as_dict()
                self.time = jp.zeros(nworld)

            def initial(self):
                self.contracts["environment"]["reach"] |= {"start_bank_sha256": "admitted"}
                z, f = self.time, self.time.astype(bool)
                return State(Dynamics(Data(z[:, None], z[:, None], z, z[:, None]), z[:, None]),
                             jp.zeros((z.size, 3)), z[:, None], z, z, f, f, z.astype(int), f, f)

            def step(self, state, action):
                time = state.dynamics.data.time + jp.where(state.done, 0., .04)
                done = time >= .08
                dynamics = state.dynamics._replace(data=state.dynamics.data._replace(time=time))
                return state._replace(dynamics=dynamics, reward=~state.done * 1., elapsed=~state.done * .04,
                                      done=done, failure=done.astype(int) * 2, terminated=done,
                                      episode_metrics=time[:, None])

            def reset_done(self, state):
                data = state.dynamics.data._replace(time=jp.where(state.done, 0., state.dynamics.data.time))
                return state._replace(dynamics=state.dynamics._replace(data=data), done=jp.zeros_like(state.done))

        parsed = SimpleNamespace(as_dict=lambda: normalized.copy())
        config = dict(unified_variant="body-v1", progressive_reach=normalized, nworld=2, seed=7)
        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.02)), model_sha256="xml", xml="<mujoco/>")
        modules = {"boulder_v1.unified_learning_env": SimpleNamespace(UnifiedLearningEnv=ToyEnv),
                   "boulder_v1.progressive_curriculum": SimpleNamespace(ReachConfig=SimpleNamespace(parse=lambda *a, **kw: parsed))}
        update = lambda state, batch: (state, {"attempts": 0, "accepted_count": 0, "rejected_count": 0, "all_finite": True})
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules),
              patch.object(jax, "default_backend", return_value="gpu"), patch("sys.stdout", new_callable=io.StringIO),
              patch.object(unified_contact, "build_contact_model", return_value=cm),
              patch.object(fast, "make_ppo_epoch_updater", return_value=update)):
            train, evaluate = (Path(tmp) / name for name in ("train", "evaluate"))
            train.mkdir()
            evaluate.mkdir()
            result = worker.run(dict(config, operation="train", rollout_horizon=1, updates=2), train)
            task = result["last_training"]["task_summary"]
            self.assertEqual(task["completed_mean_decisions"], 2)
            self.assertEqual(task["completed_mean_return"], 2)
            self.assertAlmostEqual(task["completed_mean_simulated_seconds"], .08)
            self.assertEqual(task["completed_by_nominal_decision_periods"]["1"], 2)
            self.assertEqual(task["completed_by_decision"]["1"], 0)
            self.assertEqual(task["failure_codes"]["2"], 2)
            manifest = json.loads((Path(result["final_checkpoint"]) / "manifest.json").read_text())
            self.assertEqual(manifest["curriculum"]["progressive_reach"], normalized)
            self.assertEqual(manifest["contracts"]["environment"]["reach"]["start_bank_sha256"], "admitted")
            eval_result = worker.run(dict(config, operation="evaluate", initial_policy=True,
                profiles=[dict(label="random", mode="random", seed=9)]), evaluate)
            self.assertEqual(eval_result["initial_checkpoint"]["seed"], 7)
            self.assertEqual(eval_result["evaluations"][1]["summary"]["failure_codes"]["2"], 2)
