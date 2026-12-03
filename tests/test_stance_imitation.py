import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1 import gpu_learning as g, stance_imitation as bc
from scripts import unified_learning_worker as worker


Data = NamedTuple("Data", [(k, object) for k in ("qpos", "qvel", "time", "eq_active")])
Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
State = NamedTuple("State", [(k, object) for k in ("dynamics", "obs", "episode_metrics", "reward", "elapsed",
                   "done", "success", "failure", "terminated", "operational_abort")])


class ToyStance:
    action_size = active_actions = 30
    horizon_steps, observation_size, decision_dt = 3, 3, .2
    metric_names = ("longest_task_window_s",)
    positive_action = jp.zeros(30).at[0].set(.75)
    whole = dict(task="hold", side="right", controller="residual")

    def __init__(self, cm=None, nworld=5, **condition):
        self.nworld = nworld
        self.contracts = dict(model_abi=dict(nq=5, nv=4, nu=2, names=["a", "b"], xml_sha256="xml"),
            action=dict(id="stance", size=30), observation=dict(id="stance", size=3), profile="baseline",
            environment=dict(task="whole_body_stance_v1"))

    def initial(self):
        z = jp.zeros(self.nworld)
        f = z.astype(bool)
        d = Dynamics(Data(z[:, None], z[:, None], z, z[:, None]), z[:, None])
        return State(d, jp.stack((jp.arange(self.nworld), z, z), axis=-1), z[:, None], z, z, f, f, z.astype(int), f, f)

    def step(self, state, action):
        live = ~state.done
        elapsed = jp.where(live, .2, 0.)
        time = state.dynamics.data.time + elapsed
        d = state.dynamics._replace(data=state.dynamics.data._replace(time=time))
        lane = jp.arange(self.nworld)
        done = time >= jp.where(lane == 2, .4, .6)
        skill = jp.where(lane == 3, .49, .50)
        obs = jp.stack((lane, time, jp.where(live, action[:, 0], state.obs[:, 2])), axis=-1)
        return state._replace(dynamics=d, obs=obs, reward=elapsed, elapsed=elapsed, done=done,
                              success=done & (lane != 4), failure=(done & (lane == 4)).astype(int),
                              episode_metrics=jp.where(done, skill, 0.)[:, None], terminated=done)

    def reset_done(self, state):
        return jax.tree.map(lambda a, b: jp.where(state.done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a),
                            state, self.initial())

    def trace_fields(self, state):
        return {}


def _collect(env):
    counts = dict(BC_interactions=0, BC_native_intervals=0)
    data, report = bc.collect(env, env.initial(), physics_dt=.1, finite_state=lambda s: jp.isfinite(s.obs).all(),
                              counts=counts, stopping=lambda: False)
    return data, report, counts


class StanceImitationTests(unittest.TestCase):
    def test_collection_aligns_executed_actions_and_holds_out_whole_lanes(self):
        class Scheduled(ToyStance):
            def demonstration_action(self, step):
                return self.positive_action.at[0].set(.5 + .1 * step)

        data, report, counts = _collect(Scheduled())
        self.assertEqual(report["source"], "demonstration_action")
        self.assertEqual(report["passing_lanes"], [0, 1])
        self.assertEqual(report["heldout_lanes"], [1])
        self.assertEqual(counts, dict(BC_interactions=14, BC_native_intervals=28))
        np.testing.assert_array_equal(data["heldout"], data["world"] == 1)
        np.testing.assert_allclose(data["actions"][:, 0], .5 + .1 * data["step"])
        np.testing.assert_allclose(data["observations"][:, 2], np.where(data["step"], .4 + .1 * data["step"], 0.))
        np.testing.assert_array_equal(data["terminated"], data["step"] == 2)
        single, report, _ = _collect(ToyStance(nworld=1))
        self.assertEqual(report["heldout_lanes"], [])
        self.assertFalse(single["heldout"].any())

    def test_collection_rejects_operational_abort(self):
        class Aborted(ToyStance):
            def step(self, state, action):
                return super().step(state, action)._replace(operational_abort=state.operational_abort.at[0].set(True))

        with self.assertRaisesRegex(RuntimeError, "Operational abort"):
            _collect(Aborted())

    def test_clock_fit_zeros_nonclock_features(self):
        cfg = g.PPOConfig(action_size=30, active_actions=30)
        data, _, counts = _collect(ToyStance())
        counts.update(BC_optimizer_attempts=0, BC_optimizer_accepted=0)
        original = g.init_learner(3, config=cfg)
        fitted, report = bc.fit(original, cfg, data, steps=3, counts=counts, stopping=lambda: False, clock_index=1)
        np.testing.assert_array_equal(np.asarray(fitted.params["hidden"][0]["w"])[[0, 2], :], 0.)
        self.assertEqual(report["feature_scope"], "elapsed_clock_only")
        np.testing.assert_array_equal(fitted.params["log_std"], original.params["log_std"])

    def test_worker_bc_only_frozen_eval_exact_resume_and_scratch(self):
        from boulder_v1 import gpu_fast_rollout as fast, unified_contact

        cfg = dict(unified_variant="body-v1", whole_body=ToyStance.whole, nworld=5, seed=3)
        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.1)), model_sha256="xml", xml="<mujoco/>")
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(sys.modules, {"boulder_v1.whole_body_env": SimpleNamespace(WholeBodyEnv=ToyStance)}),
              patch.object(jax, "default_backend", return_value="gpu"), patch("sys.stdout", new_callable=io.StringIO),
              patch.object(unified_contact, "build_contact_model", return_value=cm)):
            def run(label, **config):
                output = Path(tmp) / label
                output.mkdir()
                return worker.run(cfg | config, output)

            with patch.object(fast, "make_ppo_epoch_updater", side_effect=AssertionError("BC-only entered PPO")):
                warmed = run("bc", operation="train", stance_bc_steps=16, stance_bc_only=True)
            self.assertFalse(warmed["teacher_free"])
            self.assertTrue(warmed["complete"])
            self.assertEqual(warmed["planned_updates"], 0)
            self.assertEqual(warmed["counts"]["training_interactions"], 0)
            self.assertEqual(warmed["counts"]["BC_optimizer_accepted"], 16)
            self.assertEqual(warmed["counts"]["BC_samples"], 3)
            self.assertEqual(warmed["counts"]["BC_heldout_samples"], 3)
            report = warmed["stance_bc"]
            self.assertEqual(report["source"], "positive_action")
            self.assertLess(report["train_action_mse"], report["train_action_mse_before"])
            self.assertIsNotNone(report["heldout_action_mse"])
            with np.load(report["archive"]["path"]) as samples:
                np.testing.assert_array_equal(samples["actions"][:, 0], .75)
            checkpoint = Path(warmed["final_checkpoint"])
            learner, settings, manifest = g.load_checkpoint(checkpoint, expected_contracts=warmed["contracts"])
            self.assertEqual(manifest["curriculum"]["stance_bc_lineage"], [report])
            fresh = g.init_learner(3, config=settings, seed=3)
            np.testing.assert_array_equal(learner.params["log_std"], fresh.params["log_std"])
            for actual, expected in zip(jax.tree.leaves(learner.opt_state), jax.tree.leaves(fresh.opt_state), strict=True):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(int(learner.stats.count), 3)
            self.assertEqual(float(learner.stats.mean[0]), 0.)  # Held-out lane starts at 1.
            pin = dict(checkpoint=str(checkpoint), checkpoint_state_sha256=manifest["state_sha256"])
            evaluated = run("eval", operation="evaluate", **pin)
            self.assertFalse(evaluated["evaluations"][0]["checkpoint"]["teacher_free"])
            self.assertFalse(any(evaluated["fresh_learner_counter_deltas"].values()))

            def update(state, batch):
                self.assertEqual(int(state.bc_attempts), 16)
                np.testing.assert_array_equal(state.params["actor"]["w"], learner.params["actor"]["w"])
                return state, dict(attempts=0, accepted_count=0, rejected_count=0, all_finite=True)

            with patch.object(fast, "make_ppo_epoch_updater", return_value=update):
                resumed = run("resume", operation="train", rollout_horizon=1, **pin)
            self.assertEqual(resumed["counts"]["BC_interactions"], 0)
            self.assertEqual(resumed["counts"]["training_interactions"], 5)
            saved = json.loads((Path(resumed["final_checkpoint"]) / "manifest.json").read_text())
            self.assertFalse(saved["curriculum"]["teacher_free"])
            self.assertEqual(saved["curriculum"]["stance_bc_lineage"], [report])

            with self.assertRaisesRegex(ValueError, "without an exact resume"):
                run("invalid", operation="train", stance_bc_steps=1, **pin)
            with patch.object(ToyStance, "horizon_steps", 2):
                with self.assertRaisesRegex(RuntimeError, "No guard-validated stance demonstration"):
                    run("failed", operation="train", stance_bc_steps=1, stance_bc_only=True)
            self.assertFalse(list((Path(tmp) / "failed").glob("checkpoint-*")))
            self.assertFalse((Path(tmp) / "failed" / "stance-demonstrations.npz").exists())

            with patch.object(fast, "make_ppo_epoch_updater", return_value=update):
                warm_then_ppo = run("warm-then-ppo", operation="train", stance_bc_steps=16, rollout_horizon=1)
            self.assertEqual(warm_then_ppo["counts"]["BC_interactions"], 14)
            self.assertEqual(warm_then_ppo["counts"]["training_interactions"], 5)
            scratch = run("scratch", operation="train", rollout_horizon=1, minibatches=1)
            self.assertTrue(scratch["teacher_free"])
            self.assertEqual(scratch["counts"]["BC_interactions"], 0)

    def test_diverse_foot_progress_and_frozen_positive_command(self):
        from boulder_v1 import gpu_fast_rollout as fast, unified_contact

        class ToyDiverse(ToyStance):
            metric_names = (*ToyStance.metric_names, "case", "command")

            def __init__(self, cm, nworld, *, task, seed, distribution, eval_bank, difficulty, **settings):
                super().__init__(cm, nworld, **settings)
                assert task == "diverse_foot" and seed == 3
                self.contracts["action"]["id"] = "diverse"
                self.contracts["environment"]["curriculum"] = dict(distribution=distribution, eval_bank=eval_bank,
                                                                    difficulty=difficulty)
                self.offset = 10 if eval_bank == "final" else 0

            def _reset(self, level):
                state = super().initial()
                case = self.offset + 2 * level + jp.arange(self.nworld) % 2
                return state._replace(episode_metrics=jp.column_stack((state.reward, case, state.reward)))

            def initial(self, curriculum_level=0):
                self.curriculum_report = dict(admitted=True, initial_level=curriculum_level)
                return self._reset(curriculum_level)

            def step(self, state, action):
                after = super().step(state, action)
                return after._replace(episode_metrics=jp.column_stack((after.episode_metrics[:, 0],
                                                                      state.episode_metrics[:, 1], after.obs[:, 2])))

            def reset_done(self, state, *, curriculum_level=0):
                return jax.tree.map(lambda a, b: jp.where(state.done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a),
                                    state, self._reset(curriculum_level))

            def demonstration_action(self, step):
                return -self.positive_action

        cond = dict(task="diverse_foot", distribution="progressive", difficulty=2)
        cfg = dict(unified_variant="directional-v1", unified_layout="asymmetric_high_step", whole_body=cond,
                   nworld=4, seed=3)
        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.1)), model_sha256="xml", xml="<mujoco/>")
        update = lambda state, batch: (state, dict(attempts=0, accepted_count=0, rejected_count=0, all_finite=True))
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(sys.modules, {"boulder_v1.c_diverse_env": SimpleNamespace(CDiverseFootEnv=ToyDiverse)}),
              patch.object(jax, "default_backend", return_value="gpu"), patch("sys.stdout", new_callable=io.StringIO),
              patch.object(unified_contact, "build_contact_model", return_value=cm) as build_model,
              patch.object(fast, "make_ppo_epoch_updater", return_value=update)):
            def run(label, **config):
                output = Path(tmp) / label
                output.mkdir()
                return worker.run(cfg | config, output)

            def pin(result):
                checkpoint = Path(result["final_checkpoint"])
                manifest = json.loads((checkpoint / "manifest.json").read_text())
                self.assertEqual(manifest["curriculum"]["curriculum_streak"], result["curriculum_streak"])
                self.assertEqual(manifest["curriculum"]["curriculum_level"], result["curriculum_level"])
                return dict(checkpoint=str(checkpoint), checkpoint_state_sha256=manifest["state_sha256"])

            trained = run("train", operation="train", rollout_horizon=3)
            self.assertEqual(build_model.call_args.kwargs, {"shoe": "toe-v1"})
            self.assertEqual((trained["curriculum_level"], trained["curriculum_streak"]), (0, 1))
            self.assertEqual(set(trained["last_training"]["task_summary"]["cases"]), {"0", "1"})
            for options in (dict(nworld=8, rollout_horizon=3), dict(rollout_horizon=4)):
                with self.assertRaisesRegex(ValueError, "saved seed, world count and rollout horizon"):
                    run(f"shape-{options.get('nworld', 4)}", operation="train", **options, **pin(trained))
            promoted = run("resume", operation="train", rollout_horizon=3, max_transitions=12, **pin(trained))
            self.assertEqual((promoted["curriculum_level"], promoted["curriculum_streak"]), (1, 0))
            resumed = run("resume2", operation="train", rollout_horizon=3, **pin(promoted))
            self.assertEqual(resumed["curriculum_report"]["initial_level"], 1)
            self.assertEqual(set(resumed["last_training"]["task_summary"]["cases"]), {"2", "3"})

            continuous = run("continuous", operation="train", rollout_horizon=3, updates=4)
            summary = continuous["last_training"]["task_summary"]
            self.assertEqual(set(summary["cases"]), {"2", "3"})
            self.assertEqual((summary["curriculum"]["rollout_level"], continuous["curriculum_streak"]), (1, 1))

            result = run("final", operation="evaluate", whole_body=dict(cond, eval_bank="final"),
                         profiles=[dict(label="positive", mode="positive")], **pin(promoted))
            report, = result["evaluations"]
            self.assertEqual(set(report["reset_cases"]), {"12", "13"})
            self.assertEqual(report["episode_metrics"]["command"], .75)
            cloned = run("bc", operation="train", stance_bc_steps=1, stance_bc_only=True)
            with np.load(cloned["stance_bc"]["archive"]["path"]) as samples:
                np.testing.assert_array_equal(samples["actions"][:, 0], .75)
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                run("invalid", operation="train", whole_body=dict(cond, eval_bank="final"))
