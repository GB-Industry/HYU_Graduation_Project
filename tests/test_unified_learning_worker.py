import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

from scripts import unified_learning_worker as worker
from scripts.train_track_a import PRESETS


Data = NamedTuple("Data", [(k, object) for k in ("qpos", "qvel", "time", "eq_active")])
Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
State = NamedTuple("State", [(k, object) for k in ("dynamics", "obs", "episode_metrics", "reward", "elapsed",
                   "done", "success", "failure", "terminated", "operational_abort")])


def _contract():
    return dict(model_abi=dict(nq=5, nv=4, nu=2, names=["a", "b"], xml_sha256="compact"),
                action=dict(id="progressive", size=26, active=10), observation=dict(id="obs", size=3),
                profile="baseline", environment=dict(variant="body-v1", moving=0, layout="compact",
                    seed_sha256="compact", contact="compact", reach=dict(stage=1, start_bank_sha256="a")),
                unified_worker=dict(layout="compact", model_sha256="compact"))


class WorkerContracts(unittest.TestCase):
    def test_goal_frozen_contract_allows_fixture_and_sampling_only(self):
        saved = _contract()
        saved["action"] = dict(id="goal-action", size=40, active=40)
        saved["observation"] = dict(id="goal-observation", size=48)
        saved["environment"] = dict(task="whole_body_stance_v1", layout="compact_anchor", fixture={"sha256": "a"},
                                    curriculum={"bank": "train"}, dynamics="same")
        saved["unified_worker"].update(whole_body=PRESETS["unified_c_goal_control_v1"].worker["whole_body"],
                                       variant="directional-v1", rollout_horizon=16, metric_names=["case", "touch"])
        live = copy.deepcopy(saved)
        live["model_abi"]["xml_sha256"] = "offset-xml"
        live["profile"] = "grip_90"
        live["environment"].update(layout="easy_slab_offset", fixture={"sha256": "b"}, curriculum={"bank": "final"})
        live["unified_worker"].pop("rollout_horizon")
        live["unified_worker"].update(layout="easy_slab_offset", model_sha256="offset-xml")
        live["unified_worker"]["whole_body"].update(capability="grip_90", eval_bank="final", distribution="mixed",
                                                    difficulty=3, retention=.25)
        self.assertIs(worker.frozen_contract(saved, live), saved)
        for section, key, value in (("model_abi", "names", ["b", "a"]), ("action", "size", 31),
                                    ("observation", "id", "old-obs"), ("environment", "dynamics", "other"),
                                    ("unified_worker", "metric_names", ["case"])):
            with self.subTest(section=section, key=key):
                incompatible = copy.deepcopy(live)
                incompatible[section][key] = value
                with self.assertRaisesRegex(ValueError, "policy ABI"):
                    worker.frozen_contract(saved, incompatible)

    def test_active_reference_admits_case_bank_changes_without_crossing_abi(self):
        saved = _contract()
        saved["unified_worker"]["whole_body"] = PRESETS["unified_c_active_reference_v1"].worker["whole_body"]
        saved["environment"]["curriculum"] = {"bank": "train"}
        live = copy.deepcopy(saved)
        live["unified_worker"]["whole_body"]["eval_bank"] = "final"
        live["environment"]["curriculum"] = {"bank": "final"}
        self.assertIs(worker.frozen_contract(saved, live), saved)
        live["model_abi"]["xml_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "policy ABI"):
            worker.frozen_contract(saved, live)
        for task in ("diverse_foot", "goal_control", "foot_motion"):
            cross = copy.deepcopy(saved)
            # Even an otherwise identical ABI declaration must not cross task boundaries.
            cross["unified_worker"]["whole_body"]["task"] = task
            for check in (worker.frozen_contract, worker.initialization_contract):
                with self.subTest(task=task, check=check.__name__), self.assertRaisesRegex(ValueError, "cannot cross"):
                    check(saved, cross)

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


class WorkerCarriers(unittest.TestCase):
    def test_goal_carrier_builds_one_fixture_and_delegates_sampling(self):
        cm, fixture = object(), object()
        carrier, build = Mock(), Mock(return_value=(cm, fixture))
        modules = {"boulder_v1.c_goal_env": SimpleNamespace(CGoalEnv=carrier),
                   "boulder_v1.c_goal_tasks": SimpleNamespace(build_fixture=build)}
        stance = dict(PRESETS["unified_c_goal_control_v1"].worker["whole_body"], capability="grip_90",
                      goal_family="rise", distribution="mixed", difficulty=4, retention=.25)
        with patch.dict(sys.modules, modules):
            for distribution in ("mixed", "adaptive"):
                self.assertEqual(worker._stance_carrier("easy_slab", "directional-v1",
                                                        dict(stance, distribution=distribution), 6, 7),
                                 (cm, carrier.return_value))
                build.assert_called_once_with("easy_slab", "grip_90")
                carrier.assert_called_once_with(cm, 6, fixture=fixture, seed=7, family="rise",
                                                distribution="mixed", eval_bank="train", difficulty=4, retention=.25)
                build.reset_mock()
                carrier.reset_mock()

    def test_active_reference_passes_historical_carrier_settings_not_task_name(self):
        cm, layout = object(), object()
        build, active, historical = Mock(return_value=cm), Mock(), Mock()
        modules = {"boulder_v1.c_active_reference_env": SimpleNamespace(CActiveReferenceEnv=active),
                   "boulder_v1.c_diverse_env": SimpleNamespace(CDiverseFootEnv=historical),
                   "boulder_v1.unified_contact": SimpleNamespace(build_contact_model=build),
                   "boulder_v1.unified_layouts": SimpleNamespace(make_unified_layout=Mock(return_value=layout))}
        stance = dict(PRESETS["unified_c_active_reference_v1"].worker["whole_body"],
                      eval_bank="development", distribution="progressive", difficulty=3)
        common = dict(side="right", controller="residual", distribution="progressive",
                      eval_bank="development", difficulty=3, seed=7)
        with patch.dict(sys.modules, modules):
            self.assertEqual(worker._stance_carrier("asymmetric_high_step", "directional-v1", stance, 6, 7),
                             (cm, active.return_value))
            worker._stance_carrier("asymmetric_high_step", "directional-v1", dict(stance, task="diverse_foot"), 6, 7)
        build.assert_called_with(layout, "directional-v1", shoe="toe-v1")
        active.assert_called_once_with(cm, 6, **common)
        historical.assert_called_once_with(cm, 6, task="diverse_foot", **common)
        self.assertEqual(stance["task"], "active_reference")

    def test_goal_worker_rejects_adaptive_evaluation_or_wrong_partition_before_dispatch(self):
        config = PRESETS["unified_c_goal_control_v1"].worker
        with patch.object(worker, "_run_job") as dispatch:
            worker.run(dict(config, whole_body=dict(config["whole_body"], distribution="adaptive")), ".")
            self.assertEqual(dispatch.call_args.args[0]["whole_body"]["distribution"], "adaptive")
        for overrides, stance, message in (
            ({"operation": "evaluate"}, {"distribution": "adaptive", "eval_bank": "development"}, "training-only"),
            ({"operation": "evaluate"}, {"distribution": "adaptive", "eval_bank": "final"}, "training-only"),
            ({"unified_variant": "body-v1"}, {}, "requires variant C"),
            ({}, {"eval_bank": "development"}, "evaluation-only"),
            ({"operation": "evaluate", "unified_layout": "easy_slab_offset"}, {}, "final evaluation bank"),
            ({"unified_layout": "slab_hand"}, {}, "must be used together"),
        ):
            with self.subTest(overrides=overrides, stance=stance), patch.object(worker, "_run_job") as dispatch:
                with self.assertRaisesRegex(ValueError, message):
                    worker.run(dict(config, **overrides, whole_body=dict(config["whole_body"], **stance)), ".")
                dispatch.assert_not_called()


class GoalAdaptiveWeights(unittest.TestCase):
    # Deliberately not ordered by case ID or by family.
    cases = [dict(case_id=12, family="rise"), dict(case_id=5, family="shift"),
             dict(case_id=7, family="rise"), dict(case_id=1, family="shift")]
    base = [.4, .1, .4, .1]

    def test_completed_outcomes_reweight_cases_within_retention_mix_and_floors(self):
        counts = worker._goal_adaptive_counts(self.cases)
        self.assertEqual(worker._advance_goal_adaptive_counts(counts, {}), counts)
        self.assertEqual(worker._goal_adaptive_weights(self.cases, self.base, counts, 1), self.base)
        counts = worker._advance_goal_adaptive_counts(counts, {
            "12": dict(completed=20, successes=20), "7": dict(completed=20, successes=0, guard_failures=20),
            "5": dict(completed=20, successes=0),
        })
        p = worker._goal_adaptive_weights(self.cases, self.base, counts, 1)
        self.assertGreater(p[2], p[0])
        self.assertGreater(p[1], p[3])
        self.assertAlmostEqual(p[0] + p[2], .8)
        self.assertAlmostEqual(p[1] + p[3], .2)
        self.assertTrue(all(weight >= .1 * base for weight, base in zip(p, self.base, strict=True)))
        self.assertEqual(counts["1"], dict(completed=0, successes=0))
        with self.assertRaisesRegex(ValueError, "outside the training table"):
            worker._advance_goal_adaptive_counts(counts, {"999": dict(completed=1, successes=1)})

    def test_checkpoint_counters_round_trip_and_continue(self):
        counts = worker._goal_adaptive_counts(self.cases)
        counts = worker._advance_goal_adaptive_counts(counts, {"7": dict(completed=3, successes=0)})
        provenance = json.loads(json.dumps(dict(goal_adaptive_counts=counts), sort_keys=True))
        restored = worker._goal_adaptive_counts(self.cases, provenance)
        self.assertEqual(list(restored), ["12", "5", "7", "1"])
        self.assertEqual(worker._goal_adaptive_weights(self.cases, self.base, restored, 1),
                         worker._goal_adaptive_weights(self.cases, self.base, counts, 1))
        counts = worker._advance_goal_adaptive_counts(restored, {"7": dict(completed=2, successes=2)})
        self.assertEqual(counts["7"], dict(completed=5, successes=2))
        with self.assertRaisesRegex(ValueError, "must match the training case IDs"):
            worker._goal_adaptive_counts(self.cases, {})
        provenance["goal_adaptive_counts"]["7"]["successes"] = 4
        with self.assertRaisesRegex(ValueError, "Invalid goal successes"):
            worker._goal_adaptive_counts(self.cases, provenance)


class WorkerLearner(unittest.TestCase):
    def test_adaptive_worker_passes_live_reset_weights_and_resumes_counts(self):
        import jax
        import jax.numpy as jp
        from boulder_v1 import gpu_fast_rollout as fast

        class ToyGoalEnv:
            action_size = active_actions = 40
            horizon_steps, observation_size, decision_dt = 1, 3, .1
            metric_names = ("case",)
            positive_action = jp.zeros(40)
            case_weights = jp.array([.5, .5])
            case_ids = jp.array([12, 7])
            curriculum_report = dict(cases=[dict(case_id=k, family="shift") for k in (12, 7)])

            def __init__(self):
                self.contracts = _contract()
                self.contracts["action"] = dict(id="goal-action", size=40, active=40)
                self.contracts["environment"]["task"] = "whole_body_stance_v1"

            def initial(self):
                z, f = jp.zeros(2), jp.zeros(2, bool)
                return State(Dynamics(Data(z[:, None], z[:, None], z, z[:, None]), z[:, None]),
                             jp.zeros((2, 3)), self.case_ids[:, None].astype(z.dtype), z, z, f, f, z.astype(int), f, f)

            def step(self, state, action):
                done = jp.ones_like(state.done)
                success = state.episode_metrics[:, 0] == 12
                return state._replace(done=done, terminated=done, success=success, failure=(~success).astype(int),
                                      reward=success.astype(state.reward.dtype), elapsed=jp.full_like(state.elapsed, .1))

            def reset_done(self, state, *, case_weights):
                case = self.case_ids[jp.argmax(case_weights)]
                return state._replace(episode_metrics=jp.full_like(state.episode_metrics, case), done=jp.zeros_like(state.done))

        config = PRESETS["unified_c_goal_control_v1"].worker
        config = dict(config, nworld=2, rollout_horizon=1, updates=3,
                      whole_body=dict(config["whole_body"], distribution="adaptive"))
        config.pop("max_transitions", None)
        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.02)), model_sha256="xml", xml="<mujoco/>")
        update = lambda state, batch: (state, {"attempts": 0, "accepted_count": 0, "rejected_count": 0, "all_finite": True})
        with (tempfile.TemporaryDirectory() as tmp, patch.object(jax, "default_backend", return_value="gpu"),
              patch("sys.stdout", new_callable=io.StringIO), patch.object(fast, "make_ppo_epoch_updater", return_value=update),
              patch.object(worker, "_stance_carrier", side_effect=lambda *a: (cm, ToyGoalEnv()))):
            train, resume, evaluate = (Path(tmp) / name for name in ("train", "resume", "evaluate"))
            for folder in (train, resume, evaluate):
                folder.mkdir()
            result = worker.run(config, train)
            self.assertEqual(result["last_training"]["task_summary"]["cases"], {
                "7": dict(completed=2, successes=0, guard_failures=2)})
            counts = {"12": dict(completed=3, successes=3), "7": dict(completed=3, successes=0)}
            self.assertEqual(result["goal_adaptive_counts"], counts)
            path = Path(result["final_checkpoint"])
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertEqual(manifest["curriculum"]["goal_adaptive_counts"], counts)
            pinned = dict(config, checkpoint=str(path), checkpoint_state_sha256=manifest["state_sha256"])
            resumed = worker.run(dict(pinned, updates=1), resume)
            self.assertEqual(resumed["goal_adaptive_counts"], {
                "12": dict(completed=4, successes=4), "7": dict(completed=4, successes=0)})
            self.assertEqual(resumed["curriculum_dynamics"]["first_rollout_reset_case_weights"],
                             result["last_training"]["task_summary"]["curriculum"]["next_reset_case_weights"])
            frozen = worker.run(dict(pinned, operation="evaluate",
                whole_body=dict(config["whole_body"], distribution="fixed", eval_bank="final")), evaluate)
            self.assertNotIn("goal_adaptive_counts", frozen)
            self.assertFalse(frozen["curriculum_dynamics"]["adaptive_weights"])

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
