"""Core-only policy and checkpoint regressions without executing GPU physics."""

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import train_track_a as cli, unified_learning_worker as worker
from test_unified_learning_worker import Data, Dynamics, State


PRESET = "unified_c_core_connected_v1"
SETTINGS = cli.PRESETS[PRESET].worker


def contracts(g):
    return dict(model_abi=dict(xml_sha256="mock"), profile="baseline",
                environment=dict(task=cli.WHOLE_BODY_TASK, curriculum=dict(bank="train", press_n=[1, 2])),
                action=dict(id="core-action", size=40, active=40), observation=dict(id="core-obs", size=3),
                normalization=g.frozen_identity_contract(3))


class CorePolicy(unittest.TestCase):
    def test_identity_is_unclipped_and_binds_actor_but_not_critic(self):
        import jax.numpy as jp
        import numpy as np
        from boulder_v1 import gpu_learning as g

        cfg = g.PPOConfig(normalization=g.FROZEN_IDENTITY, action_size=40, active_actions=40)
        policy = g.init_learner(3, seed=9, config=cfg)
        obs = jp.array([[32., -41., .3]])
        np.testing.assert_array_equal(g.normalize(policy.stats, obs, mode=cfg.normalization), obs)
        np.testing.assert_array_equal(g.normalize(policy.stats, obs), [[10., -10., np.float32(.3)]])
        mean, _, _ = g.actor_critic(policy.params, obs, cfg.actor_mean_bound)
        np.testing.assert_array_equal(g.infer(policy, obs, config=cfg), jp.tanh(mean))
        self.assertEqual(replace(cfg, epochs=3).normalization, g.FROZEN_IDENTITY)

        abi = contracts(g)
        digest = lambda learner, config=cfg, binding=abi: g.normalized_policy_sha256(
            learner, config=config, contracts=binding)
        critic = dict(policy.params["critic"], b=jp.ones(1))
        self.assertEqual(digest(policy._replace(params=dict(policy.params, critic=critic))), digest(policy))
        self.assertNotEqual(digest(policy._replace(params=dict(policy.params, log_std=jp.zeros(40)))), digest(policy))
        self.assertNotEqual(digest(policy, config=replace(cfg, actor_mean_bound=3.)), digest(policy))
        self.assertNotEqual(digest(policy, binding=dict(abi, action=dict(abi["action"], id="other"))), digest(policy))
        for drift in (policy.stats._replace(count=jp.asarray(1.)), policy.stats._replace(mean=jp.ones(3)),
                      policy.stats._replace(m2=jp.full(3, -0.))):
            with self.assertRaisesRegex(ValueError, "stats drift"):
                digest(policy._replace(stats=drift))

    def test_both_pins_verified_and_restore_uses_only_snapshot_bytes(self):
        from boulder_v1 import gpu_learning as g

        cfg = g.PPOConfig(normalization=g.FROZEN_IDENTITY, action_size=40, active_actions=40)
        policy = g.init_learner(3, config=cfg)
        abi = contracts(g)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint"
            manifest = g.save_checkpoint(path, policy, config=cfg, contracts=abi)
            mfile, sfile = path / "manifest.json", path / "state.npz"
            mbytes, sbytes = mfile.read_bytes(), sfile.read_bytes()
            mpin = hashlib.sha256(mbytes).hexdigest()
            pins = dict(expected_manifest_sha256=mpin, expected_state_sha256=manifest["state_sha256"])
            self.assertEqual(g.checkpoint_manifest_sha256(manifest), mpin)
            for key in pins:
                with self.assertRaisesRegex(ValueError, "both manifest and state"):
                    g.read_checkpoint(path, **{key: pins[key]})
            with patch.object(g.json, "loads", wraps=json.loads) as parse:
                snapshot = g.read_checkpoint(path, **pins)
                exposed = snapshot.manifest
                exposed["config"]["actor_mean_bound"] = 0.
                mfile.write_bytes(b"not JSON")
                sfile.write_bytes(b"not NPZ")
                restored, loaded_cfg, receipt = g.restore_checkpoint(snapshot, expected_contracts=abi)
                self.assertEqual(parse.call_count, 1)
            self.assertEqual(receipt, manifest)
            self.assertEqual(loaded_cfg, cfg)
            self.assertEqual(g.normalized_policy_sha256(restored, config=cfg, contracts=abi), manifest["policy_sha256"])
            with self.assertRaisesRegex(ValueError, "manifest pin mismatch"):
                g.read_checkpoint(path, **pins)
            mfile.write_bytes(mbytes)
            with self.assertRaisesRegex(ValueError, "state pin mismatch"):
                g.read_checkpoint(path, **pins)
            sfile.write_bytes(sbytes)
            tampered = dict(manifest, policy_sha256="0" * 64)
            mfile.write_bytes(g._json_bytes(tampered))
            with self.assertRaisesRegex(ValueError, "normalized policy identity mismatch"):
                g.load_checkpoint(path, expected_contracts=abi,
                    **dict(pins, expected_manifest_sha256=g.checkpoint_manifest_sha256(tampered)))
            # Even a consistently re-pinned checkpoint cannot change the fixed stats.
            import jax
            import jax.numpy as jp
            import numpy as np
            drift = policy._replace(stats=policy.stats._replace(count=jp.asarray(2.)))
            bad_path = Path(tmp) / "bad_stats"
            with self.assertRaisesRegex(ValueError, "stats drift"):
                g.save_checkpoint(bad_path, drift, config=cfg, contracts=abi)
            self.assertFalse(bad_path.exists())
            np.savez(sfile, **{f"leaf_{i:04d}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(drift))})
            tampered = dict(manifest, state_sha256=hashlib.sha256(sfile.read_bytes()).hexdigest())
            mfile.write_bytes(g._json_bytes(tampered))
            with self.assertRaisesRegex(ValueError, "stats drift"):
                g.load_checkpoint(path, expected_contracts=abi, expected_state_sha256=tampered["state_sha256"],
                                  expected_manifest_sha256=g.checkpoint_manifest_sha256(tampered))


class CoreWorker(unittest.TestCase):
    def test_preset_and_carrier_keep_historical_connected_separate(self):
        parser = cli.build_parser()
        base = ["start", "--preset", PRESET, "--stance-goal-family", "connected_mixed"]
        cfg = cli.build_worker_config(parser.parse_args(base))
        self.assertEqual(cfg["whole_body"], dict(task="core_connected", distribution="fixed",
                                                goal_family="connected_mixed", eval_bank="train"))
        for flags, error in ((["--stance-task", "connected"], "cannot cross"),
                             (["--stance-eval-bank", "final"], "evaluation-only"),
                             (["--initialize-from", "old"], "not supported"),
                             (["--stance-bc-steps", "1"], "does not support")):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, error):
                cli.build_worker_config(parser.parse_args(base + flags))
        core, old, fixture = Mock(), Mock(), SimpleNamespace(cm=object())
        modules = {"boulder_v1.c_core_connected_env": SimpleNamespace(CCoreConnectedEnv=core),
                   "boulder_v1.c_connected_env": SimpleNamespace(CConnectedEnv=old),
                   "boulder_v1.c_connected_fixture": SimpleNamespace(build_connected_fixture=lambda: fixture)}
        with patch.dict(sys.modules, modules):
            for task, cls in ((cli.CORE_CONNECTED_TASK, core), (cli.CONNECTED_TASK, old)):
                stance = dict(cfg["whole_body"], task=task)
                self.assertEqual(worker._stance_carrier(cli.C_CONNECTED_LAYOUT, "directional-v1", stance, 2, 9),
                                 (fixture.cm, cls.return_value))
                cls.assert_called_once_with(fixture, 2, family="connected_mixed", eval_bank="train", seed=9)

    def test_training_resume_and_matched_evaluation(self):
        import jax
        import jax.numpy as jp
        from boulder_v1 import gpu_learning as g

        class ToyCarrier:
            action_size = active_actions = 40
            horizon_steps, observation_size, decision_dt = 1, 3, .1
            metric_names = ("case",)
            positive_action = jp.zeros(40)

            def __init__(self, stance):
                self.bank = stance["eval_bank"]
                self.contracts = contracts(g)
                self.contracts.pop("normalization")  # The worker supplies the frozen policy contract.
                self.contracts["environment"]["curriculum"].update(bank=self.bank)
                self.cases = (1, 2) if self.bank == "train" else (3, 4)
                self.curriculum_report = dict(bank=self.bank, layout=cli.C_CONNECTED_LAYOUT, cases=[dict(
                    case_id=case, layout=cli.C_CONNECTED_LAYOUT, family=stance["goal_family"], split=self.bank,
                    admitted=True) for case in self.cases])

            def initial(self):
                z, f = jp.zeros(2), jp.zeros(2, bool)
                data = Data(z[:, None], z[:, None], z, z[:, None])
                obs = jp.asarray([[3., 21., 6.], [-5., -8., 1.]]) * (4 if self.bank != "train" else 1)
                return State(Dynamics(data, z[:, None]), obs, jp.asarray(self.cases, z.dtype)[:, None],
                             z, z, f, f, z.astype(int), f, f)

            def step(self, state, action):
                done = jp.ones_like(state.done)
                return state._replace(done=done, terminated=done, success=done,
                                      reward=1. + action[:, 0], elapsed=jp.full_like(state.elapsed, .1))

            def reset_done(self, state):
                return state._replace(done=jp.zeros_like(state.done), obs=state.obs + .3)

        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.02)), model_sha256="xml", xml="<mujoco/>")
        cfg = dict(SETTINGS, nworld=2, rollout_horizon=1, updates=2, epochs=1, minibatches=1, seed=9)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(jax, "default_backend", return_value="gpu"),
              patch("sys.stdout", new_callable=io.StringIO),
              patch.object(g, "update_stats", side_effect=AssertionError("core stats adapted")),
              patch.object(worker, "_stance_carrier", side_effect=lambda _layout, _variant, stance, *_: (cm, ToyCarrier(stance)))):
            root = Path(tmp)
            def run(name, config):
                output = root / name
                output.mkdir()
                return worker.run(config, output)

            trained = run("train", cfg)
            identity = trained["final_checkpoint_identity"]
            path = Path(identity["path"])
            self.assertEqual(trained["policy_sha256"], identity["policy_sha256"])
            self.assertEqual(trained["cumulative_learner_counters"]["environment_transitions"], 4)
            pins = {f"checkpoint_{key}": identity[key] for key in ("state_sha256", "manifest_sha256")}
            pinned = dict(cfg, checkpoint=str(path), **pins)
            parsed = cli.build_worker_config(cli.build_parser().parse_args([
                "start", "--preset", PRESET, "--resume", str(path), "--checkpoint-manifest-sha256", identity["manifest_sha256"],
                "--checkpoint-state-sha256", identity["state_sha256"],
            ]))
            self.assertTrue(all(parsed[key] == expected for key, expected in pins.items()))
            self.assertEqual((parsed["seed"], parsed["nworld"], parsed["rollout_horizon"]), (9, 2, 1))
            eval_cmd = ["eval", "--run-root", str(root), "--checkpoint", str(path), "--stance-eval-bank", "development"]
            with patch.object(cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch:
                self.assertEqual(cli.main(eval_cmd), 1)
                submitted = dispatch.call_args.args[1]
                self.assertTrue(all(submitted[key] == expected for key, expected in pins.items()))
                dispatch.reset_mock()
                with self.assertRaisesRegex(ValueError, "pin mismatch"):
                    cli.main(eval_cmd + ["--checkpoint-manifest-sha256", "f" * 64,
                                         "--checkpoint-state-sha256", identity["state_sha256"]])
                dispatch.assert_not_called()
            dev = dict(operation="evaluate", whole_body=dict(cfg["whole_body"], eval_bank="development"))
            fresh = run("fresh", dict(cfg, **dev, initial_policy=True))
            restored = run("frozen", pinned | dev)
            resumed = run("resumed", dict(pinned, updates=1))
            self.assertEqual(fresh["policy_sha256"], trained["initial_checkpoint"]["policy_sha256"])
            self.assertEqual(restored["initial_checkpoint"], dict(identity, teacher_free=True))
            self.assertEqual(resumed["cumulative_learner_counters"]["environment_transitions"], 6)
            self.assertEqual(resumed["initial_checkpoint"], restored["initial_checkpoint"])
            for result in (fresh, restored, resumed):
                self.assertEqual(result["contracts"]["normalization"], trained["contracts"]["normalization"])
            self.assertEqual(restored["counts"]["optimizer_attempts"], 0)
            self.assertFalse(restored["evaluations"][0]["stats_adaptation"])

            from boulder_v1 import gpu_fast_rollout as fast

            def drift(policy, batch):
                return policy._replace(stats=policy.stats._replace(count=policy.stats.count + 1)), dict(
                    attempts=0, accepted_count=0, rejected_count=0, all_finite=True)

            with patch.object(fast, "make_ppo_epoch_updater", return_value=drift):
                with self.assertRaisesRegex(RuntimeError, "stats drift"):
                    run("drift", cfg)
            last_good = json.loads((root / "drift" / "latest.json").read_text())
            self.assertEqual(Path(last_good["checkpoint"]).name, "checkpoint-0000000000")
            self.assertEqual(last_good["policy_sha256"], fresh["policy_sha256"])

            with self.assertRaisesRegex(ValueError, "explicit checkpoint_manifest_sha256"):
                worker.run({k: v for k, v in pinned.items() if k != "checkpoint_manifest_sha256"}, root)
            manifest = json.loads((path / "manifest.json").read_text())
            for mutation, error in (
                (lambda m: m["curriculum"].update(teacher_free=False), "teacher-free"),
                (lambda m: m["curriculum"]["start_learner_counters"].update(rollouts=10), "learner counts"),
                (lambda m: m["external_cost_totals"].update(training_interactions=100), "training_interactions"),
            ):
                with self.subTest(error=error):
                    changed = json.loads(json.dumps(manifest))
                    mutation(changed)
                    (path / "manifest.json").write_bytes(g._json_bytes(changed))
                    with self.assertRaisesRegex(ValueError, error):
                        run(f"bad-{error}", (pinned | dev) | dict(
                            checkpoint_manifest_sha256=g.checkpoint_manifest_sha256(changed)))
