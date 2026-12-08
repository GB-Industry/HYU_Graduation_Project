"""Track A release integration without real physics or training."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

from scripts import train_track_a as cli
from scripts import unified_learning_worker as worker


PRESET = "unified_c_release_v1"
LAYOUT = "c_release_high_step"
CONFIG = cli.PRESETS[PRESET].worker


def contracts(stance, **worker_settings):
    return dict(action=dict(id="release-action-v1", size=31, active=31),
                observation=dict(id="release-obs-v1", size=3), profile="baseline",
                model_abi=dict(xml_sha256="release-plant"),
                environment=dict(task="release", layout=LAYOUT, family=stance["goal_family"],
                                 curriculum=dict(bank=stance["eval_bank"])),
                unified_worker=dict(variant="directional-v1", layout=LAYOUT, whole_body=stance, **worker_settings))


class ReleaseCLI(unittest.TestCase):
    def setUp(self):
        self.parser = cli.build_parser()
        self.start = ["start", "--preset", PRESET]

    def test_release_preset_partition_and_policy_source(self):
        for family in ("release_ready", "release_light", "release_moderate", "release_loaded"):
            cfg = cli.build_worker_config(self.parser.parse_args(self.start + [
                "--unified-layout", LAYOUT, "--stance-goal-family", family, "--transitions", "100000",
            ]))
            self.assertEqual(cfg["whole_body"], dict(task="release", goal_family=family,
                                                    distribution="fixed", eval_bank="train"))
            self.assertEqual(cfg["max_transitions"], 100_000)
            self.assertTrue({"checkpoint", "stance_bc_steps", "updates"}.isdisjoint(cfg))
        for flags, message in (
            (["--unified-layout", "compact_anchor"], "requires layout"),
            (["--stance-eval-bank", "development"], "evaluation-only"),
            (["--stance-eval-bank", "final"], "evaluation-only"),
            (["--stance-distribution", "progressive"], "distribution"),
            (["--stance-goal-family", "land_near"], "goal_family"),
            (["--stance-task", "transfer"], "cannot cross"),
            (["--initialize-from", "transfer-checkpoint"], "not supported"),
            (["--stance-bc-steps", "1"], "does not support"),
        ):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(self.parser.parse_args(self.start + flags))

    def test_manifest_only_resume_and_frozen_eval(self):
        with (tempfile.TemporaryDirectory() as tmp, patch("builtins.print"),
              patch.object(cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch):
            ckpt = Path(tmp) / "checkpoint"
            ckpt.mkdir()
            (ckpt / "state.npz").write_bytes(b"checkpoint state")
            manifest = ckpt / "manifest.json"
            resume = self.start + ["--resume", str(ckpt)]
            with self.assertRaisesRegex(ValueError, "checkpoint manifest"):
                cli.build_worker_config(self.parser.parse_args(resume))
            stance = dict(CONFIG["whole_body"], goal_family="release_light")
            saved = contracts(stance, seed=7, nworld=5, rollout_horizon=8)
            manifest.write_text(json.dumps(dict(contracts=saved)))
            resumed = cli.build_worker_config(self.parser.parse_args(resume))
            self.assertEqual(resumed["whole_body"], stance)
            self.assertEqual((resumed["seed"], resumed["nworld"], resumed["rollout_horizon"]), (7, 5, 8))
            for flags in (["--stance-goal-family", "release_ready"], ["--worlds", "6"], ["--seed", "8"]):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "Exact resume"):
                    cli.build_worker_config(self.parser.parse_args(resume + flags))
            self.assertEqual(cli.main(["eval", "--run-root", tmp, "--checkpoint", str(ckpt), "--mode", "positive",
                                       "--stance-eval-bank", "development"]), 1)
            frozen = dispatch.call_args.args[1]
            self.assertEqual(frozen["whole_body"], dict(stance, eval_bank="development"))
            self.assertEqual(frozen["profiles"], [dict(label="positive", mode="positive")])
            self.assertEqual(frozen["checkpoint_state_sha256"], resumed["checkpoint_state_sha256"])

            saved["unified_worker"]["whole_body"] = cli.PRESETS["unified_c_transfer_v1"].worker["whole_body"]
            manifest.write_text(json.dumps(dict(contracts=saved)))
            with self.assertRaisesRegex(ValueError, "cannot cross"):
                cli.build_worker_config(self.parser.parse_args(resume))
            with self.assertRaisesRegex(ValueError, "cannot cross"):
                worker.run(dict(resumed, checkpoint=str(ckpt)), tmp)  # Fails before GPU dispatch.


class ReleaseWorker(unittest.TestCase):
    def test_checkpoint_abi_does_not_allow_other_equal_width_weights(self):
        stance = CONFIG["whole_body"]
        saved = contracts(stance, seed=2, nworld=3, rollout_horizon=16)
        live = contracts(dict(stance, eval_bank="development"), seed=2, nworld=4)
        self.assertIs(worker.frozen_contract(saved, live), saved)
        for task in ("transfer", "active_reference"):
            other = copy.deepcopy(live)
            other["unified_worker"]["whole_body"]["task"] = task
            for check in (worker.frozen_contract, worker.initialization_contract):
                with self.subTest(task=task, check=check.__name__), self.assertRaisesRegex(ValueError, "cannot cross"):
                    check(other, live)
        for section, key, value in (("model_abi", "xml_sha256", "other-plant"), ("action", "id", "other-control")):
            other = copy.deepcopy(saved)
            other[section][key] = value
            with self.assertRaisesRegex(ValueError, "policy ABI"):
                worker.frozen_contract(other, live)

    def test_fixture_dispatch_uses_the_main_carrier(self):
        fixture = SimpleNamespace(cm=object())
        make_fixture = Mock(return_value=fixture)
        make_env = Mock()
        with patch.dict(sys.modules, {"boulder_v1.c_release_fixture": SimpleNamespace(build_c_release_fixture=make_fixture),
                                      "boulder_v1.c_release_env": SimpleNamespace(CReleaseEnv=make_env)}):
            stance = dict(CONFIG["whole_body"], goal_family="release_loaded", eval_bank="final")
            self.assertEqual(worker._stance_carrier(LAYOUT, "directional-v1", stance, 9, 13),
                             (fixture.cm, make_env.return_value))
        make_fixture.assert_called_once_with()
        make_env.assert_called_once_with(fixture, 9, family="release_loaded", eval_bank="final", seed=13)

    def test_nominal_feedback_and_case_reports_on_cpu_stub(self):
        import jax
        import jax.numpy as jp

        Data = NamedTuple("Data", [(k, object) for k in ("qpos", "qvel", "time", "eq_active")])
        Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
        State = NamedTuple("State", [(k, object) for k in ("dynamics", "obs", "episode_metrics", "reward", "elapsed",
                           "done", "success", "failure", "terminated", "operational_abort")])
        stance = dict(CONFIG["whole_body"], eval_bank="development")
        cases = [dict(case_id=i, family="release_ready", layout=LAYOUT, split="development") for i in (101, 102)]

        class StubRelease:
            action_size = active_actions = 31
            horizon_steps, observation_size, decision_dt = 1, 3, .1
            metric_names = ("case", "load")
            curriculum_report = dict(cases=cases, bank="development", layout=LAYOUT)

            def initial(self):
                z, f = jp.zeros(3), jp.zeros(3, dtype=bool)
                return State(Dynamics(Data(z[:, None], z[:, None], z, z[:, None]), z[:, None]),
                             jp.zeros((3, 3)), jp.column_stack((jp.asarray([102, 101, 102]), z)),
                             z, z, f, f, z.astype(int), f, f)

            def step(self, state, action):
                done = jp.ones_like(state.done)
                return state._replace(done=done, terminated=done, success=(action == 0).all(axis=1), elapsed=state.elapsed + .1)

        env = StubRelease()
        env.contracts = contracts(stance)
        fixture_cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.02)),
                                     model_sha256="release-plant", xml="<mujoco/>")
        cfg = dict(CONFIG, operation="evaluate", whole_body=stance, nworld=3, seed=1, initial_policy=True,
                   profiles=[dict(label="positive", mode="positive")])
        cpu = jax.devices("cpu")
        with (jax.default_device(cpu[0]), patch.object(jax, "default_backend", return_value="gpu"),
              patch.object(jax, "devices", return_value=cpu), patch("builtins.print"),
              patch.object(worker, "_stance_carrier", return_value=(fixture_cm, env)), tempfile.TemporaryDirectory() as tmp):
            result = worker.run(cfg, tmp)
            preparation = json.loads((Path(tmp) / "environment.json").read_text())["preparation"]
        self.assertEqual(preparation["positive_action"], [0.] * 31)
        self.assertEqual(result["curriculum_report"]["initial_lane_cases"], [102, 101, 102])
        self.assertEqual(result["curriculum_report"]["cases"], cases)
        self.assertEqual(result["counts"]["actor_calls"], 0)
        self.assertEqual(result["counts"]["training_interactions"], 0)
        self.assertEqual(result["counts"]["optimizer_attempts"], 0)
        report, = result["evaluations"]
        self.assertEqual(report["summary"]["successes"], 3)
        for row, case in zip(report["rows"], [cases[1], cases[0], cases[1]], strict=True):
            self.assertEqual({key: row[key] for key in case}, case)
