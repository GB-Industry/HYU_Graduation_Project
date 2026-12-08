"""Connected Track A wiring and checkpoint lifecycle, with physics stubbed on CPU."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

from scripts import train_track_a as cli
from scripts import unified_learning_worker as worker


PRESET = "unified_c_connected_v1"
LAYOUT = "c_connected_high_step"
VARIANT = "directional-v1"
FAMILIES = ("connected", "connected_mixed", "improved_release")
BANKS = ("train", "development", "final")
START = ["start", "--preset", PRESET]


def contracts(family, bank):
    return dict(action=dict(id="c_contact_aware_transfer_action_v1", size=40, active=40),
                observation=dict(id="c_contact_aware_transfer_obs_v1", size=3), profile="baseline",
                model_abi=dict(xml_sha256="plant"), GPU_source_preparation_intervals=0,
                environment=dict(task=cli.WHOLE_BODY_TASK, layout=LAYOUT, goal="connected_rf_transfer_v1",
                                 controller="bounded_contact_aware_v1", connected=family != "improved_release",
                                 curriculum=dict(bank=bank, family=family, press_n=[88.5 + BANKS.index(bank) * .5])))


class ConnectedIntegration(unittest.TestCase):
    def build(self, *flags, start=START):
        return cli.build_worker_config(cli.build_parser().parse_args([*start, *flags]))

    def test_registered_fixed_families_and_scratch_partition(self):
        for family in FAMILIES:
            cfg = self.build("--unified-layout", LAYOUT, "--stance-goal-family", family,
                             "--stance-distribution", "fixed", "--transitions", "98304")
            self.assertEqual((cfg["unified_variant"], cfg["unified_layout"], cfg["max_transitions"]),
                             (VARIANT, LAYOUT, 98304))
            self.assertEqual(cfg["whole_body"], dict(task="connected", goal_family=family, distribution="fixed",
                                                     eval_bank="train"))
            self.assertTrue({"updates", "checkpoint", "stance_bc_steps"}.isdisjoint(cfg))
        for flags, message in (
            (["--unified-layout", "c_release_high_step"], "requires layout"),
            (["--stance-eval-bank", "development"], "evaluation-only"),
            (["--stance-eval-bank", "final"], "evaluation-only"),
            (["--stance-distribution", "mixed"], "distribution"),
            (["--stance-goal-family", "release_loaded"], "goal_family"),
            (["--stance-task", "release"], "cannot cross"),
            (["--initialize-from", "prior"], "not supported"),
            (["--stance-bc-steps", "1"], "does not support"),
        ):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                self.build(*flags)
        with self.assertRaisesRegex(ValueError, "requires variant C"):
            worker.run(dict(self.build(), unified_variant="body-v1"), ".")

    def test_frozen_contract_changes_bank_not_task_model_or_controller(self):
        def with_worker(family, bank):
            stance = dict(self.build("--stance-goal-family", family)["whole_body"], eval_bank=bank)
            return dict(contracts(family, bank), unified_worker=dict(whole_body=stance, layout=LAYOUT, seed=3, nworld=2))

        saved = with_worker("connected", "train")
        live = with_worker("connected", "final")
        self.assertIs(worker.frozen_contract(saved, live), saved)
        with self.assertRaisesRegex(ValueError, "initialization is not supported"):
            worker.initialization_contract(saved, live)
        with self.assertRaisesRegex(ValueError, "policy ABI"):
            worker.frozen_contract(saved, with_worker("connected_mixed", "final"))
        for section, key, value in (
            ("unified_worker", "layout", "other"), ("model_abi", "xml_sha256", "other"),
            ("action", "id", "other"), ("action", "active", 31), ("observation", "size", 4),
            ("environment", "controller", "other"), ("environment", "connected", False),
        ):
            changed = copy.deepcopy(live)
            changed[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaisesRegex(ValueError, "policy ABI"):
                worker.frozen_contract(saved, changed)
        for task in ("release", "transfer", "support", "goal_control"):
            historical = copy.deepcopy(saved)
            historical["unified_worker"]["whole_body"]["task"] = task
            for check in (worker.frozen_contract, worker.initialization_contract):
                with self.subTest(task=task, check=check.__name__), self.assertRaisesRegex(ValueError, "cannot cross"):
                    check(historical, live)

    def test_connected_checkpoint_and_case_report(self):
        import jax
        import jax.numpy as jp
        from boulder_v1 import c_connected_env, c_connected_fixture

        Data = NamedTuple("Data", [(k, object) for k in ("qpos", "qvel", "time", "eq_active")])
        Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
        State = NamedTuple("State", [(k, object) for k in ("dynamics", "obs", "episode_metrics", "reward", "elapsed",
                            "done", "success", "failure", "terminated", "operational_abort")])

        class StubConnected:
            action_size = active_actions = 40
            horizon_steps, observation_size, decision_dt = 1, 3, .1
            metric_names = ("case", "destination_dwell_s")
            positive_action = jp.zeros(40)

            def __init__(self, fixture, nworld, *, family, eval_bank, seed):
                self.contracts = contracts(family, eval_bank)
                self.nworld = nworld
                first = 500 + 20 * FAMILIES.index(family) + 2 * BANKS.index(eval_bank)
                self.lanes = [first + (seed + lane) % 2 for lane in range(nworld)]
                cases = [dict(case_id=i, family=family, layout=fixture.cm.layout.name, split=eval_bank, admitted=True)
                         for i in (first, first + 1)]
                self.curriculum_report = dict(cases=cases, bank=eval_bank, layout=LAYOUT, initial_lane_cases=self.lanes)

            def initial(self):
                z = jp.zeros(self.nworld)
                f = z.astype(bool)
                self.contracts["GPU_source_preparation_intervals"] = 12
                return State(Dynamics(Data(z[:, None], z[:, None], z, z[:, None]), z[:, None]),
                             jp.zeros((self.nworld, 3)), jp.column_stack((jp.asarray(self.lanes), z)),
                             z, z, f, f, z.astype(int), f, f)

            def step(self, state, action):
                assert action.shape == (self.nworld, 40)
                done = jp.ones_like(state.done)
                return state._replace(done=done, terminated=done, success=(action == 0).all(axis=1),
                                      reward=action[:, 39], elapsed=state.elapsed + .1)

            def reset_done(self, state):
                return state._replace(done=jp.zeros_like(state.done), elapsed=jp.zeros_like(state.elapsed))

        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.02)),
                             model_sha256="plant", xml="<mujoco/>", layout=SimpleNamespace(name=LAYOUT))
        fixture = SimpleNamespace(cm=cm)
        make_fixture, make_env = Mock(return_value=fixture), Mock(side_effect=StubConnected)
        family = "improved_release"
        cfg = self.build("--worlds", "2", "--horizon", "1", "--updates", "1", "--seed", "7",
                         "--epochs", "1", "--minibatches", "1", "--stance-goal-family", family)
        cpu = jax.devices("cpu")
        with (tempfile.TemporaryDirectory() as tmp, patch("builtins.print"),
              patch.object(c_connected_fixture, "build_connected_fixture", make_fixture),
              patch.object(c_connected_env, "CConnectedEnv", make_env),
              jax.default_device(cpu[0]), patch.object(jax, "default_backend", return_value="gpu"),
              patch.object(jax, "devices", return_value=cpu)):
            train, resume, evaluate = (Path(tmp) / name for name in ("train", "resume", "evaluate"))
            for folder in (train, resume, evaluate):
                folder.mkdir()
            trained = worker.run(cfg, train)
            checkpoint = trained["final_checkpoint"]
            resume_flags = ("--resume", checkpoint, "--updates", "1")
            for flags in (("--worlds", "3"), ("--horizon", "2"), ("--seed", "8"), ("--stance-goal-family", "connected")):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "Exact resume"):
                    self.build(*resume_flags, *flags)
            resumed = worker.run(self.build(*resume_flags), resume)
            self.assertEqual(resumed["contracts"], trained["contracts"])
            self.assertEqual(resumed["cumulative_learner_counters"]["environment_transitions"], 4)
            self.assertEqual(resumed["fresh_learner_counter_deltas"]["environment_transitions"], 2)
            self.assertEqual(set(resumed["last_training"]["task_summary"]["cases"]), {"540", "541"})

            argv = ["eval", "--run-root", tmp, "--checkpoint", resumed["final_checkpoint"], "--unified-layout", LAYOUT,
                    "--stance-eval-bank", "development", "--worlds", "3", "--mode", "positive"]
            with self.assertRaisesRegex(ValueError, "saved C connected family"):
                cli.main([*argv, "--stance-goal-family", "connected"])
            with patch.object(cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch:
                cli.main(argv)
            frozen = worker.run(dispatch.call_args.args[1], evaluate)
            prep = json.loads((evaluate / "environment.json").read_text())["preparation"]
            self.assertEqual(prep["positive_action"], [0.] * 40)
            self.assertEqual(prep["curriculum_report"], frozen["curriculum_report"])
            self.assertEqual(frozen["curriculum_report"]["initial_lane_cases"], [543, 542, 543])
            self.assertEqual(frozen["counts"]["source_preparation_intervals"], 12)
            self.assertEqual(frozen["counts"]["optimizer_attempts"], 0)
            self.assertEqual(frozen["counts"]["actor_calls"], 0)
            report, = frozen["evaluations"]
            self.assertEqual(report["summary"]["successes"], 3)
            self.assertEqual([row["case_id"] for row in report["rows"]], [543, 542, 543])
            self.assertEqual(report["reset_cases"]["543"]["lanes"], 2)
            self.assertEqual(report["reset_cases"]["543"]["family"], family)

        self.assertEqual(make_fixture.call_count, 3)
        make_env.assert_called_with(fixture, 3, family=family, eval_bank="development", seed=7)
