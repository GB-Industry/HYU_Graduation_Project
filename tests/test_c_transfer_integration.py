"""CPU-only checks for the Track A transfer/support wiring."""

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

from scripts import train_track_a as cli
from scripts import unified_learning_worker as worker


def _preset(task):
    return cli.PRESETS[cli.CASE_TASK_PRESETS[task]].worker


def _contracts(task, stance=None, layout=None):
    config = _preset(task)
    stance = stance or config["whole_body"]
    layout = layout or config["unified_layout"]
    width = {"transfer": 31, "support": 40, "goal_control": 40}[task]
    return dict(
        profile="baseline",
        environment=dict(task=cli.WHOLE_BODY_TASK, goal=task, layout=layout, runtime="same",
                         family=stance["goal_family"], curriculum={"bank": stance["eval_bank"]}),
        model_abi=dict(nq=3, nv=2, nu=2, names=["a", "b"], xml_sha256="xml"),
        action=dict(id=task, size=width, active=width, coordinates=list(range(width))),
        observation=dict(id=task, size=3),
        unified_worker=dict(whole_body=stance.copy(), variant="directional-v1", layout=layout,
                            seed=1, nworld=3, rollout_horizon=1),
    )


class TransferCliTests(unittest.TestCase):
    def setUp(self):
        self.parser = cli.build_parser()
        self.start = ["start", "--preset", "unified_c_transfer_v1"]

    def test_queue_args_and_training_partition(self):
        cfg = cli.build_worker_config(self.parser.parse_args(self.start + [
            "--unified-layout", "asymmetric_high_step", "--stance-goal-family", "land_approach",
            "--stance-distribution", "fixed", "--stance-eval-bank", "train", "--seed", "42",
            "--worlds", "256", "--horizon", "16", "--transitions", "98304",
        ]))
        self.assertEqual(cfg["whole_body"], dict(task="transfer", goal_family="land_approach", distribution="fixed",
                                               eval_bank="train"))
        self.assertEqual((cfg["nworld"], cfg["rollout_horizon"], cfg["max_transitions"], cfg["seed"]), (256, 16, 98304, 42))
        self.assertTrue({"updates", "checkpoint", "stance_bc_steps"}.isdisjoint(cfg))
        for flags, error in (
            (["--unified-layout", "easy_slab"], "requires layout"),
            (["--stance-eval-bank", "development"], "evaluation-only"),
            (["--stance-eval-bank", "final"], "evaluation-only"),
            (["--stance-goal-family", "unload"], "goal_family"),
            (["--stance-distribution", "adaptive"], "distribution"),
            (["--stance-task", "goal_control"], "policy ABI"),
        ):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, error):
                cli.build_worker_config(self.parser.parse_args(self.start + flags))

    def test_grouped_std_resume_and_eval_cli(self):
        std = ["--stance-initial-std-groups", '[[[2, 1], 0.05], [[30], 0.2]]']
        cfg = cli.build_worker_config(self.parser.parse_args(self.start + std))
        self.assertEqual(cfg["initial_std_groups"], [[[2, 1], .05], [[30], .2]])
        with (tempfile.TemporaryDirectory() as tmp, patch("builtins.print"),
              patch.object(cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch):
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            (ckpt / "state.npz").write_bytes(b"state")
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=_contracts("transfer"))))
            resume = self.start + ["--resume", str(ckpt)]
            restored = cli.build_worker_config(self.parser.parse_args(resume))
            self.assertTrue({"initial_std", "initial_std_groups", "learning_rate"}.isdisjoint(restored))
            self.assertEqual((restored["nworld"], restored["rollout_horizon"], restored["seed"]), (3, 1, 1))
            for flags in (["--stance-goal-family", "land_move"], ["--worlds", "4"], std):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "saved|fresh"):
                    cli.build_worker_config(self.parser.parse_args(resume + flags))
            with self.assertRaisesRegex(ValueError, "policy ABI"):
                cli.build_worker_config(self.parser.parse_args([
                    "start", "--preset", "unified_c_goal_control_v1", "--initialize-from", str(ckpt),
                ]))

            evaluate = ["eval", "--run-root", tmp, "--stance-eval-bank", "final",
                        "--stance-goal-family", "land_move", "--unified-layout", "asymmetric_high_step"]
            self.assertEqual(cli.main(evaluate + ["--checkpoint", str(ckpt)]), 1)
            frozen = dispatch.call_args.args[1]
            self.assertEqual(frozen["whole_body"], dict(cfg["whole_body"], eval_bank="final", goal_family="land_move"))
            self.assertNotIn("initial_std_groups", frozen)
            self.assertEqual(cli.main(evaluate + ["--initial-policy", "--preset", "unified_c_transfer_v1"] + std), 1)
            self.assertEqual(dispatch.call_args.args[1]["initial_std_groups"], cfg["initial_std_groups"])

    def test_support_fixture_partition_and_dispatch(self):
        start = ["start", "--preset", "unified_c_support_v1"]
        cm, fixture, layout = object(), object(), object()
        build_fixture = Mock(return_value=(cm, fixture))
        build_model = Mock(return_value=cm)
        build_layout = Mock(return_value=layout)
        support, transfer = Mock(), Mock()
        modules = {"boulder_v1.c_goal_tasks": SimpleNamespace(build_fixture=build_fixture),
                   "boulder_v1.c_support_env": SimpleNamespace(CSupportEnv=support),
                   "boulder_v1.c_transfer_env": SimpleNamespace(CTransferEnv=transfer),
                   "boulder_v1.unified_contact": SimpleNamespace(build_contact_model=build_model),
                   "boulder_v1.unified_layouts": SimpleNamespace(make_unified_layout=build_layout)}
        with patch.dict(sys.modules, modules):
            for layout_name, family in (("easy_slab", "support_shift"), ("compact_anchor", "unload")):
                cfg = cli.build_worker_config(self.parser.parse_args(start + ["--unified-layout", layout_name,
                                                                            "--stance-goal-family", family]))
                worker._stance_carrier(layout_name, "directional-v1", cfg["whole_body"], 3, 17)
                build_fixture.assert_called_with(layout_name, "baseline")
                support.assert_called_with(cm, 3, fixture=fixture, family=family, eval_bank="train", seed=17)
            worker._stance_carrier("asymmetric_high_step", "directional-v1", _preset("transfer")["whole_body"], 4, 23)
        build_layout.assert_called_once_with("asymmetric_high_step")
        build_model.assert_called_once_with(layout, "directional-v1", shoe="toe-v1")
        transfer.assert_called_once_with(cm, 4, family="land_near", eval_bank="train", seed=23)
        with self.assertRaisesRegex(ValueError, "fixture partition"):
            cli.build_worker_config(self.parser.parse_args(start + ["--unified-layout", "slab_hand"]))


class TransferWorkerTests(unittest.TestCase):
    def test_same_task_freezes_across_banks_and_families_only(self):
        for task, family in (("transfer", "land_move"), ("support", "unload")):
            saved = _contracts(task)
            stance = dict(saved["unified_worker"]["whole_body"], goal_family=family, eval_bank="development")
            live = _contracts(task, stance)
            del live["unified_worker"]["rollout_horizon"]
            live["unified_worker"]["nworld"] = 8
            self.assertIs(worker.frozen_contract(saved, live), saved)
            for section, key, value in (("action", "id", "other"), ("action", "coordinates", [1, 0]),
                                        ("observation", "size", 4), ("model_abi", "xml_sha256", "different"),
                                        ("environment", "runtime", "different")):
                other = copy.deepcopy(live)
                other[section][key] = value
                with self.subTest(task=task, section=section, key=key), self.assertRaisesRegex(ValueError, "policy ABI"):
                    worker.frozen_contract(saved, other)
        saved = _contracts("support")
        with self.assertRaisesRegex(ValueError, "cannot cross"):
            worker.frozen_contract(saved, _contracts("goal_control"))
        with self.assertRaisesRegex(ValueError, "policy ABI"):
            worker.frozen_contract(saved, _contracts("support", layout="compact_anchor"))

    def test_cohort_requires_exact_lanes_and_bank_coverage(self):
        stance = dict(_preset("transfer")["whole_body"], eval_bank="development")
        report = dict(bank="development", layout="asymmetric_high_step",
                      cases=[dict(case_id=i, split="development", family="land_near") for i in (8, 4, 9)])
        ordered = [4, 9, 8, 4, 9]
        ids, actual = worker._fixed_case_cohort(report, ordered, stance, report["layout"], evaluate=True)
        self.assertEqual(ids, [8, 4, 9])
        self.assertEqual(actual["initial_lane_cases"], ordered)
        for lanes, msg in (([8, 4], "needs --worlds"), ([4, 8, 9], "lane rotation"), ([4, 9, 6], "case lanes")):
            with self.subTest(lanes=lanes), self.assertRaisesRegex(ValueError, msg):
                worker._fixed_case_cohort(report, lanes, stance, report["layout"], evaluate=True)

    def test_cpu_toy_rollout_resume_and_matched_eval(self):
        import jax
        import jax.numpy as jp
        from boulder_v1 import gpu_fast_rollout as fast, gpu_learning as g

        Data = NamedTuple("Data", [(k, object) for k in ("qpos", "qvel", "time", "eq_active")])
        Dynamics = NamedTuple("Dynamics", [(k, object) for k in ("data", "anchors")])
        State = NamedTuple("State", [(k, object) for k in ("dynamics", "obs", "episode_metrics", "reward", "elapsed",
                            "done", "success", "failure", "terminated", "operational_abort")])

        class ToyTransfer:
            action_size = active_actions = 31
            horizon_steps, observation_size, decision_dt = 1, 3, .1
            metric_names = ("case", "load")
            positive_action = jp.zeros(31)

            def __init__(self, layout, stance, nworld, seed):
                bank, family = stance["eval_bank"], stance["goal_family"]
                ids = (8, 5) if bank == "train" else (9, 4)
                self.lanes = [ids[(seed + i) % len(ids)] for i in range(nworld)]
                self.curriculum_report = dict(bank=bank, layout=layout, initial_lane_cases=self.lanes,
                                              cases=[dict(case_id=i, split=bank, family=family) for i in ids])
                self.contracts = _contracts("transfer", stance, layout)

            def initial(self):
                z = jp.zeros(len(self.lanes))
                f = z.astype(bool)
                return State(Dynamics(Data(z[:, None], z[:, None], z, z[:, None]), z[:, None]),
                             jp.zeros((len(self.lanes), 3)), jp.column_stack((jp.asarray(self.lanes), z)),
                             z, z, f, f, z.astype(int), f, f)

            def step(self, state, action):
                done = jp.ones_like(state.done)
                return state._replace(done=done, terminated=done, success=done, elapsed=state.elapsed + .1,
                                      episode_metrics=state.episode_metrics.at[:, 1].set(42.))

            def reset_done(self, state):
                return self.initial()

        cm = SimpleNamespace(native=SimpleNamespace(opt=SimpleNamespace(timestep=.02)), model_sha256="xml", xml="<mujoco/>")

        def update(learner, _batch):
            params = dict(learner.params, log_std=learner.params["log_std"].at[1].add(.25))
            return learner._replace(params=params), dict(attempts=0, accepted_count=0, rejected_count=0, all_finite=True)

        cfg = dict(_preset("transfer"), nworld=3, rollout_horizon=1, updates=1, seed=1,
                   initial_std_groups=[[[30], .2], [[2, 1], .05]])
        expected_groups = [[[1, 2], .05], [[30], .2]]
        profiles = [dict(label="gaussian-7", mode="gaussian", seed=7), dict(label="random-7", mode="random", seed=7)]
        with (tempfile.TemporaryDirectory() as tmp, patch.object(jax, "default_backend", return_value="gpu"),
              patch("sys.stdout", new_callable=io.StringIO), patch.object(fast, "make_ppo_epoch_updater", return_value=update),
              patch.object(worker, "_stance_carrier", side_effect=lambda l, v, s, n, k: (cm, ToyTransfer(l, s, n, k)))):
            train, resume, seeded, frozen = (Path(tmp) / name for name in ("train", "resume", "seeded", "frozen"))
            for folder in (train, resume, seeded, frozen):
                folder.mkdir()
            trained = worker.run(cfg, train)
            self.assertEqual(trained["config"]["initial_std_groups"], expected_groups)
            self.assertEqual(trained["last_training"]["episode_metrics"], {"load": 42.})
            self.assertEqual(trained["last_training"]["task_summary"]["cases"]["5"]["successes"], 2)
            original, _, manifest = g.load_checkpoint(Path(trained["final_checkpoint"]), expected_contracts=trained["contracts"])
            pinned = dict(checkpoint=trained["final_checkpoint"], checkpoint_state_sha256=manifest["state_sha256"])
            with self.assertRaisesRegex(ValueError, "without a checkpoint"):
                worker.run(dict(cfg, **pinned), resume)
            continued = {k: v for k, v in cfg.items() if k not in ("initial_std", "initial_std_groups", "learning_rate")}
            resumed = worker.run(dict(continued, **pinned), resume)
            updated, saved_config, _ = g.load_checkpoint(Path(resumed["final_checkpoint"]), expected_contracts=resumed["contracts"])
            self.assertAlmostEqual(float(updated.params["log_std"][1] - original.params["log_std"][1]), .25)
            self.assertEqual(saved_config.to_manifest_config(), resumed["config"])

            stance = dict(cfg["whole_body"], eval_bank="development", goal_family="land_approach")
            eval_cfg = dict(operation="evaluate", nworld=3, profiles=profiles, whole_body=stance)
            initial_eval = worker.run(dict(cfg, **eval_cfg, initial_policy=True), seeded)
            frozen_eval = worker.run(dict(continued, **eval_cfg, **pinned), frozen)
            self.assertEqual(initial_eval["curriculum_report"], frozen_eval["curriculum_report"])
            for result in (initial_eval, frozen_eval):
                self.assertEqual(result["counts"]["optimizer_attempts"], 0)
                for profile in result["evaluations"]:
                    self.assertEqual([row["reset_case"] for row in profile["rows"]], [4, 9, 4])
                    self.assertEqual(profile["reset_cases"]["4"]["success"], 2)
                    self.assertEqual(profile["episode_metrics"], {"load": 42.})
                self.assertEqual(result["evaluations"][1]["latent_std"], result["evaluations"][2]["latent_std"])
            self.assertAlmostEqual(initial_eval["evaluations"][1]["latent_std"][1], .05)
            self.assertGreater(frozen_eval["evaluations"][1]["latent_std"][1], .05)
