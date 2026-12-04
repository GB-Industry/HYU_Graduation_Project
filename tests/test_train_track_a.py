"""CPU-only unit tests for scripts/train_track_a.py."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_track_a as cli


class TrainTrackACliTests(unittest.TestCase):
    def test_build_worker_config_presets_transitions_and_resume(self):
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "start",
                "--preset",
                "reach20_continuous",
                "--worlds",
                "48",
                "--horizon",
                "32",
                "--transitions",
                "6144",
                "--rollout-backend",
                "optimized",
            ]
        )
        cfg = cli.build_worker_config(args)
        self.assertEqual(cfg["nworld"], 48)
        self.assertEqual(cfg["rollout_horizon"], 32)
        self.assertEqual(cfg["max_transitions"], 6144)
        self.assertNotIn("updates", cfg)
        self.assertTrue(cfg["compact_pools"])
        self.assertEqual(cfg["rollout_backend"], "optimized")

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint-0000000001"
            ckpt.mkdir()
            (ckpt / "state.npz").write_bytes(b"synthetic-npz-payload")
            rargs = parser.parse_args(["start", "--preset", "reach20_hybrid", "--resume", str(ckpt), "--updates", "2"])
            rcfg = cli.build_worker_config(rargs)
            self.assertEqual(rcfg["checkpoint"], str(ckpt.resolve()))
            self.assertEqual(rcfg["updates"], 2)
            self.assertEqual(len(rcfg["checkpoint_state_sha256"]), 64)
            self.assertTrue(rcfg["hybrid_grip"])

    def test_unified_presets_are_opt_in_and_start_from_scratch(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["start"]).preset, "reach20_continuous")
        for suffix, variant in (("a", "track-a-v1"), ("b", "body-v1"), ("c", "directional-v1")):
            with self.subTest(variant=variant):
                cfg = cli.build_worker_config(parser.parse_args(["start", "--preset", f"unified_attach_{suffix}_v1"]))
                self.assertEqual(cfg["operation"], "train")
                self.assertEqual(cfg["task"], "attachment")
                self.assertEqual(cfg["unified_variant"], variant)
                self.assertEqual(cfg["unified_layout"], "compact_anchor")
                self.assertEqual(cfg["limb"], "LEFT_HAND")
                self.assertEqual(cfg["rollout_backend"], "optimized")
                self.assertEqual((cfg["nworld"], cfg["rollout_horizon"], cfg["updates"], cfg["checkpoint_every"]),
                                 (12, 16, 4, 2))
                self.assertTrue({"bank", "checkpoint", "checkpoint_state_sha256"}.isdisjoint(cfg))
                self.assertNotIn("progressive_reach", cfg)
                self.assertNotIn("whole_body", cfg)

    def test_stance_presets_and_training_partition(self):
        parser = cli.build_parser()
        for suffix, variant in (("b", "body-v1"), ("c", "directional-v1")):
            with self.subTest(variant=variant):
                start = ["start", "--preset", f"unified_stance_{suffix}_v1"]
                cfg = cli.build_worker_config(parser.parse_args(start))
                self.assertEqual(cfg["unified_variant"], variant)
                self.assertEqual(cfg["whole_body"], dict(task="shift", side="right", controller="residual"))
                self.assertTrue({"limb", "checkpoint", "progressive_reach"}.isdisjoint(cfg))
                self.assertTrue({"stance_bc_steps", "stance_bc_only"}.isdisjoint(cfg))
                custom = cli.build_worker_config(parser.parse_args(start + [
                    "--unified-layout", "wide", "--stance-task", "edge", "--stance-side", "left",
                    "--stance-controller", "locked", "--stance-schedule", "coherent",
                ]))
                self.assertEqual(custom["unified_layout"], "wide")
                self.assertEqual(custom["whole_body"], dict(task="edge", side="left", controller="locked", schedule="coherent"))
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    parser.parse_args(start + ["--unified-layout", "slab"])

        with self.assertRaisesRegex(ValueError, "require a unified_stance"):
            cli.build_worker_config(parser.parse_args(["start", "--stance-side", "left"]))

    def test_stance_c_unload_preset_keeps_bc_explicit(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_stance_c_unload_v1"]
        cfg = cli.build_worker_config(parser.parse_args(start))
        self.assertEqual(cfg["unified_variant"], "directional-v1")
        self.assertEqual(cfg["unified_layout"], "compact_anchor")
        self.assertEqual(cfg["whole_body"], dict(task="unload", side="right", controller="residual",
                                                schedule="coherent", exploration="coordinated"))
        self.assertEqual(cfg["learning_rate"], .00004)
        self.assertTrue({"checkpoint", "stance_bc_steps", "stance_bc_only", "stance_bc_features"}.isdisjoint(cfg))
        warmup = cli.build_worker_config(parser.parse_args(start + ["--stance-bc-steps", "16"]))
        self.assertEqual(warmup["stance_bc_steps"], 16)

    def test_c_landing_preset_and_training_partition(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_c_landing_v1"]
        cfg = cli.build_worker_config(parser.parse_args(start))
        self.assertEqual(cfg["operation"], "train")
        self.assertEqual(cfg["task"], "whole_body_stance_v1")
        self.assertEqual(cfg["unified_variant"], "directional-v1")
        self.assertEqual(cfg["unified_layout"], "asymmetric_high_step")
        self.assertEqual(cfg["whole_body"], dict(task="landing", side="right", controller="residual"))
        self.assertEqual((cfg["learning_rate"], cfg["initial_std"]), (.00004, .12))
        self.assertTrue({"checkpoint", "bank", "limb", "progressive_reach",
                         "stance_bc_steps", "stance_bc_only", "stance_bc_features"}.isdisjoint(cfg))

        for budget, key in ((["--updates", "3"], "updates"), (["--transitions", "4096"], "max_transitions")):
            with self.subTest(budget=budget):
                scaled = cli.build_worker_config(parser.parse_args(start + budget + [
                    "--worlds", "64", "--horizon", "32", "--checkpoint-every", "1",
                ]))
                self.assertEqual((scaled["nworld"], scaled["rollout_horizon"], scaled["checkpoint_every"]),
                                 (64, 32, 1))
                self.assertEqual(scaled[key], int(budget[-1]))
                self.assertNotIn("updates" if key == "max_transitions" else "max_transitions", scaled)
                self.assertTrue(scaled["compact_pools"])
                self.assertEqual(scaled["whole_body"], cfg["whole_body"])

        for preset in ("unified_attach_c_v1", "unified_stance_c_v1", "unified_reach_c_v1"):
            with self.subTest(preset=preset), patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(["start", "--preset", preset, "--unified-layout", "asymmetric_high_step"])
        for overrides, message in (
            (["--stance-task", "unload"], "outside this job's whole-body stance partition"),
            (["--unified-layout", "wide"], "requires layout"),
            (["--stance-side", "left"], "requires side='right'"),
            (["--stance-reset-bank", "perturbed"], "nominal reset bank"),
            (["--preset", "unified_stance_b_v1", "--stance-task", "landing"], "requires variant C"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(start + overrides))

    def test_c_landing_bc_resume_and_eval_profiles(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_c_landing_v1"]
        flags = ["--stance-bc-steps", "16", "--stance-bc-only", "--stance-bc-features", "full",
                 "--stance-ppo-lr", ".00003", "--worlds", "4", "--seed", "8"]
        bc = cli.build_worker_config(parser.parse_args(start + flags))
        self.assertEqual((bc["stance_bc_steps"], bc["stance_bc_only"], bc["stance_bc_features"]), (16, True, "full"))
        self.assertEqual(bc["learning_rate"], .00003)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            run = Path(tmp) / "train"
            ckpt = run / "checkpoint-0000000000"
            ckpt.mkdir(parents=True)
            state = b"synthetic-landing-checkpoint"
            (ckpt / "state.npz").write_bytes(state)
            (run / "run.json").write_text(json.dumps(dict(config=bc)))
            worker = dict(variant=bc["unified_variant"], layout=bc["unified_layout"], whole_body=bc["whole_body"],
                          seed=bc["seed"], nworld=bc["nworld"])
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))

            resumed = cli.build_worker_config(parser.parse_args(start + ["--resume", str(ckpt), "--updates", "2"]))
            for key in ("whole_body", "unified_layout", "unified_variant", "seed", "nworld"):
                self.assertEqual(resumed[key], bc[key])
            self.assertEqual(resumed["updates"], 2)
            self.assertEqual(resumed["checkpoint"], str(ckpt))
            self.assertEqual(resumed["checkpoint_state_sha256"], hashlib.sha256(state).hexdigest())
            self.assertTrue({"stance_bc_steps", "stance_bc_only", "stance_bc_features",
                             "learning_rate", "initial_std", "checkpoint_mode"}.isdisjoint(resumed))

            for source in (["--initial-policy", "--preset", "unified_c_landing_v1"], ["--checkpoint", str(ckpt)]):
                for mode in ("mean", "positive", "neutral"):
                    with self.subTest(source=source, mode=mode):
                        self.assertEqual(cli.main(["eval", "--run-root", tmp, *source, "--mode", mode]), 1)
                        evaluated = dispatch.call_args.args[1]
                        for key in ("task", "whole_body", "unified_layout", "unified_variant"):
                            self.assertEqual(evaluated[key], bc[key])
                        self.assertEqual(evaluated["profiles"], [dict(label=mode, mode=mode)])
                        self.assertNotIn("reset_bank", evaluated["whole_body"])  # Nominal by default.
                        if source[0] == "--initial-policy":
                            self.assertTrue(evaluated["initial_policy"])
                            self.assertEqual((evaluated["learning_rate"], evaluated["initial_std"]), (.00004, .12))
                        else:
                            self.assertEqual(evaluated["checkpoint_state_sha256"], resumed["checkpoint_state_sha256"])

    def test_c_foot_motion_preset_and_optional_goal(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_c_foot_motion_v1"]
        cfg = cli.build_worker_config(parser.parse_args(start))
        landing = cli.build_worker_config(parser.parse_args(["start", "--preset", "unified_c_landing_v1"]))
        self.assertEqual(cfg, dict(landing, whole_body=dict(task="foot_motion", side="right", controller="residual")))
        self.assertEqual((cfg["task"], cfg["unified_variant"], cfg["unified_layout"]),
                         ("whole_body_stance_v1", "directional-v1", "asymmetric_high_step"))
        for flag, key, bounds in (
            ("--stance-motion-duration", "motion_duration", ("1.2", "3")),
            ("--stance-motion-distance", "motion_distance", (".08", ".14")),
        ):
            for bound in bounds:
                with self.subTest(flag=flag, bound=bound):
                    custom = cli.build_worker_config(parser.parse_args(start + [flag, bound]))
                    self.assertEqual(custom["whole_body"], dict(cfg["whole_body"], **{key: float(bound)}))

    def test_c_foot_motion_experimental_shoes_and_profiles(self):
        parser = cli.build_parser()
        stock = ["start", "--preset", "unified_c_foot_motion_v1"]
        toe = ["start", "--preset", "unified_c_toe_foot_motion_v1"]
        baseline = cli.build_worker_config(parser.parse_args(stock))
        toe_config = cli.build_worker_config(parser.parse_args(toe))
        self.assertEqual(toe_config, dict(baseline, whole_body=dict(baseline["whole_body"], shoe="toe-v1")))
        self.assertEqual(cli.build_worker_config(parser.parse_args(stock + ["--stance-shoe", "toe-v1"])), toe_config)
        self.assertNotIn("shoe", baseline["whole_body"])
        self.assertNotIn("motion_profile", baseline["whole_body"])
        for profile in ("cubic", "quintic"):
            with self.subTest(profile=profile):
                custom = cli.build_worker_config(parser.parse_args(toe + [
                    "--stance-shoe", "stock", "--stance-motion-profile", profile,
                ]))
                self.assertEqual(custom["whole_body"], dict(baseline["whole_body"], shoe="stock", motion_profile=profile))

    def test_diverse_foot_opt_in_and_eval_partitions(self):
        parser = cli.build_parser()
        preset = "unified_c_diverse_foot_v1"
        start = ["start", "--preset", preset]
        cfg = cli.build_worker_config(parser.parse_args(start))
        self.assertEqual(cfg["unified_layout"], "asymmetric_high_step")
        self.assertEqual(cfg["whole_body"], dict(task="diverse_foot", side="right", controller="residual",
                                                shoe="toe-v1", distribution="fixed", eval_bank="train", difficulty=4))
        scaled = cli.build_worker_config(parser.parse_args(start + ["--stance-distribution", "progressive",
                                        "--stance-difficulty", "0", "--epochs", "3", "--minibatches", "1"]))
        self.assertEqual((scaled["whole_body"]["distribution"], scaled["whole_body"]["difficulty"],
                          scaled["epochs"], scaled["minibatches"]), ("progressive", 0, 3, 1))
        for bank in ("development", "final"):
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                cli.build_worker_config(parser.parse_args(start + ["--stance-eval-bank", bank]))
        with self.assertRaisesRegex(ValueError, "requires the calibrated toe-v1"):
            cli.build_worker_config(parser.parse_args(start + ["--stance-shoe", "stock"]))
        with self.assertRaisesRegex(ValueError, "require diverse_foot"):
            cli.build_worker_config(parser.parse_args(["start", "--preset", "unified_c_toe_foot_motion_v1",
                                                       "--stance-distribution", "nominal"]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch, patch("builtins.print"):
            ckpt = Path(tmp) / "checkpoint-0000000000"
            ckpt.mkdir()
            (ckpt / "state.npz").write_bytes(b"diverse-foot-policy")
            worker = dict(variant=cfg["unified_variant"], layout=cfg["unified_layout"], whole_body=cfg["whole_body"],
                          nworld=128, rollout_horizon=32, seed=37)
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
            cli.main(["eval", "--run-root", tmp, "--checkpoint", str(ckpt), "--stance-eval-bank", "final"])
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(cfg["whole_body"], eval_bank="final"))
            with self.assertRaisesRegex(ValueError, "requires the saved C diverse foot condition"):
                cli.build_worker_config(parser.parse_args(start + ["--resume", str(ckpt), "--stance-difficulty", "1"]))
            resume = start + ["--resume", str(ckpt)]
            inherited = cli.build_worker_config(parser.parse_args(resume))
            self.assertEqual((inherited["nworld"], inherited["rollout_horizon"], inherited["seed"]), (128, 32, 37))
            for flag in ("--worlds", "--horizon"):
                with self.assertRaisesRegex(ValueError, "saved world count and rollout horizon"):
                    cli.build_worker_config(parser.parse_args(resume + [flag, "64"]))
            with self.assertRaisesRegex(ValueError, "cannot cross"):
                cli.build_worker_config(parser.parse_args(["start", "--preset", "unified_c_toe_foot_motion_v1",
                                                           "--initialize-from", str(ckpt)]))

    def test_experimental_stance_options_reject_out_of_scope_jobs(self):
        parser = cli.build_parser()
        shoe = ["--stance-shoe", "toe-v1"]
        profile = ["--stance-motion-profile", "quintic"]
        for options, message in (
            (["--preset", "unified_stance_b_v1", "--stance-task", "foot_motion", *shoe], "requires variant C"),
            (["--preset", "unified_stance_c_v1", "--stance-task", "foot_motion", *shoe], "requires layout"),
            (["--preset", "unified_stance_b_v1", *shoe], "requires C high-step foot motion"),
            (["--preset", "unified_c_landing_v1", *shoe], "requires C high-step foot motion"),
            (["--preset", "unified_c_landing_v1", *profile], "motion_profile requires --stance-task foot_motion"),
            (["--preset", "unified_attach_c_v1", *shoe], "require a unified_stance"),
            (profile, "require a unified_stance"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(["start", *options]))
        for key, flag in (("shoe", "--stance-shoe"), ("motion_profile", "--stance-motion-profile")):
            with self.subTest(key=key):
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    parser.parse_args(["start", "--preset", "unified_c_foot_motion_v1", flag, "unknown"])
                with self.assertRaisesRegex(ValueError, rf"Invalid whole_body\.{key}"):
                    cli.normalize_whole_body(dict(task="foot_motion", **{key: "unknown"}))

    def test_active_reference_keeps_diverse_settings_without_sharing_its_task(self):
        parser = cli.build_parser()
        args = ["--stance-distribution", "progressive", "--stance-difficulty", "2"]
        active = ["start", "--preset", "unified_c_active_reference_v1"]
        diverse = ["start", "--preset", "unified_c_diverse_foot_v1"]
        cfg = cli.build_worker_config(parser.parse_args(active + args))
        historical = cli.build_worker_config(parser.parse_args(diverse + args))
        self.assertEqual(cfg, dict(historical, whole_body=dict(historical["whole_body"], task="active_reference")))
        with self.assertRaisesRegex(ValueError, "policy ABI"):
            cli.build_worker_config(parser.parse_args(diverse + ["--stance-task", "active_reference"]))
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            cli.build_worker_config(parser.parse_args(active + ["--stance-eval-bank", "final"]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch, patch("builtins.print"):
            cli.main(["eval", "--run-root", tmp, "--initial-policy", "--preset", active[2],
                      "--stance-eval-bank", "development", *args])
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(cfg["whole_body"], eval_bank="development"))

    def test_goal_control_fixed_mixed_adaptive_and_partition_validation(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_c_goal_control_v1"]
        fixed = cli.build_worker_config(parser.parse_args(start + ["--stance-goal-family", "heel"]))
        self.assertEqual(fixed["whole_body"], dict(task="goal_control", capability="baseline", goal_family="heel",
                                                 distribution="fixed", eval_bank="train", difficulty=0))
        mixed = cli.build_worker_config(parser.parse_args(start + ["--unified-layout", "easy_slab",
            "--stance-capability", "grip_90", "--stance-distribution", "mixed", "--stance-difficulty", "4",
            "--stance-retention", ".3"]))
        self.assertEqual(mixed["unified_layout"], "easy_slab")
        self.assertEqual(mixed["whole_body"], dict(fixed["whole_body"], capability="grip_90", goal_family="shift",
                                                   distribution="mixed", difficulty=4, retention=.3))
        adaptive = cli.build_worker_config(parser.parse_args(start + ["--stance-distribution", "adaptive",
                                                                       "--stance-difficulty", "3"]))
        self.assertEqual(adaptive["whole_body"], dict(fixed["whole_body"], goal_family="shift", distribution="adaptive",
                                                       difficulty=3, retention=.4))
        for args, message in (
                (["--unified-layout", "wide"], "fixture partition"),
                (["--stance-eval-bank", "final"], "evaluation-only"),
                (["--stance-retention", ".3"], "requires the mixed"),
                (["--stance-distribution", "mixed", "--stance-retention", "1.1"], "fraction"),
                (["--stance-distribution", "adaptive", "--stance-retention", "1"], "retention must be less than 1"),
                (["--stance-controller", "locked"], "only goal-control")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(start + args))
        with self.assertRaisesRegex(ValueError, "require goal_control"):
            cli.build_worker_config(parser.parse_args(["start", "--preset", "unified_stance_c_v1",
                                                        "--stance-capability", "grip_90"]))

    def test_goal_checkpoint_eval_overrides_but_exact_resume_keeps_condition(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_c_goal_control_v1"]
        cfg = cli.build_worker_config(parser.parse_args(start + ["--stance-distribution", "adaptive",
            "--stance-difficulty", "3", "--stance-retention", ".2"]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch, patch("builtins.print"):
            ckpt = Path(tmp) / "checkpoint-0000000001"
            ckpt.mkdir()
            (ckpt / "state.npz").write_bytes(b"goal-control-policy")
            worker = dict(variant=cfg["unified_variant"], layout="easy_slab", whole_body=cfg["whole_body"],
                          nworld=64, rollout_horizon=32, seed=17)
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
            resume = start + ["--resume", str(ckpt)]
            inherited = cli.build_worker_config(parser.parse_args(resume))
            self.assertEqual((inherited["nworld"], inherited["rollout_horizon"], inherited["seed"]), (64, 32, 17))
            self.assertEqual(inherited["whole_body"], cfg["whole_body"])
            with self.assertRaisesRegex(ValueError, "saved C goal control condition"):
                cli.build_worker_config(parser.parse_args(resume + ["--stance-capability", "grip_90"]))
            with self.assertRaisesRegex(ValueError, "policy ABI"):
                cli.build_worker_config(parser.parse_args(["start", "--preset", "unified_c_active_reference_v1",
                                                            "--initialize-from", str(ckpt)]))
            evaluate = ["eval", "--run-root", tmp, "--checkpoint", str(ckpt), "--unified-layout", "easy_slab_offset"]
            for overrides in ([], ["--stance-distribution", "sequential"]):
                with self.assertRaisesRegex(ValueError, "explicit --stance-distribution fixed or mixed"):
                    cli.main(evaluate + ["--stance-eval-bank", "final", *overrides])
            dispatch.assert_not_called()
            with self.assertRaisesRegex(ValueError, "final evaluation bank"):
                cli.main(evaluate + ["--stance-eval-bank", "development", "--stance-distribution", "mixed"])
            cli.main(evaluate + ["--stance-eval-bank", "final", "--stance-distribution", "mixed"])
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(cfg["whole_body"], distribution="mixed",
                                                                                 eval_bank="final"))
            cli.main(evaluate + ["--stance-eval-bank", "final", "--stance-capability", "grip_90",
                                 "--stance-distribution", "fixed", "--stance-goal-family", "contact_transition"])
            dispatched = dispatch.call_args.args[1]
            self.assertEqual(dispatched["unified_layout"], "easy_slab_offset")
            self.assertEqual(dispatched["whole_body"], dict(task="goal_control", capability="grip_90",
                goal_family="contact_transition", distribution="fixed", eval_bank="final", difficulty=3))

    def test_goal_detached_hand_requires_dedicated_fixed_baseline_fixture(self):
        parser = cli.build_parser()
        preset = ["--preset", "unified_c_goal_control_v1"]
        layout = ["--unified-layout", "slab_hand"]
        family = ["--stance-goal-family", "detached_hand"]
        start = ["start", *preset]
        cfg = cli.build_worker_config(parser.parse_args(start + layout + family))
        self.assertEqual(cfg["unified_layout"], "slab_hand")
        self.assertEqual(cfg["whole_body"], dict(task="goal_control", capability="baseline", goal_family="detached_hand",
                                                 distribution="fixed", eval_bank="train", difficulty=0))
        for args, message in ((layout, "must be used together"), (family, "must be used together"),
                              (layout + family + ["--stance-distribution", "adaptive"], "requires fixed"),
                              (layout + family + ["--stance-distribution", "mixed"], "requires fixed"),
                              (layout + family + ["--stance-capability", "grip_90"], "baseline capability"),
                              (layout + family + ["--stance-side", "left"], "only goal-control")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(start + args))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch, patch("builtins.print"):
            evaluate = ["eval", "--run-root", tmp, "--initial-policy", *preset, *layout, *family]
            for bank in ("train", "development", "final"):
                cli.main(evaluate + ["--stance-eval-bank", bank])
                dispatched = dispatch.call_args.args[1]
                self.assertEqual(dispatched["unified_layout"], "slab_hand")
                self.assertEqual(dispatched["whole_body"], dict(cfg["whole_body"], eval_bank=bank))

    def test_c_foot_motion_rejects_incompatible_options(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_c_foot_motion_v1"]
        for overrides, message in (
            (["--unified-layout", "wide"], "requires layout"),
            (["--stance-side", "left"], "requires side='right'"),
            (["--stance-controller", "locked"], "standard independent residual"),
            (["--stance-schedule", "coherent"], "standard independent residual"),
            (["--stance-exploration", "coordinated"], "standard independent residual"),
            (["--stance-reset-bank", "perturbed"], "nominal reset bank"),
            (["--limb", "RIGHT_HAND"], "--limb is not supported"),
            (["--bank", "anchor"], "--bank is not supported"),
            (["--preset", "unified_stance_b_v1", "--stance-task", "foot_motion"], "requires variant C"),
            (["--stance-motion-duration", "1.19"], "motion_duration"),
            (["--stance-motion-duration", "3.01"], "motion_duration"),
            (["--stance-motion-distance", ".079"], "motion_distance"),
            (["--stance-motion-distance", ".141"], "motion_distance"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(start + overrides))
        for key, valid in (("duration", "1.8"), ("distance", ".12")):
            flag = f"--stance-motion-{key}"
            for preset in ("reach20_continuous", "unified_attach_c_v1", "unified_stance_c_v1", "unified_c_landing_v1"):
                with self.subTest(flag=flag, preset=preset), self.assertRaisesRegex(ValueError, "require"):
                    cli.build_worker_config(parser.parse_args(["start", "--preset", preset, flag, valid]))
            for invalid in ("nan", "inf"):
                with self.subTest(flag=flag, invalid=invalid), patch("sys.stderr"), self.assertRaises(SystemExit):
                    parser.parse_args(start + [flag, invalid])
        for invalid in (True, "1.8", None, float("nan")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "motion_duration"):
                cli.normalize_whole_body(dict(task="foot_motion", motion_duration=invalid))

    def test_c_foot_motion_checkpoint_inheritance_and_eval_overrides(self):
        parser = cli.build_parser()
        preset = "unified_c_foot_motion_v1"
        start = ["start", "--preset", preset]
        default = cli.build_worker_config(parser.parse_args(start))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            run = Path(tmp) / "train"
            ckpt = run / "checkpoint-0000000001"
            ckpt.mkdir(parents=True)
            state = b"synthetic-foot-motion-checkpoint"
            (ckpt / "state.npz").write_bytes(state)
            # The checkpoint contract wins over stale launch settings.
            (run / "run.json").write_text(json.dumps(dict(config=dict(
                default, whole_body=dict(default["whole_body"], motion_duration=3., motion_distance=.14),
            ))))
            condition = dict(default["whole_body"], motion_duration=1.8, motion_distance=.12)
            worker = dict(variant="directional-v1", layout="asymmetric_high_step", whole_body=condition, seed=8, nworld=4)
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
            resume = start + ["--resume", str(ckpt)]
            resumed = cli.build_worker_config(parser.parse_args(resume))
            self.assertEqual(resumed["whole_body"], condition)
            self.assertEqual((resumed["seed"], resumed["nworld"]), (8, 4))
            self.assertEqual(resumed["checkpoint"], str(ckpt))
            self.assertEqual(resumed["checkpoint_state_sha256"], hashlib.sha256(state).hexdigest())
            self.assertTrue({"initial_std", "learning_rate", "checkpoint_mode"}.isdisjoint(resumed))
            self.assertEqual(cli.build_worker_config(parser.parse_args(resume + ["--stance-motion-duration", "1.8"])), resumed)
            for flag, value in (("--stance-motion-duration", "2"), ("--stance-motion-distance", ".13")):
                with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Exact resume"):
                    cli.build_worker_config(parser.parse_args(resume + [flag, value]))

            evaluate = ["eval", "--run-root", tmp, "--mode", "positive"]
            frozen = evaluate + ["--checkpoint", str(ckpt)]
            self.assertEqual(cli.main(frozen), 1)
            evaluated = dispatch.call_args.args[1]
            self.assertEqual(evaluated["whole_body"], condition)
            self.assertEqual(evaluated["checkpoint_state_sha256"], resumed["checkpoint_state_sha256"])
            self.assertEqual(cli.main(frozen + ["--stance-motion-duration", "2.5"]), 1)
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(condition, motion_duration=2.5))

            initial = evaluate + ["--initial-policy", "--preset", preset, "--stance-motion-distance", ".09"]
            self.assertEqual(cli.main(initial), 1)
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(default["whole_body"], motion_distance=.09))
            dispatch.reset_mock()
            with self.assertRaisesRegex(ValueError, "requires layout"):
                cli.main(initial + ["--unified-layout", "slab"])
            dispatch.assert_not_called()

    def test_c_foot_motion_checkpoint_inherits_experimental_semantics(self):
        parser = cli.build_parser()
        stock = "unified_c_foot_motion_v1"
        toe = "unified_c_toe_foot_motion_v1"
        baseline = cli.PRESETS[stock].worker
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            run = Path(tmp) / "train"
            ckpt = run / "checkpoint-0000000001"
            ckpt.mkdir(parents=True)
            (ckpt / "state.npz").write_bytes(b"synthetic-foot-motion-checkpoint")
            eval_args = ["eval", "--run-root", tmp, "--mode", "mean"]
            frozen = eval_args + ["--checkpoint", str(ckpt)]
            for recorded, matching, changed, resume_preset in (
                ({}, ("stock", "cubic"), ("toe-v1", "quintic"), toe),
                (dict(shoe="stock", motion_profile="cubic"), ("stock", "cubic"), ("toe-v1", "quintic"), toe),
                (dict(shoe="toe-v1", motion_profile="quintic"), ("toe-v1", "quintic"), ("stock", "cubic"), stock),
            ):
                with self.subTest(recorded=recorded):
                    condition = dict(baseline["whole_body"], **recorded)
                    worker = dict(variant="directional-v1", layout="asymmetric_high_step", whole_body=condition)
                    (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
                    # A reused run root and the selected resume preset may disagree with the checkpoint.
                    stale = dict(condition, shoe=changed[0], motion_profile=changed[1])
                    (run / "run.json").write_text(json.dumps(dict(config=dict(baseline, whole_body=stale))))
                    resume = ["start", "--preset", resume_preset, "--resume", str(ckpt)]
                    same_flags = ["--stance-shoe", matching[0], "--stance-motion-profile", matching[1]]
                    for flags in ([], same_flags):
                        self.assertEqual(cli.build_worker_config(parser.parse_args(resume + flags))["whole_body"], condition)
                        self.assertEqual(cli.main(frozen + flags), 1)
                        self.assertEqual(dispatch.call_args.args[1]["whole_body"], condition)
                    dispatch.reset_mock()
                    for key, value in zip(("shoe", "motion_profile"), changed):
                        flags = [f"--stance-{key.replace('_', '-')}", value]
                        with self.assertRaisesRegex(ValueError, rf"Exact resume.*whole_body\.{key}"):
                            cli.build_worker_config(parser.parse_args(resume + flags))
                        with self.assertRaisesRegex(ValueError, rf"Frozen evaluation.*whole_body\.{key}"):
                            cli.main(frozen + flags)
                    dispatch.assert_not_called()

            self.assertEqual(cli.main(eval_args + ["--initial-policy", "--preset", toe,
                                                   "--stance-motion-profile", "quintic"]), 1)
            self.assertEqual(dispatch.call_args.args[1]["whole_body"],
                             dict(baseline["whole_body"], shoe="toe-v1", motion_profile="quintic"))

    def test_stance_reset_bank_training_partition(self):
        parser = cli.build_parser()
        c_start = ["start", "--preset", "unified_stance_c_v1", "--stance-reset-bank"]
        b_start = ["start", "--preset", "unified_stance_b_v1", "--stance-reset-bank"]
        for command, bank in ((b_start, "nominal"), (c_start, "nominal"), (c_start, "perturbed")):
            with self.subTest(command=command, bank=bank):
                cfg = cli.build_worker_config(parser.parse_args(command + [bank]))
                self.assertEqual(cfg["whole_body"]["reset_bank"], bank)
        for command, message in (
            (b_start + ["perturbed"], "requires variant C"),
            (c_start + ["heldout"], "evaluation-only"),
            (["start", "--preset", "unified_attach_c_v1", "--stance-reset-bank", "nominal"], "require a unified_stance"),
        ):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(command))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parser.parse_args(c_start + ["unknown"])

    def test_stance_reset_bank_checkpoint_inheritance_and_eval_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            ckpt = Path(tmp)
            (ckpt / "state.npz").write_bytes(b"stance")
            manifest = ckpt / "manifest.json"
            condition = dict(task="unload", side="right", controller="residual", reset_bank="perturbed")
            worker = dict(variant="directional-v1", layout="compact_anchor", whole_body=condition)
            manifest.write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
            parser = cli.build_parser()
            resume = ["start", "--preset", "unified_stance_c_v1", "--resume", tmp]
            self.assertEqual(cli.build_worker_config(parser.parse_args(resume))["whole_body"], condition)

            evaluate = ["eval", "--run-root", tmp, "--checkpoint", tmp]
            self.assertEqual(cli.main(evaluate), 1)
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], condition)
            self.assertEqual(cli.main(evaluate + ["--stance-reset-bank", "heldout"]), 1)
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(condition, reset_bank="heldout"))

            condition["reset_bank"] = "heldout"
            manifest.write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                cli.build_worker_config(parser.parse_args(resume))

            dispatch.reset_mock()
            initial = ["eval", "--run-root", tmp, "--initial-policy", "--preset", "unified_stance_b_v1"]
            for bank in ("perturbed", "heldout"):
                with self.subTest(bank=bank), self.assertRaisesRegex(ValueError, "requires variant C"):
                    cli.main(initial + ["--stance-reset-bank", bank])
            dispatch.assert_not_called()

    def test_stance_bc_config_and_checkpoint_continuation(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_stance_b_v1", "--stance-task", "unload",
                 "--stance-schedule", "persistent", "--stance-exploration", "coordinated", "--worlds", "4"]
        bc = ["--stance-bc-steps", "16"]
        condition = dict(task="unload", side="right", controller="residual", schedule="persistent",
                         exploration="coordinated")
        warmup = cli.build_worker_config(parser.parse_args(start + bc))
        self.assertEqual(warmup["whole_body"], condition)
        self.assertEqual(warmup["stance_bc_steps"], 16)
        self.assertNotIn("stance_bc_only", warmup)
        reduced_step = cli.build_worker_config(parser.parse_args(start + bc + ["--stance-ppo-lr", "0.00004"]))
        self.assertEqual(reduced_step["learning_rate"], .00004)
        independent = cli.build_worker_config(parser.parse_args(start + ["--stance-exploration", "independent"]))
        self.assertEqual(independent["whole_body"], dict(condition, exploration="independent"))

        bc_only = cli.build_worker_config(parser.parse_args(start + bc + ["--stance-bc-only"]))
        self.assertIs(bc_only["stance_bc_only"], True)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = run / "checkpoint-0000000000"
            ckpt.mkdir()
            (ckpt / "state.npz").write_bytes(b"synthetic-stance-bc-checkpoint")
            (run / "run.json").write_text(json.dumps(dict(config=bc_only)))
            worker = dict(variant="body-v1", layout="compact_anchor", whole_body=condition, seed=0, nworld=4)
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))

            for command in (start, start[:3]):
                resumed = cli.build_worker_config(parser.parse_args(command + ["--resume", str(ckpt)]))
                self.assertEqual(resumed["whole_body"], condition)
                self.assertEqual(resumed["nworld"], 4)
                self.assertEqual(resumed["checkpoint"], str(ckpt))
                self.assertTrue({"stance_bc_steps", "stance_bc_only", "checkpoint_mode"}.isdisjoint(resumed))

    def test_stance_bc_rejects_incompatible_options(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_stance_b_v1"]
        for command, message in (
            (start + ["--stance-task", "excursion", "--stance-exploration", "coordinated"], "requires independent"),
            (["start", "--stance-bc-steps", "8"], "unified_stance training preset"),
            (["start", "--preset", "unified_attach_b_v1", "--stance-bc-steps", "8"], "unified_stance training preset"),
            (start + ["--resume", "unused", "--stance-bc-steps", "8"], "incompatible with --resume"),
            (start + ["--stance-bc-only"], "requires --stance-bc-steps"),
            (start + ["--stance-bc-steps", "0", "--stance-bc-only"], "positive integer"),
            (start + ["--stance-bc-steps", "-1"], "positive integer"),
        ):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(command))
        for flags in (["--stance-bc-steps", "8"], ["--stance-bc-only"]):
            with self.subTest(flags=flags), patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(["eval", *flags])

    def test_stance_checkpoint_metadata_and_witness_on_dev_layouts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            ckpt = Path(tmp)
            (ckpt / "state.npz").write_bytes(b"stance")
            condition = dict(task="unload", side="left", controller="residual")
            worker = dict(variant="body-v1", layout="wide", whole_body=condition, seed=9, nworld=4)
            (ckpt / "manifest.json").write_text(json.dumps(dict(contracts=dict(unified_worker=worker))))
            parser = cli.build_parser()
            cfg = cli.build_worker_config(parser.parse_args([
                "start", "--preset", "unified_stance_b_v1", "--resume", tmp,
            ]))
            self.assertEqual((cfg["unified_layout"], cfg["whole_body"], cfg["seed"], cfg["nworld"]),
                             ("wide", condition, 9, 4))

            for mode, layout in (("positive", "slab"), ("neutral", "overhang")):
                command = ["eval", "--run-root", tmp, "--checkpoint", tmp, "--mode", mode,
                           "--unified-layout", layout]
                self.assertEqual(cli.main(command), 1)
                evaluated = dispatch.call_args.args[1]
                self.assertEqual(evaluated["whole_body"], condition)
                self.assertEqual(evaluated["unified_layout"], layout)
                self.assertEqual(evaluated["profiles"], [dict(label=mode, mode=mode)])
            with self.assertRaisesRegex(ValueError, "attachment partition"):
                cli.main(["eval", "--run-root", tmp, "--initial-policy", "--preset", "unified_attach_b_v1",
                          "--unified-layout", "slab"])
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(command[:-1] + ["cross_body"])

            self.assertEqual(cli.main(command + ["--stance-task", "excursion", "--stance-schedule", "persistent",
                                                 "--stance-exploration", "independent"]), 1)
            self.assertEqual(dispatch.call_args.args[1]["whole_body"], dict(
                condition, task="excursion", schedule="persistent", exploration="independent"))

    def test_progressive_reach_presets_and_geometry_flags(self):
        parser = cli.build_parser()
        self.assertNotIn("progressive_reach", cli.build_worker_config(parser.parse_args(["start"])))
        for suffix, variant in (("a", "track-a-v1"), ("b", "body-v1"), ("c", "directional-v1")):
            with self.subTest(variant=variant):
                cmd = ["start", "--preset", f"unified_reach_{suffix}_v1"]
                cfg = cli.build_worker_config(parser.parse_args(cmd))
                self.assertEqual(cfg["unified_variant"], variant)
                self.assertEqual(cfg["progressive_reach"], {
                    "stage": 1, "direction": "normal", "orientation_deg": 0.0, "mode": "fixed",
                })
                self.assertTrue({"bank", "checkpoint", "checkpoint_state_sha256", "checkpoint_mode"}.isdisjoint(cfg))
                custom = cli.build_worker_config(parser.parse_args(cmd + [
                    "--stage", "3", "--start-distance-mm", "12.5", "12.5", "--approach-direction", "left",
                    "--orientation-deg", "-5.5", "--curriculum-mode", "progressive", "--replay-fraction", ".25",
                    "--promotion-report", "external-report.json",
                ]))
                self.assertEqual(custom["progressive_reach"], {
                    "stage": 3, "distance_m": [0.0125, 0.0125], "direction": "left", "orientation_deg": -5.5,
                    "mode": "progressive", "replay_fraction": 0.25,
                    "promotion_report": str(Path("external-report.json").resolve()),
                })
        with self.assertRaisesRegex(ValueError, "unified_reach preset or checkpoint"):
            cli.build_worker_config(parser.parse_args(["start", "--preset", "unified_attach_a_v1", "--stage", "1"]))
        for option in (["--stage", "0"], ["--start-distance-mm", "12"], ["--orientation-deg", "nan"]):
            with self.subTest(option=option), patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(["start", "--preset", "unified_reach_a_v1", *option])

    def test_progressive_resume_inherits_checkpoint_geometry_and_initialize_uses_target(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_reach_c_v1"]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "source"
            ckpt = run / "checkpoint-0000000004"
            ckpt.mkdir(parents=True)
            state = b"synthetic-progressive-checkpoint"
            (ckpt / "state.npz").write_bytes(state)
            reach = {"stage": 2, "distance_m": [0.02, 0.025], "direction": "right", "orientation_deg": 3.0,
                     "mode": "fixed"}
            source = {"unified_layout": "wide", "limb": "RIGHT_HAND", "seed": 17, "progressive_reach": reach}
            run_json = run / "run.json"
            run_json.write_text(json.dumps({"config": source}))

            resume = start + ["--resume", str(ckpt)]
            resumed = cli.build_worker_config(parser.parse_args(resume))
            for key, value in source.items():
                self.assertEqual(resumed[key], value)
            self.assertEqual(resumed["checkpoint"], str(ckpt))
            self.assertEqual(resumed["checkpoint_state_sha256"], hashlib.sha256(state).hexdigest())
            self.assertNotIn("checkpoint_mode", resumed)
            override = cli.build_worker_config(parser.parse_args(resume + ["--orientation-deg", "0", "--seed", "0"]))
            self.assertEqual(override["progressive_reach"], dict(reach, orientation_deg=0.0))
            self.assertEqual(override["seed"], 0)

            init = start + ["--initialize-from", str(ckpt), "--stage", "3", "--unified-layout", "compact_anchor"]
            initialized = cli.build_worker_config(parser.parse_args(init))
            self.assertEqual(initialized["checkpoint_mode"], "initialize")
            self.assertEqual(initialized["checkpoint_state_sha256"], resumed["checkpoint_state_sha256"])
            self.assertEqual(initialized["progressive_reach"], {
                "stage": 3, "direction": "normal", "orientation_deg": 0.0, "mode": "fixed",
            })
            self.assertEqual(initialized["limb"], "LEFT_HAND")
            self.assertEqual(initialized["unified_layout"], "compact_anchor")

            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parser.parse_args(init + ["--resume", str(ckpt)])
            with self.assertRaisesRegex(ValueError, "outside the source run"):
                cli.main(init + ["--run-root", str(run)])
            self.assertEqual((ckpt / "state.npz").read_bytes(), state)
            self.assertEqual(json.loads(run_json.read_text()), {"config": source})

            # Historical source metadata signifies stage 0 even under a reach preset.
            source.pop("progressive_reach")
            run_json.write_text(json.dumps({"config": source}))
            self.assertNotIn("progressive_reach", cli.build_worker_config(parser.parse_args(resume)))

    def test_unified_resume_and_training_layout_guard(self):
        parser = cli.build_parser()
        start = ["start", "--preset", "unified_attach_b_v1"]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            state = b"synthetic-unified-checkpoint"
            (ckpt / "state.npz").write_bytes(state)
            cfg = cli.build_worker_config(parser.parse_args(start + [
                "--resume", str(ckpt), "--unified-layout", "wide", "--limb", "RIGHT_HAND",
            ]))
            self.assertEqual(cfg["checkpoint"], str(ckpt.resolve()))
            self.assertEqual(cfg["checkpoint_state_sha256"], hashlib.sha256(state).hexdigest())
            self.assertEqual(cfg["unified_layout"], "wide")
            self.assertEqual(cfg["limb"], "RIGHT_HAND")
            self.assertNotIn("bank", cfg)
        for option, message in ((["--bank", "anchor"], "--bank"),
                                (["--rollout-backend", "reference"], "optimized rollout backend")):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, message):
                cli.build_worker_config(parser.parse_args(start + option))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parser.parse_args(start + ["--unified-layout", "asymmetric_high_step"])

    def test_unified_eval_inherits_session_and_pins_checkpoint(self):
        parser = cli.build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "train-run"
            ckpt = run / "checkpoint-0000000004"
            ckpt.mkdir(parents=True)
            state = b"synthetic-unified-checkpoint"
            (ckpt / "state.npz").write_bytes(state)
            worker = cli.build_worker_config(parser.parse_args([
                "start", "--preset", "unified_attach_c_v1", "--unified-layout", "wide", "--limb", "RIGHT_HAND",
            ]))
            (root / "session_meta.json").write_text(json.dumps({"worker": worker}))
            (run / "run.json").write_text("{}")
            (run / "latest.json").write_text(json.dumps({"checkpoint": str(ckpt)}))
            eval_run = root / "evals" / "eval-run"
            eval_run.mkdir(parents=True)
            (eval_run / "result.json").write_text("{}")
            trace = eval_run / "unified-trace.npz"
            trace.touch()
            command = ["eval", "--run-root", str(root), "--mode", "mean", "--save-traces"]
            receipt = {"status": "succeeded", "run_dir": str(eval_run)}
            with patch.object(cli, "_execute_runner_job", return_value=receipt) as dispatch, patch("builtins.print") as show:
                self.assertEqual(cli.main(command), 0)
                self.assertEqual(json.loads(show.call_args.args[0])["traces"], [str(trace)])
                eval_root, cfg, _runtime = dispatch.call_args.args
                self.assertEqual(eval_root, root / "evals")
                self.assertEqual(cfg["operation"], "evaluate")
                self.assertEqual(cfg["checkpoint"], str(ckpt.resolve()))
                self.assertEqual(cfg["checkpoint_state_sha256"], hashlib.sha256(state).hexdigest())
                for key in ("task", "unified_variant", "unified_layout", "limb", "nworld", "rollout_backend"):
                    self.assertEqual(cfg[key], worker[key])
                self.assertTrue({"bank", "reach", "updates"}.isdisjoint(cfg))
                self.assertTrue(cfg["save_all_traces"])
                self.assertEqual(cfg["profiles"], [{"label": "mean", "mode": "mean"}])

                self.assertEqual(cli.main(command + [
                    "--checkpoint", str(ckpt), "--unified-layout", "asymmetric_high_step",
                ]), 0)
                heldout = dispatch.call_args.args[1]
                self.assertEqual(heldout["unified_layout"], "asymmetric_high_step")
                self.assertEqual(heldout["limb"], "RIGHT_HAND")
                dispatch.reset_mock()
                for option in (["--bank", "anchor"], ["--rollout-backend", "reference"], ["--release"]):
                    with self.subTest(option=option), self.assertRaises(ValueError):
                        cli.main(command + option)
                dispatch.assert_not_called()

    def test_legacy_eval_defaults_keep_anchor_bank_and_six_worlds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state.npz").write_bytes(b"synthetic-checkpoint")
            with patch.object(cli, "_execute_runner_job", return_value={"status": "busy"}) as dispatch:
                self.assertEqual(cli.main(["eval", "--run-root", str(root), "--checkpoint", str(root)]), 1)
                cfg = dispatch.call_args.args[1]
                self.assertEqual(cfg["bank"], str((ROOT / cli.BANKS["anchor"]).resolve()))
                self.assertEqual(cfg["nworld"], 6)
                self.assertTrue(cfg["reach"])
                self.assertNotIn("unified_variant", cfg)

    def test_frozen_eval_initial_policy_from_preset_with_random_profiles(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            command = ["eval", "--run-root", tmp, "--initial-policy", "--preset", "unified_reach_b_v1",
                       "--seed", "14", "--mode", "gaussian", "--seeds", "12", "--random-seed", "12",
                       "--random-seed", "13"]
            self.assertEqual(cli.main(command), 1)
            eval_root, cfg, _runtime = dispatch.call_args.args
            self.assertEqual(eval_root, Path(tmp) / "evals")
            self.assertEqual(cfg["operation"], "evaluate")
            self.assertTrue(cfg["initial_policy"])
            self.assertEqual(cfg["seed"], 14)
            self.assertEqual(cfg["unified_variant"], "body-v1")
            self.assertEqual(cfg["progressive_reach"]["stage"], 1)
            self.assertTrue({"checkpoint", "checkpoint_state_sha256", "checkpoint_mode"}.isdisjoint(cfg))
            self.assertEqual(cfg["profiles"], [
                {"label": "gaussian-12", "mode": "gaussian", "seed": 12},
                {"label": "random-12", "mode": "random", "seed": 12},
                {"label": "random-13", "mode": "random", "seed": 13},
            ])
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                cli.main(command + ["--checkpoint", tmp])

    def test_frozen_eval_inherits_reach_settings_from_recorded_run_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "_execute_runner_job", return_value={"status": "busy"}
        ) as dispatch, patch("builtins.print"):
            root = Path(tmp)
            run = root / "source"
            ckpt = run / "checkpoint-0000000002"
            ckpt.mkdir(parents=True)
            (ckpt / "state.npz").write_bytes(b"synthetic-checkpoint")
            command = ["eval", "--run-root", tmp, "--mode", "mean", "--random-seed", "12"]
            trained = cli.build_worker_config(cli.build_parser().parse_args([
                "start", "--preset", "unified_reach_c_v1", "--stage", "2", "--seed", "78",
                "--start-distance-mm", "21", "24", "--approach-direction", "up",
            ]))
            (run / "run.json").write_text(json.dumps({"config": trained}))
            (root / "session_meta.json").write_text(json.dumps({"worker": cli.PRESETS["unified_attach_a_v1"].worker}))

            self.assertEqual(cli.main(command + ["--initial-policy"]), 1)
            initial = dispatch.call_args.args[1]
            self.assertEqual(initial["seed"], 78)
            self.assertEqual(initial["unified_variant"], "directional-v1")
            self.assertEqual(initial["progressive_reach"], trained["progressive_reach"])

            # If a checkpoint records effective curriculum settings, use them ahead of the launch config.
            effective = dict(trained["progressive_reach"], stage=3)
            (ckpt / "manifest.json").write_text(json.dumps({"curriculum": {"progressive_reach": effective}}))
            self.assertEqual(cli.main(command + ["--checkpoint", str(ckpt), "--orientation-deg", "5"]), 1)
            frozen = dispatch.call_args.args[1]
            self.assertEqual(frozen["checkpoint"], str(ckpt))
            self.assertEqual(frozen["progressive_reach"], dict(effective, orientation_deg=5.0))
            self.assertNotIn("initial_policy", frozen)
            self.assertEqual(frozen["profiles"], [{"label": "mean", "mode": "mean"},
                                                  {"label": "random-12", "mode": "random", "seed": 12}])

    def test_unified_render_dispatches_to_optional_renderer(self):
        renderer = ModuleType("scripts.render_unified_learning")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / "evals" / "eval-run"
            run.mkdir(parents=True)
            (run / "unified-trace.npz").touch()
            output = root / "video"
            sheet = output / "contact-sheet.png"
            renderer.render_run = Mock(return_value=sheet)
            with patch.dict(sys.modules, {renderer.__name__: renderer}), patch("builtins.print") as show:
                self.assertEqual(cli.main([
                    "render", "--unified", "--run-root", str(root), "--output", str(output),
                ]), 0)
                self.assertEqual(json.loads(show.call_args.args[0])["contact_sheet"], str(sheet))
            renderer.render_run.assert_called_once_with(run, output)

    def test_help_and_presets_remain_engine_free(self):
        code = (
            "import sys; from scripts import train_track_a as cli; "
            "assert cli.main(['presets']) == 0; "
            "blocked = {'jax','jaxlib','mujoco','warp','optax','torch','boulder_v1'}; "
            "assert not (set(sys.modules) & blocked)"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            env=os.environ | dict(PYTHONDONTWRITEBYTECODE="1"),
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        presets = json.loads(res.stdout)
        self.assertGreaterEqual(len(presets), 5)

    def test_status_reads_latest_run_separated_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run123"
            run_dir.mkdir()
            (run_dir / "run.json").write_text("{}")
            (run_dir / "tb").mkdir()
            (run_dir / "latest.json").write_text(json.dumps({"checkpoint": str(run_dir / "ckpt"), "state_sha256": "a" * 64}))
            (run_dir / "events.jsonl").write_text(
                json.dumps(
                    {
                        "event": "ppo_update",
                        "cycle": 0,
                        "mean_reward": 1.25,
                        "optimizer_metrics": {"policy_loss": -0.01, "value_loss": 0.2, "proposal_kl": 0.002},
                        "task_summary": {"transfer_success_rate": 0.25, "physical_valid_fraction": 1.0},
                        "throughput_summary": {"ppo_transitions_per_s": 50.0},
                    }
                )
                + "\n"
            )
            (run_dir / "result.json").write_text(
                json.dumps({"status": "completed", "elapsed_s": 12.0, "counts": {"training_interactions": 600}})
            )
            with patch.object(cli, "_gpu_status", return_value={"memory_used_mib": 100.0}), patch.object(
                cli, "_find_worker_pids", return_value=[]
            ):
                rc = cli.main(["status", "--run-root", str(root)])
                self.assertEqual(rc, 0)

    def test_packaged_run_root_guard_blocks_in_tree_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "track_a_package_manifest.json").write_text("{}")
            with patch.object(cli, "ROOT", fake_root), patch("scripts.pack_track_a.verify_package") as ver:
                with self.assertRaisesRegex(ValueError, "outside the verified package"):
                    cli._check_packaged_run_root(fake_root / "runs")
                ver.assert_called_once_with(fake_root)
                cli._check_packaged_run_root(Path("/tmp/external-track-a-runs"))


if __name__ == "__main__":
    unittest.main()
