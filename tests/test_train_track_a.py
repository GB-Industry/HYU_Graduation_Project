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
