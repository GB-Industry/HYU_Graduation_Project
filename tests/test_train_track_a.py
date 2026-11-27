"""CPU-only unit tests for scripts/train_track_a.py."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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
