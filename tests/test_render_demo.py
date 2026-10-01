import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from boulder_v1.runtime import mujoco_available

ROOT = Path(__file__).resolve().parents[1]


class RenderDemoTests(unittest.TestCase):
    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_render_static_stance(self):
        from scripts.render_demo import render_static_stance

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            out_file = render_static_stance(
                profile_name="base",
                output_dir=out_dir,
                width=640,
                height=360,
            )
            self.assertTrue(out_file.exists())
            self.assertGreater(out_file.stat().st_size, 1000)
            self.assertEqual(out_file.name, "stance_base.png")

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_render_single_limb_reach_transition_short(self):
        from scripts.render_demo import render_single_limb_reach_transition

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            res = render_single_limb_reach_transition(
                profile_name="base",
                output_dir=out_dir,
                steps=35,
                fps=30,
                width=640,
                height=360,
                save_keyframes=True,
            )
            self.assertEqual(res["frame_count"], 35)
            self.assertEqual(res["resolution"], (640, 360))
            if res.get("mp4") is not None:
                self.assertTrue(res["mp4"].exists())
                self.assertGreater(res["mp4"].stat().st_size, 0)
            if res.get("gif") is not None:
                self.assertTrue(res["gif"].exists())
                self.assertGreater(res["gif"].stat().st_size, 0)

            # Milestones 20 and 30 should have triggered
            self.assertIn("transition_00_initial.png", res["keyframes"])
            self.assertIn("transition_01_release.png", res["keyframes"])
            self.assertTrue(res["keyframes"]["transition_00_initial.png"].exists())

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_cli_render_demo_stance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "render_demo.py"),
                "--mode",
                "stance",
                "--profile",
                "base",
                "--width",
                "640",
                "--height",
                "360",
                "--output",
                tmpdir,
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
            self.assertIn("[SUCCESS]", proc.stdout)
            self.assertTrue((Path(tmpdir) / "stance_compact_strong.png").exists())
            self.assertTrue((Path(tmpdir) / "stance_base.png").exists())
