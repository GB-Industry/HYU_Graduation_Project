import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from boulder_v1.runtime import mujoco_available
from boulder_v1.schema import Limb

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

            # Keyframe milestones should trigger
            self.assertIn("transition_00_initial.png", res["keyframes"])
            self.assertIn("transition_01_pre_shift.png", res["keyframes"])
            self.assertIn("transition_02_release.png", res["keyframes"])
            self.assertTrue(res["keyframes"]["transition_00_initial.png"].exists())
            self.assertTrue(res["keyframes"]["transition_01_pre_shift.png"].exists())

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_render_single_limb_reach_transition_all_seven_keyframes(self):
        from scripts.render_demo import render_single_limb_reach_transition

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            res = render_single_limb_reach_transition(
                profile_name="base",
                output_dir=out_dir,
                limb=Limb.RIGHT_HAND,
                from_region_id="H4",
                to_region_id="H5",
                steps=210,
                fps=30,
                width=640,
                height=360,
                save_keyframes=True,
            )
            self.assertEqual(res["frame_count"], 210)
            self.assertTrue(res["reattached"])
            self.assertTrue(res["eligibility_detected"])

            expected_7_keyframes = [
                "transition_00_initial.png",
                "transition_01_pre_shift.png",
                "transition_02_release.png",
                "transition_03_support.png",
                "transition_04_reach.png",
                "transition_05_attach.png",
                "transition_06_stabilized.png",
            ]
            for kf in expected_7_keyframes:
                self.assertIn(kf, res["keyframes"], f"Missing required keyframe: {kf}")
                self.assertTrue(res["keyframes"][kf].exists(), f"Keyframe file missing: {kf}")
                self.assertGreater(res["keyframes"][kf].stat().st_size, 1000)

            from scripts.render_demo import generate_transition_montage
            montage_path = generate_transition_montage(res["keyframes"], out_dir)
            self.assertIsNotNone(montage_path)
            self.assertTrue(montage_path.exists())
            self.assertGreater(montage_path.stat().st_size, 5000)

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

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_render_transition_sequence(self):
        from scripts.render_demo import render_transition_sequence

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            res = render_transition_sequence(
                profile_name="base",
                output_dir=out_dir,
                steps_per_move=40,
                fps=30,
                width=640,
                height=360,
                save_keyframes=True,
            )
            self.assertGreater(res["frame_count"], 0)
            if res.get("mp4") is not None:
                self.assertTrue(res["mp4"].exists())
            if res.get("gif") is not None:
                self.assertTrue(res["gif"].exists())
            if res.get("montage") is not None:
                self.assertTrue(res["montage"].exists())
            self.assertIn("00_initial", res["keyframes"])
            self.assertTrue(res["keyframes"]["00_initial"].exists())
