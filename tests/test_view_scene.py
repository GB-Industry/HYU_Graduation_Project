import subprocess
import sys
import unittest
from pathlib import Path

from scripts.view_scene import PROFILES, validate_scene_headlessly


class ViewSceneTests(unittest.TestCase):
    def test_headless_validation_base_profile(self):
        self.assertTrue(validate_scene_headlessly("base", steps=50, verbose=False))

    def test_headless_validation_all_profiles(self):
        for profile_name in PROFILES:
            with self.subTest(profile=profile_name):
                self.assertTrue(validate_scene_headlessly(profile_name, steps=50, verbose=False))

    def test_cli_headless_flag(self):
        root = Path(__file__).resolve().parents[1]
        cmd = [sys.executable, str(root / "scripts" / "view_scene.py"), "--headless"]
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")
        self.assertIn("[SUCCESS]", proc.stdout)
        self.assertIn("left_hand_site", proc.stdout)
        self.assertIn("right_hand_site", proc.stdout)
        self.assertIn("left_foot_site", proc.stdout)
        self.assertIn("right_foot_site", proc.stdout)


if __name__ == "__main__":
    unittest.main()
