import subprocess
import sys
import unittest
from pathlib import Path

from boulder_v1 import ClimberProfile, build_mjcf, compile_model, make_synthetic_scene
from boulder_v1.runtime import mujoco_available
from scripts.view_scene import PROFILES, configure_camera, validate_scene_headlessly


class ViewSceneTests(unittest.TestCase):
    def test_headless_validation_base_profile(self):
        self.assertTrue(validate_scene_headlessly("base", mode="stance", steps=50, verbose=False))
        self.assertTrue(validate_scene_headlessly("base", mode="transition", steps=50, verbose=False))
        self.assertTrue(validate_scene_headlessly("base", mode="pose", steps=50, verbose=False))
        self.assertTrue(validate_scene_headlessly("base", mode="free", steps=50, verbose=False))

    def test_headless_validation_all_profiles(self):
        for profile_name in PROFILES:
            with self.subTest(profile=profile_name):
                self.assertTrue(validate_scene_headlessly(profile_name, mode="stance", steps=50, verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="transition", steps=50, verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="pose", steps=50, verbose=False))
                self.assertTrue(validate_scene_headlessly(profile_name, mode="free", steps=50, verbose=False))

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_camera_framing_derived_from_model_stat(self):
        import mujoco
        scene = make_synthetic_scene()
        model = compile_model(build_mjcf(scene, ClimberProfile(name="base")))
        cam = mujoco.MjvCamera()
        configure_camera(cam, model)

        # Distance should comfortably encompass model extent (~3.78m * 1.15)
        self.assertAlmostEqual(cam.distance, float(model.stat.extent * 1.15), places=3)
        self.assertGreater(cam.distance, 4.0)

        # Lookat should center between wall and climber, at mid-wall height
        self.assertEqual(cam.lookat[0], float(model.stat.center[0]))
        self.assertAlmostEqual(cam.lookat[1], float(model.stat.center[1] - 0.30), places=3)
        self.assertAlmostEqual(cam.lookat[2], float(model.stat.center[2] * 0.95), places=3)

        # Camera angle should provide slight 3D perspective
        self.assertEqual(cam.azimuth, 105.0)
        self.assertEqual(cam.elevation, -12.0)

    def test_cli_headless_flag(self):
        root = Path(__file__).resolve().parents[1]
        for mode in ("stance", "transition", "pose", "free"):
            with self.subTest(mode=mode):
                cmd = [sys.executable, str(root / "scripts" / "view_scene.py"), "--headless", "--mode", mode]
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
