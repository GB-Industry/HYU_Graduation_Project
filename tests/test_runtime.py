import unittest

from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.runtime import compile_model, mujoco_available, smoke_step
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile


class RuntimeTests(unittest.TestCase):
    def test_missing_mujoco_has_actionable_error(self):
        if mujoco_available():
            self.skipTest("MuJoCo is installed; missing-dependency path not applicable")
        with self.assertRaisesRegex(RuntimeError, "pip install"):
            compile_model("<mujoco/>")

    @unittest.skipUnless(mujoco_available(), "MuJoCo package unavailable")
    def test_model_compiles_and_steps(self):
        xml = build_mjcf(make_synthetic_scene(), ClimberProfile(name="base"))
        result = smoke_step(xml, steps=50)
        self.assertTrue(result.finite)
        self.assertEqual(result.steps, 50)
        self.assertGreater(result.nu, 0)


if __name__ == "__main__":
    unittest.main()
