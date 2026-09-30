import unittest

from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import ClimberProfile, WallSurface


class SchemaTests(unittest.TestCase):
    def test_profile_rejects_nonpositive_morphology(self):
        with self.assertRaises(ValueError):
            ClimberProfile(name="bad", upper_arm_length=0.0)

    def test_wall_rejects_nonpositive_friction(self):
        with self.assertRaises(ValueError):
            WallSurface(id="bad", center=(0, 0, 0), size=(1, 1, 1), friction=0)

    def test_synthetic_scene_references_known_contacts(self):
        scene = make_synthetic_scene()
        known = {r.id for r in scene.contact_regions}
        self.assertTrue(set(scene.start_configuration.values()).issubset(known))
        self.assertTrue(set(scene.goal_regions).issubset(known))


if __name__ == "__main__":
    unittest.main()
