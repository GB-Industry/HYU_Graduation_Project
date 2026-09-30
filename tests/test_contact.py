import unittest

from boulder_v1.contact import GripController, can_attach, contact_allowed, orientation_compatibility
from boulder_v1.scene_factory import make_synthetic_scene
from boulder_v1.schema import Affordance, ClimberProfile, Limb


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.scene = make_synthetic_scene()
        self.h3 = self.scene.region("H3")
        self.profile = ClimberProfile(name="test", grip_capacity=500.0)

    def test_limb_affordance_compatibility(self):
        self.assertTrue(contact_allowed(Limb.LEFT_HAND, Affordance.GRASP, self.h3))
        self.assertFalse(contact_allowed(Limb.LEFT_FOOT, Affordance.GRASP, self.h3))

    def test_orientation_penalizes_wrong_facing_hand(self):
        good = orientation_compatibility((0.0, 1.0, 0.0), self.h3.normal)
        bad = orientation_compatibility((0.0, -1.0, 0.0), self.h3.normal)
        self.assertAlmostEqual(good, 1.0)
        self.assertAlmostEqual(bad, 0.0)

    def test_grip_breaks_above_capacity(self):
        ctrl = GripController()
        below = ctrl.evaluate(self.profile, self.h3, (0.0, 1.0, 0.0), required_load=250.0)
        above = ctrl.evaluate(self.profile, self.h3, (0.0, 1.0, 0.0), required_load=900.0)
        self.assertTrue(below.maintain)
        self.assertFalse(above.maintain)
        self.assertGreater(above.utilization, 1.0)

    def test_can_attach_eligible(self):
        # Hand directly at hold position with matching normal
        ok = can_attach(
            limb=Limb.LEFT_HAND,
            region=self.h3,
            effector_pos=self.h3.position,
            effector_normal=(0.0, 1.0, 0.0),
            affordance=Affordance.GRASP,
            max_distance=0.08,
            min_orientation=0.5,
        )
        self.assertTrue(ok)

    def test_can_attach_rejects_excess_distance(self):
        # Position far from hold (e.g. 0.5m away)
        far_pos = (self.h3.position[0], self.h3.position[1] - 0.5, self.h3.position[2])
        ok = can_attach(
            limb=Limb.LEFT_HAND,
            region=self.h3,
            effector_pos=far_pos,
            effector_normal=(0.0, 1.0, 0.0),
            affordance=Affordance.GRASP,
            max_distance=0.08,
        )
        self.assertFalse(ok)

    def test_can_attach_rejects_incompatible_affordance(self):
        # Foot attempting to GRASP
        ok = can_attach(
            limb=Limb.LEFT_FOOT,
            region=self.h3,
            effector_pos=self.h3.position,
            effector_normal=(0.0, 1.0, 0.0),
            affordance=Affordance.GRASP,
        )
        self.assertFalse(ok)

    def test_can_attach_rejects_incompatible_orientation(self):
        # Normal facing directly away from hold normal
        opposing_normal = (0.0, -1.0, 0.0)
        ok = can_attach(
            limb=Limb.LEFT_HAND,
            region=self.h3,
            effector_pos=self.h3.position,
            effector_normal=opposing_normal,
            affordance=Affordance.GRASP,
            min_orientation=0.2,
        )
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
