"""Engine-free reach geometry and comparator regression tests."""
from copy import deepcopy
import unittest

import numpy as np

from tests.test_contact_task_stance import stance, worker, native
from tests.test_contact_task_posture import arguments, fixture, root_rotation, rot, NAMES
from tests.test_contact_task_target import TargetTests
from tests.test_contact_task_control import feedback_fixture


class ReachTests(unittest.TestCase):
    def test_measured_arm_only_with_full_root_rotation_and_named_motor_order(self):
        data = fixture(True)
        root = data[0][:3]+[.003, .002, .006]
        rotation = rot(0, .012) @ rot(1, -.017) @ root_rotation(data[0][3:7])
        for moving in range(4):
            for motion in (False, True):
                args = arguments(data, [.004, .002, -.003, .01, .5 if motion else 0., .003 if motion else 0., 0., .5, -1.], moving)
                options = dict(root_position=root, root_rotation=rotation, brake=1.)
                before = deepcopy(args)
                result = stance.reach_requests(*args, NAMES, **options)
                old = stance.stance_requests(*args, NAMES, **options)
                measured = worker._pure().brake.brake_requests(*args, NAMES, **options)
                self.assertTrue(result.valid)
                mask = np.array([moving < 2 and motion and name.startswith(("left" if moving == 0 else "right")+"_")
                    and any(k in name for k in ("shoulder", "elbow", "wrist")) for name in NAMES])
                np.testing.assert_array_equal(result.motor_requests[~mask], old.motor_requests[~mask])
                expected = np.clip(2.*(measured.target_reference-args[1])/(.25*.25), -1., 1.)
                np.testing.assert_array_equal(result.motor_requests[mask], expected[mask])
                self.assertLessEqual(np.max(np.abs(result.motor_requests)), 1.)
                for a, b in zip(args, before):
                    np.testing.assert_array_equal(a, b)
                if moving < 2 and motion:
                    self.assertGreater(np.linalg.norm(result.motor_requests-old.motor_requests), .001)
                    invalid = stance.reach_requests(*args, NAMES, **dict(options, root_rotation=np.eye(3)*1.01))
                    self.assertFalse(invalid.valid)
                    np.testing.assert_array_equal(invalid.motor_requests, 0.)

    def test_progress_requires_actual_separation_gap_and_support_not_command_or_time(self):
        arrays = TargetTests().arrays("transfer")
        feedback = feedback_fixture((1,))
        feedback.update(positive_brake_ready=np.ones(1, bool), selected_source_gap_m=np.array([.005]))
        feedback["commands"][:, 5] = .008
        feedback["released"][:] = True
        feedback["selected_attached"][:] = False
        feedback["target_reference_feasible"] = np.ones(1, bool)
        action = stance.positive_action(arrays, feedback, mode=stance.REACH_MODE)
        self.assertEqual(action[0, 4], 1.)
        self.assertEqual(action[0, 5], 0.)
        for key, value in (("released", False), ("selected_source_gap_m", .0049),
                ("required_support_valid", False), ("stable", False), ("target_reference_feasible", False)):
            changed = deepcopy(feedback)
            changed[key][:] = value
            self.assertEqual(stance.positive_action(arrays, changed, mode=stance.REACH_MODE)[0, 4], 0.)
        feedback["commands"][:, 4] = .999
        self.assertEqual(stance.positive_action(arrays, feedback, mode=stance.REACH_MODE)[0, 5], -1.)
        feedback["commands"][:, 4:6] = [0., .015]
        feedback["selected_source_gap_m"][:] = .0049
        self.assertGreater(stance.positive_action(arrays, feedback, mode=stance.TARGET_MODE)[0, 4], 0.)
        self.assertEqual(stance.positive_action(arrays, feedback, mode=stance.REACH_MODE)[0, 4], 0.)
        for value in (None, np.ones(1)):
            changed = deepcopy(feedback)
            if value is None:
                changed.pop("released")
            else:
                changed["released"] = value
            np.testing.assert_array_equal(stance.positive_action(arrays, changed, mode=stance.REACH_MODE), 0.)
        self.assertEqual(worker._pure().brake.action_contract(stance.REACH_MODE), (stance.REACH_ABI, 10))
        command = feedback["commands"][0]
        np.testing.assert_array_equal(native.integrate_commands(command, action[0, :9],
            dict(operation="transfer", moving_limb="LEFT_HAND"), stance.REACH_MODE),
            native.integrate_commands(command, action[0, :9], dict(operation="transfer", moving_limb="LEFT_HAND"), stance.TARGET_MODE))


if __name__ == "__main__":
    unittest.main()
