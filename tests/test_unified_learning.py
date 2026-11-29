import copy
import unittest

import numpy as np

from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_learning_seed import prepare_landing
from boulder_v1.unified_native import NativeContactEnv
from scripts.unified_learning_worker import frozen_contract


class UnifiedLandingTests(unittest.TestCase):
    def test_nominal_trial_keeps_selected_hand_detached_at_handoff(self):
        for variant in Variant:
            cm = build_contact_model(make_unified_layout("compact_anchor"), variant)
            for hand in (0, 1):
                with self.subTest(variant=variant, hand=hand):
                    seed = prepare_landing(cm, hand)
                    env = NativeContactEnv(cm, seed.qpos)
                    step = env.step(seed.admit_control, seed.admit_intent, seed.admit_target)
                    self.assertEqual(step.current.hand_hold[hand], -1)
                    self.assertTrue(step.current.grip_valid[1-hand])
                    step = env.step(seed.capture_control, seed.capture_intent, seed.capture_target)
                    self.assertTrue(step.acquired[hand])
                    self.assertEqual(step.current.hand_hold[hand], cm.destinations[hand])
                    self.assertTrue(np.all(step.current.foot_support.any(axis=1)))

    def test_frozen_evaluation_can_change_geometry_but_not_policy_abi(self):
        original = dict(model_abi=dict(xml_sha256="a", names=["j"]),
                        environment=dict(variant="body-v1", moving=0, layout="compact_anchor",
                                         seed_sha256="seed", contact="a"),
                        observation=dict(id="v1", size=10),
                        unified_worker=dict(layout="compact_anchor", model_sha256="a"))
        live = copy.deepcopy(original)
        live["model_abi"]["xml_sha256"] = "b"
        live["environment"].update(layout="asymmetric_high_step", seed_sha256="other", contact="b")
        live["unified_worker"].update(layout="asymmetric_high_step", model_sha256="b")
        self.assertEqual(frozen_contract(original, live), original)
        live["environment"]["moving"] = 1
        with self.assertRaisesRegex(ValueError, "matching body, limb"):
            frozen_contract(original, live)
