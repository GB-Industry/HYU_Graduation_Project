from dataclasses import FrozenInstanceError
import math
import unittest

import mujoco
import numpy as np

from boulder_v1.contact import CAPTURE_DISTANCE
from boulder_v1.progressive_seed import prepare_reach_seed
from boulder_v1.schema import Limb
from boulder_v1.support import MAX_SLIP_SPEED
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_learning_seed import prepare_landing
from boulder_v1.unified_native import NativeContactEnv


class ReachSeedTests(unittest.TestCase):
    def test_compact_body_and_directional_gaps_and_admission(self):
        rays = {"normal": (0., -1., 0.), "left": (-1., -1., 0.), "right": (1., -1., 0.),
                "up": (0., -1., 1.), "down": (0., -1., -1.)}
        layout = make_unified_layout("compact_anchor")
        for variant in (Variant.BODY, Variant.DIRECTIONAL):
            cm = build_contact_model(layout, variant)
            for hand, side in enumerate(("left_", "right_")):
                landing = prepare_landing(cm, hand)
                env = NativeContactEnv(cm, landing.qpos)
                model, data = env.model, env.data
                site = cm.capture_sites[hand]
                original_site = data.site_xpos[site].copy()
                original_rot = data.site_xmat[site].reshape(3, 3).copy()
                target, old = cm.destinations[hand], cm.source[hand]
                dest_frame = data.geom_xmat[cm.hold_geoms[target]].reshape(3, 3).copy()
                arm_names = tuple(side + name for name in ("shoulder", "elbow", "forearm", "wrist"))
                arm_qpos = {int(model.jnt_qposadr[j]) for j in range(model.njnt)
                            if model.joint(j).name.startswith(arm_names)}
                hinges = model.jnt_limited.astype(bool) & (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
                lo, hi = model.jnt_range[hinges].T
                qadr = model.jnt_qposadr[hinges]
                allowed = {frozenset((int(cm.limb_geoms[i]), int(cm.hold_geoms[h])))
                           for i, h in enumerate(cm.source) if i != hand}

                def gap(hold):
                    return mujoco.mj_geomDistance(model, data, int(cm.limb_geoms[hand]),
                                                  int(cm.hold_geoms[hold]), 1., None)

                cases = [(direction, distance, 0.) for direction in rays for distance in (.004, .007, .010)]
                for direction, distance, tilt in [*cases, ("normal", .007, 8.)]:
                    with self.subTest(variant=variant, hand=hand, direction=direction, distance=distance, tilt=tilt):
                        seed = prepare_reach_seed(cm, landing, hand, distance, direction, tilt)
                        changed = set(np.flatnonzero(np.asarray(seed.qpos) != landing.qpos))
                        self.assertTrue(changed and changed <= arm_qpos)
                        self.assertEqual(seed.torque_ff, landing.torque_ff)
                        self.assertEqual(seed.admit_intent, landing.admit_intent)
                        self.assertEqual(seed.admit_target, landing.admit_target)
                        self.assertTrue(np.all(np.asarray(seed.admit_control) >= model.actuator_ctrlrange[:, 0]))
                        self.assertTrue(np.all(np.asarray(seed.admit_control) <= model.actuator_ctrlrange[:, 1]))

                        env.reset(seed.qpos)
                        self.assertFalse(data.eq_active.any())
                        self.assertFalse(data.qvel.any())
                        self.assertTrue(np.all((data.qpos[qadr] >= lo) & (data.qpos[qadr] <= hi)))
                        self.assertAlmostEqual(gap(target), seed.start_gap_m, places=11)
                        self.assertAlmostEqual(gap(target), distance, delta=.00005)
                        self.assertGreater(gap(old), CAPTURE_DISTANCE + .0002)
                        offset = dest_frame.T @ (data.site_xpos[site] - original_site)
                        np.testing.assert_allclose(offset, -offset[1] * np.asarray(rays[direction]), atol=.00015)
                        actual_rot = data.site_xmat[site].reshape(3, 3)
                        relative = dest_frame.T @ actual_rot @ original_rot.T @ dest_frame
                        self.assertAlmostEqual(math.degrees(math.atan2(relative[2, 1], relative[1, 1])), tilt, delta=.5)

                        step = env.step(seed.admit_control, seed.admit_intent, seed.admit_target)
                        self.assertEqual(tuple(step.acquired), tuple(map(bool, seed.admit_intent)))
                        self.assertFalse(step.release_reason.any())
                        self.assertFalse(step.violation_s.any())
                        for epoch in (step.applied, step.endpoint, step.current):
                            self.assertEqual(tuple(epoch.hand_hold), seed.admit_target)
                            self.assertTrue(epoch.grip_valid[1 - hand])
                            self.assertLessEqual(epoch.loaded_pairs, allowed)
                            self.assertTrue(epoch.foot_support[[0, 1], cm.source[2:]].all())
                            self.assertLessEqual(epoch.contacts.slip_mps[[2, 3], cm.source[2:]].max(), MAX_SLIP_SPEED)
                        self.assertGreater(min(gap(target), gap(old)), CAPTURE_DISTANCE + .0002)
                        if direction == "normal" and distance == .004:
                            env.reset(seed.qpos)
                            both_targets = list(seed.admit_target)
                            both_targets[hand] = int(target)
                            premature = env.step(seed.admit_control, (1, 1), both_targets)
                            self.assertFalse(premature.acquired[hand])

    def test_invalid_requests_fail_closed_and_seed_is_frozen(self):
        cm = build_contact_model(make_unified_layout("compact_anchor"), Variant.BODY)
        landing = prepare_landing(cm, Limb.LEFT_HAND)
        for moving, gap, direction, tilt in ((0, CAPTURE_DISTANCE, "normal", 0), (0, np.nan, "normal", 0),
                                              (0, .004, "inward", 0), (0, .004, "normal", np.inf),
                                              (True, .004, "normal", 0), (1, .004, "normal", 0)):
            with self.subTest(moving=moving, gap=gap, direction=direction, tilt=tilt), self.assertRaises(ValueError):
                prepare_reach_seed(cm, landing, moving, gap, direction, tilt)
        seed = prepare_reach_seed(cm, landing, Limb.LEFT_HAND.value, .004, "normal")
        with self.assertRaises(FrozenInstanceError):
            seed.start_gap_m = .007
