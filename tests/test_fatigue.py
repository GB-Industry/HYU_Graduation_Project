"""Synthetic math/ownership tests; native-load evidence lives in test_fatigue_native."""
from dataclasses import FrozenInstanceError, replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from boulder_v1.contact_geometry import ContactMode
from boulder_v1.fatigue import HandFatigueState, advance_stamina, bounded_capacity
from boulder_v1.grasp import GraspManager
from boulder_v1.schema import Affordance, ClimberProfile, ContactRegion, Limb, SourceType


LH, RH = Limb.LEFT_HAND, Limb.RIGHT_HAND


def synthetic_manager(dt=.002):
    manager = GraspManager.__new__(GraspManager)
    manager.profile = ClimberProfile("synthetic")
    manager.mode = ContactMode.PHYSICAL
    manager.model = SimpleNamespace(opt=SimpleNamespace(timestep=dt))
    manager.data = SimpleNamespace(time=0., warning=[])
    manager.scene = None
    manager.require_session = Mock()
    manager._fatigue_enabled = False
    manager._fatigue = {l: HandFatigueState() for l in (LH, RH)}
    manager._fatigue_step_count = 0
    manager._fatigue_last_time = None
    region = ContactRegion("hold", SourceType.HOLD, (0., 0., 0.), (0., -1., 0.), .9,
                           frozenset((Affordance.GRASP,)))
    manager._attachments = {l: SimpleNamespace(region=region) for l in (LH, RH)}
    manager._reaction = Mock(side_effect=lambda l, d: (85., 0., 0.))
    manager.enable_fatigue()
    return manager


class FatigueMathTests(unittest.TestCase):
    def test_profile_rates(self):
        profile = ClimberProfile("base")
        self.assertEqual((profile.grip_fatigue_rate, profile.grip_recovery_rate), (.01, .05))
        self.assertEqual(profile.to_dict()["grip_fatigue_rate"], .01)
        for name in ("grip_fatigue_rate", "grip_recovery_rate"):
            for value in (-.1, math.nan, math.inf, -math.inf, True, False, "0.01", None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(profile, **{name: value})
            self.assertEqual(getattr(replace(profile, **{name: 0}), name), 0.)

    def test_squared_base_utilization_quality_strength_endurance(self):
        def loss(capacity=850., quality=1., rate=.01):
            return 1. - advance_stamina(1., attached=True, load=85., base_capacity=capacity * quality,
                                       fatigue_rate=rate, recovery_rate=.05, dt=1.)
        self.assertAlmostEqual(loss(), .0001)
        self.assertAlmostEqual(loss(quality=.5), 4 * loss())
        self.assertAlmostEqual(loss(capacity=425.), 4 * loss())
        self.assertAlmostEqual(loss(rate=.02), 4 * loss(rate=.005))
        self.assertAlmostEqual(advance_stamina(.2, attached=True, load=85., base_capacity=850.,
                               fatigue_rate=.01, recovery_rate=.05, dt=1.), .1999)

    def test_clamp_and_exact_monotonic_recovery_paired_dt(self):
        for dt in (.001, .002):
            s = .2
            for _ in range(round(2. / dt)):
                new = advance_stamina(s, attached=False, load=0., base_capacity=None,
                                      fatigue_rate=.01, recovery_rate=.05, dt=dt)
                self.assertGreaterEqual(new, s)
                s = new
            self.assertAlmostEqual(s, 1. - .8 * math.exp(-.1), places=12)
            s = 1.
            for _ in range(round(2. / dt)):
                s = advance_stamina(s, attached=True, load=425., base_capacity=850.,
                                    fatigue_rate=.01, recovery_rate=.05, dt=dt)
            self.assertAlmostEqual(s, .995, places=12)
        self.assertEqual(advance_stamina(.01, attached=True, load=850., base_capacity=850.,
                         fatigue_rate=1., recovery_rate=1., dt=1.), 0.)

    def test_planning_limits_cannot_inflate_base(self):
        self.assertEqual(bounded_capacity(850., LH, {LH: 1700.}), 850.)
        self.assertEqual(bounded_capacity(850., LH, {LH: 170.}), 170.)
        for limits in ({LH: True}, {LH: "1"}, {LH: math.nan}, {LH: -1.}, {Limb.LEFT_FOOT: 1.}):
            with self.assertRaises(ValueError):
                bounded_capacity(850., LH, limits)


class FatigueOwnershipTests(unittest.TestCase):
    def test_atomic_native_accounting_and_immutable_queries(self):
        gm = synthetic_manager()
        gm.data.time = .002
        gm.completed_native_step(0., applied_data=gm.data)
        snapshot = gm.fatigue_snapshot()
        for limb in (LH, RH):
            self.assertAlmostEqual(snapshot[limb].stamina, 1. - .01 * .1 ** 2 * .002)
            self.assertEqual(snapshot[limb].step_count, 1)
            self.assertEqual(snapshot[limb].load, 85.)
            self.assertEqual(snapshot[limb].base_utilization, .1)
        with self.assertRaises(TypeError):
            gm.stamina[LH] = .2
        with self.assertRaises(FrozenInstanceError):
            snapshot[LH].stamina = .2
        for _ in range(10):
            self.assertEqual(gm.fatigue_snapshot(), snapshot)
            self.assertEqual(gm.grip_capacity(LH, gm._attachments[LH].region), 850. * gm.stamina[LH])
        for before, now, dt in ((0., .002, .002), (.004, .006, .002), (.002, .006, .002),
                                (.002, .003, .001), (.002, .004, .002)):
            gm.data.time, gm.model.opt.timestep = now, dt
            if before == .002 and now == .004:
                gm._reaction.side_effect = lambda l, d: (85., 0., 0.) if l == LH else (math.nan, 0., 0.)
            with self.assertRaises(ValueError):
                gm.completed_native_step(before, applied_data=gm.data)
            self.assertEqual(gm.fatigue_snapshot(), snapshot)
        self.assertEqual(snapshot[LH].step_count, 1)

    def test_attachment_lifecycle_does_not_reset_and_detached_recovers(self):
        gm = synthetic_manager()
        gm._fatigue[LH] = HandFatigueState(stamina=.2)
        gm._attachments.pop(LH)
        gm.data.time = .002
        gm.completed_native_step(0., applied_data=gm.data)
        self.assertGreater(gm.stamina[LH], .2)
        self.assertFalse(gm.fatigue_snapshot()[LH].attached)
        self.assertLess(gm.stamina[RH], 1.)
        previous = gm.fatigue_snapshot()
        gm.enable_fatigue()
        self.assertEqual(gm.fatigue_snapshot(), previous)
        gm._attachments[LH] = gm._attachments[RH]
        gm.data.time = .004
        gm.completed_native_step(.002, applied_data=gm.data)
        self.assertLess(gm.stamina[LH], previous[LH].stamina)
        self.assertEqual(previous[LH].step_count, 1)
        self.assertEqual(gm.fatigue_snapshot()[LH].step_count, 2)

    def test_disabled_completion_is_a_true_noop(self):
        gm = synthetic_manager()
        gm._fatigue_enabled = False
        before = gm.fatigue_snapshot()
        gm.completed_native_step(None, applied_data=object())
        self.assertEqual(gm.fatigue_snapshot(), before)
        gm._reaction.assert_not_called()


if __name__ == "__main__":
    unittest.main()
