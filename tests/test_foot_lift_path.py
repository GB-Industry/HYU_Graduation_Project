"""Fast lift-reference contracts only; no native integration or physical claims."""
from dataclasses import asdict, replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from boulder_v1 import foot_transfer as ft
from boulder_v1.contact_geometry import Frame
from boulder_v1.schema import Limb
from boulder_v1.single_hand import minimum_jerk, reach_frame


class FootLiftPathTests(unittest.TestCase):
    def setUp(self):
        # A nonidentity source rotation catches unintended orientation changes.
        c, s = math.cos(.17), math.sin(.17)
        self.begin = Frame((-.12, .28, .41), ((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
        c, s = math.cos(.3), math.sin(.3)
        rotation = np.array(self.begin.rotation) @ np.array(((1., 0., 0.), (0., c, -s), (0., s, c)))
        self.clear = Frame((-.12, .28, .512), tuple(map(tuple, rotation)))
        self.request = ft.FootRequest(Limb.LEFT_FOOT, "source", "target", lift_s=3., lift_m=.102,
                                     airborne_pitch_rad=.3, separation_m=.01, separation_s=.3)

    def test_three_positional_defaults_only_append_disabled_staging_fields(self):
        request = ft.FootRequest(Limb.LEFT_FOOT, "source", "target")
        self.assertEqual(asdict(request), {
            "limb": Limb.LEFT_FOOT, "source": "source", "target": "target",
            "unload_s": 2., "lift_s": 1.5, "support_s": .5, "reach_s": 3.,
            "contact_timeout_s": 3., "load_s": 2., "settle_timeout_s": 5.,
            "lift_m": .03, "clearance_m": .02, "airborne_pitch_rad": 0.,
            "separation_m": 0., "separation_s": 0., "path": None, "reference_continuation": None,
        })

    def test_disabled_staging_is_byte_exact_original_reach_frame(self):
        default = ft.FootRequest(Limb.LEFT_FOOT, "source", "target")
        pitched = replace(self.request, separation_m=0., separation_s=0.)
        for request in (default, replace(default, lift_m=0.), pitched):
            clear = Frame(tuple(np.array(self.begin.position) + (0., 0., request.lift_m)),
                          self.clear.rotation if request.airborne_pitch_rad else self.begin.rotation)
            for dt in (.001, .002):
                times = [-dt, 0., *(i * dt for i in range(1, round(request.lift_s / dt) + 1)), request.lift_s + dt]
                for time in times:
                    actual = ft._lift_frame(self.begin, clear, time, request)
                    expected = reach_frame(self.begin, clear, time, request.lift_s, 0.)
                    self.assertEqual(np.array(actual.position).tobytes(), np.array(expected.position).tobytes())
                    self.assertEqual(np.array(actual.rotation).tobytes(), np.array(expected.rotation).tobytes())
        with patch.object(ft, "reach_frame", wraps=reach_frame) as original:
            ft._lift_frame(self.begin, self.clear, .112, default)
        original.assert_called_once_with(self.begin, self.clear, .112, default.lift_s, 0.)

    def test_separation_is_vertical_minimum_jerk_with_exactly_held_orientation(self):
        for time in (-.01, 0., .001, .107, .112, .15, .299, .3):
            with self.subTest(time=time):
                frame = ft._lift_frame(self.begin, self.clear, time, self.request)
                b, _ = minimum_jerk(time, self.request.separation_s)
                self.assertEqual(frame.position, (*self.begin.position[:2], self.begin.position[2] + .01 * b))
                self.assertIs(frame.rotation, self.begin.rotation)
        at_recontact_time = ft._lift_frame(self.begin, self.clear, .112, self.request)
        self.assertGreater(at_recontact_time.position[2] - self.begin.position[2], .0025)

    def test_remaining_ascent_uses_separated_origin_and_delays_pitch(self):
        separated = Frame((-.12, .28, .42), self.begin.rotation)
        for time in (.301, .5, 1.5, 2.999, 3., 3.01):
            with self.subTest(time=time):
                actual = ft._lift_frame(self.begin, self.clear, time, self.request)
                expected = reach_frame(separated, self.clear, time - .3, 2.7, 0.)
                np.testing.assert_allclose(actual.position, expected.position, atol=1e-16, rtol=0.)
                np.testing.assert_array_equal(actual.rotation, expected.rotation)
        middle = ft._lift_frame(self.begin, self.clear, 1.65, self.request)
        self.assertGreater(np.linalg.norm(np.array(middle.rotation) - self.begin.rotation), .1)
        self.assertLess(np.linalg.norm(np.array(middle.rotation) - self.begin.rotation),
                        np.linalg.norm(np.array(self.clear.rotation) - self.begin.rotation))

    def test_endpoints_and_segment_join_are_position_velocity_acceleration_continuous(self):
        def values(time):
            frame = ft._lift_frame(self.begin, self.clear, time, self.request)
            return np.concatenate((frame.position, np.array(frame.rotation).ravel()))

        np.testing.assert_array_equal(values(0.)[:3], self.begin.position)
        np.testing.assert_allclose(values(.3)[:3], (-.12, .28, .42), atol=1e-16, rtol=0.)
        np.testing.assert_allclose(values(3.)[:3], self.clear.position, atol=1e-16, rtol=0.)
        np.testing.assert_allclose(values(3.)[3:], np.array(self.clear.rotation).ravel(), atol=1e-15, rtol=0.)
        h = 1e-4
        for time in (0., .3, 3.):
            with self.subTest(time=time):
                before2, before, at, after, after2 = (values(time + offset * h) for offset in (-2, -1, 0, 1, 2))
                np.testing.assert_allclose(before, at, atol=1e-10, rtol=0.)
                np.testing.assert_allclose(after, at, atol=1e-10, rtol=0.)
                np.testing.assert_allclose((at - before) / h, 0., atol=4e-8, rtol=0.)
                np.testing.assert_allclose((after - at) / h, 0., atol=4e-8, rtol=0.)
                np.testing.assert_allclose((at - 2 * before + before2) / h ** 2, 0., atol=.003, rtol=0.)
                np.testing.assert_allclose((after2 - 2 * after + at) / h ** 2, 0., atol=.003, rtol=0.)

    def test_full_separation_height_allows_pitch_only_second_segment(self):
        request = replace(self.request, separation_m=self.request.lift_m)
        ft._validate_separation(request, .002)
        at = ft._lift_frame(self.begin, self.clear, request.separation_s, request)
        self.assertEqual(at.position, self.clear.position)
        self.assertIs(at.rotation, self.begin.rotation)
        later = ft._lift_frame(self.begin, self.clear, 1.5, request)
        np.testing.assert_allclose(later.position, self.clear.position, atol=1e-16, rtol=0.)
        self.assertFalse(np.array_equal(later.rotation, self.begin.rotation))


if __name__ == "__main__":
    unittest.main(verbosity=2)
