import unittest

from scripts.render_unified_learning import playback_indices


class PlaybackTests(unittest.TestCase):
    def test_unequal_endpoint_spacing_and_quarter_speed(self):
        t = [0.002, 0.102, 0.202, 0.222]
        normal = playback_indices(t, 1., 50)
        slow = playback_indices(t, .25, 50)
        self.assertEqual(normal.tolist(), [0]*5 + [1]*5 + [3])
        self.assertEqual(slow.tolist(), [0]*20 + [1]*20 + [2]*3 + [3])
        self.assertEqual(len(slow), 4*len(normal))

    def test_bad_timestamps_or_rate(self):
        for t in ([.1, .1], [.2, .1], [.1, float("nan")], []):
            with self.assertRaises(ValueError):
                playback_indices(t, 1., 50)
        with self.assertRaises(ValueError):
            playback_indices([0., 1.], 0., 50)
