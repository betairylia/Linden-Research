"""Warm incident light belongs to the same scene as the camera and wall."""

import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from linden.palette import palette
from linden.world import World


class Lighting(TestCase):
    def setUp(self):
        self.w = World(160)
        self.w.add(palette("lagoon"))
        self.red = self.w.add(palette("oxblood"))
        self.w.stamp(np.full((96, 75, 3), 27, np.uint8), (36, 36, 39))

    def floor(self, threads=2):
        with patch.dict(os.environ, LINDEN_THREADS=str(threads), LINDEN_CRISP="1"):
            return np.array(self.w.image(0, 90, frame=(84, 74, 42, 89), mode="night", size=(149, 121), spp=3))

    def test_light_is_occluded(self):
        before = self.floor()
        self.w.stamp(np.full((5, 7, 6), 131, np.uint8), (82, 71, 50), self.red)
        after = self.floor()
        np.testing.assert_array_equal(after, self.floor(7))
        # Wall between the lamp and a point on the floor. It leaves the
        # floor sample and lamp uncovered from this overhead camera.
        self.w.stamp(np.full((3, 20, 25), 42, np.uint8), (88, 64, 42))
        blocked = self.floor()
        window = np.s_[56:65, 87:96, 0]
        self.assertGreater(after[window].mean(), before[window].mean() + 45)
        self.assertLess(blocked[window].mean(), after[window].mean() - 36)

    def test_moods_preserve_openings(self):
        self.w.stamp(np.full((6, 6, 11), 129, np.uint8), (82, 71, 50), self.red)
        shots = [
            np.array(self.w.image(0, 90, frame=(84, 74, 42, 89), mode=q, size=(157, 123), spp=1))
            for q in ("sun", "blue", "dusk", "night")
        ]
        self.assertTrue(all(p[61, 78, 0] > 150 for p in shots))
        self.assertLess(shots[-1][37, 78].mean(), shots[0][37, 78].mean())
