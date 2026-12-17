"""Rotor sweep, docking corridor and lock sequencing."""

from unittest import TestCase

import numpy as np

from linden.boarding import cruise
from linden.docking import reserve
from linden.ink import Patch
from linden.palette import palette
from linden.turning import Corridor
from linden.world import World
from studies.aerostat import prepare


class Sweep(TestCase):
    def test_does_not_skip_rows_or_wrap(self):
        stamp = Patch.blank([-9, 4, -9], [10, 33, 10])
        stamp.a[:] = 1
        stamp.a[9, 2:, 9] = 0
        w = World(160)
        w.add(palette("iris"))
        w.stamp(np.ones((45, 124, 29), "u1"), (35, 21, 47))
        origin = np.array([61, 22, 64])
        for distance in (0, 1, 16, 30, 47):
            sweep = Corridor.from_parts([stamp], distance)
            control = World(160)
            control.add(w.banks[0])
            for y in range(distance + 1):
                control.stamp(stamp.a, stamp.low + origin + [0, y, 0])
            hit = sum(
                (tile[w.tiles[key] > 0] != 0).sum() for key, tile in control.tiles.items() if key in w.tiles
            )
            self.assertEqual(sweep.overlaps(w, origin), hit)


class Airgate(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pier = reserve(prepare((54, 0, 0)))

    def test_part_recovery_and_latching(self):
        w = World(1152)
        result = self.pier.measure(w, rotations=24)
        self.assertEqual(result["propeller"], dict(swept=0, samples=24, contacts=0, outside=0, changed=0))
        self.assertFalse(any(self.pier.moving_clearance(w).values()))
        self.assertIsNone(result["lowered"]["steps"])
        self.assertLess(result["lowered"]["furthest"], -38)
        self.assertTrue(result["open"]["steps"])
        self.assertTrue(result["open"]["returnSteps"])
        self.assertEqual(result["open"]["pieces"], 1)
        self.assertTrue(all(x["reached"] for x in result["open"]["inside"]))

    def test_moving_ship_with_plank_out_is_rejected(self):
        w = World(1152)
        with self.assertRaises(ValueError):
            cruise(self.pier, w, [0.99], [0.02], [0.0])
        tracks, motion = cruise(self.pier, w, [0.0, 1.0], [0.0, 1.0], [0.1, 0.0])
        self.assertEqual(len(tracks), 3)
        self.assertEqual(len(list(motion)), 2)
        self.assertEqual(tracks[0][1][0, 0, 1] - tracks[0][1][1, 0, 1], 320.0)
