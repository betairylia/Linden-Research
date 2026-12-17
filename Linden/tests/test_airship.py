"""Invariants of the gas chart, cargo, tension solve and installed deck."""

from unittest import TestCase

import numpy as np
from scipy import ndimage as nd

from linden.aerostat import LIFT, OFF, arrange, fly, load
from linden.courier import courier
from linden.gore import Cut
from linden.tether import check


class Gas(TestCase):
    def test_sealed_shell_and_lift(self):
        for long in (False, True):
            bag = Cut.tailor(3, long).shape(660000.0)
            patch, volume, center = bag.inflate()
            self.assertEqual(nd.binary_fill_holes(patch.a > 0).sum(), volume)
            self.assertLess(abs(volume / 660000.0 - 1), 0.001)
            np.testing.assert_allclose(
                center, [bag.bias, 0.0, 0.0] if long else [0.0, 0.0, bag.bias], atol=0.09
            )


class Freight(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ship = courier(1)

    def test_change_ends(self):
        q = self.ship
        a = load(q, (q.empty * 0.81, 0.0))
        b = load(q, (0.0, q.empty * 0.81))
        self.assertAlmostEqual(a.magnitude, b.magnitude)
        self.assertGreater(b.center[0], a.center[0] + 43.0)
        for purpose in ("koi", "twin", "trio"):
            for trial in (a, b):
                blobs = arrange(q.seed, purpose, trial)
                lift = []
                for bag, position in blobs:
                    coeff, bias = bag.cut.measure()
                    mass = LIFT * bag.r**3 * coeff
                    location = position.copy()
                    if bag.cut.long:
                        location[0] += bias * bag.length
                    lift.append((mass, location))
                amounts, points = zip(*lift)
                self.assertAlmostEqual(sum(amounts), a.magnitude)
                np.testing.assert_allclose(
                    np.average(points, weights=amounts, axis=0), trial.center[:2], atol=1.0e-6
                )

    def test_buoyancy_and_ropes(self):
        q = self.ship
        hold = (0.0, q.empty * 0.81)
        before = fly(q, "trio", hold, tied=False)
        self.assertLess(before.arm, 1.0)
        self.assertGreater(max(check(c)["residual"] for c in before.cells), 0.30)
        after = fly(q, "trio", hold)
        self.assertLess(after.arm, 1.0)
        self.assertLess(abs(after.error), 0.006)
        for cell in after.cells:
            row = check(cell)
            self.assertGreater(row["share"], 0.0)
            self.assertLess(row["residual"], 1.0e-6)
            self.assertLess(check(cell, snap=True), 0.04)
        w = after.model()
        self.assertEqual(len(w.pieces()), 1)
        self.assertEqual(after.clashes, 0)
        self.assertTrue(all(x["reached"] for x in q.travel(model=w, offset=OFF)))
