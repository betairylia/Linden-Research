"""Cases which passed the floor drawing but failed as occupied 3D streets."""

import unittest

import numpy as np

from linden.avenue.delivery import rebuild
from linden.avenue.district import build
from linden.avenue.ruler import scheme
from linden.avenue.stair import inverse
from linden.world import World
from studies.bazaar import spec
from studies.shortcuts import select
from studies.switchback import compare, original


class AvenueTest(unittest.TestCase):
    def test_shear_is_invertible_near_each_fitting(self):
        p = spec(440)
        for j in range(len(p.runs)):
            row = scheme(p, j)
            u = np.linspace(1, row.length - 1, 53)
            f = np.linspace(0.01, 0.99, len(u))
            inward = row.at(u, f * row.depth)
            v, q, d = inverse(row, inward[:, :2])
            np.testing.assert_allclose(v, u, atol=0.004)
            np.testing.assert_allclose(q, f, atol=0.0001)
            self.assertGreater(d.min(), 20)

    def test_both_shelves_leave_the_stair_usable(self):
        for seed in [83, 91]:
            with self.subTest(seed=seed):
                w = World(896)
                d = build(spec(seed), w, [448, 448, 273])
                self.assertTrue(any(k.number < 0 and k.item == "Shelf" and k.adjust > 0 for k in d.stalls))
                self.assertNotIn(None, d.local_walk(w))
                self.assertTrue(all(k.check(w) == (0, True) for k in d.stalls))
                self.assertEqual(len(w.pieces()), 1)

    def test_third_landing_and_return(self):
        w, d, f = original(13)
        base = compare(w, d, d, f)
        self.assertEqual(len(f.floors), 4)
        self.assertEqual(base["steps"], 1174)
        alt = World(w.size)
        new = rebuild(d, alt, f, 5)
        self.assertEqual(len(d.stalls), 6)
        for a, b in zip(d.stalls, new.stalls, strict=True):
            np.testing.assert_array_equal(a.socket, b.socket)
            np.testing.assert_array_equal(a.stand, b.stand)
        other = compare(alt, new, d, f)
        self.assertEqual(other["steps"], 804)
        case = dict(seed=13, base=base, new={"5": other})
        self.assertEqual(select(case, 0.03)["choice"], "base")
        self.assertEqual(select(case, 0.04)["saved"], 370)
        other["blocked"] = [7]
        self.assertEqual(select(case, 0.1)["choice"], "base")


if __name__ == "__main__":
    unittest.main()
