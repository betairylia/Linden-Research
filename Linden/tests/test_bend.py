from unittest import TestCase
import numpy as np
from linden.bend import Reorient, Barrier
from linden.arbor import Arbor


class Bending(TestCase):
    @staticmethod
    def tree():
        pts = np.array(
            [
                [25, 22, 3],
                [25, 22, 27],
                [25, 22, 43],
                [26, 23, 49],
                [31, 22, 51],
                [24, 25, 56],
                [32, 23, 55],
                [32, 28, 58],
            ],
            float,
        )
        parents = np.array([0, 0, 1, 2, 2, 3, 4, 4])
        r = np.array([7, 6, 5, 2, 3, 1, 1, 1], float)
        return Arbor(pts, parents, r, np.array([5, 6, 7]), 1, "test")

    def system(self):
        mask = np.zeros((24, 24, 24), bool)
        mask[11:17, 5:13, :18] = True
        return Reorient(self.tree(), (Barrier.from_mask(mask, 3), Barrier.from_mask(mask, 3)), 6)

    def test_gradient(self):
        f = self.system()
        rng = np.random.default_rng(7)
        for _ in range(6):
            b = f.baseline()
            v = rng.normal(0, 0.15, len(b))
            u = rng.normal(size=len(b))
            step = 1e-5
            gradient = f.energy(v)[1] @ u
            finite = (f.energy(v + step * u)[0] - f.energy(v - step * u)[0]) / (2 * step)
            self.assertAlmostEqual(finite, gradient, places=4)

    def test_limits(self):
        f = self.system()
        tree = f.tree
        new, q = f.solve(36)
        np.testing.assert_allclose(new.lengths(), tree.lengths(), atol=1.0e-10)
        np.testing.assert_array_equal(new.xyz[:2], tree.xyz[:2])
        np.testing.assert_array_equal(new.parent, tree.parent)
        np.testing.assert_array_equal(new.tips, tree.tips)
        self.assertLess(q["final"], q["start"])
        self.assertLess(q["angle_max"], 48.3)
