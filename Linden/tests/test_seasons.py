from unittest import TestCase

import numpy as np

from linden.crown.grain import bark
from linden.crown.light import Gaps, Sun, resources
from linden.crown.petiole import foliage, swatches
from linden.crown.relief import Relief, occupied
from linden.crown.seasons import Season
from linden.world import World


class Growth(TestCase):
    def test_each_bud_keeps_its_share_in_neutral_plant(self):
        parent = np.array([0, 0, 0, 1, 1, 2, 3, 3])
        leading = np.array([True, True, False, True, False, True, True, False])
        at = np.array([1, 1, 4, 4, 5, 6, 7])
        tip = np.array([True, False, True, False, False, True, True])
        signal = np.array([0.0, 0.2, 0.6, 0.1, 0.0, 1.0, 0.4])
        q = resources(parent, tip, leading, at, signal, 2.0, 1.0)
        np.testing.assert_allclose(q[0], signal * 2)
        np.testing.assert_allclose(q[1][0], signal.sum())
        for control in (0.81, 1.0, 1.7):
            share, _ = resources(parent, tip, leading, at, signal, 2.0, control)
            self.assertAlmostEqual(share.sum(), signal.sum() * 2)
            self.assertTrue((share[signal == 0] == 0).all())

    def test_sky(self):
        s = Sun(np.array([[0.0, 0.0, 42.0]]))
        pts = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 43.0], [90.0, 90.0, 2.0]])
        h = s.sample(pts)
        self.assertLess(h[0], 1.0)
        np.testing.assert_allclose(h[1:], 1)

    def test_projection_is_conservative_at_occupied_points(self):
        w = World(224)
        w.add(swatches("cherry"))
        rng = np.random.default_rng(5793)
        a = rng.random((65, 45, 39)) < 0.004
        start = [113, 88, 32]
        w.stamp(a.astype(np.uint8), start)
        pts = np.argwhere(a) + start
        for pitch in (2, 4, 8):
            r = Relief.cells(occupied(w, pitch), pitch)
            self.assertLessEqual(r.sample(pts).max(), 0)
            self.assertGreater(r.sample(np.zeros((1, 3)))[0], 60.0)

    def test_next_year_does_not_move_previous_nodes(self):
        a = Season(151).start()
        a.run(7)
        r = a.run(5)
        self.assertEqual(a.year, 12)
        np.testing.assert_array_equal(r.tree.xyz, Season(151).start().run(12).tree.xyz)
        fine = a.ramify(2)
        n = len(r.tree.xyz)
        np.testing.assert_array_equal(fine.tree.xyz[:n], r.tree.xyz)
        self.assertTrue((fine.tree.parent[1:] < np.arange(1, len(fine.tree.parent))).all())
        self.assertTrue((fine.tree.radius > 0).all())
        self.assertTrue((fine.born[1:] >= fine.born[fine.tree.parent[1:]]).all())
        self.assertEqual(fine.log[-1]["branches"], len(fine.tree.xyz) - 1)

    def test_window_and_air_column(self):
        t = World(896)
        t.add(swatches("coast"))
        wall = np.full((28, 500, 456), 31, np.uint8)
        corner = (540, 198, 90)
        t.stamp(wall, corner)
        b = Relief.cells(occupied(t, 4), 4)
        s = Season(7, kind="coast", ground=30.0, gaps=Gaps(b)).start((412, 448, 30))
        s.run(12)
        r = s.ramify(2)
        w = World(896)
        w.add(swatches("coast"))
        foliage(r, tassels=0.29, block=b).draw(w)
        bark(r.tree).draw(w)
        self.assertEqual(w.stamp(wall, corner, 0, "check"), 0)
        self.assertEqual(len(w.pieces()), 1)
        self.assertGreaterEqual(w.pieces(range(170, 190))[:, 4].min(), 30)
