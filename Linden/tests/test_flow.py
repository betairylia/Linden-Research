"""Closed-form flows and numerical derivatives on a grafted tree."""

from unittest import TestCase

import numpy as np

from linden.crown.flow import Network
from linden.elastic import stiffness


class NetworkTests(TestCase):
    def setUp(self):
        xyz = np.array([[-24, 0, 0], [24, 0, 0], [0, 0, 48], [0, 0, 110], [45, 13, 66]])
        self.xyz = xyz
        self.net = Network(xyz, [[0, 2], [1, 2], [2, 3], [2, 4], [4, 3], [4, 1]], [0, 1])
        self.load = np.zeros((5, 6))
        self.load[4, 2] = -13.0
        self.load[3, 4] = -24.0
        self.demand = np.array([0.0, 0.0, 0.0, 32.0, 7.0])
        self.r = np.array([11.0, 9.0, 7.0, 6.0, 3.0, 5.0])

    def test_split(self):
        t = Network(self.xyz[:3], [[0, 2], [1, 2]], [0, 1])
        h, f, s = t.flow(np.array([2.0, 6.0]), np.array([0.0, 0.0, 8.0]))
        np.testing.assert_allclose(f, [2.0, 6.0])
        np.testing.assert_allclose(s, [2.0, 6.0, 0.0], atol=1.0e-12)

    def test_two_sources_and_closed_path(self):
        t = self.net
        stat = t.evaluate(self.r, self.demand, self.load)
        np.testing.assert_allclose(stat.supply.sum(), self.demand.sum())
        np.testing.assert_allclose(stat.supply[t.free], 0.0, atol=1.0e-11)
        np.testing.assert_allclose(stat.reaction[t.free], 0.0, atol=1.0e-8)
        f = stat.reaction + self.load
        np.testing.assert_allclose(f[:, :3].sum(0), 0.0, atol=1.0e-8)
        np.testing.assert_allclose((f[:, 3:] + np.cross(self.xyz, f[:, :3])).sum(0), 0.0, atol=1.0e-8)
        k = stiffness(self.xyz, t.links, self.r)
        np.testing.assert_allclose(k @ stat.u.ravel(), f.ravel(), atol=1.0e-8)

    def test_wood_gain(self):
        t = self.net
        s = t.evaluate(self.r, self.demand, self.load)
        for i in range(len(self.r)):
            eps = self.r[i] * 1.0e-4
            delta = np.eye(len(self.r))[i] * eps
            upper = t.evaluate(self.r + delta, self.demand, self.load)
            lower = t.evaluate(self.r - delta, self.demand, self.load)
            volume = t.wood(self.r + delta) - t.wood(self.r - delta)
            for field, derivative in [("hydro", s.water_gain), ("strain", s.brace_gain)]:
                ref = (getattr(lower, field) - getattr(upper, field)) / volume
                np.testing.assert_allclose(derivative[i], ref, rtol=2.0e-5, atol=2.0e-13)

    def test_stiffness_responds_to_furniture(self):
        t = self.net
        designs = []
        for i in (3, 4):
            f = np.zeros((5, 6))
            f[i, 2] = -50.0
            a = t.thicken(self.r, self.demand, f, low=2.5, high=12.0, share=0.87)
            self.assertLess(a.log[-1], 0.92)
            self.assertTrue(np.all(np.diff(a.log) <= 0))
            self.assertAlmostEqual(t.wood(a.radius), t.wood(self.r))
            self.assertTrue((a.radius >= 2.5 - 1e-8).all() and (a.radius <= 12.0 + 1e-8).all())
            designs.append(a)
        self.assertGreater(designs[0].radius[2], designs[1].radius[2])
        self.assertLess(designs[0].radius[-1], designs[1].radius[-1])

    def test_either_goal_in_isolation(self):
        null = np.zeros_like(self.load)
        t = self.net
        a = t.thicken(self.r, self.demand, self.load, share=0.0)
        b = t.thicken(self.r, self.demand, null, share=0.0)
        c = t.thicken(self.r, self.demand, self.load, share=1.0)
        np.testing.assert_allclose(a.radius, b.radius, atol=1e-8)
        self.assertLess(a.state.hydro, c.state.hydro)
        self.assertLess(c.state.strain, a.state.strain)
