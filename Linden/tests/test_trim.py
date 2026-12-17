"""Independent checks on signed load superposition and cargo packing."""

import unittest
from itertools import chain

import numpy as np

from linden.crown.flow import Network
from linden.crown.influence import Influence
from linden.docking import controls
from linden.gantry import gantry
from linden.port.freight import options, package


class Stowage(unittest.TestCase):
    def test_pier(self):
        cases = options()
        self.assertEqual(len(cases), 1221)
        xy = set(map(tuple, chain(*cases)))
        w = gantry(controls(86)[0], 13)
        for x, y in xy:
            p, center = package(x, y)
            i, j, k = p.low - w.low
            h, v, z = p.a.shape
            self.assertTrue(np.all(w.a[i : i + h, j : j + v, k - 1] > 0))
            self.assertFalse(w.a[i : i + h, j : j + v, k : k + z].any())
            self.assertLess(np.linalg.norm(center[:2] - [x, y]), 1)
            self.assertGreater(min(abs(p.low[0]), abs(p.stop[0])), 8)
        for a, b in cases:
            self.assertTrue(abs(a[0] - b[0]) >= 15 or abs(a[1] - b[1]) >= 21)

    def test_signed_load(self):
        net = Network(
            [[0, 0, 0], [5, 7, 9], [12, 7, 10], [14, -3, 0]], [(0, 1), (1, 2), (2, 3), (0, 2)], [0, 3]
        )
        radius = np.array([1.4, 1.2, 1.8, 0.8])
        demand = np.array([0.0, 1.0, 3.0, 0.0])
        rng = np.random.default_rng(238)
        loads = rng.normal(size=(5, net.n, 6))
        amplitudes = rng.normal(size=(12, 4, 5))
        solver = Influence(net, radius, demand, loads)
        results = solver.peak(amplitudes, chunk=17)
        for key in np.ndindex(results.shape):
            f = np.einsum("i,ijk->jk", amplitudes[key], loads)
            state = net.evaluate(radius, demand, f)
            self.assertAlmostEqual(results[key], np.max(net.stress(radius, state)), places=9)
        zeros = Influence(net, radius, demand, [loads[0], -loads[0]])
        self.assertAlmostEqual(float(zeros.peak([1, 1])), 0, places=9)
