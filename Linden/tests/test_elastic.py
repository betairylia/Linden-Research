from itertools import combinations
from unittest import TestCase

import numpy as np
from linden.arbor import Arbor
from linden.elastic import Branches, Frame, YOUNG, SHEAR, member


class Elastic(TestCase):
    def test_cantilever(self):
        length = 75
        r = 5.3
        tree = Frame([[0, 0, 0], [length, 0, 0]], [[0, 1]], r)
        loads = np.array([[0] * 6, [3.0, 0, -7.5, 10.0, 0.0, 0.0]])
        result = tree.loaded(loads)
        area = np.pi * r**2
        inertia = np.pi * r**4 / 4
        np.testing.assert_allclose(
            result.u[1],
            [
                3 * length / YOUNG / area,
                0.0,
                -7.5 * length**3 / (3 * YOUNG * inertia),
                10 * length / (SHEAR * 2 * inertia),
                7.5 * length**2 / (2 * YOUNG * inertia),
                0.0,
            ],
        )
        np.testing.assert_allclose(result.moment_error(tree.xyz, [], loads), 0, atol=1.0e-10)

    def test_rigid_motion(self):
        r = np.random.default_rng(222)
        d = r.normal(size=(18, 3)) * 20
        move = r.normal(size=(18, 3))
        spin = r.normal(size=(18, 3))
        v = np.c_[move, spin, move + np.cross(spin, d), spin]
        k = member(d, r.uniform(1, 7, 18))
        np.testing.assert_allclose(k @ v[:, :, None], 0, atol=1.0e-7)

    def test_propped(self):
        xyz = np.array([[0, 0, 0], [4, 8, 27], [11, 9, 36], [39, 16, 48], [-3, -19, 42], [-8, 13, 23.0]])
        links = np.array([[0, 1], [1, 2], [2, 3], [1, 4], [1, 5]])
        frame = Frame(xyz, links, [21, 14, 6, 9, 7])
        load = np.random.default_rng(14).normal(size=(len(xyz), 6))
        load[:, 2] -= 300
        free = frame.loaded(load)
        sites = np.array([2, 3, 4, 5])
        bases = xyz[sites] * [1.0, 1.0, 0.0] - [2.0, 3.0, 0]
        props = frame.props(sites, bases, [5.0, 3.0, 8.0, 6.0])
        for n in (1, 2, 3, 4):
            choices = list(combinations(range(len(sites)), n))
            released = props.release(free, choices)
            for js, reduction in zip(choices, released):
                choice = sites[list(js)]
                after = props.support(free, js)
                dense = frame.k.toarray()
                for j, node in zip(js, choice):
                    sl = slice(6 * node, 6 * (node + 1))
                    dense[sl, sl] += props.spring[j]
                target = np.linalg.solve(dense[6:, 6:], load.ravel()[6:])
                np.testing.assert_allclose(after.u.ravel()[6:], target, rtol=2e-8)
                np.testing.assert_allclose(after.moment_error(xyz, choice, load), 0.0, atol=1.0e-7)
                self.assertAlmostEqual(after.energy, free.energy - reduction, places=8)
                self.assertGreater(reduction, 0.0)

    def test_transfer(self):
        xyz = np.array([[0, 0, 0], [1, 1, 30], [5, 6, 38], [22, 11, 48], [-27, 3, 29.0]])
        tree = Arbor(
            xyz, np.array([0, 0, 1, 2, 1]), np.array([14, 7, 3, 2.5, 4.0]), np.array([3, 4]), 9, "test"
        )
        a, b = Branches(tree, minimum=1.0), Branches(tree, minimum=5.0)
        loads = [
            t.weight()
            + t.load(np.array([1, 2, 4]), np.array([[2, 1], [3.0, 11], [-39, 5]]), np.array([3.0, 4.0, 18.0]))
            for t in (a, b)
        ]
        reactions = [t.frame.loaded(f).forces[0] for t, f in zip((a, b), loads)]
        np.testing.assert_allclose(*reactions, atol=1.0e-8)
        self.assertLess(len(loads[1]), len(loads[0]))
