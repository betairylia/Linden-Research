"""A real street and a compliance update over more than one fixed base."""

from unittest import TestCase

import numpy as np

from linden.bower import Door, Pose
from linden.causeway import crossing
from linden.elastic import member
from linden.interlace import draw
from linden.network import Network, rotated, sum_forces
from linden.operate import FLOOR
from linden.palette import palette
from linden.passage import walk
from linden.world import World


class LoadTests(TestCase):
    def test_new_support_matches_rebuilding_whole_system(self):
        xyz = np.array(
            [[0.0, 50, 0], [12, 60, 84], [31, 74, 97], [100, 62, 101], [134, 47, 86], [142, 54, 0]]
        )
        loads = np.random.default_rng(123).normal(size=(6, 6))
        loads[:, 2] -= 39.0
        n = Network()
        n.nodes(xyz, loads)
        n.bars(np.arange(5), np.arange(1, 6), [14, 6, 7, 8, 15])
        n.fixed = [0, 5]
        free = n.build()
        original = free.response()
        np.testing.assert_allclose(free.imbalance(original, loads), 0, atol=1.0e-7)
        sites = np.array([1, 2, 3, 4])
        grid = free.candidates(sites)
        anchors = [1, 2]
        feet = np.array([[29, 55, 8], [98, 72, 6]])
        radii = [3.1, 5.4]
        nodes = sites[anchors]
        delta = xyz[nodes] - feet
        springs = member(delta, radii)[:, 6:, 6:]
        answer, force = grid.change(original.reshape(-1, 1), anchors, springs)
        positions = answer.reshape(-1, 6)
        n.stakes(nodes, feet, radii)
        full = n.build()
        reference = full.response()
        np.testing.assert_allclose(positions, reference[:6], atol=1.0e-9)
        np.testing.assert_allclose(free.imbalance(positions, loads, nodes, force[:, :, 0]), 0.0, atol=1e-7)
        self.assertLess(np.sum(loads * positions), np.sum(loads * original))

    def test_reflected_loads_preserve_world_moments(self):
        rng = np.random.default_rng(330)
        xyz = rng.integers(50, 140, (15, 3))
        f = rng.normal(size=(15, 6))
        total = sum_forces(xyz, f)
        for flip in [True, False]:
            for q in range(4):
                p = Pose(np.array([192, 192, 0]) @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]), q, flip)
                origin = p.apply([0, 0, 0])
                np.testing.assert_allclose(p.revert(p.apply(xyz)), xyz)
                expect = rotated(total[None], p)[0]
                expect[3:] += np.cross(origin, expect[:3])
                np.testing.assert_allclose(sum_forces(p.apply(xyz), rotated(f, p)), expect, atol=1e-8)


class Streets(TestCase):
    def test_turn_also_carries_door(self):
        a = np.arange(12 * 8 * 4).reshape(12, 8, 4)
        for flip in [True, False]:
            for q in range(4):
                pose = Pose(np.array([250, 310, 5]), q, flip)
                out, low = pose.box(a, [150, 121, 30])
                mouth = Door(np.array([152, 123, 32]), np.array([0, -1]))
                self.assertEqual(out[tuple(pose.door(mouth).center - low)], a[2, 2, 2])
                np.testing.assert_array_equal(pose.door(mouth).rim, pose.apply(mouth.rim))

    def test_both_directions_at_an_angle(self):
        a = Door(np.array([362, 746, 212]), np.array([0.28, -0.96]))
        b = Door(np.array([573, 684, 241]), np.array([-0.6, -0.8]))
        street = crossing(a, b, pull=(0.42, 0.58), sag=0.045)
        center = street.length * 0.5
        foot = street.at(center, 10.0)
        foot[2] = 90
        w = World(832)
        bank = w.add(palette("lagoon"))
        back, deck = draw(street, 41, piers=[(center, foot, 8.2)])
        back.place(w, bank)
        deck.place(w, bank)
        points = np.rint(street.at([8, street.length - 8])).astype(int)
        for x, y in [points, points[::-1]]:
            go = walk(w, x, materials=FLOOR)
            end, d = go.nearest(y)
            self.assertEqual(d, 0)
            route = go.path(end)
            self.assertLessEqual(abs(np.diff(route[:, 2])).max(), 2)
            self.assertTrue((abs(np.diff(route[:, :2], axis=0)).sum(1) == 1).all())
