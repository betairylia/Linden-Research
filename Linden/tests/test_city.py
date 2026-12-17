"""Regressions from the large settlement scan and mechanism reservations."""

import unittest

import numpy as np

from linden.avenue.district import build
from linden.avenue.turn import blocked, clear_landing
from linden.city.aperture import Window
from linden.city.canopy import choose
from linden.city.commission import space
from linden.city.flyover import crossings
from linden.city.streets import columns, reactions, weigh
from linden.city.vespers import plan_city
from linden.city.walkway import Footpaths, visits
from linden.city.windmill import Wind
from linden.ferry import WALKABLE
from linden.palette import palette
from linden.passage import walk
from linden.world import World


def stage(n):
    w = World(n)
    w.add(palette("lagoon"))
    return w


class CityTests(unittest.TestCase):
    def test_combined_load_includes_replacement(self):
        w = stage(256)
        w.stamp(np.full([31, 20, 2], 43, "u1"), [58, 31, 30])
        layer = stage(256)
        layer.stamp(np.full([16, 23, 19], 144, "u1"), [68, 32, 31])
        before, m = columns(w)
        addition, dm = columns(layer, w)
        after, total = columns(w)
        self.assertAlmostEqual(m.sum() + dm.sum(), total.sum(), places=7)
        np.testing.assert_allclose(m @ before + dm @ addition, total @ after)
        q = weigh(after, total, np.array([[64, 31, 6], [82, 38, 6]]))
        np.testing.assert_allclose(q.load @ q.gravity, total @ after)

    def test_two_reactions_preserve_offset(self):
        u = np.array([21.0, -33.0])
        v = np.array([142.0, 57.0])
        c = np.array([53.0, 30.0])
        f, p = reactions(c, 72.0, np.stack([u, v]))
        self.assertGreater(f.min(), 0)
        self.assertAlmostEqual(f.sum(), 72.0)
        np.testing.assert_allclose(f @ p, 72 * c)

    def test_walk_slot_matches_volume_and_clearance_above_step(self):
        w = stage(128)
        w.stamp(np.full([62, 42, 1], 55, "u1"), [13, 22, 12])
        w.stamp(np.full([32, 42, 2], 54, "u1"), [75, 22, 13])
        # At x=72 the leading edge of the foot reaches the upper floor.
        # A beam behind it clears the idle pose and catches the upward step.
        w.stamp(np.full([1, 8, 1], 43, "u1"), [68, 28, 31])
        a = walk(w, [32, 48, 12], materials=WALKABLE)
        g = Footpaths.roads(w, a)
        self.assertGreater(g.check(a), 1000)
        b = walk(w, [89, 48, 14], materials=WALKABLE)
        self.assertEqual(g.check(b), len(a.xyz))
        i, j = g.at([[71, 31, 12], [71, 49, 12]])
        self.assertEqual(g.steps[i, 1], -1)
        self.assertNotEqual(g.steps[j, 1], -1)

    def test_tour_can_resolve_a_hop_tie(self):
        a = np.ones((5, 5))
        a[0, 1] = 8.0
        a[0, 2] = 9.0
        routes = visits(a)
        self.assertEqual(len(routes), 6)
        self.assertEqual(min(routes)[1][1], 3)

    def test_crossing_keeps_same_bridge_ends(self):
        a = plan_city(211, grade=False)
        b = plan_city(211)
        self.assertTrue(list(crossings(a.road, a.graph.edges)))
        self.assertTrue(b.stats["flyovers"])
        np.testing.assert_array_equal(a.sites[:, :2], b.sites[:, :2])
        for old, road, (i, j) in zip(a.road, b.road, b.graph.edges):
            # The first and last five samples extend into each threshold.
            np.testing.assert_array_equal(road.points[:, :2], old.points[:, :2])
            mouth = np.array([b.entrance(i, j), b.entrance(j, i)])
            delta = road.points[[0, -1]] - mouth
            np.testing.assert_allclose(delta[:, 2], 0.0, atol=1.0e-7)
            np.testing.assert_allclose(np.linalg.norm(delta[:, :2], axis=1), 5.0, atol=1.0e-5)

    def test_a_dry_side_of_a_roof_is_not_hidden_by_a_tree_behind_it(self):
        x, z = np.mgrid[64:161:5, 64:161:5]
        q = np.c_[x.ravel(), np.full(x.size, 112), z.ravel()]
        before, behind = Window(q, (0, 0)).cost(np.array([[112, 31, 112], [112, 208, 112]], float))
        self.assertGreater(before, 0.82)
        self.assertEqual(behind, 0.0)

    def test_equal_wood_acceptance_protects_worst_joint(self):
        r = dict(
            bound=dict(energy=100.0, water=11.0, worst=4.0, ties=0),
            brace=dict(energy=65.0, water=11.0, worst=4.1, ties=1),
        )
        self.assertEqual(choose(r), "bound")
        r["brace"]["worst"] = 3.9
        self.assertEqual(choose(r), "brace")

    def test_rotor_needs_clearance_between_blades(self):
        w = stage(352)
        u = Wind(np.array([153.0, 151.0, 184.0]), np.array([0.0, -1.0, 0.0]), 94.0, 4, 0.2)
        w.stamp(np.ones((2, 2, 2), "u1"), [211, 153, 231])
        self.assertEqual(space(w, u), 8)
        self.assertEqual(u.wheel().finish().place(w, 0, "check"), 0)
        self.assertGreater(len(u.reserve()), 400)

    def test_real_landing_repairs(self):
        cases = {
            44: (6, "Showcase"),
            73: (2, "Counter"),
            140: (6, "landing"),
            165: (11, "landing"),
            223: (0, "landing"),
            229: (3, "landing"),
            237: (5, "landing"),
            337: (1, "landing"),
            345: (0, "stair"),
        }
        for seed, (idx, kind) in cases.items():
            with self.subTest(seed=seed):
                m = plan_city(seed)
                layer = stage(1024)
                events = []
                site = build(m.plots[idx], layer, [512, 512, 256], repairs=events)
                site, changed = clear_landing(layer, site)
                if changed:
                    events.append(changed)
                self.assertEqual(len(blocked(layer, site)), 0)
                self.assertTrue(events)
                self.assertEqual(events[0]["item"], kind)
                self.assertTrue(all(s.check(layer) == (0, True) for s in site.stalls))
