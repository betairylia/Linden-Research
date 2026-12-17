"""A boarding call has physical and logical prerequisites."""

import unittest
from types import SimpleNamespace

import numpy as np

from linden.palette import palette
from linden.port.ticket import coupon
from linden.port.travel import Deck
from linden.world import World
from studies.admission import Permit


class Boarding(unittest.TestCase):
    def test_gate(self):
        a = SimpleNamespace(keys={"tickets": np.array([1, 1, 4]), "desk": np.array([7, 6, 7])})
        k = Permit(13)
        self.assertFalse(k.issue(a, [3, 4, 4]))
        self.assertLess(k.command(1, 1), 0.8)
        self.assertFalse(k.cross(1, 1, 1))
        self.assertTrue(k.issue(a, [1, 1, 4]))
        self.assertFalse(k.issue(a, [1, 1, 4]))
        self.assertFalse(k.submit(a, [7, 6, 7]))
        self.assertEqual(k.command(0.99, 1), 0)
        self.assertEqual(k.command(1, 1), 1)
        self.assertFalse(k.cross(1, 0.99, 1))
        self.assertFalse(k.cross(1, 1, 0.99))
        self.assertTrue(k.cross(1, 1, 1))
        self.assertTrue(k.submit(a, [7, 6, 7]))
        self.assertFalse(k.submit(a, [7, 6, 7]))

    def test_engraving(self):
        a = coupon(3)
        b = coupon(4)
        self.assertGreater(np.count_nonzero(a.a != b.a), 20)
        self.assertTrue(np.array_equal(a.a[:45], b.a[:45]))
        self.assertRaises(ValueError, coupon, 100)

    def test_smooth_route(self):
        w = World(128)
        w.add(palette("lagoon"))
        w.stamp(np.full((112, 112, 5), 53, "u1"), [8, 8, 8])
        w.stamp(np.full((5, 67, 22), 41, "u1"), [58, 34, 13])
        p, q = [23, 52, 12], [98, 52, 12]
        deck = Deck(w, p)
        lane = deck.path(p, q)
        self.assertGreater(lane.length, 78)
        np.testing.assert_allclose(lane.at(0), p)
        np.testing.assert_allclose(lane.at(1), q)
        self.assertGreaterEqual(deck.index(lane.at(np.linspace(0, 1, 2048))).min(), 0)
