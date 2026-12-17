"""End-to-end transfer through the wharf, lift, market and airship."""

from unittest import TestCase

import numpy as np

from linden.ferry import WALKABLE
from linden.passage import walk
from linden.port.grove import Nursery, overlap
from linden.port.salon import build
from linden.port.terminal import Terminal, fill_columns


class Passenger(TestCase):
    def test_dependencies(self):
        # Same branch geometry. The ticket and tea sleeves need a higher roof.
        from studies.concourse import layout

        with self.assertRaisesRegex(ValueError, "tea"):
            build(layout(1, 0, fit_height=False))
        a = build(layout(1, 0))
        b = build(layout(1, 1))
        c = build(layout(1, 2))
        self.assertIn("tea", a.kiosks)
        self.assertNotIn("tea", c.kiosks)
        self.assertGreater(a.tower["base"][0], b.tower["base"][0])
        self.assertFalse(np.array_equal(a.bearings, b.bearings))

    def test_guards_close_only_occupied_columns(self):
        for axis in range(3):
            q = np.array([[0, 0, 0], [-2, -2, -2], [3, 3, 3], [-2, -2, -2]])
            q[0, axis] = -7
            last = q[0].copy()
            last[axis] = 2
            r = fill_columns(np.vstack([q, last]), axis)
            self.assertEqual(len(r), 12)
            self.assertTrue((last == r).all(axis=1).any())

    def test_elbows_and_both_landings(self):
        scene = Terminal()
        nursery = Nursery(scene)
        host = nursery.train(1)
        net = host.net
        np.testing.assert_allclose(net.wood(host.initial), net.wood(host.design.radius))
        tree = host.art()
        self.assertFalse(overlap(tree, scene.static(pier=True)))
        self.assertFalse(scene.dock.span.overlaps(tree, scene.dock.offset))
        scene.install(tree)
        host.attach(tree)
        record = scene.audit(tree, rotations=12)
        self.assertEqual(record["lift"], dict(positions=277, motion=0, passenger=0, cabin=True))
        self.assertTrue(all(k and k > 0 for k in record["steps"].values()))
        self.assertFalse(any(record["clearance"].values()))
        d = record["dock"]
        self.assertIsNone(d["closed"]["steps"])
        self.assertIsNone(d["lowered"]["steps"])
        self.assertGreater(d["open"]["returnSteps"], 0)
        self.assertEqual(d["approach"], 0)
        self.assertEqual(d["propeller"]["contacts"], 0)
        scene.lift.put(tree, scene.lift.span)
        scene.dock.arrive(tree)
        self.assertEqual(len(tree.pieces()), 1)
        p = scene.layout()
        self.assertEqual(walk(tree, p["desk"], materials=WALKABLE).nearest(p["upper"])[1], 0.0)
