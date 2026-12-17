"""Checks for the volume, the moving pilot boat and the rock deposition."""

from unittest import TestCase

import numpy as np
from scipy import ndimage as nd

from linden.actors import rotation
from linden.obstacles import probe, projections
from linden.palette import palette
from linden.reef.fairway import Envelope
from linden.reef.shingle import clasts, dredge
from linden.reef.skiff import Passage, boat
from linden.reef.water import Spring, ocean
from linden.world import World
from studies.headland import example


class Approach(TestCase):
    def test_moving_cube(self):
        w = World(96)
        w.add(palette("lagoon"))
        w.stamp(np.array([[[192, 143]]], np.uint8), [51, 50, 49])
        d = rotation(2, np.pi * 0.25)[0]
        for x, margin, kind in [(49.81, 0.0, "hit"), (49.75, 0.076, "near"), (49.75, 0.005, "clear")]:
            self.assertEqual(probe(w, np.array([[x, 50, 50]]), d, margin)[0], kind)
        self.assertEqual(probe(w, np.array([[51.0, 50.0, 49.0]]), d, 0.0)[0], "near")
        for a in np.linspace(0, np.pi * 2, 16):
            turn = rotation(2, a)[0]
            extent = (np.abs(turn[:, 0]).sum() + 1.0) * 0.5
            self.assertAlmostEqual(projections([extent, 0.0, 0.0], turn), 0.0)

    def test_sail_attachment_and_static_pose(self):
        g = example(1)
        voyage = Passage.follow(g)
        for mast in (29, 34, 56):
            self.assertEqual(nd.label(boat(mast).a)[1], 1)
            for t in (0.0, 0.3, 0.5, 0.888, 1.0):
                part = voyage.at(t, mast)
                self.assertEqual(nd.label(part.a)[1], 1)
        with self.assertRaises(ValueError):
            voyage.pose(1.01)

    def test_hanging_boulder(self):
        a = np.zeros((6, 7, 8), np.uint8)
        # A vertical pile, a stone laid across a void, a third stone
        # resting on the span, and an unrelated stone at the edge.
        ijk = np.array(
            [[1, 1, 0], [1, 1, 1], [1, 1, 2], [2, 1, 2], [3, 1, 2], [1, 1, 3], [1, 1, 4], [4, 1, 0]]
        )
        log = np.c_[np.ravel_multi_index(ijk.T, a.shape), [1, 1, 2, 2, 2, 3, 3, 4]]
        channel = np.zeros(a.shape[:2], bool)
        channel[3, 1] = True
        points = clasts(a, log, channel, 4, 3)
        np.testing.assert_array_equal(np.column_stack(points), ijk[2:7])

    def test_draught_and_inventory(self):
        g = example(4)
        q = g.chart()
        spring = Spring(g, q)
        spring.channel(q)
        Envelope.fit(g, 56).apply(g, q)
        p, fall, log = g.rock(q, record=True)
        self.assertEqual(fall["lost"], 0)
        self.assertEqual(fall["dropped"], len(np.unique(log[:, 0])))
        before = np.bincount(p.a.ravel())
        self.assertGreater(dredge(g, p, q, log), 0)
        np.testing.assert_array_equal(before, np.bincount(p.a.ravel()))
        spring.carve(p)
        ocean(g, p)
        stage = World(1920)
        p.place(stage, stage.add(palette("lagoon")))
        spring.paint().draw(stage)
        path = Passage.follow(g)
        self.assertEqual(path.audit(stage, 56)["state"], "clear")
        self.assertEqual(path.audit(stage, 79)["state"], "hit")
        self.assertEqual(len(stage.pieces()), 1)
