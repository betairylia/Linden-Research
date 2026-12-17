"""Run from Sylva with python -m unittest planners.search_test."""

from itertools import combinations
from math import dist
import unittest

import numpy as np

from environment import make_site
from planners.search import plan
from schema import PROGRAMS


class TestSearch(unittest.TestCase):
    def check_layout(self, site, program, seed):
        layout = plan(site, program, seed)
        pods = layout.pods
        self.assertEqual(layout, plan(site, program, seed))
        self.assertCountEqual((task for p in pods for task in p.tasks), program.tasks)
        self.assertIn(program.tasks[0], pods[0].tasks)
        for pair in program.pairs:
            self.assertTrue(any(set(pair) <= set(p.tasks) for p in pods))
        centers = [(p.x, p.y) for p in pods] + [site.lift]
        for i, pod in enumerate(pods):
            self.assertGreaterEqual(site.clear(*centers[i]), pod.r + 4)
            self.assertGreaterEqual(dist(centers[i], site.lift), pod.r + 21)
            self.assertGreaterEqual(pod.r, {1: 19, 2: 22, 3: 26}[len(pod.tasks)])
        for i, j in combinations(range(len(pods)), 2):
            self.assertGreaterEqual(dist(centers[i], centers[j]), pods[i].r + pods[j].r + 9)
        connected = {-1}
        for i, j in layout.edges:
            self.assertIn(i, connected)
            connected.add(j)
            x, y = np.rint(np.linspace(centers[i], centers[j], 240)).astype(int).T
            self.assertGreaterEqual(site.field[x, y].min(), 7)
        self.assertEqual(connected, set(range(-1, len(pods))))
        return len(pods)

    def test_sweep(self):
        for job in ("smith", "inn", "post"):
            program = PROGRAMS[job]
            sizes = set()
            for kind in ("tree", "co", "flower", "cliff", "cave"):
                for seed in range(1, 7):
                    with self.subTest(job=program.kind, kind=kind, seed=seed):
                        site = make_site("tree" if kind == "co" else kind, seed, kind == "co")
                        sizes.add(self.check_layout(site, program, seed))
            self.assertEqual(sizes, {2, 3})

    def test_rush(self):
        """The weighted objective should respond to a change in forge traffic."""
        adjacent = {"smith": 0, "rush": 0}
        for seed in range(1, 7):
            site = make_site("tree", seed)
            self.check_layout(site, PROGRAMS["rush"], seed)
            for job in adjacent:
                layout = plan(site, PROGRAMS[job], seed)
                adjacent[job] += any({"forge", "anvil"} <= set(p.tasks) for p in layout.pods)
        self.assertGreater(adjacent["rush"], adjacent["smith"])

    def test_no_clearance(self):
        site = make_site("tree", 1)
        site.field[:] = 0
        with self.assertRaisesRegex(ValueError, "exhausted"):
            plan(site, PROGRAMS["inn"], 1)
