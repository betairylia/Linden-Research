from collections import Counter
from itertools import combinations
import json
import unittest
from math import dist, hypot
from time import perf_counter

from environment import make_site
from planners.growth import plan
from schema import PROGRAMS


def check_growth(site, program, layout):
    pods = layout.pods
    assert 2 <= len(pods) <= 4
    centers = [(p.x, p.y) for p in pods] + [site.lift]
    assert len(layout.edges) == len(pods)
    assert set(t for p in pods for t in p.tasks) == set(program.tasks)
    assert sum(len(p.tasks) for p in pods) == len(program.tasks)
    assert program.tasks[0] in pods[0].tasks
    for a, b in program.pairs:
        assert any(a in p.tasks and b in p.tasks for p in pods)
    for i, pod in enumerate(pods):
        assert (0, 19, 22, 26)[len(pod.tasks)] <= pod.r <= 31
        assert site.clear(pod.x, pod.y) >= pod.r + 4
        assert dist(site.lift, centers[i]) >= pod.r + 21
        assert 0 <= pod.rise <= 2 and 2 <= pod.p <= 3.6 and hypot(*pod.lean) <= 8
        assert pod.roof in ("spire", "hood", "bell", "petal")
    for i, j in combinations(range(len(pods)), 2):
        assert dist(centers[i], centers[j]) >= pods[i].r + pods[j].r + 9
    for i, (parent, child) in enumerate(layout.edges):
        assert child == i and -1 <= parent < child and (parent == -1) == (child == 0)
        a, b = centers[parent], centers[child]
        for t in range(101):
            q = tuple(u + (v - u) * t / 100 for u, v in zip(a, b))
            assert site.clear(*q) >= 8
            for j, p in enumerate(pods):
                if j not in (parent, child):
                    assert dist(q, centers[j]) >= p.r + 7
    json.dumps(layout.notes)


def sweep(count):
    shapes, retries = Counter(), Counter()
    timings = []
    sites = ("tree", "co", "cliff", "flower", "cave")
    for seed in range(1, count + 1):
        for kind in sites:
            site = make_site("tree", seed, True) if kind == "co" else make_site(kind, seed)
            for name, program in PROGRAMS.items():
                start = perf_counter()
                layout = plan(site, program, seed)
                timings.append(perf_counter() - start)
                try:
                    check_growth(site, program, layout)
                    if seed <= 6:
                        assert plan(site, program, seed) == layout
                except AssertionError:
                    print(kind, seed, name, layout)
                    raise
                retries[layout.notes["attempts"]] += 1
                shapes[name, tuple(i for i, j in layout.edges)] += 1
    return shapes, retries, timings


class TestGrowth(unittest.TestCase):
    def test_sweep(self):
        shapes, retries, _ = sweep(6)
        self.assertEqual(sum(retries.values()), 6 * 5 * len(PROGRAMS))
        self.assertEqual({parents for _, parents in shapes}, {(-1, 0), (-1, 0, 0), (-1, 0, 1)})

    def test_no_clearance(self):
        site = make_site("tree", 1)
        site.field[:] = 0
        with self.assertRaisesRegex(ValueError, "No clear ground"):
            plan(site, PROGRAMS["inn"], 1)

    def test_isolated_lift(self):
        site = make_site("tree", 1)
        site.field[:, :132] = 0
        with self.assertRaisesRegex(ValueError, "Growth stalled"):
            plan(site, PROGRAMS["inn"], 1)


if __name__ == "__main__":
    import sys

    shapes, retries, timings = sweep(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    print(shapes)
    print("attempts", retries, "avg ms", 1000 * sum(timings) / len(timings), "max ms", max(timings) * 1000)
