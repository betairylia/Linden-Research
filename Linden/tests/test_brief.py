from collections import Counter
from unittest import TestCase

import numpy as np
from scipy.ndimage import label

from linden.brief import KIT, corpus, request
from linden.fixtures import ART, asset, visitor
from linden.siting import Siting, Site
from linden.volume import N


class BriefTests(TestCase):
    def test_rotated_fine_details(self):
        from studies.stamps import measure

        rng = np.random.default_rng(55)
        for name in ("Shelf", "Anvil", "Garden", "Desk"):
            split = 0
            for a in np.linspace(0.0, 2 * np.pi, 97):
                t = dict(role=name, socket=[*rng.uniform(180, 181, 2), 45], look=[np.cos(a), np.sin(a)])
                info = measure(t)
                split += int(info["split"])
                self.assertEqual(0, info["remaining"])
                self.assertEqual(0, info["replaced"])
            self.assertGreater(split, 0)

    def test_compiler_archive(self):
        for name in ["smith", "clinic"]:
            rows = corpus(name)
            self.assertEqual(512, len(rows))
            graphs = [request(seed, name) for seed in range(512)]
            for g in graphs:
                self.assertEqual(len(g.ids), len(g.nodes))
                self.assertEqual(len(set(g.ids)), len(g.nodes))
                self.assertEqual(g.nodes[:2], ("Entrance", "Counter"))
                if name == "smith":
                    self.assertEqual(g.nodes[2:5], ("Anvil", "Furnace", "Bellows"))
                # Every new socket is connected to the entrance component.
                for j in range(1, len(g.nodes)):
                    self.assertTrue(any(b == j and a < j for a, b in g.edges))
            counts = Counter(len(g.nodes) for g in graphs)
            if name == "smith":
                self.assertTrue(counts[5] and counts[10])
                self.assertTrue(any("Showcase" not in g.nodes for g in graphs))
                self.assertTrue(any(len(g.edges) >= len(g.nodes) + 1 for g in graphs))

    def test_asset_reservations(self):
        for key in ART:
            with self.subTest(role=key):
                g = KIT[key]
                a = asset(key)
                self.assertEqual(a.shape, (g.half * 2 + 1, g.back * 2 + 1, g.height))
                self.assertEqual(label(a)[1], 1)
                self.assertTrue(a[:, :, 0].any())
        x, y = np.ogrid[-3:4, -3:4]
        self.assertFalse(visitor()[np.hypot(x, y) > 3].any())
        self.assertEqual(label(visitor())[1], 1)

    def test_deterministic_fit(self):
        free = np.full((N, N), N, np.float32)
        g = request(23)
        s = Site(np.array([192.0, 233.0]), 78, free, free)
        a = Siting(g, s, 99).fit(count=7, steps=28)
        b = Siting(g, s, 99).fit(count=7, steps=28)
        self.assertEqual(a.records(78), b.records(78))
        self.assertEqual([r["id"] for r in a.records(78)["anchors"]], list(g.ids))
