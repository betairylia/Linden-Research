import unittest
import numpy as np
from linden.grammar import infer
from linden.topiary import glyph


class DerivationTests(unittest.TestCase):
    def test_graph_initialization_does_not_read_the_two_observations(self):
        t, _ = infer(glyph("T"), 35, 0)
        u, _ = infer(glyph("U"), 35, 0, front=glyph("A"), habit=0.6)
        a, b = t["start"], u["start"]
        np.testing.assert_equal(a.slots, b.slots)
        np.testing.assert_equal(a.tree.xyz, b.tree.xyz)
        np.testing.assert_equal(a.sizes, b.sizes)
        self.assertNotEqual(a.loss, b.loss)

    def test_replay_and_structure(self):
        def roll():
            return infer(glyph("K"), 31, 2000, 0.81, "cool", 0.93, 0.31)

        a, info = roll()
        b, report = roll()
        self.assertEqual(info, report)
        self.assertGreater(info["accepted_resize"], 0)
        self.assertLess(a["best"].loss, a["start"].loss)
        for key, t in a.items():
            np.testing.assert_equal(t.tree.xyz, b[key].tree.xyz)
            self.assertEqual(t.slots[0], 0)
            self.assertTrue(np.all(t.tree.parent[1:] < np.arange(1, len(t.slots))))
            self.assertTrue(np.all(t.slots[t.tree.parent[1:]] == t.slots[1:] // 2))
            self.assertTrue(np.all(t.tree.radius > 0))
            self.assertTrue(np.all(np.isfinite(t.tree.xyz)))

    def test_different_rules_share_the_first_tree_and_both_scores(self):
        samples = []
        for method in ["sample", "climb", "tips", "mh", "cool"]:
            t, s = infer(glyph("N"), 124, 20, 0.8, method, 0.93, 0.31)
            samples.append((t["start"].loss, s["initial_proposals"], len(t["start"].slots)))
        self.assertEqual(len(set(samples)), 1)


if __name__ == "__main__":
    unittest.main()
