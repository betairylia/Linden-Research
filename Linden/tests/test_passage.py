import unittest
import numpy as np

from linden.volume import Canvas
from linden.passage import walk


class WalkTests(unittest.TestCase):
    def setUp(self):
        self.c = Canvas()
        self.c.box((4, 4, 22), (66, 10, 22), 54)
        self.start = (9, 7, 22)
        self.end = (60, 7, 22)

    def test_only_complete_footprints(self):
        v = walk(self.c, self.start)
        self.assertEqual(v.nearest(self.end)[1], 0)
        self.assertEqual(set(v.xyz[:, 1]), {7})
        self.assertEqual(len(v.xyz), 57)
        self.assertTrue(np.all(v.xyz[:, 2] == 22))
        i, d = v.nearest(self.end)
        p = v.path(i)
        self.assertEqual(len(p), 52)
        self.assertTrue(np.all(p[0] == self.start) and np.all(p[-1] == self.end))
        # No walking across a missing support underneath the side of a foot.
        self.c.a[27, 4, 22] = 0
        self.assertGreater(walk(self.c, self.start).nearest(self.end)[1], 30)

    def test_overhead(self):
        # Exactly 18 clear voxels pass. One lower lintel fails.
        self.c.box((34, 4, 41), (39, 10, 43), 44)
        self.assertEqual(walk(self.c, self.start).nearest(self.end)[1], 0)
        self.c.a[35, 4, 40] = 44
        self.assertGreater(walk(self.c, self.start).nearest(self.end)[1], 20)
        self.assertEqual(walk(self.c, self.start, height=17).nearest(self.end)[1], 0)

    def test_stairs_and_material_filter(self):
        self.c.box((27, 4, 23), (66, 10, 24), 45)
        end = (60, 7, 24)
        self.assertEqual(walk(self.c, self.start).nearest(end)[1], 0)
        self.assertGreater(walk(self.c, self.start, materials=[54]).nearest(end)[1], 20)
        self.assertGreater(walk(self.c, self.start, step=1).nearest(end)[1], 20)
        self.assertEqual(walk(self.c, end).nearest(self.start)[1], 0)
        self.assertGreater(walk(self.c, end, step=1).nearest(self.start)[1], 12)

    def test_multiple_levels(self):
        self.c.box((4, 4, 49), (66, 10, 49), 54)
        high = (60, 7, 49)
        self.assertEqual(walk(self.c, self.start).nearest(high)[1], 27)
        self.assertEqual(walk(self.c, high).nearest(self.start)[1], 27)

    def test_no_floor_or_head_space(self):
        v = walk(self.c, (30, 15, 22))
        self.assertEqual(v.xyz.shape, (0, 3))
        self.assertEqual(v.nearest(self.start)[0], None)
        self.c.box((4, 4, 31), (12, 5, 36), 44)
        self.assertEqual(len(walk(self.c, self.start).xyz), 0)


if __name__ == "__main__":
    unittest.main()
