"""Checks on sheets folded through space and on clipped subvolumes."""

from unittest import TestCase

import numpy as np
from scipy import ndimage as nd

from linden.fabric import fabric, silk
from linden.ink import Patch


class Cloth(TestCase):
    def setUp(self):
        self.points = np.array(
            [
                [[-3.0, 11.0, -3.1], [-3.0, 9.0, 16.0]],
                [[6.5, 12.2, -3.0], [6.0, 14.0, 16.0]],
                [[14.0, 10.0, -5.0], [14.0, 8.0, 17.0]],
                [[14.0, -6.0, -5.0], [14.0, -7.0, 18.0]],
            ]
        )

    def test_axes(self):
        ref = fabric(self.points, 122)
        self.assertEqual(nd.label(ref.a)[1], 1)
        self.assertTrue(np.all(ref.a[2:-2, :, 4:-4].any(axis=1)))
        for axes in [(1, 0, 2), (2, 1, 0), (1, 2, 0)]:
            changed = fabric(self.points[..., axes], 122)
            np.testing.assert_array_equal(changed.low, ref.low[list(axes)])
            np.testing.assert_array_equal(changed.a, ref.a.transpose(axes))

    def test_cut(self):
        ref = fabric(self.points, [46, 73])
        corner = ref.low + [5, 4, 3]
        part = Patch.blank(corner, corner + 10)
        fabric(self.points, [46, 73], target=part)
        np.testing.assert_array_equal(ref.a[5:15, 4:14, 3:13], part.a)
        self.assertTrue({46, 73}.issubset(set(np.unique(ref.a))))

    def test_degenerate(self):
        data = np.zeros((3, 3, 3))
        data[2, :, 2] = 18
        tape = fabric(data, 121)
        self.assertTrue(np.all(tape.a[1, 1, 1:-1] == 121))
        for r in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                fabric(data, 12, r)
        self.assertTrue((silk()[120:140, 3] == 255).all())
