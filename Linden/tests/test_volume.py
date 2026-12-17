"""Moving cameras can skip empty bricks without losing thin parts."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from linden.palette import palette
from linden.volume import BUILD, Canvas


class TrackTest(TestCase):
    def test_poses_do_not_accumulate(self):
        w = Canvas()
        w.box([155, 148, 167], [195, 175, 203], 76)
        colors = palette("lagoon")
        shots = [(0, 9, 192, 192, 185, 250)] * 4
        scan = np.zeros_like(w.a, dtype=bool)
        scan[203:252, 94:142, 188:235] = 1
        pose = np.flatnonzero(scan)
        cut = np.flatnonzero(w.a)
        frames = [([], 0), (pose, 92), (cut, 0), ([], 0)]
        with TemporaryDirectory(dir=BUILD) as tmp:
            dest = Path(tmp) / "moving.rgb"
            w.track(dest, colors, shots, size=128, spp=1, mode="materials", poses=frames, timeout=15)
            images = np.fromfile(dest, np.uint8).reshape(4, 128, 128, 3)
            np.testing.assert_array_equal(images[0], images[3])
            self.assertTrue(np.any(images[1] == 92))
            self.assertFalse(np.any(images[2]))
            self.assertTrue(np.any(images[3] == 76))

    def test_directions_on_and_across_brick_edges(self):
        w = Canvas()
        w.box((55, 104, 104), (201, 160, 232), 10)
        w.oval((204, 216, 106), (105, 55, 81), 130)
        w.line([95, 120, 140], [304, 264, 280], 1.4, 174)
        cameras = [(0, 0), (0, 90), (-90, 30), (180, 27), (49, 62), (-21, 13)]
        shots = [(a, b, 192, 192, 176, 384) for a, b in cameras]
        with TemporaryDirectory(dir=BUILD) as tmp:

            def render(reference):
                dest = Path(tmp) / "raw.rgb"
                env = os.environ.copy()
                env.pop("LINDEN_REFERENCE", None)
                if reference:
                    env["LINDEN_REFERENCE"] = "1"
                w.track(
                    dest, palette("lagoon"), shots, size=120, spp=1, mode="materials", timeout=15, env=env
                )
                return np.fromfile(dest, np.uint8).reshape(len(shots), 120, 120, 3)

            fast, reference = render(False), render(True)
        for view, a, b in zip(cameras, fast, reference):
            # Exact corner hits can choose either neighboring voxel.
            self.assertLess(np.any(a != b, axis=-1).mean(), 0.0005, view)
            self.assertTrue(a.any())
