"""Render the same geometry as separate moving volumes and as static voxels."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from linden.actors import Body, rotation
from linden.ink import Patch
from linden.palette import palette
from linden.volume import BUILD
from linden.world import World


class Bodies(TestCase):
    def setUp(self):
        self.w = World(160)
        self.w.add(palette("lagoon"))
        self.w.stamp(np.full((129, 132, 2), 32, np.uint8), (12, 11, 13))
        self.part = Patch.blank([-4, -6, 1], [16, 24, 18])
        self.part.a[:12, 3:26, 6:9] = 4
        self.part.a[:10, 20:, 3:16] = 61
        self.part.a[7:18, :8, 5:10] = 130
        self.body = Body.make(self.w, self.part, palette("oxblood"))
        self.frame = (32.48, 17.42, 81, 80, 41, 102.0)
        self.frames = np.array([self.frame] * 2)
        self.offset = [[71, 82, 43], [77, 91, 62]]

    def test_pose_equivalence(self):
        angle = rotation(2, [0.0, np.pi / 2])
        obj = self.body.path(self.offset, angle)

        def run(mode):
            with TemporaryDirectory(dir=BUILD) as d:
                out = Path(d) / "result.rgb"
                self.w.track(out, self.frames, mode=mode, size=(192, 171), spp=2, actors=[obj])
                return np.fromfile(out, "u1").reshape(2, 171, 192, 3)

        ids = run("identity")
        foot = run("blue")
        for j, scene in enumerate(ids):
            control = self.w.copy()
            rot = np.rint(angle[j]).astype(int)
            lo = np.minimum(self.part.low @ rot, (self.part.stop - 1) @ rot)
            control.stamp(np.rot90(self.part.a, j), lo + self.offset[j], 1)
            ref = control.image(
                *self.frame[:2], size=(192, 171), spp=1, frame=self.frame[2:], mode="identity"
            )
            self.assertLess(np.count_nonzero(scene[:, :, :2] != np.asarray(ref)[:, :, :2]), 10)
            self.assertGreater(np.sum(scene[:, :, 1] == 1), 400)
            self.assertGreater(foot[j][scene[:, :, 0] == 130, 0].mean(), 220)

    def test_miniature_matches_full_grid(self):
        coarse = self.body.path(self.offset)
        a = self.part.a
        for k in range(3):
            a = np.repeat(a, 2, axis=k)
        mini = Body.make(self.w, Patch(2 * self.part.low, a), palette("oxblood"))
        fine = mini.path(self.offset, pivot=[-0.5] * 3, pitch=0.5)
        with TemporaryDirectory(dir=BUILD) as d:

            def result(obj):
                path = Path(d) / "pitch.rgb"
                self.w.track(path, self.frames, size=(192, 171), mode="identity", actors=[obj])
                return np.fromfile(path, "u1").reshape(2, 171, 192, 3)

            self.assertLess(np.count_nonzero(result(coarse)[..., :2] != result(fine)[..., :2]), 10)

    def test_interleaved_motion(self):
        obj = self.body.path(self.offset)
        packet = (np.array([[70, 41, 63]]), np.array([111]))
        with TemporaryDirectory(dir=BUILD) as d:
            self.w.track(
                Path(d) / "m.rgb",
                self.frames,
                mode="identity",
                size=(71, 61),
                actors=[obj],
                poses=[packet] * 2,
            )
            bad = self.body.path(self.offset, np.diag([1.0, 1.0, 2.0]))
            with self.assertRaises(ValueError):
                self.w.track(Path(d) / "m.rgb", self.frames, mode="identity", size=(71, 61), actors=[bad])
