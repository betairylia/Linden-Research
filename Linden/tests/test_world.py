"""Street volumes and camera moves keep the samples of individual models."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from linden.ink import Pens
from linden.palette import palette
from linden.passage import walk
from linden.volume import BUILD, Canvas
from linden.world import World, eye


class Compositing(TestCase):
    def setUp(self):
        self.w = World(96)
        self.blue = self.w.add(palette("lagoon"))
        self.red = self.w.add(palette("oxblood"))
        self.block = np.ones((67, 58, 35), np.uint8) * 4

    def test_voxel_order_and_boundaries(self):
        rng = np.random.default_rng(145)
        a = rng.integers(1, 256, (67, 58, 35), dtype=np.uint8)
        a[::3] = 0
        w = self.w
        self.assertEqual(w.add(palette("oxblood")), self.red)
        w.stamp(a, (29, 5, 31), self.red)
        oracle = np.zeros((96,) * 3, np.uint16)
        oracle[29:, 5:63, 31:66] = np.where(a, 256 + a.astype(np.uint16), 0)
        np.testing.assert_array_equal(oracle, w.patch((0, 0, 0), (96,) * 3))
        pts = rng.integers(0, 96, size=(8192, 3))
        np.testing.assert_array_equal(w.sample(pts), oracle[tuple(pts.T)])
        with TemporaryDirectory(dir=BUILD) as d:
            f = Path(d) / "sample.lnd"
            w.native_file(f)
            read = World.read(f)
            np.testing.assert_array_equal(read.banks, w.banks)
            np.testing.assert_array_equal(read.patch((0, 0, 0), (96,) * 3), oracle)
            g = Path(d) / "other.lnd"
            read.native_file(g)
            self.assertEqual(f.read_bytes(), g.read_bytes())
            with f.open("ab") as t:
                t.write(b"extra")
            with self.assertRaises(ValueError):
                World.read(f)
            f.write_bytes(g.read_bytes()[:-5])
            with self.assertRaises(ValueError):
                World.read(f)

    def test_no_partial_stamp_on_failure(self):
        w = self.w
        p = (26, 17, 28)
        w.stamp(self.block, p, self.blue, mode="strict")
        before = w.patch([0] * 3, [96] * 3)
        self.assertEqual(w.stamp(self.block, (0, 0, 0), self.red, "check"), 41 * 41 * 7)
        with self.assertRaises(ValueError):
            w.stamp(self.block, (0, 0, 0), self.red, "strict")
        with self.assertRaises(IndexError):
            w.stamp(self.block, (30, 0, 0))
        with self.assertRaises(IndexError):
            w.stamp(self.block, (0, -1, 0))
        np.testing.assert_array_equal(before, w.patch([0] * 3, [96] * 3))
        w.stamp(self.block, [0] * 3, self.red, "under")
        np.testing.assert_array_equal(w.sample([[0, 0, 0], p]), [260, 4])
        w.stamp(self.block * 0, [0] * 3, self.red, "overwrite")
        np.testing.assert_array_equal(w.sample([[0, 0, 0], p, [90, 62, 59]]), [0, 0, 4])
        w.stamp(before, (0, 0, 0), None, "overwrite")
        np.testing.assert_array_equal(before, w.patch([0] * 3, [96] * 3))

    def test_sparse_large_address(self):
        w = World(4096)
        w.add(palette("iris"))
        w.stamp(np.full((3, 3, 3), 255, np.uint8), (4093,) * 3)
        self.assertEqual(len(w.tiles), 1)
        b = next(w.blocks())
        self.assertEqual(b["key"][0], 512**3 - 1)
        self.assertEqual(w.sample([[4095] * 3])[0], 255)
        np.testing.assert_array_equal(w.pieces(), [[27, 4093, 4093, 4093, 4093, 4095]])

    def test_world_brush_matches_box(self):
        from linden.ink import Patch

        rng = np.random.default_rng(7749)
        p = Pens()
        p.stamps(
            np.c_[
                rng.uniform(-5, 100, (2100, 3)),
                rng.uniform(0.1, 12, (2100, 3)),
                rng.choice([0, -116, 232, 7, 39, 255], 2100),
            ]
        )
        a = Patch.blank([0] * 3, [96] * 3)
        p.add_to(a)
        with self.assertRaises(IndexError):
            p.draw(self.w, self.red)
        p.draw(self.w, self.red, clip=True)
        arr = self.w.patch((0, 0, 0), (96,) * 3)
        np.testing.assert_array_equal(a.a, arr & 255)
        np.testing.assert_array_equal(a.a > 0, arr >> 8)

    def test_sparse_islands(self):
        from scipy import ndimage as nd

        w = self.w
        self.assertEqual(w.pieces().shape, (0, 6))
        rng = np.random.default_rng(821)
        a = rng.choice([0, 4, 44], (96,) * 3, p=[0.67, 0.249, 0.081]).astype("u1")
        # Complete vertical runs touch three blocks. End faces cannot wrap.
        a[:3, 20:27] = 44
        a[-1, 25] = 4
        w.stamp(a, (0, 0, 0), self.red)
        for group in (None, [4], [44]):
            mask = a > 0 if group is None else a == group[0]
            label, n = nd.label(mask)
            data = w.pieces(group)
            self.assertEqual(n, len(data))
            sizes = np.bincount(label.ravel())
            where = label[tuple(data[:, 1:4].T)]
            self.assertEqual(n, len(set(where)))
            self.assertNotIn(0, where)
            np.testing.assert_array_equal(data[:, 0], sizes[where])
            z = np.nonzero(mask)[2]
            lo = np.full(n + 1, 97)
            hi = np.zeros(n + 1, int)
            ids = label[mask]
            np.minimum.at(lo, ids, z)
            np.maximum.at(hi, ids, z)
            np.testing.assert_array_equal(data[:, 4], lo[where])
            np.testing.assert_array_equal(data[:, 5], hi[where])


class WorldTrack(TestCase):
    def test_same_walk_on_several_tiles_at_large_addresses(self):
        w = World(4096)
        v = Canvas()
        v.box([12, 46, 166], [212, 96, 170], 41)
        for j in range(24):
            v.box([210 + j * 6, 46, 162 + 2 * j], [216 + j * 6, 96, 170 + 2 * j], 54)
        v.box([137, 58, 171], [161, 79, 260], 47)
        v.box([191, 78, 171], [253, 85, 184], 54)
        v.box([120, 45, 187], [124, 65, 193], 45)
        v.box([294, 58, 199], [316, 79, 217], 239)
        offset = np.array([3628, 1821, 2262])
        w.add(palette("iris"))
        w.stamp(v.a, offset, w.add(palette("lagoon")))
        origin = np.array([20, 67, 170])
        options = dict(materials=[41, 47, 54])
        r = walk(v, origin, **options)
        s = walk(w, origin + offset, **options)
        np.testing.assert_array_equal(s.xyz, r.xyz + offset)
        np.testing.assert_array_equal(s.parent, r.parent)
        self.assertGreater(len(s.xyz), 10000)
        self.assertEqual(s.nearest(offset + [345, 67, 216])[1], 0)

    def test_freehand_batch_in_rectangular_bounds(self):
        a = Canvas()
        b = Pens()
        for w in (a, b):
            w.oval([14, 52, 119], [9, 5, 27], 243)
            w.tube([[10, 60, 71], [140, 91, 118], [292, 53, 138]], 2.77, 52)
            w.line([60, 80, 92], [130, 57, 97], 5.2, -128)
            w.oval([295, 54, 139], 7, 0)
        patch = b.finish()
        v = Canvas()
        v.a[tuple(slice(lo, hi) for lo, hi in zip(patch.low, patch.stop))] = patch.a
        self.assertTrue(np.array_equal(a.a, v.a))

    def test_camera_inside_a_street(self):
        w = World(1024)
        w.add(palette("lagoon"))
        b = w.add(palette("oxblood"))
        wall = np.full((21, 3, 21), 4, np.uint8)
        w.stamp(wall, (897, 710, 304), b)
        target = (907.5, 710, 314.5)

        def observe(y):
            return np.asarray(w.look((907.5, y, 314.5), target, 90, mode="identity", size=(101, 101)))

        a = observe(670)
        np.testing.assert_array_equal(a[50, 50], [4, b, 40])
        self.assertEqual(np.count_nonzero(a[50, :, 0]), 27)
        near = observe(690)
        self.assertEqual(np.count_nonzero(near[50, :, 0]), 53)
        with self.assertRaises(ValueError):
            eye(target, target)
        with self.assertRaises(ValueError):
            eye(target, (0, 0, 0), 180)

    def test_materials_match_single_canvas(self):
        w = World(384)
        canvas = Canvas()
        canvas.box((55, 104, 104), (201, 160, 232), 10)
        canvas.oval((204, 216, 106), (105, 55, 81), 130)
        canvas.line([95, 120, 140], [304, 264, 280], 1.4, 174)
        canvas.line([24, 172, 174], [202, 38, 165], 1.1, 236)
        colors = palette("lagoon")
        w.add(palette("dawn"))
        w.stamp(canvas.a, (0, 0, 0), w.add(colors))
        shots = [
            (a, b, 192, 192, 176, 384)
            for a, b in [(0, 0), (0, 90), (-90, 30), (180, 27), (49, 62), (-21, 13)]
        ]
        with TemporaryDirectory(dir=BUILD) as d:
            f = Path(d) / "scene.rgb"
            cache = f.with_suffix(".lnd")
            w.native_file(cache)
            for mode in ["materials", "portrait"]:
                canvas.track(f, colors, shots, size=(224, 160), spp=1, mode=mode, timeout=15)
                baseline = f.read_bytes()
                w.track(f, shots, size=(224, 160), spp=1, mode=mode, timeout=15, cache=cache)
                self.assertTrue(baseline == f.read_bytes(), mode)

    def test_moving_part_crosses_an_empty_tile(self):
        w = World(640)
        for theme in ["lagoon", "oxblood"]:
            w.add(palette(theme))
        part = np.full((36, 28, 56), 4, np.uint8)
        p = [490, 210, 300]
        w.stamp(part, p)
        pts = np.argwhere(part) + p
        poses = [
            ([], 0),
            (pts, 260),
            (np.vstack((pts, pts + [58, 0, 0])), np.repeat([0, 260], len(pts))),
            (pts, 0),
            ([], 0),
        ]
        shots = [(0, 6, 524, 230, 320, 130)] * len(poses)
        with TemporaryDirectory(dir=BUILD) as d:
            f = Path(d) / "pose.rgb"

            def see(mode):
                w.track(f, shots, poses=poses, size=(160, 128), spp=1, mode=mode, timeout=15)
                return np.fromfile(f, np.uint8).reshape(-1, 128, 160, 3)

            ids = see("materials")
            np.testing.assert_array_equal(ids[0], ids[1])
            self.assertGreater(np.count_nonzero(ids[2] == 4), 1000)
            self.assertFalse(np.any(ids[3]))
            np.testing.assert_array_equal(ids[0], ids[4])
            colors = see("portrait")
            np.testing.assert_array_equal(colors[0], colors[4])
            self.assertGreater(np.count_nonzero(colors[0] != colors[1]), 1000)
            pixels = ids[0, :, :, 0] == 4
            self.assertGreater(colors[1][pixels][:, 0].mean(), colors[0][pixels][:, 0].mean() + 45)
