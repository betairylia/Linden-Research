"""A braced passenger lift and water landing in spindle coordinates."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..crown.relief import box
from ..ferry import Ferry
from ..hoist import LOW, Shaft, audit, car, drive, rope
from ..ink import Patch, Pens
from ..interlace import pearl
from ..palette import palette
from ..volume import C, Canvas, N


def jetty(w, s):
    """A flared timber landing with an open seaward end and mooring posts."""
    p = Pens()
    x0 = s.x
    y0 = s.y
    k = s.side
    for j in range(13, 99):
        side = 17 + round(13 * np.sin(np.pi * (j - 13) / 85.0) ** 2)
        drift = k * round(10 * np.sin(np.pi * (j - 13) / 85.0) ** 2)
        a = x0 + drift - side
        b = x0 + drift + side
        w.box([a, y0 - j, LOW - 5], [b, y0 - j, LOW - 1], 44)
        w.box([a, y0 - j, LOW], [b, y0 - j, LOW], 52 + (j // 3) % 5)
        w.box([a, y0 - j, LOW], [a + 2, y0 - j, LOW], 45)
        w.box([b - 2, y0 - j, LOW], [b, y0 - j, LOW], 45)
        if j not in (17, 38, 60, 83, 96):
            continue
        for x in (a + 1, b - 1):
            p.line([x, y0 - j, 2], [x, y0 - j, LOW + 5], 2.74, 44)
            p.oval([x, y0 - j, LOW + 3.0], (3.12, 3.12, 1.37), 104)
            if j in (38, 83):
                p.line([x, y0 - j, LOW + 2], [x, y0 - j, LOW + 19], 1.94, 45)
                pearl(p, [x, y0 - j, LOW + 22.0], 0.86)
    # A cargo bollard and two crates sit outside a ten-wide walking lane.
    for i, dx in enumerate([21, 31]):
        x = x0 + dx * k
        y = y0 - 47 - i * 10
        w.box([x - 4, y - 3, LOW + 1], [x + 4, y + 3, LOW + 8], 53 + i * 2)
        for d in (-3, 3):
            w.box([x + d, y - 3, LOW + 1], [x + d, y + 3, LOW + 8], 105)
    for sig in [-1, 1]:
        p.line([x0 + 16 * sig, y0 - 87.0, LOW + 2.0], [x0 + 16 * sig, y0 + 6.0, LOW - 6], 2.46, 44)
    w.stamps(np.concatenate(p.paths))


def stays(w, s):
    """An open lattice, two flying struts below the landing, and the guide posts."""
    p = Pens()
    x, y, z = s.x, s.y, s.top
    for sig in (-1, 1):
        tx = x + sig * 20
        levels = np.linspace(LOW + 12.0, z - 25.0, 1 + round((z - LOW - 37) / 43.0))
        for sy in (-1, 1):
            yy = y + sy * 16.0
            p.line([tx, yy, 5.0], [tx, yy, z - 23.0], 2.61, 43)
            p.line([tx + sig * 1.74, yy, 7.0], [tx + sig * 1.74, yy, z - 25.0], 1.12, 47)
            for i, (a, b) in enumerate(zip(levels[:-1], levels[1:])):
                y1, y2 = (y, yy) if (i + sy) % 2 else (yy, y)
                p.line([tx, y1, a], [tx, y2, b], 1.76, 45)
                p.line([tx, yy, a], [tx, y, a], 1.51, 46)
                p.oval([tx, yy, a], (3.17, 3.17, 1.57), 104)
            p.tube([[tx, yy, z - 48.0], [tx, yy, z - 24.0], [tx, y, z - 9.0]], 2.64, 43)
        # Each brace joins the supporting posts and is trimmed back before
        # the station's precomputed deck. The lift itself has an open back.
        for h in levels[1:-1:2]:
            p.line([tx, y - 17.5, h + 1.0], [tx, y - 20.0, h + 9.0], 1.61, 44)
            pearl(p, [tx, y - 20.0, h + 10.0], 0.8)
        p.line([tx, y + 2.0, z - 45.0], [tx, y + 12.0, z - 16.0], 2.64, 44)
    w.stamps(np.concatenate(p.paths))


class Lift:
    def __init__(self, upper, theme="juniper", side=1, base=17):
        self.upper = np.asarray(upper, int)
        h = int(self.upper[2]) - base
        if not 96 < h <= N - 80:
            raise ValueError("Lift travel outside local prefab range")
        self.shaft = s = Shaft(C, C, side, h, np.zeros((2, 2)), 0.0)
        self.offset = self.upper - [C, C, h]
        self.lower = self.offset + [C, C, LOW]
        self.shore = self.lower + [0, -87, 0]
        self.theme = theme
        w = Canvas()
        jetty(w, s)
        stays(w, s)
        drive(w, s)
        car(w, s)
        rope(w, s)
        self.audit = audit(w, s)
        b = SimpleNamespace(canvas=w, details={"lift": s.record(), "entry": self.upper.tolist()})
        motion = Ferry(b)
        self.motion = motion
        a = np.array([C - 46, C - 118, 0])
        z = np.array([C + 47, C + 24, N])
        self.slab = Patch(a + self.offset, motion.fixed.a[tuple(slice(i, j) for i, j in zip(a, z))].copy())
        self.cabin = motion.seats()
        self.span = h - LOW
        self.local_clash = self.audit["collisions"]

    def cells(self, pitch):
        q = self.upper
        v = self.lower
        u = self.shaft.side
        return np.vstack(
            [
                box(v + [-17, -12, -3], q + [17, 12, 37], pitch),
                box(v + [30 * u - 5, -7, 2], q + [30 * u + 5, 7, 25], pitch),
            ]
        )

    def pose(self, step):
        idx, col = self.motion.pose(int(step) + LOW)
        xyz = np.column_stack(np.unravel_index(idx, (N, N, N))) + self.offset
        return xyz, col

    def install(self, w, *, strict=True):
        bank = w.add(palette(self.theme))
        self.slab.place(w, bank, "strict" if strict else "paint")
        return bank

    def put(self, w, step):
        points, ink = self.pose(step)
        bank = w.add(palette(self.theme))
        block = Patch.blank(points.min(axis=0), points.max(axis=0) + 1)
        block.paint(points, ink)
        block.place(w, bank, "strict")

    def check(self, w):
        """Count collisions over every integer pose in the actual decorated scene."""
        lo = self.lower + [-17, -13, -4]
        lo[0] = min(lo[0], self.lower[0] + 30 * self.shaft.side - 7)
        hi = self.upper + [18, 14, 41]
        hi[0] = max(hi[0], self.upper[0] + 30 * self.shaft.side + 8)
        fixed = w.patch(lo, hi - lo)
        dx, dy = np.nonzero(np.add.outer(np.arange(-3, 4) ** 2, np.arange(-3, 4) ** 2) <= 9)
        off = np.array([dx - 3, dy - 3]).T
        rider = np.tile(np.c_[off, np.ones(len(off), int)], (18, 1))
        rider[:, 2] = np.repeat(np.arange(1, 19), len(off))
        count = 0
        trapped = 0
        for i in range(self.span + 1):
            p, _ = self.pose(i)
            count += np.count_nonzero(fixed[tuple((p - lo).T)])
            q = rider + self.lower + [0, 0, i]
            trapped += np.count_nonzero(fixed[tuple((q - lo).T)])
        return dict(
            positions=self.span + 1,
            motion=int(count),
            passenger=int(trapped),
            cabin=self.cabin,
        )
