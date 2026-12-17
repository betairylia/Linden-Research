"""Mezzanines and a stair following the measured outer wall.

The stair changes its direction in XY continuously. Only the tread height
is rounded. Where the run falls short, a clerestory lights the hall below.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np

from ..ink import Patch, Pens
from ..interlace import pearl
from ..volume import norm
from .ruler import Strip


def inverse(row, xy):
    """Invert the deformed chart by solving the depth equation first."""
    way = row.plan.way
    s, r = way.chart(xy)
    a = row.run.local(s, way)
    delta = r - way.lane(s) - row.run.inset
    u = a.copy()
    for _ in range(10):
        k = np.sin(pi * u / row.length)
        depth = row.run.depth(row.run.first + np.clip(u, -6, row.length + 6))
        f = (delta - row.offset * k * 0.39) / (depth + row.offset * k * 0.61)
        u = a - (row.lean * f + row.bend * np.sin(pi * f)) * (0.48 + 0.52 * k)
    return u, f, depth


@dataclass
class Stair:
    row: Strip
    floors: np.ndarray
    t: np.ndarray
    d: np.ndarray
    start: float
    length: float
    reverse: bool
    widening: float | None = None

    @property
    def offset(self):
        return self.widening or 0.0

    def lane(self, k):
        if self.widening is None:
            return 4.55, 24.45
        width = (19.9 + self.offset) / 2
        low = 4.55 + width * (1 - k % 2)
        return low, low + width

    def returning(self, k):
        return self.widening is not None and k % 2 == 1

    @staticmethod
    def for_strip(row):
        if len(row.levels) < 3:
            return None
        floors = np.rint(row.levels[:-1]).astype(int)
        t = np.linspace(0, row.length, round(2.4 * row.length))
        width = row.run.depth(row.run.first + t)
        points = row.at(t, row.depth * (1 - 15.0 / width))
        d = np.r_[0, np.cumsum(norm(np.diff(points, axis=0)))]
        span = d[-1]
        h = np.diff(floors).max()
        # Landing at each end gives both the upper and lower route a
        # place to turn. Short spans stay open to the rafters.
        if span < h * 1.92 + 42:
            return None
        rng = row.rng(631)
        length = min(span - 42, rng.uniform(1.94, 2.5) * h)
        start = 21 + rng.random() * (span - 42 - length)
        return Stair(row, floors, t, d, start, length, rng.random() < 0.5)

    def tread(self, s, y, z):
        u = np.interp(self.d[-1] - s if self.reverse else s, self.d, self.t)
        width = self.row.run.depth(self.row.run.first + u)
        return self.row.at(u, self.row.depth * (1 - y / width), z)

    def boards(self):
        # Only address a narrow bounding region in the developed chart.
        rim = np.linspace(0, self.row.length, round(self.row.length) + 1)
        pts = np.vstack([self.row.at(rim, y) for y in [0, self.row.depth]])[:, :2]
        lo = np.floor(pts.min(0)).astype(int) - 4
        stop = np.ceil(pts.max(0)).astype(int) + 5
        xy = np.argwhere(np.ones(stop - lo, bool)) + lo
        s, r = self.row.plan.way.chart(xy)
        u = self.row.run.local(s, self.row.plan.way)
        xy = xy[(u >= -12) & (u <= self.row.length + 12) & (r > 15)]
        x, f, width = inverse(self.row, xy)
        keep = (x > 0) & (x < self.row.length) & (f > 0) & (f < 1)
        xy, x, f, width = [v[keep] for v in [xy, x, f, width]]
        y = (1 - f) * width
        d = np.interp(x, self.t, self.d)
        s = (self.d[-1] - d if self.reverse else d) - self.start
        # The slot is slightly wider than the tread. The top landing starts
        # at the same elevation as the very last riser.
        opening = (s >= 0) & (s < self.length) & (y < 24.45 + self.offset)
        p = Patch.blank(np.r_[lo, -4], np.r_[stop, self.floors[-1] + 1])
        plank = 53 + (np.floor(d / 4.9) + np.floor(y / 38)) % 4
        wood = np.where(abs(y - 25.3 - self.offset) < 1.7, 44, plank)
        deck = (~opening).nonzero()[0]
        i, j = (xy - lo).T
        for k, (a, b) in enumerate(zip(self.floors, self.floors[1:])):
            lower, upper = self.lane(k)
            rise = np.flatnonzero(opening & (y >= lower) & (y < upper))
            t = np.clip(s / self.length, 0, 1)
            z = a + np.rint((b - a) * (1 - t if self.returning(k) else t)).astype(int)
            tint = np.where((y > upper - 2.25) | (y < lower + 2.55), 104, 54 + z % 3)
            for offset in range(4):
                color = wood[deck] if not offset else 45 if offset == 1 else 43
                p.a[i[deck], j[deck], b + 4 - offset] = color
                c = tint[rise] if not offset else 44
                p.a[i[rise], j[rise], z[rise] + 4 - offset] = c
        return p

    def fence(self):
        if self.widening is not None:
            return self.paired_rail()
        p = Pens()
        a, b = self.start, self.start + self.length
        for z0, z1 in zip(self.floors, self.floors[1:]):

            def flight(line):
                return z0 + np.clip((line - a) / self.length, 0, 1) * (z1 - z0)

            for y, lo, hi, upper in [(22.9, a, b, False), (25.41, a, b - 7, True)]:
                s = np.linspace(lo, hi, round((hi - lo) * 1.8))
                z = s * 0 + z1 if upper else flight(s)
                for delta, r, c in [(1, 1.5, 43), (5, 1.13, 45), (10, 1.34, 105)]:
                    p.scatter(self.tread(s, y, z + delta), r, c)
                for v in np.linspace(lo, hi, round(self.length / 10) + 1):
                    base = z1 if upper else flight(v)
                    joint = self.tread(v, y, base)
                    p.line(joint - [0, 0, 1], joint + [0, 0, 10], 1.18, 44)
                    p.oval(joint + [0, 0, 10], 1.53, 105)
            for v, z in [(a, z0), (b, z1)]:
                t = self.tread(v, 22.9, z)
                p.line(t, t + [0, 0, 13], 1.42, 44)
                pearl(p, t + [0, 0, 14.5], 0.77)
            # The floor under the top gallery and the three sides of its
            # stairwell stay visible from the trading floor.
            for dz, r, c in [(-3, 2.21, 44), (-4, 1.37, 104), (3, 1.24, 44), (9.8, 1.31, 105)]:
                # This very same landing starts the flight to the next
                # story. A rail across it belongs only on the last floor.
                if dz > 0 and z1 != self.floors[-1]:
                    continue
                y = np.linspace(0, 25.1, 47)
                p.scatter(self.tread(a - 1, y, z1 + dz), r, c)
        return p

    def paired_rail(self):
        """Keep the turn between two neighboring flights completely open."""
        p = Pens()
        a, b = self.start, self.start + self.length
        back, middle = self.lane(1)
        front = 24.45 + self.offset
        for k, (z0, z1) in enumerate(zip(self.floors, self.floors[1:])):
            parent, child = (b, a) if self.returning(k) else (a, b)

            def handrail(y, left, right, start, stop):
                s = np.linspace(left, right, round(abs(right - left) * 1.58))
                z = np.linspace(start, stop, len(s))
                for h, r, c in [(1.0, 1.48, 43), (5.4, 1.0, 45), (10.0, 1.19, 105)]:
                    p.scatter(self.tread(s, y, z + h), r, c)
                for j in np.rint(np.linspace(0, len(s) - 1, round(self.length / 10) + 1)).astype(int):
                    q = self.tread(s[j], y, z[j])
                    p.line(q - [0, 0, 1], q + [0, 0, 10], 1.07, 44)
                    p.oval(q + [0, 0, 10], 1.42, 105)

            handrail(middle, parent, child, z0, z1)
            if not self.returning(k):
                handrail(front - 0.57, parent, child, z0, z1)
            handrail(front + 1.26, a, b, z1, z1)
            # The closed side swaps ends at every landing.
            y = np.linspace(back - 4, front + 0.7, 80)
            fixed = parent + (1 if self.returning(k) else -1)
            for dz, r, c in [(-3, 2.13, 44), (-4, 1.27, 104), (3, 1.19, 44), (9.8, 1.3, 105)]:
                p.scatter(self.tread(fixed, y, z1 + dz), r, c)
            for t in np.linspace(1.0, front, 5):
                q = self.tread(fixed, t, z1)
                p.line(q, q + [0, 0, 9.6], 1.3, 44)
            post = self.tread(child, middle, z1)
            p.line(post, post + [0, 0, 13], 1.41, 45)
            pearl(p, post + [0, 0, 14], 0.76)
        return p

    def install(self, w, o, bank):
        patch = self.boards()
        # Hide the wooden bolt ends in the wall but do not paint over glass.
        w.stamp(patch.a, o + patch.low, bank, "under")
        self.fence().draw(w, bank, o)

    def route(self, level):
        start = self.start
        v = np.linspace(start - 9, start + self.length + 9, 300)
        z0, z1 = self.floors[level : level + 2]
        h = np.rint(z0 + (z1 - z0) * np.clip((v - start) / self.length, 0, 1))
        if self.widening is not None:
            return self.tread(v[::-1] if self.returning(level) else v, np.mean(self.lane(level)), h)
        return self.tread(v, 14, h)
