"""A tidal pilot boat. Test the runner, the boards and both sails against the arch."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import ndimage as nd

from ..actors import Body, rotation
from ..ink import Patch, Pens
from ..palette import palette


def planks():
    p = Pens()
    for y in range(-24, 25):
        u = y / 24.0
        w = 1.13 + 7.36 * (1.0 - abs(u) ** 2.36) ** 0.8
        prow = 4 * u**4 + 0.7 * u
        top = int(np.rint(5.0 + prow))
        floor = round(-3.64 + prow * 0.99)
        for z in range(floor, top + 1):
            v = (z - floor) / (top - floor)
            x = w * (0.31 + 0.69 * v**0.48)
            tone = (43, 46, 52, 44, 53, 45, 45, 104, 43, 106)[int(v * 9)]
            if z <= 1 + prow or abs(y) >= 18:
                points = np.arange(-round(x), round(x) + 1)
                tone = 52 + y % 5 if z == round(1 + prow) or z == top else tone
            else:
                points = np.array([-x, x])
            p.scatter(np.c_[points, np.full(len(points), y), np.full(len(points), z)], 1.07, tone)
        if y in (-13, -6, 6, 14):
            p.line([-w, y, 4], [w, y, 4], 1.16, 57)
    p.tube([[0, 20, 1], [0, 24, 7], [0, 28, 11]], [1.8, 1.42, 1.06], 44)
    p.oval([0, 27, 11], 1.41, 106)
    p.line([0, -21, 8], [0, -21, 15], 0.93, 103)
    p.oval([0, -21, 15], 2.15, 131)
    p.oval([0, -21, 17], (2.12, 2.12, 1.21), 104)
    return p


@lru_cache(maxsize=54)
def boat(mast=34):
    """Replaceable rig. +Y is forward. The index origin is on the waterline."""
    if not 23 <= mast <= 84:
        raise ValueError("Mast length outside skiff range")
    p = planks()
    p.line([0, 3, 1], [0, 3, mast], 1.11, 44)
    p.line([0, 3, 2], [0, 3, 9], 1.52, 103)
    p.oval([0, 3, mast + 0.25], 1.42, 106)
    t = np.linspace(0.0, 1.0, 64)
    s, h = np.meshgrid(t, np.linspace(0.0, 1.0, 2 * mast), indexing="ij")
    # Wind pulls both canvas panels to port. Keep seam coordinates on
    # the curved surfaces so the bindings still meet the spars after reefing.
    for direction, reach, tone in ((-1, 21.0, 84), (1, 17.0, 25)):
        rise = mast - (3.1 if direction < 0 else 6.36)
        end = 1.0 - (0.86 if direction < 0 else 1.0) * h
        x = -s * (3.7 if direction < 0 else 1.1) * end - 4.64 * end**0.59 * np.sin(np.pi * s)
        y = 3.0 + direction * (0.92 + s * reach * end)
        z = rise * h + (1.0 - h) * (9.0 + 1.12 * s**2)
        seam = (s > 0.959) | (s < 0.038) | (h < 0.073) | (h > 0.93)
        c = tone + np.rint(0.84 * s + 1.32 * h + 0.48 * np.sin(y * 1.49))
        c = np.where(seam, 105 if direction < 0 else 86, c)
        if direction < 0:
            d = ((s - 0.52) / 0.21) ** 2 + ((h - 0.39) / 0.16) ** 2
            c = np.where((d < 1) & (d > 0.43), 106, c)
        p.scatter(np.c_[x.ravel(), y.ravel(), z.ravel()], 0.97, c.ravel())
        p.line([0, 3, rise], [0, 26 if direction > 0 else -23, 10], 0.88, 42)
    for i in range(10):
        x = 1.1 * np.sin(i * 0.77)
        p.oval([x, 3 - i, mast - 1.51 + i * 0.18], (1.09, 1.0, max(1.1, 2.34 - i * 0.137)), 83 + i % 3)
    return p.finish()


@dataclass
class Passage:
    xyz: np.ndarray
    angles: np.ndarray

    @classmethod
    def follow(cls, g, shift=0.0):
        xy = g.track() + g.axes[0] * shift
        d = np.gradient(xy, axis=0)
        theta = np.unwrap(np.arctan2(-d[:, 0], d[:, 1]))
        phase = np.linspace(0, 1, len(d)) * 26.0 + g.phase
        heel = 0.050 * np.sin(phase) - 0.023
        lift = 0.28 + 0.37 * np.sin(1.6 * phase + 2.0)
        return cls(np.c_[xy, g.sea + lift], np.c_[heel, theta])

    def pose(self, t=None):
        if t is None:
            xyz, a = self.xyz, self.angles
        else:
            t = np.atleast_1d(t)
            if (t < 0).any() or (t > 1.0).any():
                raise ValueError("Outside the voyage")
            s = np.linspace(0, 1, len(self.xyz))
            p = np.array([np.interp(t, s, v) for v in np.c_[self.xyz, self.angles].T]).T
            xyz, a = p[:, :3], p[:, 3:]
        return xyz, rotation(1, a[:, 0]) @ rotation(2, a[:, 1])

    def actor(self, w, t, mast=34):
        return Body.make(w, boat(mast), palette("lagoon")).path(*self.pose(t))

    def at(self, t, mast=34):
        """Rasterize the same continuous transform as the animated actor."""
        trans, matrix = self.pose(t)
        p = boat(mast)
        rot = matrix[0]
        center = trans[0]
        corners = np.indices((2, 2, 2)).reshape(3, -1).T * p.a.shape + p.low - 0.5
        edge = corners @ rot + center
        lo, hi = np.floor(edge.min(0)).astype(int), np.ceil(edge.max(0)).astype(int) + 1
        out = Patch.blank(lo, hi)
        nd.affine_transform(
            p.a, rot, offset=(lo - center) @ rot.T - p.low, output=out.a, order=0, mode="grid-constant"
        )
        # The static export has no instance transform. Subsample edges of thin
        # stays where a single centre sample would break face connectivity.
        if nd.label(out.a)[1] > 1:
            mask = p.a != 0
            shell = mask & ~nd.binary_erosion(mask, iterations=2)
            ijk = np.argwhere(shell)
            ink = p.a[shell]
            for off in (0.181, 0.311, 0.441):
                for direction in np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1:
                    part = np.rint((ijk + p.low + direction * off) @ rot + center).astype(int) - lo
                    take = out.a[tuple(part.T)] == 0
                    out.a[tuple(part[take].T)] = ink[take]
                if nd.label(out.a)[1] == 1:
                    break
        return out

    def check(self, w, mast=34):
        """An intentionally conservative vertical test of all occupied voxels.

        Take the lowest obstacle in each XY column, starting below the keel.
        Expand its footprint to cover voxel cubes, rounding, and the half step
        to the nearest pose. A negative result can include near misses.
        """
        p = boat(mast)
        voxels = np.argwhere(p.a) + p.low
        r = np.linalg.norm(voxels, axis=1).max()
        spacing = np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)
        turning = abs(np.diff(self.angles, axis=0)).sum(axis=1)
        sweep = float((spacing + r * turning).max() / 2)
        # Two voxel shapes, one rotated, plus rounding the continuous
        # center to its nearest grid point. Any colliding integer index
        # differs by at most floor(bound).
        edge = int(np.floor(0.5 * np.sqrt(3.0) + 0.5 + 0.5 + sweep + 1e-6))
        pos, matrix = self.pose()
        lo = np.floor(pos.min(0) - r - edge - 1).astype(int)
        hi = np.ceil(pos.max(0) + r + edge + 2).astype(int)
        lo[2] = max(0, int(pos[:, 2].min()) - 11)
        region = w.patch(lo, hi - lo) % 256
        solid = (region != 0) & ((region < 190) | (region >= 200))
        stop = np.where(solid.any(2), solid.argmax(2), region.shape[2])
        stop = nd.minimum_filter(stop, size=2 * edge + 1, mode="nearest")
        gap = []
        for i in range(0, len(pos), 32):
            seg = slice(i, i + 32)
            xyz = np.rint(voxels @ matrix[seg] + pos[seg, None, :]).astype(np.int32) - lo
            x, y, z = np.moveaxis(xyz, 2, 0)
            if z.min() < edge:
                raise ValueError("Keel extends below the test")
            gap.extend((stop[x, y] - z - 1 - edge).min(1))
        return np.asarray(gap), edge

    def audit(self, w, mast=34, *, depth=7):
        """Cover each questionable half-interval with a tighter cube test."""
        from ..obstacles import HALF, probe

        gap, edge = self.check(w, mast)
        p = boat(mast)
        voxels = np.argwhere(p.a) + p.low
        radius = HALF + np.linalg.norm(voxels, axis=1).max()
        distance = np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)
        angle = abs(np.diff(self.angles, axis=0)).sum(1)
        velocity = distance + radius * angle
        n = len(gap) - 1
        report = dict(
            mast=mast,
            positions=n + 1,
            buffer=edge,
            spare=int(gap.min()),
            warnings=int((gap < 0).sum()),
            probes=0,
            state="clear",
        )
        todo = []
        for i in np.argsort(gap)[::-1]:
            if gap[i] < 0:
                if i > 0:
                    todo.append((i - 0.25, 0.25, i - 1, 0))
                if i < n:
                    todo.append((i + 0.25, 0.25, i, 0))
        while todo:
            center, width, i, step = todo.pop()
            xyz, turn = self.pose(center / n)
            kind, j = probe(w, voxels @ turn[0] + xyz[0], turn[0], width * velocity[i])
            report["probes"] += 1
            if kind == "hit":
                report.update(state="hit", time=float(center / n), obstacle=j)
                break
            if kind == "near":
                if step == depth:
                    report.update(state="unresolved", time=float(center / n))
                else:
                    for k in (-0.5, 0.5):
                        todo.append((center + k * width, width / 2, i, step + 1))
        return report
