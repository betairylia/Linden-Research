"""Root flares feel for the actual shoreline rather than a flat plinth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from .strata import ease


@dataclass(frozen=True)
class Rooting:
    count: int
    free: int
    caught: int
    turn: float | None
    reach: float
    error: float
    embedded: float


class Bed:
    """Test an entire root and its two subsidiary branches as a unit.

    The first point is on the parent trunk, the last is buried. The rest
    interpolate between the artist's flare and locally smoothed ground.
    """

    def __init__(self, g, heights, water):
        self.low = g.low[:2]
        self.raw = heights.astype(np.float32) + g.base
        self.floor = nd.gaussian_filter(self.raw, 2.1)
        self.shore = nd.distance_transform_edt((self.raw > g.sea + 5) & ~water).astype(np.float32)
        self.log = []

    def tile(self, field, xy):
        return nd.map_coordinates(field, (xy - self.low).T, order=1, cval=-300.0)

    def tips(self, group, stops):
        q = group[stops]
        xy = np.rint(q[:, :2]).astype(int) - self.low
        # The unadapted control may reach well beyond a narrow island.
        # There it hangs over open water, outside this local ground grid.
        inside=np.all((xy>=0)&(xy<self.raw.shape),axis=1)
        level=np.zeros(len(q),np.float32)
        level[inside]=self.raw[tuple(xy[inside].T)]
        error = q[:, 2] - q[:, 5] - level
        good = (self.tile(self.shore, q[:, :2]) > 0.72) & (error < 0.5)
        return int(good.sum()), float(np.maximum(0.0, error).max())

    def embed(self, lines, origin, radius, block):
        src = np.vstack(lines)
        stops = np.cumsum(list(map(len, lines))) - 1
        count = len(lines)
        old, height = self.tips(src, stops)
        xy = src[:, :2] - origin[:2]
        # Use elevation to make the end of a lateral inherit the height
        # of its actual parent before it descends into the soil.
        level = src[:, 2] - origin[2]
        grip = 1.0 - ease((level / radius - 0.045) / 0.49)
        margin = src[:, 3:6].max(1)
        best = np.inf
        chosen = None
        # Spend space before sacrificing length. A root growing from the
        # wet side of a bank may bend along the shore, or stay much shorter.
        for scale in (1.0, 0.86, 0.72, 0.56, 0.41):
            if (1.0 - scale) * 1.6 > best:
                break
            for k in range(15):
                theta = (-1) ** k * ((k + 1) // 2) * 0.116
                base = abs(theta) * 0.75 + (1.0 - scale) * 1.6
                if base > best:
                    break
                co, si = np.cos(theta), np.sin(theta)
                tips = origin[:2] + (xy * scale) @ np.array([[co, si], [-si, co]])
                dist = self.tile(self.shore, tips)
                if np.min(dist - 0.79 * margin) < 1.0:
                    continue
                # Smooth the descent across ledges. At the last few
                # samples, meet the measured ground even on a crease.
                contour = self.tile(self.floor, tips)
                offset = grip * (contour - origin[2] - 2.15)
                row = src.copy()
                row[:, :2] = tips
                row[:, 2] += offset
                start = 0
                for last in stops:
                    section = slice(start, last + 1)
                    h = nd.gaussian_filter1d(row[section, 2], 1.91, mode="nearest")
                    n = min(len(h), 24)
                    final = self.raw[tuple(np.rint(tips[last] - self.low).astype(int))]
                    h[-n:] += ease(np.linspace(0.0, 1.0, n)) * min(0.0, final - 1.14 - h[-1])
                    row[section, 2] = h
                    start = last + 1
                if block is not None and np.any(block.sample(row[:, :3]) < margin):
                    continue
                contact, gap = self.tips(row, stops)
                if contact != count:
                    continue
                effort = np.abs(offset)
                score = base + 0.011 * effort.mean() + 0.008 * effort.max()
                if score < best:
                    best = score
                    chosen = (row, Rooting(count, old, contact, theta, scale, height, gap))
        if chosen is None:
            self.log.append(Rooting(count, old, 0, None, 0.0, height, 0.0))
            return []
        group, result = chosen
        self.log.append(result)
        out = []
        # Steep parts receive additional samples, never a disconnected
        # chain of blobs. Keep the material of each rootlet.
        for part in np.split(group, stops[:-1] + 1):
            size = np.linalg.norm(np.diff(part[:, :3], axis=0), axis=1)
            distance = np.r_[0.0, np.cumsum(size)]
            x = np.linspace(0.0, distance[-1], max(len(part), 1 + int(np.ceil(distance[-1] / 0.68))))
            out.append(np.column_stack([np.interp(x, distance, v) for v in part.T]).astype(np.float32))
        return out

    def report(self):
        return dict(
            tips=sum(row.count for row in self.log),
            planar=sum(row.free for row in self.log),
            anchored=sum(row.caught for row in self.log),
            unavailable=sum(row.count for row in self.log if row.turn is None),
            shorter=sum(row.reach < 0.99 for row in self.log),
            rotated=sum(abs(row.turn or 0.0) > 0.001 for row in self.log),
            floating=round(max((row.error for row in self.log), default=0.0), 2),
            after=round(max((row.embedded for row in self.log), default=0.0), 2),
        )
