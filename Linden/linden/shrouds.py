"""Attach balloon lines outside occupied cabins and keep the walking deck free."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import ndimage as nd

from .gore import Bag
from .ink import Patch, Pens
from .keel import D, Keel
from .volume import C


def roof(a):
    """Highest occupied voxel in each vertical column, padded for fittings."""
    x, y, z = np.nonzero(a[:, :, D + 12 :])
    height = np.full(a.shape[:2], D + 11, int)
    np.maximum.at(height, (x, y), z + D + 12)
    return nd.maximum_filter(height, size=9)


def clearance(patch: Patch, height):
    """Lowest translation giving a prescribed gap between roof and bag.
    The bag includes its finials and beaded collar. Every column counts.
    """
    low = np.maximum(0, patch.low[:2])
    end = np.minimum(height.shape, patch.stop[:2])
    if any(end <= low):
        return 0

    def rectangle(a, b):
        return tuple(slice(x, y) for x, y in zip(a, b))

    piece = patch.a[rectangle(low - patch.low[:2], end - patch.low[:2])]
    occupied = piece.any(axis=2)
    if not occupied.any():
        return 0
    bottom = (piece > 0).argmax(axis=2) + patch.low[2]
    top = height[rectangle(low, end)]
    return int((top - bottom)[occupied].max())


@dataclass(frozen=True)
class Stay:
    x: float
    side: int
    foot: np.ndarray
    loop: np.ndarray  # local z relative to the center of the gas bag
    cable: float

    def limit(self, height):
        """Minimal lift required by the shaft of a straight stay."""
        u = np.linspace(0, 1, 330)[1:]
        xy = self.foot[:2] + (self.loop[:2] - self.foot[:2]) * u[:, None]
        x, y = np.rint(xy).astype(int).T
        valid = (x >= 0) & (x < height.shape[0]) & (y >= 0) & (y < height.shape[1])
        mast = height[x[valid], y[valid]]
        u = u[valid]
        check = mast > D + 21
        if check.any():
            need = (mast[check] + 4 - self.foot[2]) / u[check] + self.foot[2] - self.loop[2]
            return float(need.max())
        return 0.0

    def draw(self, w: Pens, k: Keel, dz):
        anchor = self.foot
        top = self.loop + np.array([0.0, 0.0, dz])
        # The bracket has two feet in the hull, mostly below the rail.
        ribs = k.at(self.x, self.side, [-2, -18], -1)
        w.line(ribs[0], anchor, 2.1, 44)
        w.line(ribs[1], anchor, 1.64, 45)
        # Long outriggers have a third, in-plane brace and a tapered rail.
        if abs(anchor[0] - ribs[0, 0]) > 12.0:
            end = k.at(self.x + np.sign(self.x) * 14.0, self.side, -7.0, -2.0)
            w.line(end, anchor, 1.91, 46)
            w.tube([ribs[0], anchor], [3.11, 1.93], 44)
            w.line(ribs[0] + [0, 0, 2.0], anchor + [0, 0, 1.0], 1.36, 105)
            for u in (0.25, 0.5, 0.75):
                a = (1 - u) * ribs[0] + u * anchor
                b = (1 - u) * ribs[1] + u * anchor
                w.line(a, b, 1.18, 104)
                w.oval(a, 2.2, 106)
        w.oval(ribs[0], (2.93, 2.93, 3.75), 105)
        w.oval(anchor, 3.5, 104)
        w.oval(anchor + [0, 0, 1.5], (2.96, 2.96, 1.94), 106)
        w.line(anchor, top, self.cable, 42)
        for u in [0.021, 0.064, 0.927, 0.952]:
            w.oval(anchor + (top - anchor) * u, (2.13, 2.13, 2.18), 105)
        w.oval(top, 3.63, 45)
        w.oval(top + [0, 0, -1.5], 2.99, 106)


def alternatives(k, bag, center, side, x, u, r):
    """Move a loop along its gore or the bracket a little farther out."""
    for swing in (0, 1, 2, 3, 4, 5):
        if bag.cut.long:
            angle = -pi / 2 + side * (0.634 + 0.123 * swing)
            high = bag.at(u, angle)
        else:
            angle = side * (pi * 0.5 - u * (0.631 - 0.038 * swing))
            high = bag.at(-0.733 + 0.081 * swing, angle)
        for extra in [0.0, 6.0, 12.0]:
            foot = k.at(x, side, -2.0, 7.5)
            distance = max(47.0, abs(foot[1] - C)) + extra
            foot[1] = C + side * distance
            yield Stay(x, side, foot, center + high, r), swing * 2.2 + extra * 0.53


def stays(k, bag: Bag, at, station, kind, height, base):
    """Loop positions are read from the same chart as the patterned skin."""
    center = np.array([*at, 0.0])
    r = 1.28 if kind == "trio" else 1.47
    if bag.cut.long:
        # Four pairs lean under the long envelope.
        labels = [(-103.0, -0.63), (-46.0, -0.31), (44.0, 0.27), (107.0, 0.61)]
    elif kind == "trio":
        start = [(-119, -68), (-32, 32), (68, 119)][station]
        labels = list(zip(start, [-1.0, 1.0]))
    else:
        start = [(-118, -51), (51, 118)][station]
        labels = list(zip(start, [-1.0, 1.0]))
    for x, u in labels:
        for side in (-1, 1):
            best = None
            score = np.inf
            for option, price in alternatives(k, bag, center, side, x, u, r):
                if price >= score:
                    continue
                need = option.limit(height)
                value = price + max(0, need - base)
                if value < score:
                    best, score = option, value
                if value == 0:
                    break
            yield best


def rig(k, groups):
    w = Pens()
    for lines, dz in groups:
        for line in lines:
            line.draw(w, k, dz)
    return w.finish()
