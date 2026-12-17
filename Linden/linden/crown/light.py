"""Bud competition in local space and five oblique views of the sky."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

LOOKS = np.array([[0.05, 0.08], [0.74, 0.09], [-0.59, 0.34], [-0.17, -0.86], [0.06, 0.97]])


@dataclass
class Shadow:
    pitch: float
    slope: np.ndarray
    tile: np.ndarray
    origin: np.ndarray

    @classmethod
    def build(cls, pts, slope, pitch, spread=1):
        cells = np.rint((pts[:, :2] - pts[:, 2:] * slope) / pitch).astype(int)
        low = cells.min(0) - spread - 1
        top = cells.max(0) + spread + 2
        z = np.full(top - low, -1.0e6, np.float32)
        np.maximum.at(z, tuple((cells - low).T), pts[:, 2])
        if spread:
            z = nd.maximum_filter(z, size=2 * spread + 1)
        return cls(pitch, slope, z, low)

    def height(self, points):
        q = (points[:, :2] - points[:, 2:] * self.slope) / self.pitch
        ij = np.rint(q).astype(np.int32) - self.origin
        # The rim is empty by construction.
        np.clip(ij, 0, np.asarray(self.tile.shape) - 1, out=ij)
        return self.tile[tuple(ij.T)]


class Sun:
    """A fractional visibility estimate. Hard surfaces have a persistent shadow."""

    def __init__(self, opaque=None, *, pitch=5.0):
        self.hard = (
            [] if opaque is None or not len(opaque) else [Shadow.build(opaque, r, pitch, 1) for r in LOOKS]
        )
        self.shade = []

    def season(self, green, scale):
        self.shade = [] if not len(green) else [Shadow.build(green, r, 8.4 * scale, 1) for r in LOOKS]

    def sample(self, points):
        z = points[:, 2]
        q = np.zeros_like(z, dtype=float)
        for i, r in enumerate(LOOKS):
            light = 1.0
            if self.shade:
                # Allow a clear ray through the shoot's own budding point.
                gap = self.shade[i].height(points) - z
                light = np.clip(1.0 - 0.083 * (gap - 2.1), 0.105, 1.0)
            if self.hard:
                light = np.where(self.hard[i].height(points) < z + 1.0, light, 0.027)
            q += light
        return q / len(LOOKS)


class Gaps:
    """A clearance query for active buds. Final contacts use the full drawing."""

    def __init__(self, block=None):
        self.block = block
        self.index = None

    def season(self, wood):
        self.index = cKDTree(wood)

    def space(self, points):
        return self.index.query(points, distance_upper_bound=70.0)[0]

    def free(self, points):
        if self.block is None:
            return np.full(len(points), 1.0e3)
        return self.block.sample(points)


def resources(parents, tip, leading, at, signal, budget, control):
    """Push light to the root. Send growth back, favoring the continuing shoot.

    'leading' marks the continuation edges in the existing tree. 'tip'
    marks prospective continuation buds. A single junction can support any
    number of new buds or branches. With neutral control, light shares pass
    through unchanged. A dormant branch cannot consume an unlit sibling.
    """
    q = np.bincount(at, weights=signal, minlength=len(parents))
    for i in range(len(q) - 1, 0, -1):
        q[parents[i]] += q[i]
    support = q * np.where(leading, control, 1.0)
    preference = signal * np.where(tip, control, 1.0)
    total = np.bincount(at, weights=preference, minlength=len(q))
    np.add.at(total, parents[1:], support[1:])
    ratio = np.zeros(len(q))
    if total[0] > 0:
        ratio[0] = budget * q[0] / total[0]
    for i in range(1, len(q)):
        if total[i] > 0:
            ratio[i] = ratio[parents[i]] * support[i] / total[i]
    return preference * ratio[at], q
