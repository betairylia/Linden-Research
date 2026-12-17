"""A coarse distance query for growth, separate from collision testing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from ..world import TILE


@dataclass
class Relief:
    pitch: int
    low: np.ndarray
    distance: np.ndarray

    @classmethod
    def cells(cls, cells, pitch, margin=80):
        """Each input triple denotes a filled cube in coarse index space."""
        if not len(cells):
            raise ValueError("At least one occupied cell needed")
        pad = int(np.ceil(margin / pitch)) + 2
        lo = np.min(cells, axis=0) - pad
        hi = np.max(cells, axis=0) + pad
        free = np.ones(hi - lo + 1, bool)
        free[tuple((cells - lo).T)] = False
        # Offsets of the sample and obstacle within their cells are bounded
        # by two half-diagonals. A negative sample denotes a blocked point.
        z = nd.distance_transform_edt(free)
        z -= np.sqrt(3.0)
        return cls(pitch, lo, (z * pitch).astype(np.float32))

    def sample(self, p):
        if not len(p):
            return np.empty(0)
        loc = p / self.pitch - self.low - 0.5
        return nd.map_coordinates(self.distance, loc.T, order=1, cval=1000.0)


def occupied(w, pitch=4, *, materials=None):
    if TILE % pitch:
        raise ValueError("Coarsening must divide a world tile")
    n = TILE // pitch
    groups = []
    include = np.ones(256, bool)
    if materials is not None:
        include.fill(False)
        include[list(materials)] = True
    include[0] = False
    for k, a in sorted(w.tiles.items()):
        raw = (a != 0) if materials is None else include[a % 256]
        cells = raw.reshape(n, pitch, n, pitch, n, pitch).any(axis=(1, 3, 5))
        if cells.any():
            groups.append(np.argwhere(cells) + np.array(k) * n)
    if not groups:
        return np.empty((0, 3), int)
    return np.vstack(groups)


def box(low, high, pitch):
    """Integer cells meeting an axis-aligned swept volume, endpoints inclusive."""
    a = np.floor(np.asarray(low) / pitch).astype(int)
    b = np.floor(np.asarray(high) / pitch).astype(int)
    return np.indices(b - a + 1).reshape(3, -1).T + a
