"""Separate a moving cluster of rotated voxel cubes from a fixed voxel field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

HALF = np.sqrt(3.0) * 0.5


def axes(rotation):
    """Face normals plus all edge cross-products of the two orientations."""
    basis = np.eye(3)
    c = np.cross(rotation[:, None, :], basis[None, :, :]).reshape(-1, 3)
    v = np.vstack([rotation, basis, c])
    d = np.linalg.norm(v, axis=1)
    take = d > 1.0e-12
    return v[take] / d[take, None]


def projections(delta, turn):
    """Positive for a separating plane. Negative for overlapping interiors."""
    normal = axes(turn)
    size = 0.5 * (np.abs(normal).sum(1) + np.abs(normal @ turn.T).sum(1))
    return np.max(np.abs(np.asarray(delta) @ normal.T) - size, axis=-1)


def probe(world, pts, turn, margin, *, fluid=(190, 200)):
    """Inspect only nearby fixed voxels. Return a separation class and witness.

    `margin` bounds the motion of *any point* until the next probe. A
    hit is an actual pair of overlapping cubes at this pose. A close call
    needs a shorter time interval or must remain unresolved.
    """
    delta = int(np.floor(1.0 + HALF + margin + 1.0e-7))
    centers = np.rint(pts).astype(np.int32)
    lo, stop = centers.min(0) - delta, centers.max(0) + delta + 1
    if lo.min() < 0 or stop.max() > world.size:
        raise ValueError("No clearance data outside the world")
    material = world.patch(lo, stop - lo) % 256
    full = (material != 0) & ((material < fluid[0]) | (material >= fluid[1]))
    if not full.any():
        return "clear", None
    close = nd.maximum_filter(full, size=2 * delta + 1)
    x = np.flatnonzero(close[tuple((centers - lo).T)])
    if not x.size:
        return "clear", None
    offsets = np.indices((delta * 2 + 1,) * 3).reshape(3, -1).T - delta
    near = False
    for k in range(0, len(x), 160):
        j = x[k : k + 160]
        test = centers[j, None] + offsets
        rows, cols = np.nonzero(full[tuple(np.moveaxis(test - lo, 2, 0))])
        targets = test[rows, cols]
        dist = projections(targets - pts[j[rows]], turn)
        if len(dist):
            at = np.argmin(dist)
            if dist[at] < -1.0e-8:
                return "hit", targets[at].tolist()
            if dist[at] < margin + 1.0e-8:
                near = True
    return ("near" if near else "clear"), None
