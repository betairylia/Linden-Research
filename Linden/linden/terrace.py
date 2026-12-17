"""Sweep an inhabited ledge along a measured floor outline."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from .runs import runs, index, spans
from .volume import N, X, Y
from .wood import tassels


def veranda(b, entry, wood=None):
    """Wrap the sill, enlarging the landing in front of the door.

    The same outline is also measured for the load calculation, before any
    branches are cut out of the building. It follows the occupied floor, not
    the bounding box of the roof. A rail is allowed to stop against a limb.
    """
    p = b.plan
    w = b.canvas
    z = p.z
    floor = b.core[:, :, z + 2]
    dist = nd.distance_transform_edt(~floor)
    r = p.rng(681)
    a = np.mean(np.column_stack(np.nonzero(floor)), axis=0)
    angle = np.arctan2(Y - a[1], X - a[0])
    phase = r.uniform(-np.pi, np.pi)
    width = r.uniform(9.8, 14.6) + 4.1 * np.sin(angle + phase) + 2.3 * np.cos(3 * angle - phase)
    if entry is not None:
        q = entry.center + entry.out * 7
        widen = 19.5 - np.hypot(X - q[0], Y - q[1]) * 0.32
        width = np.maximum(width, widen)
    edge = np.minimum(np.minimum(X, Y), np.minimum(N - 1 - X, N - 1 - Y))
    gap = np.minimum(width - dist, edge - (14.0 if p.method == "workshop" else 6.0))
    gap = nd.gaussian_filter(np.maximum(gap, -8), 2.55)
    ledge = (gap > 0) & ~floor
    rng = p.rng(683)
    grain = 53 + (np.floor((X * np.cos(phase) + Y * np.sin(phase)) / 4).astype(int) % 4)
    for h, threshold, color in [
        (0, 0, None),
        (-1, -0.3, 45),
        (-2, -0.7, 46),
        (-3, -0.6, 105),
        (-4, 0.3, 44),
        (-5, 2, 43),
        (-6, 6, 44),
    ]:
        x, y = np.nonzero((gap > threshold) & ~floor)
        sl = w.a[:, :, z + h]
        use = sl[x, y] == 0
        x, y = x[use], y[use]
        sl[x, y] = color if h else np.where(gap[x, y] < 2, 47, grain[x, y])
    b.details["veranda_area"] = int(ledge.sum())
    # The outer handrail is broken at the gate and at real trunks.
    for line in runs(gap > 1):
        valid = line.curvature < 1.72
        if entry is not None:
            across = (line.xy - entry.center) @ entry.tangent
            depth = (line.xy - entry.center) @ entry.out
            valid &= (np.abs(across) > 14.8) | (depth < 0)
        if wood is not None:
            obstructed = wood[:, :, z - 1 : z + 16].any(axis=2)
            valid &= ~nd.binary_dilation(obstructed, iterations=2)[index(line.xy)]
        floor_gap = dist[index(line.xy)]
        valid &= floor_gap > 3.0
        for arc in spans(valid):
            if len(arc) < 9:
                continue
            coords = line.xy[arc]
            for h, gauge, ink in [(10.2, 1.48, 45), (11.6, 0.94, 106), (4, 1.02, 46)]:
                w.tube(np.c_[coords, np.full(len(arc), z + h)], gauge, ink, False)
            posts = np.linspace(0, len(arc) - 1, max(2, 1 + round(len(arc) / 8.65))).astype(int)
            for i, j in enumerate(posts):
                k = arc[j]
                q = line.xy[k]
                w.line([*q, z - 2], [*q, z + 11], 1.22, 44)
                if i % 3 == 0 or j == posts[-1]:
                    w.oval([*q, z + 11], (1.92, 1.92, 2.25), 105)
                    if i % 9 == 3:
                        w.oval([*q, z + 14], (2.22, 2.22, 3.1), 131)
                        w.oval([*q, z + 17], (2.46, 2.46, 1.16), 105)
                if i % 2 == 0 and floor_gap[k] > 6:
                    inside = q - line.normal[k] * (floor_gap[k] + 2)
                    w.line([*q, z - 4], [*inside, z - 11], 1.86, 45)
                    w.line([*inside, z - 11], [*inside, z - 2], 1.77, 44)
                if j > 0 and i % 3 == 1:
                    w.line([*q, z + 2], [*line.xy[arc[posts[i - 1]]], z + 10], 0.98, 47)
                if i % 7 == 3 and gap[index(q)] > 0:
                    # Ivy rooted on the rim, with real stems to every raceme.
                    outside = q + line.normal[k] * 2
                    w.line([*q, z - 1], [*outside, z + 2], 1.53, 168)
                    w.oval([*outside, z + 1], (4, 3.9, 3.3), 173)
                    if rng.random() < 0.85:
                        tassels(
                            w,
                            np.r_[outside, z - 1],
                            rng,
                            rng.uniform(12, 25),
                            3,
                            attach=p.method == "workshop",
                        )
