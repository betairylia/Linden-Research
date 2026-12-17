"""Curved masonry arches measured between tower seats."""

from __future__ import annotations
import numpy as np

from .design import H
from .fields import axes
from .volume import X, Y


def keystone(b, arch):
    c = b.surfaces[arch["stroke"]]
    s = c.source
    z = b.plan.z + s.first * H
    u, v, length = axes(s.path, X[c.loc[0]], Y[:, c.loc[1]])
    # Start against the actual shafts and overlap the impost by a few voxels.
    low = arch["a"] * 0.79
    high = length - arch["b"] * 0.79
    span = max(1, high - low)
    t = 2 * (u - low) / span - 1
    # The crown is tangent to the upper gallery at midspan. For a long
    # unsupported run the arch grows deeper; it can reach below the sill.
    rise = min(53.0, span * 0.48, arch["depth"])
    head = z - 12.0 - rise * (1 - np.sqrt(np.maximum(0, 1 - t**2)))
    shoulder = s.radius * (1.0 + 0.044 * np.cos(np.pi * t))
    d = shoulder - abs(v)
    stone = (d > -4.05) & (u > low - 6) & (u < high + 6)
    x, y = np.nonzero(stone)
    if not len(x):
        return
    inside = b.core[c.loc]
    patch = b.canvas.a[c.loc]
    # Color bands follow the curve, with shorter radial courses at the ends.
    masonry = np.arcsin(np.clip(t[x, y], -1.0, 1.0))
    wedge = np.floor(masonry * span / 15.0).astype(int)
    crown = head[x, y]
    width = d[x, y]
    for level in range(int(z - 17 - rise), z - 1):
        step = level - crown
        along = width >= -1.0
        face = (width < 0.7) & (step < 6.5) & (width >= np.where(step > 2.0, -2.9, -4.0))
        allow = (step >= 0) & (along | face) & ~inside[x, y, level]
        if not allow.any():
            continue
        ashlar = 33 + (wedge + level // 5) % 3
        border = np.where(step < 1.7, 104, 35 + wedge % 3)
        color = np.where(face, border, ashlar)
        color = np.where((abs(t[x, y]) < 0.071) & (step < 9) & (width < 0.5), 105, color)
        patch[x[allow], y[allow], level] = color[allow]
    # Tie a projecting impost into each neighboring wall.
    for sign in (-1, 1):
        edge = np.abs(t - sign) * span * 0.5
        for k in range(-2, 4):
            row = int(round(z - 12 - rise + k))
            ok = (edge < 5 + 1.65 * np.cos(k * 0.87)) & (d > -5) & ~inside[:, :, row]
            patch[:, :, row][ok] = 36 if k != 1 else 105


def bridges(b):
    for arc in b.plan.traces.get("bridges", []):
        keystone(b, arc)
