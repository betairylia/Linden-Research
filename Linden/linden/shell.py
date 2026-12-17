"""Union first, shell once. The roof boundary is independent of interior ownership."""

from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as nd

from .design import H, Plan
from .volume import Canvas, N
from .fields import Chart, chart, arches


def columns(volume, x, y, low, high, value):
    """Fill integer columns [low, high] after clipping. Scalar or per-column ink."""
    if len(x) == 0:
        return
    low, high = np.broadcast_arrays(np.clip(low, 0, N), np.clip(high, -1, N - 1), x)[:2]
    n = np.maximum(high.astype(int) - low.astype(int) + 1, 0)
    which = np.repeat(np.arange(len(x)), n)
    z = np.arange(len(which)) + (low - np.cumsum(n) + n)[which]
    if not np.isscalar(value):
        value = value[which]
    volume[x[which], y[which], z] = value


def combine(p: Plan, surfaces: list[Chart]):
    solid = np.zeros((N, N, N), bool)
    for c in surfaces:
        s = c.source
        # Jetties at different levels. The top band fixes the measured contour.
        area = solid[c.loc]
        for level in range(s.first, s.level):
            z0 = p.z + level * H
            last = level == s.level - 1
            depth = c.storey(level)
            x, y = np.nonzero(depth >= 0)
            bottom = c.base[x, y] if level == s.first else z0 - 3
            if level == s.first and level > 0 and any(s.drift):
                bottom = (
                    z0
                    - 4
                    - np.rint(s.radius * 0.98 * np.clip(depth[x, y] / s.radius, 0, 1) ** 1.7).astype(int)
                )
            top = c.top[x, y] if last else z0 + H
            columns(area, x, y, bottom, top, True)
    for band, t, top in arches(p):
        x, y = np.nonzero(band & (t < 1))
        columns(solid, x, y, 0, np.rint(top[x, y]).astype(int), False)
    return solid


def cladding(p: Plan, core, a):
    """Reserve air only after all sources and cuts have settled."""
    inside = nd.minimum_filter(core, size=(5, 5, 5), mode="constant", cval=0)
    x, y, z = np.nonzero(core & ~inside)
    row = (z - p.z) % H
    seam = (row >= H - 3) | (row == 0)
    # Large quiet panels, a heavier base, a continuous beam at every floor.
    wash = 26 + (np.sin(x * 0.037 + y * 0.027 + z * 0.021) * 1.16).astype(int)
    k = (z - p.z) // 4
    brick = 34 + (((x + (k % 2) * 4) // 9 * 7 + ((y + (k % 2) * 4) // 9) * 3 + k * 11) % 4)
    ink = np.where(z < p.z + 7, brick, np.where(seam, 44, wash))
    a[x, y, z] = ink
    for h in range(p.z, p.z + H * 6, H):
        a[:, :, h - 2 : h + 1][core[:, :, h - 2 : h + 1]] = 53


def cover(c: Chart, a, core, owner, index, highest, order=False):
    """A lower overhang reaches the next wall beneath a higher overhang.

    Only intrusion into a *body* clips a skin. Using a single top height for all
    columns would produce a slit under every projecting upper roof.
    """
    edge = c.edge
    x, y = np.nonzero((edge >= 0) & (c.top < N - 1))
    if not len(x):
        return
    z = c.top[x, y].astype(int)
    body = core[c.loc]
    active = (~body[x, y, np.minimum(z + 1, N - 1)]) | order
    x, y, z = x[active], y[active], z[active]
    if not len(x):
        return
    # The skin spans steep jumps between adjacent voxels.
    minimum = nd.minimum_filter(c.top, footprint=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool))
    dz = np.clip(z - minimum[x, y] + 2, 4, 16)
    course = c.course[x, y]
    strip = c.along[x, y]
    row = np.floor(course).astype(int)
    tile = np.floor(strip + (row % 2) * 0.5).astype(int)
    flake = (row * 177 + tile * 571 + tile * row * 43) % 17
    color = np.where(flake < 3, 4, np.where(flake < 9, 5, 6))
    color -= ((course % 1) < 0.19).astype(int)
    color -= (((strip + row * 0.5) % 1) < 0.14).astype(int)
    trim = edge[x, y]
    seams = c.rib[x, y] | c.ridge[x, y]
    color = np.where(seams, 3, color)
    if c.source.section in ("dome", "lantern"):
        color += 70
        color = np.where(seams, 17, color)
    z = z + ((trim < 1.6) | seams)
    highest_here = highest[c.loc]
    owners = owner[c.loc]
    view = a[c.loc]
    terrace = c.source.section == "terrace"
    if terrace:
        z = c.top[x, y].astype(int)
    for d in range(0, int(dz.max()) + 1):
        zz = z - d
        if d == 0:
            ink = np.where(trim < 1.7, 18, np.where(trim < 2.8, 13, color))
        elif d == 1:
            ink = np.where(trim < 1.8, 16, np.maximum(1, color - 1))
        else:
            ink = np.where(trim < 2.2, 12, np.where(d < dz - 1, np.maximum(1, color - 2), 11))
        if terrace:
            ink = np.where(d == 0, 54 + ((x // 4 + y // 14) % 3), np.where(d == 2, 105, 44))
        prev = view[x, y, zz]
        exposed = (~body[x, y, np.minimum(zz + 1, N - 1)]) | (c.depth[x, y] >= 0) | order
        keep = (
            (d <= dz)
            & exposed
            & ((prev == 0) | ((prev >= 21) & (prev < 71)) | (highest_here[x, y] <= z) | order)
        )
        view[x[keep], y[keep], zz[keep]] = ink[keep]
    wins = (z > highest_here[x, y]) | order
    highest_here[x[wins], y[wins]] = z[wins]
    owners[x[wins], y[wins]] = index


def valleys(a, height, owner):
    """Trace lead flashing along seams where two different visible pitches meet."""
    mark = np.zeros_like(height, bool)
    for i in (0, 1):
        who = np.roll(owner, 1, i)
        h2 = np.roll(height, 1, i)
        seam = (who != owner) & (owner >= 0) & (who >= 0) & (np.abs(height - h2) <= 4)
        mark |= seam
    x, y = np.nonzero(mark)
    z = height[x, y]
    a[x, y, z] = 16
    return mark


@dataclass
class Building:
    plan: Plan
    canvas: Canvas
    surfaces: list[Chart]
    core: np.ndarray
    top: np.ndarray
    owner: np.ndarray
    seams: np.ndarray
    details: dict = field(default_factory=dict)


def raise_shell(p: Plan, *, plain=False, order=False, cut=None):
    surfaces = [chart(p, s) for s in p.strokes]
    core = combine(p, surfaces)
    if cut is not None:
        core[cut] = False
    out = Canvas()
    if plain:
        out.a[core] = 25
    else:
        cladding(p, core, out.a)
    top = np.zeros((N, N), np.int16)
    owner = np.full((N, N), -1, np.int16)
    for idx, c in enumerate(surfaces):
        cover(c, out.a, core, owner, idx, top, order=order)
    seams = valleys(out.a, top, owner)
    if cut is not None:
        out.a[cut] = 0
    return Building(p, out, surfaces, core, top, owner, seams)
