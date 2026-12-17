"""Two curved arcades, a clerestory and a changing roof section."""

from __future__ import annotations

from math import pi, tau

import numpy as np

from ..interlace import pearl
from .spine import coords, stamp


def arcade(w, tr, side):
    step = tr.spacing[1] - tr.spacing[0]
    s = np.linspace(tr.start, tr.end, int((tr.end - tr.start) * 2.6) + 1)[:, None]
    h = np.arange(0.0, 57.0, 0.71)[None, :]
    u = (s - tr.start) / step
    bay = np.floor(u)
    d = abs((u - bay) * 2.0 - 1.0)
    rim = tr.eave(s, side)
    crest = rim - 3.6 - 10.0 * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - (d * 1.02) ** 2)))
    framed = (h < 10.0) | (h > crest) | (d > 0.79)
    # A few fully open balconies interrupt the traceried glazing.
    open_air = (bay.astype(int) + tr.seed + side) % 3 == 0
    pane = ~open_air | framed
    upper = crest - h < 2.2
    stud = (d < 0.089) | (abs(h - (crest - 6.2)) < 0.86) | (abs(d - 0.79) < 0.115)
    stretch = h - 11.0
    z = 24 + np.floor(((s * 0.33 + h * 0.16 + tr.seed) % 2))
    shade = 94 + np.rint(1.4 * np.sin(u * 2.5 + 0.35 * h) + 0.99 * np.cos(h * 0.32) + 0.5)
    warm = (bay + tr.seed + side) % 5 != 3
    glass = np.where(warm, np.where(h < 16.0, 129, 130 + (h > 21)), shade)
    ink = np.where(framed, z, glass)
    ink = np.where((d > 0.83) | ((stud | upper) & ~framed), 44, ink)
    ink = np.where(h < 8.0, 72 + (np.floor(s / 4.0) % 3), ink)
    ink = np.where((h < 3.0) | (abs(stretch) < 1.42) | (h >= rim - 2.0), 45, ink)
    ink = np.where((abs(h - 7.6) < 0.88) | (abs(h - (rim - 4.7)) < 0.81), 105, ink)
    use = pane & (h <= rim + 4.0)
    q = tr.edge(s, side, h, 5.5)
    w.scatter(q[use], 1.11, ink[use])
    # A window is a local strip, parameterized by station and height.
    for j, (a, b) in enumerate(zip(tr.spacing[:-1], tr.spacing[1:])):
        t = np.linspace(a, b, 73)
        angle = (t - a) / (b - a) * 2 - 1.0
        cap = tr.eave(t, side) - 4.1 - 10.9 * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - angle**2)))
        for v, c, r in ((0.65, 45, 1.96), (-1.0, 104, 1.1)):
            w.scatter(tr.edge(t, side, cap + v, 3.81), r, c)
        for y in [9.0, 12.2]:
            w.scatter(tr.edge(t, side, y, 3.82), 1.29, 45 if y > 10 else 105)
        if (j + tr.seed + side) % 3 == 0:
            for x in np.linspace(a + 4.0, b - 4.0, 4):
                w.line(tr.edge(x, side, 0.0, 4.0), tr.edge(x, side, 10.6, 4.0), 1.22, 44)
        else:
            at = (a + b) * 0.5
            med = tr.edge(at, side, tr.eave(at, side) - 2.7, 3.1)
            w.oval(med, (1.83, 3.36, 3.48), 104)
            w.oval(med + [side, 0, 0], (1.75, 2.31, 2.63), 106)
    for i, k in enumerate(tr.spacing):
        h = tr.eave(k, side)
        p = tr.edge(k, side, 0.0, 4.84)
        w.line(p - [0, 0, 7.0], p + [0, 0, h + 1.0], 2.3, 43)
        w.line(p + [side * 1.6, 0, -6.0], p + [side * 1.61, 0.0, h], 1.29, 47)
        for z, c, r in [
            (-3.0, 103, 3.4),
            (2.0, 44, 3.2),
            (4.0, 104, 3.17),
            (11.0, 103, 3.0),
            (h - 8.0, 105, 3.14),
            (h - 4.0, 45, 3.37),
        ]:
            w.oval(p + [0, 0, z], (r, r, 1.51), c)
        # Canted brackets hold up the projecting corners.
        wing = tr.edge(k, side, h + 1.0, -5.3)
        w.tube([p + [0, 0, h - 15.0], p + [side * 3, 0, h - 7.0], wing], [2.61, 2.17, 2.06], 45)
        if i % 2 == 0:
            tip = wing + [side * 2.0, 0, -10.5]
            w.line(wing, tip, 1.06, 104)
            pearl(w, tip, 0.93)


def roof_level(tr, s, side, band, t):
    """Two independent continuous eaves. Each spans its own width."""
    mid = tr.middle(s)
    radius = tr.sizes[side](s) - side * mid
    h = tr.eave(s, side)
    apex = tr.crown(s)
    width = 0.52 * radius
    ridge = h + 9.2
    flare = 2.0 * np.cos((s - tr.start) / (tr.end - tr.start) * pi * 2.0)
    if band == "skirt":
        x = width - 2.5 + t * (radius + 8.9 - width)
        z = h + (1.0 - t) ** 1.57 * 9.96 + (t**7) * 3.25 + flare * t * t
    else:
        x = t * (width + 4.3)
        if tr.style == "round":
            f = np.sqrt(np.maximum(0.01, 1.0 - (0.991 * t) ** 2))
        elif tr.style == "sail":
            f = (1.0 - t) ** 1.72
        else:
            f = 0.46 * (1.0 - t) + 0.54 * (1.0 - t) ** 1.75
        z = ridge + 9.7 + (apex - ridge - 9.7) * f + t**6 * 2.7
    return tr.point(s, mid + side * x, z)


def glazing(w, tr, sign):
    s = np.linspace(tr.start, tr.end, int((tr.end - tr.start) * 2.1))[:, None]
    rise = np.linspace(6.0, 23.0, 23)[None, :]
    v = tr.middle(s)
    offset = sign * (tr.sizes[sign](s) - sign * v) * 0.52
    e = tr.eave(s, sign)
    pts = tr.point(s, offset + v, rise + e)
    d = (s - tr.start) / (tr.spacing[1] - tr.spacing[0])
    post = abs(d * 2 - np.round(d * 2)) < 0.097
    glass = 129.0 + (rise >= 10.0) + (rise >= 17.0)
    ink = np.where(post | (abs(rise - 13.0) < 0.81), 44, glass)
    ink = np.where((rise < 9.0) | (rise > 19.0), 46, ink)
    stamp(w, pts, 1.13, ink)
    for h, r, c in [(8.0, 1.57, 105), (19.0, 1.6, 45)]:
        w.scatter(tr.point(s[:, 0], (v + offset)[:, 0] + sign * 1.21, e[:, 0] + h), r, c)


def tiles(w, tr, side, band):
    lo = tr.start - 7.0
    hi = tr.end + 7.0
    s = np.linspace(lo, hi, int((hi - lo) * 2.11) + 1)[:, None]
    t = np.linspace(0.0, 1.0, 95)[None, :]
    q = roof_level(tr, s, side, band, t)
    pitch = 7 if band == "skirt" else 9
    row = np.floor(t * pitch)
    # Row ends lap over the course immediately below, each with a short
    # highlight on its sunward edge. Ridge caps mask the two meeting faces.
    k = np.floor((s + (row % 2) * 2.85) / 5.72)
    v = np.sin(0.7 * k + row * 0.83 + tr.seed * 3.7) + 0.36 * np.cos(k * 13.4 - row * 1.37)
    edge = t * pitch - row
    shade = 4 + np.rint(v) + 1.0 * (edge > 0.69) - 1.0 * (edge < 0.12) + 1.0 * (t > 0.69)
    shade = np.clip(shade, 2, 8)
    stamp(w, q - [0, 0, 1.74], 1.76, 44)
    stamp(w, q, 1.49, shade - 1)
    up = q + coords(0.0, 0.0, edge * 0.88 + v * 0.32)
    stamp(w, up, 1.27, shade)
    for d, dk, r, c in [(1.0, -0.99, 2.18, 45), (1.0, 0.45, 1.63, 105), (0.943, 0.86, 1.24, 73)]:
        p = roof_level(tr, s[:, 0], side, band, d)
        w.scatter(p + [0.0, 0.0, dk], r, c)
    for j, k in enumerate([lo, *tr.spacing, hi]):
        p = roof_level(tr, k, side, band, t.ravel())
        end = k in [lo, hi]
        col = 105 if end or j % 3 == 1 else 76
        w.scatter(p + [0.0, 0.0, 0.66], 1.85, 44 if end else 3)
        w.scatter(p + [0.0, 0.0, 1.61], 1.29, col)
        w.oval(p[-1], 2.36, 105)
        # Timber hoops inside frame the sightline along the platform.
        if not end:
            w.scatter(p - [0.0, 0.0, 3.02], 1.54, 46)


def entrances(w, tr):
    for s, sign in [(tr.start, -1), (tr.end, 1)]:
        roof = tr.crown(s)
        y = tr.low + s
        center = tr.center(s)
        # A permanent tall opening with a swept arch and stained rose above.
        for side in (-1, 1):
            for band in ("skirt", "vault"):
                r = roof_level(tr, s, side, band, np.linspace(0.0, 1.0, 91))
                going = r[:, 0] - center
                mask = (abs(going) > 13.0) | (r[:, 2] > 41.0)
                lower = np.where(
                    abs(going) < 13.0, 27.0 + 9.0 * np.sqrt(np.maximum(0.0, 1.0 - (going / 13.0) ** 2)), 0.0
                )
                h = np.arange(0, 110.0)
                use = (h >= lower[:, None]) & (h <= r[:, 2:] + 0.54) & mask[:, None]
                z = np.broadcast_to(h, use.shape)
                x = np.broadcast_to(going[:, None], use.shape)
                pattern = (abs(np.mod(x + 3.6, 7.2) - 3.6) < 0.86) | (abs(z - 9.3) < 1.41)
                warm = (abs(x) > 15.0) & (z > 11.0) & (z < tr.cornice - 4.0)
                wall = np.where(pattern, 44, np.where(warm, 130.0, 25.0 + np.floor(z % 9.0 / 6.0)))
                p = coords(x[use] + center, y, z[use])
                w.scatter(p, 1.21, wall[use])
            p = tr.point(s, side * 13.0, 0.0)
            w.line(p - [0, 0, 4.0], p + [0, 0, 31.0], 2.33, 44)
            w.line(p + [0, sign * 1.65, 0], p + [0, sign * 1.65, 27.0], 1.27, 105)
            pearl(w, p + [side * 3.0, sign * 5.0, 22.0], 1.02)
            w.line(p + [0.0, 0.0, 27.0], p + [side * 3.0, sign * 5.0, 27.0], 1.33, 45)
        a = np.linspace(0.0, pi, 99)
        arch = coords(center + 13.0 * np.cos(a), y, 26.8 + 10.5 * np.sin(a))
        w.scatter(arch, 2.56, 44)
        w.scatter(arch + [0.0, sign * 1.57, 0.0], 1.32, 105)
        lamp = np.array([center, y + sign * 1.8, min(roof - 10.0, 49.0)])
        for depth, r, c in [
            (0.0, 12.6, 44),
            (1.0, 11.5, 104),
            (2.0, 10.4, 105),
            (3.0, 9.5, 44),
            (4.0, 8.6, 131),
        ]:
            w.oval(lamp + [0.0, sign * depth, 0.0], (r, 1.83, r), c)
        for v in np.linspace(0.0, tau, 8, endpoint=False):
            d = np.array([np.cos(v), 0.0, np.sin(v)])
            w.line(lamp + [0.0, sign * 5.0, 0.0], lamp + [0.0, sign * 5.0, 0.0] + d * 9.2, 0.95, 104)
            w.oval(lamp + d * 11.6 + [0.0, sign * 2.0, 0.0], 1.35, 106)
        w.oval(lamp + [0.0, sign * 6.0, 0.0], (3.3, 1.91, 3.3), 106)


def awning(w, tr):
    for side in (-1, 1):
        arcade(w, tr, side)
        glazing(w, tr, side)
        tiles(w, tr, side, "skirt")
        tiles(w, tr, side, "vault")
    entrances(w, tr)
    s = np.linspace(tr.start - 8, tr.end + 8, 481)
    p = tr.point(s, tr.middle(s), tr.crown(s))
    w.scatter(p, 2.74, 44)
    w.scatter(p + [0, 0, 1.98], 2.26, 105)
    w.scatter(p + [0, 0, 3.47], 1.27, 106)
    for j in [0, -1]:
        w.oval(p[j] + [0, 0, 3.5], 3.4, 105)
        w.oval(p[j] + [0, 0, 7.5], (2.0, 2.0, 4.5), 106)
