"""Large accents whose available space comes from the measured architecture."""

from __future__ import annotations

from math import pi, tau
import numpy as np
from .volume import N, unit, norm, polar
from .runs import Frame, index
from .joinery import gate


def instrument(w, xy, base, r, phase, clock=0.0):
    """A bowl on three forks supporting an inclined dial and a small golden sun."""
    diameter = min(2.2 * r, 59.0, (N - base - 5) * 0.75)
    if diameter < 23:
        return
    scale = diameter / 50.0

    def point(x, y, h):
        return np.array([xy[0] + x * scale, xy[1] + y * scale, base + h * scale])

    # The stepped plinth clears the upper balustrade.
    for h in range(-3, 16):
        rad = (15 - 5 * np.sin(np.clip((h + 1) / 17.0, 0, 1) * pi)) * scale
        color = 105 if h in (3, 12, 15) else 34 + h % 3
        w.oval(point(0, 0, h), [rad, rad, 1.21], color)
    for i in range(4):
        d = polar(i * tau / 4 + phase)
        w.tube(
            [point(*d * 9, 5), point(*d * 21, 12), point(*d * 21, 27), point(*d * 24, 30)],
            [2.8, 2.5, 1.37, 1.72],
            104,
        )
        w.oval(point(*d * 24, 30), 2.46, 106)
    center = point(0, 0, 35.0)
    angles = np.linspace(0, tau, 101)
    for j, (a, slope, radius, width, ink) in enumerate(
        (
            (0.0, 0.23, 26, 1.56, 104),
            (0.17, 1.57, 23, 1.61, 105),
            (1.67, 1.25, 22, 1.32, 106),
            (-0.24, -0.75, 24, 1.38, 104),
        )
    ):
        # The outer, graduated rim stays fixed to the four forks. The inner
        # rings may turn with the astronomical clock in the moving study.
        a += clock * (0.0, 0.38, -0.6, 0.23)[j]
        v = np.r_[polar(a + phase), 0.0]
        lateral = np.r_[-v[1], v[0], 0.0] * np.cos(slope) + [0, 0, np.sin(slope)]
        d = np.outer(np.cos(angles), v) + np.outer(np.sin(angles), lateral)
        orbit = center + d * radius * scale
        w.tube(orbit, width, ink, False)
        if j == 0:
            for i, pt in enumerate(orbit[:-1:5]):
                high = 2.05 if i % 5 else 5.3
                w.line(pt, pt + [0, 0, high * scale], 1.13, 106)
                if i % 5 == 0:
                    w.oval(pt + [0, 0, high * scale], 1.87, 131)
        elif j == 1:
            w.line(orbit[25], orbit[75], 1.24, 104)
            w.line(orbit[0], orbit[50], 0.96, 105)
        else:
            w.oval(orbit[(38 * j) % 100], 3.44 * scale, 75 if j == 2 else 131)
    for a in np.linspace(0, tau, 13)[:-1]:
        u = np.array([np.cos(a), 0.29 * np.cos(a), np.sin(a)])
        w.tube([center, center + u * 10 * scale, center + u * 14 * scale], [2.04, 1.96, 0.75], 105)
    w.oval(center, 8.2 * scale, 130)
    w.oval(center - [1, 1, 0], 6.8 * scale, 132)
    w.line(point(0, 0, 55), point(0, 0, 64), 1.17, 103)
    w.oval(point(0, 0, 61.5), 2.56, 106)


def dial(b):
    count = 0
    settings = []
    for i, c in enumerate(b.surfaces):
        s = c.source
        if s.section != "parapet" or "high" not in s.tags:
            continue
        valid = (b.owner[c.loc] == i) & (c.depth > s.radius * 0.5)
        if not valid.any():
            continue
        z = int(c.top[valid].max())
        xy = np.array(s.path[0])
        phase = b.plan.rng(126).uniform(-0.11, 0.69)
        instrument(b.canvas, xy, z, s.radius, phase)
        settings.append((xy.tolist(), z, s.radius, phase))
        count += 1
    b.details["dials"] = count
    b.details["instruments"] = settings


def suspension(w, a, b, z, rng):
    """A shallow hanging deck and two deeper catenaries with vertical hangers."""
    direction = unit(b - a)
    side = np.array([-direction[1], direction[0]])
    gap = norm(b - a)
    k = max(6, round(gap / 3.18))
    t = np.linspace(0, 1, 2 * k + 1)
    axis = a[None, :] + (b - a)[None, :] * t[:, None]
    amount = 0.16 * gap
    # Both cables are fitted through their attachment points.
    sag = (np.cosh((t - 0.5) * 1.56) - np.cosh(0.78)) / (np.cosh(0.78) - 1)
    mid = z + np.rint(sag * min(0.066 * gap, 11))
    ext = np.c_[axis, mid]
    d = np.r_[side, 0.0]
    for i, pt in enumerate(ext):
        color = 54 + i // 2 % 3
        w.line(pt - d * 9 - [0, 0, 1], pt + d * 9 - [0, 0, 1], 1.72, color)
    for sign in (-1, 1):
        anchors = ext + sign * d * 9
        top = np.c_[anchors[:, :2], z + 19 + amount + amount * sag]
        w.tube(top, 1.29, 46, False)
        for end in [0, -1]:
            peak = top[end] + [0, 0, 2.0]
            w.line(anchors[end] - [0, 0, 7], peak, 1.87, 44)
            w.oval(peak, 2.41, 105)
        for h, gauge, col in [(10, 1.11, 45), (-2, 1.54, 44)]:
            w.tube(anchors + [0, 0, h], gauge, col, False)
        for j in range(1, len(t) - 1, 4):
            w.line(anchors[j] - [0, 0, 2], top[j], 0.97, 45)
            if j % 16 == 5:
                w.line(anchors[j] - [0, 0, 3], anchors[j] - [0, 0, 7], 0.93, 105)
                w.oval(anchors[j] - [0, 0, 8], (1.86, 1.86, 2.52), 130)
                w.oval(anchors[j] - [0, 0, 10], (1.99, 1.99, 1.16), 105)


def raised_paths(b):
    saved = []
    for link in b.plan.traces.get("rope", []):
        z = link["z"]
        a, c = np.array(link["a"]), np.array(link["b"])
        direction = unit(c - a)
        pts = np.linspace(a, c, round(norm(a - c) * 2))
        x, y = index(pts)
        ok = ~b.core[x, y, z + 13]
        free = np.diff(np.r_[0, ok, 0].astype(int))
        intervals = [(i, j) for i, j in zip(np.flatnonzero(free == 1), np.flatnonzero(free == -1))]
        if not intervals:
            continue
        i, j = max(intervals, key=lambda pair: pair[1] - pair[0])
        if j - i < 16:
            continue
        start, end = pts[i], pts[j - 1]
        suspension(b.canvas, start - direction * 3.0, end + direction * 3.0, z, b.plan.rng(128))
        for q, d in [(start, direction), (end, -direction)]:
            f = Frame(q, d)
            gate(b.canvas, f, z)
        saved.append([start.tolist(), end.tolist(), int(z)])
    b.details["hanging"] = saved
