"""Windows, shutters, opened shutters and arches on independently measured walls."""

from __future__ import annotations

from math import pi

import numpy as np

from ..ink import Pens
from ..interlace import pearl
from ..port.spine import stamp


def rail(p, w, s, z, move=0.0, scale=1.0):
    """A bracket with a hook for the shopkeeper's lamp."""
    a = w.at(s, move, z)
    b = w.at(s, move + 7 * scale, z + 1)
    p.line(a, b, 1.34, 43)
    p.line(w.at(s, move, z - 5 * scale), b, 0.95, 105)
    p.line(b, b - [0, 0, 3 * scale], 1.01, 45)
    pearl(p, b - [0, 0, 6.5 * scale], scale)


def capital(p, w, s, low, high, stone):
    frame = [43, 44, 105, 45] if not stone else [33, 36, 105, 38]
    a = w.at(s, 0.8, low)
    b = w.at(s, 0.8, high)
    p.line(a, b, 2.14, frame[0])
    p.line(w.at(s, 2.1, low), w.at(s, 2.1, high), 1.06, frame[1])
    for v, r, c in [
        (0.45, 2.77, frame[1]),
        (2.83, 2.34, frame[2]),
        (high - low - 4, 2.53, frame[2]),
        (high - low - 2, 2.87, frame[1]),
    ]:
        p.oval(a + [0, 0, v], (r, r, 1.6), c)


def frieze(p, w, level, stone=False):
    q = w.margin()
    for dz, r, out, c in [
        (-1, 2.41, 1.42, 35 if stone else 43),
        (0.86, 1.94, 2.35, 37 if stone else 45),
        (1.89, 1.11, 2.87, 105),
    ]:
        p.scatter(w.at(q, out, level + dz), r, c)


def ogive(x, radius):
    rel = np.maximum(0, 1 - (x / radius) ** 2)
    return radius * (np.sqrt(rel) * 0.74 + 0.26 * (1 - abs(x) / radius))


def lancets(p, w, mid, hw, bottom, top, model, kind, frame=44):
    # An entire set of panes follows one strip coordinate chart.
    count = 2 if (kind == 2 and hw > 7.1) else 1
    size = hw / count
    for j in range(count):
        center = mid - hw + (j + 0.5) * size * 2
        a = size * 0.91
        u = np.linspace(-a, a, max(8, round(a * 3)))[:, None]
        arch = ogive(u, a) * (0.67 if kind == 0 else 1.06)
        head = top + arch - a * 0.94
        z = np.arange(0, top - bottom + 4)[None, :] + bottom
        ok = z <= head
        bars = (abs(u) < 0.66) | (abs(z - top + a * 1.05) < 0.94)
        if kind == 1:
            bars = bars | (
                (np.abs(u) + abs(z - top + a * 1.07) < a * 1.03)
                & (np.abs(np.abs(u) + abs(z - top + a * 1.07) - a * 0.59) < 0.89)
            )
        glow = 129 + (z > bottom + 3).astype(int) + (z > ((bottom + top) / 2)).astype(int)
        ink = np.where(bars, 45, glow)
        pane = w.at(center + u, 1.42, z)
        p.scatter(pane[ok], 1.01, ink[ok])
        for sign in [-1, 1]:
            s = center + sign * a
            p.line(w.at(s, 1.71, bottom), w.at(s, 1.71, top - a * 0.91), 1.13, frame)
        for raise_by, r, c, out in [(0, 1.35, frame, 1.82), (1.48, 0.83, 105, 1.9)]:
            p.scatter(w.at(center + u[:, 0], out, head[:, 0] + raise_by), r, c)
    p.scatter(w.at(np.linspace(mid - hw - 1, mid + hw + 1, round(3 * hw)), 2.54, bottom), 1.49, frame)
    if kind != 2:
        p.oval(w.at(mid, 2.07, top + 1.13), 1.88, 105)


def gallery(p, w, x, lo, hi, height, kind, rng):
    # A short bow window or planted balcony, fitted to an actual opening.
    s = np.linspace(lo, hi, max(8, int(1.61 * (hi - lo))))
    v = (s - lo) / (hi - lo)
    size = 2.6 + 4.85 * np.sin(pi * v) ** 0.71
    top = w.at(s, size, height)
    for c, r, dz in [(44, 1.89, 0), (105, 1.16, 1.26), (44, 1.25, 6.67)]:
        p.scatter(top + [0, 0, dz], r, c)
    for i in np.rint(np.linspace(0, len(s) - 1, max(4, round((hi - lo) * 0.27)))).astype(int):
        a = top[i]
        p.line(a, w.at(s[i], 0.91, height), 1.86, 45)
        p.line(a, a + [0, 0, 6.2], 1.02, 104)
        p.oval(a + [0, 0, 6.87], 1.24, 106)
        if i in (0, len(s) - 1) or kind == 2:
            p.line(w.at(s[i], 1.73, height - 5.1), a, 1.09, 44)
    if rng.random() < 0.62:
        vines = w.at(s, size - 0.7, height + 3.68)
        p.scatter(vines, (1.83 + np.sin(9 * v + 1) ** 2), 174)
        for i in rng.choice(len(s), round((hi - lo) * 0.49), replace=False):
            tint = int(rng.choice([215, 217, 184, 186]))
            q = vines[i]
            a = q + rng.uniform(-2.6, 2.6, 3)
            p.line(q, a, 1.16, 176)
            p.oval(a, 1.73, tint)


def panel(p, model, w, low, high, *, road, exposed, number):
    rng = model.rng(200 + number)
    span = high - low
    if road and low == 0:
        # Independent arched doors, one per station. The returned walls are
        # outside them. There are no divisions between neighboring stations.
        center = w.s(model.doors)
        edge = np.r_[0.0, 0.5 * (center[1:] + center[:-1]), w.length]
    else:
        count = max(1, round(w.length / rng.uniform(21, 29)))
        edge = np.linspace(0, w.length, count + 1)
        center = 0.5 * (edge[1:] + edge[:-1])
    open_arc = road and low == 0
    stone = model.plan.style == "steeple" and low == 0
    q = w.margin(0.78)
    s = q[:, None]
    z = np.arange(int(np.ceil(span + 1)))[None, :]
    col = np.searchsorted(edge[1:-1], s)
    half = 0.5 * np.diff(edge)[col]
    rel = s - center[col]
    # Limewash, exposed stone at the feet, and a repeat along the sill.
    bricks = ((s + np.floor(z / 4) * 6.17) // 11 + np.floor(z / 4) * 3) % 5
    ink = model.wall + np.where(bricks < 1, -1, np.where(bricks < 3, 0, 1))
    if stone:
        ink = 34 + bricks
    ink = np.where(z < 5.0, 33 + bricks, ink)
    ink = np.where((abs(z - 6) < 1) | (abs(z - span + 4) < 1), 44, ink)
    keep = np.ones(ink.shape, bool)
    if open_arc:
        arch = np.minimum(19, np.minimum(center - edge[:-1], edge[1:] - center) - 3.5)
        top = span - 5.1 - 0.56 * arch[col] + 0.56 * ogive(rel, arch[col])
        keep = (abs(rel) > arch[col]) | (z >= top)
        for m, r in zip(center, arch):
            u = np.linspace(-r, r, round(3 * r))
            a = high - 5.1 - 0.56 * r + 0.56 * ogive(u, r)
            for d, tint in [(1.71, 44), (2.8, 105)]:
                p.scatter(w.at(m + u, d, a), 1.56 if tint == 44 else 1.03, tint)
            for sign in [-1, 1]:
                k = m + sign * r
                capital(p, w, k, low, high - 5.1 - 0.56 * r, stone)
                rail(p, w, k, high - 7.3 - 0.45 * r, scale=0.91)
            p.oval(w.at(m, 2.63, high - 4.48), 2.4, 105)
    else:
        # Actual transmission to the inside face. Kept slightly smaller
        # than the exterior trim to avoid leaks around angled mullions.
        k = rel / half
        inner = (abs(k) < 0.56) & (z > span * 0.29) & (z < span - 7 - 0.58 * np.abs(k) ** 2 * half)
        m = (abs(rel) < 0.79) | (abs(z - span * 0.62) < 0.74)
        ink = np.where(inner, np.where(m, 44, np.where(z < span * 0.49, 129, 130)), ink)
    wall = w.at(s, 0, z + low)
    p.scatter(wall[keep], 1.33, ink[keep])
    for t in edge:
        capital(p, w, t, low, high, stone)
    if not open_arc:
        kind = int(rng.choice([0, 1, 1, 2]))
        threshold = rng.uniform(0.10, 0.53)
        for i, m in enumerate(center):
            a, b = edge[i : i + 2]
            hw = (b - a) * (0.31 if kind != 2 else 0.34)
            if not exposed and rng.random() < 0.34:
                for sign in [-1, 1]:
                    p.line(
                        w.at(m + sign * (m - a - 2), 1.49, low + 5),
                        w.at(m - sign * (m - a - 2), 1.49, high - 4),
                        1.04,
                        45,
                    )
                continue
            bottom = low + max(7.2, 0.26 * span)
            lancets(p, w, m, hw, bottom, high - 6.4, model, kind)
            if exposed and rng.random() < threshold and hw > 5.3:
                gallery(p, w, m, a + 2, b - 2, bottom - 4, kind, rng)
            elif rng.random() < 0.31 and hw >= 7.2:
                for sign in [-1, 1]:
                    s0 = m + sign * (hw + 1.5)
                    p.line(w.at(s0, 1.71, bottom), w.at(s0, 1.71, high - 9.8), 1.73, model.hue)
    if low > 0:
        frieze(p, w, low, stone)
    if high == model.levels[-1]:
        frieze(p, w, high, stone)


def loggia(p, model, w, high, number, road, exposed):
    rng = model.rng(230 + number)
    if road:
        t = w.s(model.doors)
        edge = np.r_[0.0, 0.5 * (t[1:] + t[:-1]), w.length]
    else:
        edge = np.linspace(0, w.length, 1 + max(1, round(w.length / 39)))
    for j, q in enumerate(edge):
        capital(p, w, q, 0.0, high, False)
        p.line(w.at(q, 1, 11), w.at(q, 1, high - 3), 2.63, 44)
        if j % 2 == 0:
            rail(p, w, q, high - 6.0, scale=0.98)
        for sign in [-1, 1]:
            if (sign < 0 and j == 0) or (sign > 0 and j == len(edge) - 1):
                continue
            p.tube(
                [
                    w.at(q, 1, high - 13),
                    w.at(q + sign * 3.7, 1, high - 5.1),
                    w.at(q + sign * 12, 1, high - 1.5),
                ],
                [1.95, 1.89, 1.5],
                45,
            )
            p.line(w.at(q, 1, high - 5), w.at(q, 5.0, high - 1), 1.17, 105)
        p.oval(w.at(q, 2.3, high - 12), (2, 2, 2), 104)
    for a, b in zip(edge, edge[1:]):
        u = np.linspace(a, b, round((b - a) * 2))
        f = (u - a) / (b - a)
        curve = high - 4.94 - 3.42 * abs(np.cos(pi * f)) ** 1.44
        if not road:
            p.scatter(w.at(u, 0.3, 4), 2.42, 45)
            p.scatter(w.at(u, 0.3, 8), 1.43, 104)
            for t in np.linspace(a, b, max(3, round((b - a) * 0.22))):
                p.line(w.at(t, 0, 0.3), w.at(t, 0, 8.2), 1.21, 44)
        if model.frontage == "bower":
            p.scatter(w.at(u, 1.7, curve), 2 + np.cos(f * 26) * 0.5, 173)
            for t in u[::6]:
                mid = w.at(t, 1.7, high - 1.74)
                length = rng.uniform(5, 12)
                end = mid + [0, 1.4, -length]
                p.line(mid, end, 1.5, 174)
                p.oval(end, (1.63, 1.71, 2.55), int(rng.choice([185, 184, 215])))
        else:
            p.scatter(w.at(u, 0.8, curve), 1.38, 104)
            for t in np.linspace(a, b, max(3, round((b - a) / 6))):
                p.line(w.at(t, 0.8, np.interp(t, u, curve)), w.at(t, 0.8, high), 1.01, 45)
    frieze(p, w, high)


def awning(p, w, a, b, z, hue):
    # A scalloped cloth apron bows away from the wall.
    n = round((b - a) / 7.7)
    s = np.linspace(a, b, max(21, round(1.8 * (b - a))))[:, None]
    f = (s - a) / (b - a) * n
    t = np.linspace(0, 1, 24)[None, :]
    out = 1 + 9.0 * t + 2.1 * t * t
    hem = z - 7.21 * t - 1.19 * np.sin(pi * t)
    shade = np.where(np.floor(f) % 2 == 0, 26, hue + 1)
    stamp(p, w.at(s, out, hem), 1.12, shade)
    for t in [1, 2, 3]:
        drop = np.abs(np.sin(pi * f[:, 0])) ** 0.71 * t - 0.5
        p.scatter(w.at(s[:, 0], 12.0, z - 7.2 - drop), 1.09, (shade[:, 0] + 1) if t < 3 else 106)
    for q in [a, b]:
        p.line(w.at(q, 1, z - 11), w.at(q, 12, z - 7), 1.21, 44)
        p.line(w.at(q, 12, z - 7), w.at(q, 1, z + 0.01), 1.22, 104)


def walls(model):
    p = Pens()
    for j, side in enumerate(["street", "water", "left", "right"]):
        w = model.trace(side)
        road = side == "street"
        visible = side in ("street", "water")
        for i, (low, high) in enumerate(zip(model.levels, model.levels[1:])):
            if i == 0 and model.frontage in ("porch", "stalls", "bower"):
                loggia(p, model, w, high, j, road, visible)
            else:
                panel(p, model, w, low, high, road=road, exposed=visible, number=j * 20 + i)
        if model.frontage == "shop" and side == "water" and model.rng(257).random() < 0.65:
            n = max(1, round(w.length / 66.0))
            v = np.linspace(0, w.length, n + 1)
            for a, b in zip(v[:-1], v[1:]):
                awning(p, w, a + 3, b - 3, model.levels[1] - 2, model.hue)
    return p
