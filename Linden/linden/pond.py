"""Waterline, floating lotus leaves, ripples and clusters of small flowers."""

from __future__ import annotations

from math import pi, tau
import numpy as np

from .volume import Canvas, C, N, X, Y, norm, polar
from .shell import columns

SURFACE = 10


def pool(w, root, dock, rng):
    # Bound the pool by overlapping waves with room for the root and the pier.
    x, y = X - C, Y - C
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    bank = 158.0 + 13.0 * np.sin(3.0 * theta + rng.uniform(-pi, pi)) + 7.0 * np.cos(5 * theta + 0.26)
    bank += 4.4 * np.sin(theta * 8.7 + 1.0) + 2.0 * np.cos(theta * 19.0)
    bank += 2.0 * np.cos(x * 0.13 + y * 0.03)
    d = bank - r
    wet = np.hypot(X - dock.center[0], Y - dock.center[1])
    rear = np.hypot(X - root[0], Y - root[1])
    for more in (dock.deck + 22.0 - wet, 48.0 - rear):
        # Smooth the banks where the pad and the root meet the waterline.
        q = np.maximum(0.0, 37.0 - np.abs(d - more)) ** 2 / 148.0
        d = np.maximum(d, more) + q
    d = np.minimum(d, np.minimum(np.minimum(X, Y), np.minimum(N - X - 1, N - Y - 1)) - 6)
    swell = np.sin(0.059 * x + 0.079 * y + 0.5) + np.cos(0.129 * y + 0.7 * np.sin(x * 0.116))
    flicker = np.sin(0.34 * y - 0.12 * x + 0.077 * np.sqrt(wet) * 2.0) + np.sin(0.25 * y + 0.12 * x)
    broad = 194.0 - 1.0 * np.clip((d - 18.0) / 72.0, 0.0, 1.0) + 0.31 * swell + 0.29 * flicker
    for z in range(2, SURFACE + 1):
        value = 190 + ((z - 2) // 3) + (d % 9 < 1.2) * (z > 6)
        ok = d > max(0.7, 2.2 * (8 - z))
        w.a[:, :, z][ok] = value[ok]
    dry = d < 0.7
    top = w.a[:, :, SURFACE]
    ink = np.rint(broad)
    edge = d + 0.9 * flicker
    ink += np.where((edge < 4) | (edge > 7) & (edge < 10), 1, 0)
    ink += np.where((rear < 54) | (wet < dock.deck + 15), 1, 0)
    top[~dry] = np.clip(ink[~dry], 192, 197)
    # Thin cyan flecks catch the light, with real thin shadows underneath.
    for _ in range(195):
        a = rng.uniform(0, tau)
        pos = C + polar(a) * rng.uniform(40, 175)
        wide = rng.uniform(1.8, 8.8)
        if d[tuple(np.rint(pos).astype(int))] < wide + 5.0:
            continue
        w.oval(np.r_[pos, SURFACE + 0.57], (wide, 0.82, 0.66), int(rng.integers(195, 199)))
    return d


def ripple(w, c, size, rng):
    for i in range(5):
        begin = rng.uniform(0, tau)
        a = np.linspace(begin, begin + rng.uniform(0.27, 1.82), 29)
        q = polar(a) * (size * (1.28 + 0.12 * i) + 4.0) + c
        w.tube(np.c_[q, np.full(len(q), SURFACE)], 1.04, 196 + i % 2, False)


def pad(w, c, r, angle, rng, height=13):
    """A shallow dished pad opens along one sector. Veins spread from the notch."""
    lo = np.maximum(0, (c - r * 1.15 - 1).astype(int))
    hi = np.minimum(N, (c + r * 1.15 + 2).astype(int))
    x, y = np.ogrid[lo[0] : hi[0], lo[1] : hi[1]]
    d = np.hypot(x - c[0], y - c[1])
    a = (np.arctan2(y - c[1], x - c[0]) - angle + pi) % tau - pi
    phase = rng.uniform(0.0, pi)
    t = d / (r * (0.97 + 0.063 * np.sin(a * 3 + phase) + 0.031 * np.sin(a * 7.0) + 0.017 * np.sin(a * 12.0)))
    slit = (abs(a) < 0.16 + 0.06 * np.cos(a + phase)) & (t > 0.12)
    on = (t < 1.0) & ~slit
    i, j = np.nonzero(on)
    z = height + np.rint(
        0.5 * np.sin(4.0 * a + 1.0) * t + t**6 * (1.62 + 0.6 * np.sin(7.0 * a + phase))
    ).astype(int)
    tip = np.abs(np.sin((a + phase + 0.088 * t * t) * 5.5)) * t * r / 5.5
    ribs = tip < 0.65
    light = rng.integers(0, 3)
    pattern = 172 + light + np.rint(0.91 * t + np.sin(a * 3 + 0.2) * 0.68).astype(int)
    pattern += ribs + (t > 0.92).astype(int)
    pattern = np.minimum(178, pattern)
    u, v = i + lo[0], j + lo[1]
    columns(w.a, u, v, 10, z[i, j], 171 + int(light))
    w.a[u, v, z[i, j]] = pattern[i, j]


def lotus(w, p, r, rng):
    """Opposing fans of petals around a short crown of stamens."""
    phase = rng.uniform(-pi, pi)
    color = 210 if rng.random() < 0.72 else 180
    q = np.linspace(0.0, 1.0, 20)
    w.oval(p, (r * 0.27, r * 0.27, 4.2), 173)
    for row, n in enumerate((10, 8, 5)):
        d = r * np.sin((0.51 - row * 0.095) * pi * q) * (1.0 - row * 0.21)
        lift = r * (q**1.45 * (0.42 + 0.32 * row) + q * 0.21)
        width = r * (0.029 + 0.21 * np.sin(q * pi) ** 0.68) * (1.0 - row * 0.13)
        for i in range(n):
            angle = phase + tau * (i + 0.12 * row) / n
            across = polar(angle + pi * 0.5)
            centers = np.c_[d[:, None] * polar(angle), lift * rng.uniform(0.87, 1.14)] + p
            shade = color + np.clip(np.rint(3.0 + row * 0.5 + q * 4.0), 1, 8)
            for side in (-1.0, -0.73, -0.25, 0, 0.25, 0.73, 1.0):
                line = centers + (side * width)[:, None] * np.r_[across, 0.32 * side]
                w.scatter(line, np.maximum(0.84, width * 0.51), shade + (abs(side) > 0.9))
    top = p + [0, 0, r * 0.75]
    w.oval(top, (0.27 * r, 0.27 * r, 0.26 * r), 106)
    for a in np.arange(6) * tau / 6:
        w.oval(top + np.r_[polar(a) * 0.21 * r, r * 0.13], 1.19, 132)


def reed(w, p, rng, size=1.0):
    """A small tuft of curling blades and the occasional beadlike seed head."""
    base = np.r_[p, SURFACE - 2]
    n = int(rng.integers(7, 14))
    for j in range(n):
        angle = 2.4 * j
        height = size * rng.uniform(12, 41)
        width = rng.uniform(4, 15) * size
        f = polar(angle + rng.uniform(-0.16, 0.16))
        tip = base + np.r_[f * width, height]
        bend = base + np.r_[f * width * 0.47, height * 0.93]
        path = [base, base + [0, 0, height * 0.37], bend, tip]
        w.tube(path, [1.7, 2.13, 1.28, 1.14], int(rng.integers(173, 177)))
        if j % 5 == 0:
            end = tip + [0, 0, 4]
            w.line(tip, end, 1.0, 175)
            w.oval(end, (1.67, 1.67, 4.85), int(rng.choice([105, 214, 185, 186])))
            w.oval(end + [0, 0, 3.71], 1.46, 106)


def nursery(b, stalks, dock, edges, decoration=True):
    w = Canvas()
    root = stalks.tree.xyz[0, :2]
    rng = b.plan.rng(3129)
    wet = pool(w, root, dock, rng)
    ripple(w, dock.center, dock.deck, rng)
    # Let an asymmetric floating pad grow back toward the pond at a tight bank.
    radius = dock.deck * 1.39
    offset = max(0.0, 1.12 * radius + 4.0 - dock.center[1])
    pad(w, dock.center + [0.0, offset], radius, -pi * 0.5, rng, 15)
    # A clear circular landing nested inside the larger pad.
    if decoration:
        from scipy.spatial import cKDTree

        paths = cKDTree(np.vstack([e.path[:, :2] for e in edges]))
        near = [(root, 36.0), (dock.center, dock.deck + 12.0)]
        rings = []
        for i in range(380):
            if len(rings) > 26:
                break
            c = C + polar(rng.uniform(-pi, pi)) * rng.uniform(45.0, 161.0)
            r = rng.uniform(21, 39) if i < 51 else rng.uniform(7.0, 20.0)
            if wet[tuple(c.astype(int))] < r * 1.35 or paths.query(c)[0] < r + 9:
                continue
            if any(norm(q - c) < rad + 0.97 * r for q, rad in near):
                continue
            near.append((c, r))
            rings.append((c, r))
        for j, (c, r) in enumerate(rings):
            if r > 16:
                ripple(w, c, r, rng)
            pad(w, c, r, rng.uniform(-pi, pi), rng)
            if (r > 18 and rng.random() < 0.7) or rng.random() < 0.12:
                lotus(w, np.r_[c, 14], rng.uniform(0.36, 0.61) * r, rng)
            elif r > 12 and rng.uniform() < 0.18:
                reed(w, c, rng, 0.53)
        for j in range(16):
            c = root + polar(tau * j / 16.0) * rng.uniform(29, 62)
            if np.min(c) < 30 or np.max(c) > N - 31:
                continue
            if wet[tuple(c.astype(int))] < 6 or paths.query(c)[0] < 28:
                continue
            reed(w, c, rng, 1.17)
    # Trim ripples to the actual shoreline. The first two z layers are clear.
    above = w.a[:, :, : SURFACE + 2]
    beyond = (wet < 0.7)[:, :, None]
    above[beyond & (above >= 190) & (above <= 199)] = 0
    np.copyto(b.canvas.a, w.a, where=b.canvas.a == 0)
