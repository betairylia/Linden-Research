"""Flying tackle assembled from transverse cloth ribs and profiles in a local plane."""

from __future__ import annotations

from math import pi, tau

import numpy as np

from .fabric import stretch
from .interlace import pearl
from .keel import D
from .volume import C


def pennant(w, point, height=19, width=26, ink=113, direction=-1):
    w.line(point, point + [0.0, 0.0, height], 1.14, 45)
    w.oval(point + [0.0, 0.0, height], 1.95, 106)
    rng = np.linspace(0.0, 1.0, int(width * 2) + 1)
    for k, u in enumerate(rng):
        middle = point + [direction * width * u, 2.4 * np.sin(8 * u), height - 7 + 2.3 * np.sin(4 * u)]
        neck = 4.51 - u * 0.9 + 1.52 * np.sin(4 * u) ** 2
        gap = max(0, (u - 0.72) * 12)
        for sig in [-1, 1]:
            a = middle + [0.0, 0.0, sig * gap]
            b = middle + [0.0, 0.0, sig * neck]
            w.line(a, b, 1.03, ink + (k // 9) % 2)
            w.oval(b, 1.1, 106 if u < 0.21 else ink + 1)


def sail(w, k, side, kind):
    """Curve both the spars and the hem of each flying fin."""
    rng = np.random.default_rng([k.seed, 2511])
    color = int(rng.choice([120, 120, 122, 133]))
    start = rng.uniform(-85.0, -64.0)
    root = rng.uniform(112.0, 141.0)
    length = rng.uniform(66.0, 102.0)
    offset = rng.uniform(-57, -24)
    if kind == 0:
        offset -= 12
    if kind == 2:
        length *= 1.13
    sweep = rng.uniform(19, 38)
    phase = rng.random() * pi
    count = 6 if kind == 0 else 5

    def at(s, f):
        s, f = np.broadcast_arrays(s, f)
        base = start + root * f
        h = rng_h + 3.0 * np.sin(f * pi)
        edge = k.at(base, side, h, -1.5)
        x = base + offset * s + s**2 * (f - 0.5) * root * (0.38 if kind == 2 else -0.38)
        if kind == 1:
            x += s**1.87 * (1.0 - f) * 19.0
        scallop = (3.0 + 3.0 * kind) * np.sin(f * pi * count) ** 2
        v = length * (0.54 + 0.46 * np.sin(0.22 + 2.36 * f)) * (1.0 - 0.26 * f) - scallop
        if kind == 1:
            v -= 24 * f
        if kind == 2:
            v = length * (1.0 - 0.5 * f) - scallop
        y = edge[..., 1] + side * s * v
        z = edge[..., 2] - s * sweep * (1.12 - f * 0.39) + s**1.56 * 20 * (0.5 - f)
        z += np.sin(pi * s) * (11.0 + 4.7 * np.sin(phase + pi * f * 1.86))
        if kind == 1:
            z -= np.sin(pi * s) * 10
        if kind == 2:
            z += s**3 * 16
        z += np.sin(f * pi * count) ** 2 * (1.0 + 3.47 * np.sin(s * pi))
        return np.stack((C + x, y, z), axis=-1)

    rng_h = rng.uniform(-32.0, -24.0)
    s, f = np.meshgrid(np.linspace(0.0, 1, 86), np.linspace(0.0, 1, 127), indexing="ij")
    p = at(s, f)
    # Fine piping encloses each cream gore. The larger design is traced
    # across the whole surface, so cloth remains legible in silhouette.
    u = f * count
    ink = np.where((np.floor(u) + kind) % 2, color + 2, 126)
    ink = np.where(s > 0.84, color + 1, ink)
    ink = np.where((s > 0.79) & (s < 0.836), 106, ink)
    if kind == 1:
        ink = np.where((abs(0.5 - f) + s * 0.4) > 0.48, color, ink)
    elif kind == 2:
        ink = np.where(s + 0.29 * np.sin(pi * f) < 0.54, 126, ink)
    else:
        ink = np.where(s + f * 0.32 < 0.33, color + 1, ink)
    ribbed = (np.sin(pi * u) ** 2 > 0.78) & ((ink >= 133) | ((ink >= 120) & (ink < 125)))
    ink[ribbed] += 1
    stretch(w, p, ink, 0.94)
    for j in range(count + 1):
        f = j / count
        q = at(np.linspace(0.0, 1.0, 256), f)
        w.scatter(q, 1.62 if j in (0, count) else 1.17, 44 if j in (0, count) else 104)
        w.oval(q[0], (2.8, 2.8, 3.1), 105)
        w.oval(q[-1], (1.86, 1.86, 2.42), 106)
        if j in (0, count // 2, count):
            hook = k.at(start + root * f, side, -4.0, 0.65)
            w.line(hook, q[116], 1.11, 45)
            w.line(q[len(q) // 3], k.at(start + root * f, side, -41.0, 0.34), 1.57, 47)
    edge = at(1.0, np.linspace(0, 1, 360))
    w.scatter(edge, 1.47, 105)
    w.scatter(at(0.07, np.linspace(0, 1, 340)), 1.44, 104)


def wheel(w, center, seed, angle=0.0):
    """A feather propeller in the YZ plane; the local axle points toward +X."""
    rng = np.random.default_rng([seed, 2513])
    n = int(rng.choice([3, 4, 5]))
    radius = rng.uniform(26, 36)
    for j in range(n):
        a = j * tau / n + angle
        s, t = np.meshgrid(np.linspace(0.0, 1.0, 76), np.linspace(-1, 1, 42), indexing="ij")
        theta = a + 0.48 * s
        width = 9.2 * np.sin(np.pi * s**1.33) ** 0.52 + 1.0
        y = radius * s * np.cos(theta) - width * t * np.sin(theta)
        z = radius * s * np.sin(theta) + width * t * np.cos(theta)
        x = 3.8 * s * t
        blade = center + np.stack((x, y, z), -1)
        color = np.where(abs(t) > 0.76, 104, np.where(t < 0, 24, 26))
        color[(s > 0.81) & (s < 0.95)] = 114
        w.scatter(blade.reshape(-1, 3), 1.06, color.ravel())
        w.scatter(blade[:, 21], 1.2, 105)
    w.oval(center, (6.21, 7.6, 7.6), 105)
    w.oval(center + [-3.0, 0.0, 0.0], (4.63, 5.0, 5.0), 46)
    w.oval(center + [-6.0, 0.0, 0.0], 3.8, 106)


def axle(k):
    return np.array([C - 176.0, k.line(-k.aft), D - 7.0])


def engine(w, k, angle=0.0):
    center = axle(k)
    stem = k.at(-k.aft + 0.88, 0, -7.0)
    seat = stem.copy()
    seat[0] = C - k.aft + 17
    seat[2] = D - 8
    w.line(seat, center, 4.2, 44)
    w.line(stem, seat, 3.4, 45)
    for u in [5.0, 14.0, 21.0]:
        w.oval(center + [u, 0, 0], (1.81, 6.24, 6.24), 105)
    # Save the stationary shaft under the rotor for arbitrary later poses.
    low = np.floor(center).astype(int) - [13, 42, 42]
    sl = tuple(slice(i, i + n) for i, n in zip(low, [23, 85, 85]))
    bearing = w.a[sl].copy()
    wheel(w, center, k.seed, angle)
    return sl, bearing


def plumage(w, root, direction, side, colors):
    """Layered curved blades follow the contour of the bow."""
    x, y, z = direction
    u, v = np.meshgrid(np.linspace(0, 1, 85), np.linspace(-1, 1, 39), indexing="ij")
    s = x * u
    t = y * u + side * 2.72 * np.sin(pi * u)
    h = z * u + np.sin(pi * u) * 4.8
    broad = (np.sin(pi * u**0.84) ** 0.76) * (np.hypot(x, z) * 0.16)
    a, b = np.array([-z, x]) / np.hypot(x, z)
    pts = root + np.stack([s + broad * v * a, t + side * v**2 * 1.5, h + broad * v * b], -1)
    ink = np.where(v < -0.79, colors[0], np.where(v < 0.45, colors[1], colors[2]))
    w.scatter(pts.reshape(-1, 3), 1.12, ink.ravel())
    w.scatter(pts[:, 20], 1.21, 106)


def prow(w, k, kind):
    root = k.at(k.bow - 8)
    high = root.copy()
    high[0] = C + 169.0
    high[2] = max(150.0, root[2] + 31.0)
    shape = np.array(
        [k.at(k.bow - 21, 0, -7), root, high + [-4.0, 0.0, -13.0], high + [-14, 0, 1], high + [-11, 0, 11]]
    )
    if kind == 0:
        # Gilded bird with a forward beak and a pair of swept wings.
        w.tube(shape, [11.0, 9.0, 7.0, 6.0, 6.9], 104)
        head = shape[-1]
        w.oval(head, (8.62, 6.59, 6.25), 106)
        w.tube([head, head + [11.0, 0.0, -1.6], head + [18, 0, -3.7]], [5.45, 3.88, 1.69], 105)
        for side in [-1, 1]:
            eye = head + [0.7, 5.5 * side, 1.77]
            w.oval(eye, 1.94, 91)
            w.oval(eye + [0.51, side * 1.59, 0.35], 1.0, 132)
            for j in range(3):
                w.tube(
                    [
                        head + [-1, side * 1.6, 4],
                        head + [-6, side * 2.0, 7],
                        head + [-11.0 - 4 * j, side * 3.2, 13.0 - j * 3],
                    ],
                    [2.06, 1.87, 1.04],
                    103 + j,
                )
    else:
        # A crescent rising from the cutwater, carrying a suspended pearl.
        center = high + [-8, 0, -3.0]
        a = np.linspace(-pi * 0.5, pi * 0.66, 151)
        ring = center + np.c_[18 * np.cos(a), a * 0.0, 18 * np.sin(a)]
        w.tube([root, ring[16], ring[34]], [13, 8, 6], 104)
        w.scatter(ring, np.linspace(7.1, 1.33, len(ring)), 105)
        w.line(ring[113], center + [1.0, 0.0, 5.0], 1.11, 105)
        pearl(w, center, 1.47)
        for side in [-1, 1]:
            w.scatter(ring + [0.0, side * 2.0, 0.0], 1.62, 106)
    for side in [-1, 1]:
        for i in range(3):
            c = k.at(k.bow - 14 - i * 3, side, 8 - 5 * i, -0.9)
            w.line(c, root, 4.71, 104)
            plumage(
                w, c, [-30.0 - 5 * i, side * (17 + i * 4.0), 27.0 - i * 7.2], side, [103, 104 + i % 2, 106]
            )
        x = np.linspace(k.bow - 62.0, k.bow - 5.0, 174)
        z = -4.5 + 16 * ((x - x[0]) / (x[-1] - x[0])) ** 2
        w.scatter(k.at(x, side, z, 0.28), 1.84, 105)
    # A pendant clear of the hull.
    o = high + [10.0, 0.0, -11.0]
    w.tube([root, high + [-1, 0, -13], o], [3.6, 2.2, 2.48], 105)
    w.line(o, o + [0.0, 0.0, -24.0], 1.03, 45)
    pearl(w, o + [0.0, 0.0, -29.0], 1.35)


def decorate(w, k):
    rng = np.random.default_rng([k.seed, 2516])
    kind = int(rng.integers(0, 3))
    for sign in [-1, 1]:
        sail(w, k, sign, kind)
    base = engine(w, k)
    prow(w, k, int(rng.integers(0, 2)))
    point = k.at(-k.aft + 12, 0, 0)
    pennant(w, point, 34, 23, 113)
    w.line(point, k.at(-k.aft + 38, 1, 1, -2), 1.14, 44)
    for x in [-104.0, 0.0, 99.0]:
        p = np.array([C + x, k.line(x), D - k.depth(x) + 0.51])
        d = rng.uniform(15, 25)
        w.line(p, p + [0, 0, -d], 1.17, 45)
        for h in [-1, -5, -d + 2.6]:
            w.oval(p + [0.0, 0.0, h], (2.5, 2.5, 1.52), 106)
        pearl(w, p + [0.0, 0.0, -d - 4.0], 1.37)
    return base
