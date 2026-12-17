"""A pair of hoisting towers and a big backlit clock mark an aerial pier."""

from __future__ import annotations

from math import tau

import numpy as np

from .aerostat import stack
from .bower import Door
from .ink import Patch, Pens
from .interlace import pearl
from .pinion import pennant


def width(y):
    u = np.asarray(y, dtype=float)
    return np.interp(
        u, [-106, -101, -89, -72, -35, -21, -9, -1], [20.0, 24.0, 37.0, 41.0, 38.0, 36.0, 23.0, 17.0]
    )


def plinth(seed):
    w = Patch.blank([-44, -106, -15], [45, 0, 1])
    x, y, z = np.ogrid[-44:45, -106:0, -15:1]
    a, b = abs(x), -y
    d = width(y) - a
    reach = -7.0 - 6 * np.clip(d / 4.0, 0, 1)
    top = np.where(np.mod(b, 4) == 0, 52, 53 + ((x // 35 + b // 4 + seed) % 5))
    top = np.where(d < 3.0, 45, top)
    top = np.where((d >= 3.0) & (d < 4.5), 105, top)
    radius = np.hypot(x, y + 59.0)
    top = np.where(abs(radius - 24.5) < 1.32, 47, top)
    top = np.where(abs(radius - 23.0) < 0.92, 104, top)
    dx, dy = abs(x), abs(y + 59.0)
    compass = np.minimum(dx + 0.317 * dy, dy + 0.317 * dx)
    top = np.where((radius > 6) & (compass < 6.8), 105, top)
    top = np.where((radius > 6) & (compass < 3.6), 46, top)
    top = np.where(radius < 9.0, 44, top)
    top = np.where(radius < 7.5, 106, top)
    top = np.where(radius < 4.4, 45, top)
    border = (d < 3) | (b >= 98)
    ink = np.where(z == 0, top, np.where(z <= -6, 43, 46))
    ink = np.where(border & (z < 0), np.where(z == -3, 105, 44), ink)
    w.a[:] = np.where((d > 0.0) & (z >= reach), ink, 0)
    return w


def rails(w):
    for sign in (-1, 1):
        y = np.linspace(-104, -4, 268)
        x = sign * (width(y) - 1.5)
        for level, r, c in [(4, 1.18, 47), (11.0, 1.57, 44), (12.0, 1.06, 104), (-4, 1.65, 105)]:
            w.scatter(np.c_[x, y, y * 0 + level], r, c)
        for j, s in enumerate(np.linspace(-104, -4, 13)):
            a = np.array([sign * (width(s) - 1.5), s, 0])
            w.line(a + [0, 0, -3], a + [0, 0, 11], 1.57, 44)
            if j in (0, 4, 8, 12):
                pearl(w, a + [0, 0, 16], 0.94 if j < 12 else 0.69)
            else:
                w.oval(a + [0, 0, 11], 1.84, 105)
        for s in [-90, -61, -26, -7]:
            side = width(s)
            root = np.array([sign * 5.0, -55.0, -35.0])
            out = np.array([sign * side, s, -8.0])
            w.tube([root, root * 0.57 + out * 0.43 + [0, 0, 7], out], [5.6, 4.05, 2.8], 44)
            w.line(out + [0, 0, 6.5], out, 2.67, 105)
            w.line(out, root + [0.0, 0.0, 4.0], 1.96, 104)
        w.line([sign * 28.0, -85.0, -8.0], [sign * 28.0, -14.0, -8.0], 3.5, 45)
    # Sockets for a stone capital or major branch below the pier.
    w.oval([0, -55, -30], (16, 17, 8.7), 44)
    w.oval([0, -55, -35], (15.5, 16.6, 3.1), 105)
    w.oval([0, -55, -38], (14.2, 15.1, 4.1), 43)


def roof(w, center, sign):
    h = np.linspace(0, 1, 43)
    # A small pinched pagoda roof shelters each pulley.
    for j, t in enumerate(h):
        a = 8.42 * (1.0 - t) ** 2 + 1.42
        ink = 105 if j < 5 else 1 + (j // 5) % 5
        w.oval(center + [0.0, 0.0, t * 20.0], (a, a, 1.64), ink)
    for theta in np.linspace(0, tau, 8, endpoint=False):
        u = 8.5 * (1.0 - h) ** 2 + 1.34
        p = center + np.c_[u * np.cos(theta), u * np.sin(theta), h * 20.0]
        w.scatter(p, 1.06, 105 if sign > 0 else 7)
    w.oval(center + [0, 0, 21], 2.79, 105)
    pennant(w, center + [0, 0, 21], 18, 21, 113, -1)


def clock(w, p, seed):
    """The dial faces the approach from the city, with a lantern on the reverse."""
    rng = np.random.default_rng([seed, 2611])
    for depth, rad, ink in [
        (0, 18.31, 44),
        (-1.0, 17.0, 104),
        (-2.0, 15.61, 105),
        (-3.0, 14.4, 43),
        (-4.0, 13.0, 129),
        (-5.0, 12.0, 132),
    ]:
        w.oval(p + [0.0, depth, 0.0], (rad, 2.26, rad), ink)
    for i, a in enumerate(np.linspace(0, tau, 12, endpoint=False)):
        r = np.array([np.cos(a), 0.0, np.sin(a)])
        w.line(
            p + r * 11.7 + [0.0, -6.0, 0.0],
            p + r * (8.72 if i % 3 == 0 else 10.0) + [0.0, -6.0, 0.0],
            1.34,
            44,
        )
        w.oval(p + 17.5 * r, 1.66, 106)
    origin = p + [0.0, -7.38, 0.0]
    for length, angle in [(6.15, rng.uniform(2.0, 3.0)), (10.0, rng.uniform(0.31, 1.0))]:
        w.line(origin, origin + [np.cos(angle) * length, 0.0, np.sin(angle) * length], 1.3, 42)
    w.oval(origin, 2.41, 103)
    w.oval(origin + [0, -1.8, 0], 1.27, 106)
    for angle in np.linspace(0, tau, 8, endpoint=False):
        r = np.array([np.cos(angle), 0.0, np.sin(angle)])
        w.tube([p + r * 13.0 + [0.0, 2.0, 0.0], p + r * 7.0 + [0.0, 3.0, 0.0]], [1.47, 2.86], 105)
    pearl(w, p + [0.0, 4.0, 0.0], 1.58)


def towers(w, plank, seed):
    h = plank.run + 9.0
    for side in (-1, 1):
        at = plank.top(side)
        foot = at - [0, 0, h + 6]
        w.tube([foot, at], [4.82, 3.6], 44)
        for dx, dy in [(-2.91, -2.91), (-2.91, 2.91), (2.91, -2.91), (2.91, 2.91)]:
            w.line(foot + [dx, dy, 0], at + [dx, dy, 0], 1.5, 46)
        for z in (8.0, 17.0, h * 0.54, h - 6.0, h + 6.0):
            w.oval(at + [0, 0, z - h], (6.54, 6.54, 2.33), 105)
        joint = at + [0.0, 0.0, -3.0]
        heel = np.array([side * 29.0, -51.0, 0.0])
        w.tube([heel, at + [side * 5.0, -9.0, -26.0], joint], [4.04, 2.88, 2.51], 45)
        for level in (0.27, 0.64):
            a = heel * (1 - level) + joint * level
            w.line(a, at + [0, 0, a[2] - h], 2.1, 104)
        # Cable drum and sheave, with the cable on the inner side.
        w.line(at - [9.0, 0.0, 0.0], at + [9.0, 0.0, 0.0], 3.4, 105)
        w.oval(at, (4.98, 5.77, 5.77), 42)
        for x in (-4, 4):
            w.oval(at + [x, 0, 0], (1.84, 6.1, 6.1), 105)
        top = at + [0.0, 0.0, 8.0]
        roof(w, top, side)
        horn = at + [side * 17.0, 0, -9.0]
        w.tube([at + [0.0, 0.0, -15.0], horn - [side * 6, 0, 0], horn], [3.24, 2.22, 1.82], 45)
        w.line(horn, horn + [0, 0, -9.0], 1.02, 45)
        pearl(w, horn - [0, 0, 14.0], 1.42)
        # Side plate of the hinge sits outside the rotating leaf.
        hinge = np.array([side * 15.0, -1.0, -2.0])
        w.oval(hinge, (2.2, 4.86, 5.38), 44)
        w.oval(hinge + [side * 2.0, 0.0, 0.0], (2.1, 4.21, 4.21), 105)
    arc = np.linspace(0.0, np.pi, 139)
    for depth in (-25.0, -19.0):
        points = np.c_[np.cos(arc) * 20.0, 0.0 * arc + depth, h - 28.0 + 19.0 * np.sin(arc)]
        w.scatter(points, 2.65, 45)
        w.scatter(points - [0.0, 0.0, 1.73], 1.17, 105)
        for z in [h - 7, h + 6]:
            w.line([-22.0, depth, z], [22.0, depth, z], 2.73, 44)
    clock(w, np.array([0.0, -25.0, h + 2.0]), seed)


def gantry(plank, seed):
    pen = Pens()
    rails(pen)
    towers(pen, plank, seed)
    turnstile(pen)
    return stack([pen.finish(), plinth(seed)])


def turnstile(w):
    """A rail extends from each guide post to the outside edge of the pier."""
    for side in (-1.0, 1.0):
        p = np.array([17.0 * side, -38.0, 0.0])
        w.line(p, p + [0.0, 0.0, 47.0], 2.34, 44)
        for z in (3.0, 12.0, 39.0, 46.0):
            w.oval(p + [0, 0, z], (2.64, 2.82, 1.57), 105)
        pearl(w, p + [0.0, 0.0, 51.0], 0.84)
        w.line(p + [0.0, 0.0, 39.0], [side * 21.0, -22.0, 47.0], 1.89, 45)
        for z in (4.0, 11.0):
            w.line(p + [0, 0, z], p + [side * 20.0, 0.0, z], 1.45, 45)
        for x in [23.0, 30.0, 36.0]:
            w.line([side * x, -38.0, -2.0], [side * x, -38.0, 12.0], 1.38, 44)
            w.oval([side * x, -38.0, 12.0], 1.69, 105)
    w.line([-18.0, -38.0, 44.0], [18.0, -38.0, 44.0], 2.21, 45)
    w.line([-18.0, -38.0, 46.0], [18.0, -38.0, 46.0], 1.1, 105)
    for x in [-11.0, 11.0]:
        w.oval([x, -38.0, 44.0], (1.9, 2.7, 2.7), 106)


def gate(spindle):
    return Door(np.asarray(spindle) + [0.0, -106.0, 0.0], np.array([0.0, -1.0]), lip=1.0, inner=12.0)
