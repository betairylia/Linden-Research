"""A hull is a family of sections along a sheer line.

The passenger deck follows the middle of the line. Bow and stern can lift
without pitching the part reserved for walking and rigid cargo.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import ndimage as nd

from .interlace import pearl
from .volume import C, Canvas

D = 108


@dataclass
class Keel:
    seed: int
    aft: float
    bow: float
    beam: float
    draft: float
    full: float
    stern: float
    prow: float
    bend: float
    bias: float

    def parameter(self, x):
        return x / np.where(x > 0, self.bow, self.aft)

    def line(self, x):
        t = self.parameter(x)
        return C + self.bend * np.sin(t * pi * 0.94) + self.bias * t**2

    def depth(self, x):
        t = self.parameter(x)
        return self.draft * np.maximum(0.001, 1.0 - abs(t) ** 2.14) ** 0.54 * (1 - 0.12 * t)

    def upper(self, x):
        t = self.parameter(x)
        return D + np.where(t > 0, self.prow, self.stern) * (np.maximum(0, abs(t) - 0.63) / 0.37) ** 1.69

    def radius(self, x, height):
        t = self.parameter(x)
        q = np.clip((D - height) / np.maximum(0.51, self.depth(x)), 0, 2)
        # The upper third stays broad. Section fullness varies toward the bow.
        base = np.maximum(0.0, 1 - np.abs(t) ** self.full) ** (0.62 + 0.081 * t)
        cross = np.maximum(0.0, 1 - q**1.47) ** 0.69
        waist = 1.0 + 0.069 * np.cos(3.5 * t + 0.6) - 0.066 * t
        return (self.beam * base * waist * cross + 1.45) * (1.0 - 0.076 * q) + 0.04 * np.maximum(
            0, height - D
        )

    def at(self, x, side=0, h=0.0, off=0.0):
        u, s, v, n = np.broadcast_arrays(
            np.asarray(x, float), np.asarray(side, float), np.asarray(h, float), np.asarray(off, float)
        )
        z = self.upper(u) + v
        y = self.line(u) + s * (self.radius(u, z) + n)
        return np.stack([u + C, y, z], axis=-1)

    def paint(self):
        w = Canvas()
        lo = [C - self.aft - 9, C - self.beam - 25, D - self.draft - 8]
        hi = [C + self.bow + 9, C + self.beam + 25, D + max(self.prow, self.stern) + 7]
        a, i, j, z = w.patch(lo, hi)
        x = i - C
        t = self.parameter(x)
        y = j - self.line(x)
        deep = self.depth(x)
        top = self.upper(x)
        radius = self.radius(x, z)
        mask = (abs(t) < 1) & (abs(y) < radius) & (z >= (D - deep)) & (z <= np.rint(top))
        # Hollow below deck. A little extra thickness at keel and topsides.
        shell = mask & ~nd.binary_erosion(mask, iterations=3)
        k, l, m = np.nonzero(shell)
        X = x[k, 0, 0]
        Y = y[k, l, 0]
        Z = z[0, 0, m]
        u = t[k, 0, 0]
        h = top[k, 0, 0] - Z
        taper = (D - Z) / deep[k, 0, 0]
        planks = np.floor(h * 0.24 + 0.16 * np.sin(X * 0.084) + Y * 0.023)
        grain = planks % 3 - 0.64 * np.cos(X * 0.159 + planks * 2.71)
        coat = np.floor(3.25 + grain - 1.48 * taper).clip(1, 6).astype(int)
        coat = np.where(taper > 0.65, 42 + (planks % 3).astype(int), coat)
        side = self.radius(X, Z) - abs(Y)
        under = (abs(Y) < 6) & (taper > 0.6)
        coat[under] = 45
        # Gunwale, broad painted band and gold beading near the bilge.
        for low, high, color in [
            (0, 7, 44),
            (6.5, 10, 106),
            (10, 12, 46),
            (12, 27, 4),
            (26, 28, 103),
            (28, 30, 105),
        ]:
            hit = (h >= low) & (h < high)
            coat[hit] = color
        d = np.mod(X + 8, 16) - 8
        # The portholes follow the local waterline.
        ring = np.hypot(d, h - 18.0)
        zone = (abs(u) < 0.88) & (side < 5)
        coat[zone & (ring < 5.94)] = 42
        coat[zone & (ring < 4.76)] = 105
        coat[zone & (ring < 3.37)] = 92
        coat[zone & (ring < 2.70)] = np.where((h[zone & (ring < 2.7)] < 17.6), 132, 129)
        coat[(taper > 0.69) & (abs(Y) < 3.3)] = 105
        # Staggered planking above the interior, following the sheer at the ends.
        deck = (h < 1.5) & (side >= 0.8)
        course = (np.floor((j[0, l, 0] + 2) / 4)).astype(int)
        grain = np.floor((X + (course % 3) * 13) / 41).astype(int)
        coat[deck] = 53 + ((course * 7 + grain * 3 + grain * course) % 5)[deck]
        coat[(side < 3.2) & (h < 2)] = 47
        coat[(side < 1.8) & (h < 1.2)] = 106
        a[k, l, m] = coat
        return w


def design(seed):
    rng = np.random.default_rng([seed, 2501])
    return Keel(
        seed,
        rng.uniform(143, 158),
        rng.uniform(143, 158),
        rng.uniform(43, 49),
        rng.uniform(53, 69),
        rng.uniform(2.21, 3.25),
        rng.uniform(13, 29),
        rng.uniform(19, 33),
        rng.uniform(-3.1, 3.1),
        rng.uniform(-2, 2),
    )


def strakes(w, k):
    """Stern to bow strips on the actual transverse surface."""
    rng = np.random.default_rng([k.seed, 2502])
    x = np.linspace(-k.aft + 0.55, k.bow - 0.55, 620)
    for side in [-1, 1]:
        for z, r, off, color in [
            (-1.7, 2.41, -0.1, 43),
            (-4, 1.55, 0.08, 46),
            (-7.7, 1.78, 0.27, 105),
            (-9.1, 1.12, 1.41, 106),
            (-28.0, 1.95, 0.12, 103),
            (-29.4, 1.0, 0.4, 106),
        ]:
            p = k.at(x, side, z, off)
            cover = p[:, 2] > D - k.depth(x) + 1.95
            w.scatter(p[cover], r, color)
        for u in np.arange(-112, 113, 32.0):
            q = u + 8
            stations = q + np.array([-1.9, -1.0, 0, 2.0])
            lo = -(min(44, k.depth(q) - 4))
            line = k.at(stations, side, [0, -12, -31, lo], 0.5)
            if lo > -28:
                continue
            w.tube(line, [2.21, 1.39, 1.55, 2.5], 45)
            w.oval(line[0], (2.79, 2.71, 1.83), 103)
            for d in [-5.0, -27.0, lo + 1]:
                w.oval(k.at(q, side, d, 0.72), 1.89, 106)
        # A catenary of carved trim with brighter joints.
        for j in range(-3, 3):
            t = np.linspace(0, 1, 77)
            start = j * 32 + 8
            u = start + 32 * t
            z = -31.0 - np.sin(pi * t) * rng.uniform(5.0, 12.0) + 0.52 * np.sin(t * 5 * pi)
            p = k.at(u, side, z, 0.51)
            w.scatter(p, 1.64, 46)
            w.scatter(p + [0.0, 0.0, -0.81], 1.1, 105)
            end = p[len(p) // 2]
            w.oval(end, (2.5, 2.4, 2.33), 106)
        # Inlaid copper follows the rabbet below the window band.
        x0 = x[np.abs(k.parameter(x)) < 0.77]
        z = -0.79 * k.depth(x0)
        w.scatter(k.at(x0, side, z, 0.16), 1.3, 104)
    v = k.depth(x)
    w.scatter(np.c_[C + x, k.line(x), D - v], 2.56, 44)
    w.scatter(np.c_[C + x, k.line(x), D - v - 1.49], 1.59, 105)
    for x0 in [-k.aft + 0.68, k.bow - 0.68]:
        w.line(k.at(x0, 0, -k.depth(x0)), k.at(x0, 0, 4), 3.0, 45)


def rails(w, k, opening=0.0):
    rng = np.random.default_rng([k.seed, 2503])
    for side in [-1, 1]:
        runs = (
            [(-k.aft + 3, k.bow - 3)]
            if side == 1
            else [(-k.aft + 3, opening - 13), (opening + 13, k.bow - 3)]
        )
        for l, r in runs:
            x = np.linspace(l, r, round((r - l) * 2.1))
            for h, size, color in [(10.4, 1.8, 45), (11.6, 1.08, 105), (4.1, 1.08, 46)]:
                w.scatter(k.at(x, side, h, -1.38), size, color)
            keys = np.linspace(l, r, 1 + round((r - l) / 9.42))
            for j, s in enumerate(keys):
                p = k.at(s, side, -0.6, -1.35)
                w.line(p, p + [0, 0, 12.1], 1.22, 44)
                if j % 2 == 0:
                    w.oval(p + [0, 0, 11.5], 1.81, 104)
                if j in (0, len(keys) - 1) or j % 7 == 4:
                    pearl(w, p + [0.0, 0.0, 15.5], rng.uniform(0.68, 0.89))
                if j % 3 == 1:
                    w.line(p + [0, 0, 10.0], k.at(keys[j - 1], side, 0, -1.39), 1.01, 46)
    # A short porch accepts a rigid boarding ramp.
    a = k.at(opening, -1)
    w.box(a + [-14, -4, -5], a + [14, 7, -1], 44)
    w.box(a + [-14, -4, 0], a + [14, 7, 0], 55)
    for side in [-1, 1]:
        x = opening + side * 13.8
        w.line(k.at(x, -1, 0, -1.0), k.at(x, -1, 14, -1.0), 1.84, 44)
        w.oval(k.at(x, -1, 12, -1.0), 2.36, 106)
    return np.rint(a + [0.0, -3.0, 0.0]).astype(int)
