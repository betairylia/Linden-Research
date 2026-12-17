"""Lantern towers grown from a station's wide service bays."""

from __future__ import annotations

from math import pi, tau

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..interlace import pearl
from ..pinion import pennant
from .spine import coords, stamp


class Spire:
    def __init__(self, w, origin, radius, sides, phase=0.0, *, oval=1.0):
        self.o = np.asarray(origin, float)
        self.radius = radius
        self.n = sides
        self.phi = phase
        self.oval = oval
        self.pen = w
        self.a = np.linspace(0.0, tau, max(103, round(radius * 13.0)))

    def point(self, a, h, k=1.0, flute=0.0, turn=0.0):
        u = a + self.phi + turn
        theta = (a % (tau / self.n)) - pi / self.n
        r = self.radius * k * np.cos(pi / self.n) / np.cos(theta)
        r += flute * np.sin(a * self.n * 0.5) ** 2
        return self.o + coords(r * np.cos(u), self.oval * r * np.sin(u), h)

    def ring(self, h, k, r, c, *, flutter=0.0):
        t = self.a
        z = h + flutter * (0.5 - 0.5 * np.cos(t * self.n))
        self.pen.scatter(self.point(t, z, k), r, c)

    def drum(self, height):
        w = self.pen
        a = self.a[:, None]
        z = np.linspace(0.0, height, int(height * 1.49))[None, :]
        frac = (a * self.n / tau) % 1.0
        edge = abs(frac - 0.5) * 2.0
        arch = height - 4.0 - (height * 0.31) * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - (edge * 1.27) ** 2)))
        glass = (z > 6.0) & (z < arch) & (edge < 0.68)
        blocks = 23.0 + ((np.floor(z / 4.5) + np.floor(frac * 3)) % 3)
        pane = np.where(z < 9.0, 129.0, np.where(z < height * 0.55, 130.0, 131.0))
        ink = np.where(glass, pane, blocks)
        ink = np.where((edge < 0.105) & glass, 104.0, ink)
        ink = np.where((z >= arch - 1) & (z < arch + 1.1) & (edge < 0.71), 45.0, ink)
        if height > 28.0:
            # Tracery in the high part of each lancet and a waist of stone.
            belt = z - height * 0.43
            ink = np.where(abs(belt) < 4.4, 25.0 + np.round(np.sin(3.1 * frac)), ink)
            ink = np.where((abs(belt - 3.2) < 0.82) | (abs(belt + 3.2) < 0.93), 44.0, ink)
            lattice = abs(edge * 0.98 - abs((z - height * 0.71) / 6.71))
            ink = np.where((lattice < 0.128) & glass, 104.0, ink)
            self.ring(height * 0.43, 1.04, 2.03, 45)
            self.ring(height * 0.43 + 1.51, 1.065, 1.25, 105)
            for v in np.arange(self.n) * tau / self.n:
                bracket = self.point(v, height * 0.43, 0.99)
                w.oval(bracket, (2.81, 2.81, 4.16), 103)
                w.oval(self.point(v, height * 0.43, 1.12), 2.11, 106)
        ink = np.where(edge > 0.82, 44.0, ink)
        ink = np.where((z < 3.0) | (z > height - 3.3), 45.0, ink)
        ink = np.where(abs(z - 4.0) < 1.0, 105.0, ink)
        q = self.point(a, z, 0.94)
        stamp(w, q, 1.39, ink)
        for v in np.arange(self.n) * tau / self.n:
            w.line(self.point(v, -1.0), self.point(v, height + 1.4), 1.52, 44)
            w.oval(self.point(v, 5.0), 2.12, 105)
            w.oval(self.point(v, height - 4.0), 2.22, 105)
        for z, k, r, c in [
            (-0.86, 1.04, 2.4, 44),
            (1.2, 1.07, 1.6, 104),
            (height - 3.0, 1.0, 1.9, 104),
            (height - 1.0, 1.07, 1.79, 44),
            (height + 1.0, 1.08, 1.73, 105),
        ]:
            self.ring(z, k, r, c)

    def bell(self, z, h):
        # Open belfry. The two bells can be seen through the column spacing.
        w = self.pen
        self.ring(z, 0.91, 1.6, 105)
        for v in np.arange(self.n) * tau / self.n:
            w.line(self.point(v, z, 0.85), self.point(v, z + h, 0.83), 1.92, 44)
            for side in [-1, 1]:
                a = v + side * tau / self.n * 0.5
                w.tube(
                    [
                        self.point(v, z + 0.46 * h, 0.85),
                        self.point(0.69 * v + 0.31 * a, z + 0.79 * h, 0.84),
                        self.point(a, z + h - 1.0, 0.86),
                    ],
                    1.21,
                    104,
                )
            w.oval(self.point(v, z + 5.0, 0.85), 2.4, 105)
        for delta in [-0.38, 0.38]:
            center = self.o + [self.radius * delta, 0.0, z]
            w.line(center + [0.0, 0.0, h + 0.5], center + [0.0, 0.0, 5.0], 1.31, 43)
            for d, r, ink in [
                (4.0, 1.7, 105),
                (8.0, 6.7, 105),
                (9.0, 5.9, 103),
                (11.0, 4.9, 104),
                (14.0, 4.0, 105),
                (17.0, 3.16, 106),
            ]:
                w.oval(center + [0.0, 0.0, d], (r, r, 2.47), ink)
        w.oval(self.o + [0.0, 0.0, z + h], (self.radius, self.radius * self.oval, 2.4), 44)
        self.ring(z + h, 1.04, 1.8, 105)

    def hood(self, z, h, style, *, scale=1.0):
        w = self.pen
        # Each curve is a radial section through one roof petal.
        profiles = {
            "spire": ([0.0, 0.15, 0.34, 0.73, 1.0], [1.25, 0.91, 0.62, 0.22, 0.061]),
            "lantern": (
                [0.0, 0.18, 0.36, 0.54, 0.78, 0.94, 1.0],
                [1.25, 0.93, 0.81, 0.85, 0.43, 0.123, 0.072],
            ),
            "iris": ([0.0, 0.21, 0.38, 0.59, 0.82, 1.0], [1.34, 1.12, 0.92, 0.71, 0.18, 0.047]),
            "crescent": (
                [0.0, 0.11, 0.36, 0.52, 0.74, 0.94, 1.0],
                [1.21, 0.91, 1.0, 0.87, 0.46, 0.108, 0.062],
            ),
        }
        profile = PchipInterpolator(*profiles[style])
        twist = 0.64 if style == "iris" else 0.18 if style == "lantern" else 0.0
        steps = max(round(self.radius * 0.58), round(h / 4.5))
        v = np.linspace(0.0, 1.0, max(round(h * 2.23), 55))

        def surface(a, u, k):
            shift = twist * u**1.2
            scallop = 0.5 - 0.5 * np.cos(a * self.n)
            flutter = (2.18 if style != "iris" else h * 0.13) * (1.0 - u) ** 3
            bulge = scallop * (1.0 - u) * (0.047 if style != "iris" else 0.175)
            r = (profile(u) + bulge) * scale + 0.031 * k
            return self.point(a, z + h * u + scallop * flutter, r, turn=shift)

        a = self.a[:, None]
        u = v[None, :]
        col = a * self.n / tau
        y = np.floor(u * steps)
        stagger = np.floor(
            a * (np.maximum(2.0, np.floor(self.radius * profile(u) / 4.0)) + 0.1) + (y % 2) * 0.55
        )
        dye = np.cos(13.11 * stagger + y * 37.691) + np.cos(0.331 * y + col * 0.761)
        ink = np.clip(
            np.floor(5.0 + dye * 0.73 + 0.8 * (u * steps - y < 0.124) + 0.64 * np.cos(a * self.n)), 2, 8
        )
        stamp(w, surface(a, u, 0.0), 1.43, ink)
        for i, c, layer in [(0, 44, -0.8), (1, 105, 0.3), (2, 106, 0.9)]:
            pts = surface(self.a, 0.013 * i, layer)
            w.scatter(pts - [0.0, 0.0, 2.0 - i], 2.11 - 0.35 * i, c)
        for i, a in enumerate(np.arange(self.n) * tau / self.n):
            q = surface(a, v, 0.61)
            w.scatter(q, 1.58, 3)
            w.scatter(surface(a, v, 0.98) + [0.0, 0.0, 0.53], 1.18, 105 if i % 2 == 0 else 76)
            w.oval(q[0], 2.17, 106)
        for angle in np.arange(self.n) * tau / self.n:
            # Purlins join each projecting petal to the belfry cap.
            p = surface(angle, 0.0, 0.0)
            w.tube(
                [self.point(angle, z - 2.4, 0.72), self.point(angle, z + 0.11, 1.0), p], [2.4, 2.1, 1.82], 45
            )
            w.line(self.point(angle, z - 1.0, 0.77), surface(angle, 0.145, -0.32), 1.72, 44)
        tip = self.o + [0.0, 0.0, z + h]
        for dz, size, c in [(0.0, 4.21, 103), (2.0, 3.63, 105), (5.0, 2.54, 106)]:
            w.oval(tip + [0.0, 0.0, dz], size, c)
        return tip


def vane(w, c, side):
    # A suspended star inside a slender crescent marks the passenger end.
    c = c + [0, 0, 14.0]
    a = np.linspace(0.36 * pi, 1.67 * pi, 151)
    radial = np.array([0.76, 0.65, 0.0])
    tail = c + np.cos(a)[:, None] * radial * 12.0 + coords(0.0, 0.0, np.sin(a) * 13.7)
    w.scatter(tail, 0.95 + 2.76 * np.sin(np.linspace(0.0, pi, len(a))), 105)
    w.scatter(tail + radial * 1.75, 1.12, 106)
    w.line(tail[0], c + radial * 3.5, 1.01, 104)
    p = c + radial * 3.45
    w.oval(p, 3.1, 131)
    for d in [radial, [0, 0, 1]]:
        w.line(p - np.array(d) * 5.0, p + np.array(d) * 5.0, 1.3, 106)


def towers(w, tr):
    rng = np.random.default_rng([tr.seed, 3167])
    anchor = tr.stop("tea" if tr.market else "tickets")
    s = anchor.s
    side = anchor.side
    e = tr.eave(s, side)
    k = tr.sizes[side](s)
    r = min(rng.uniform(22.0, 28.4), k * 0.484)
    c = tr.edge(s, side, e - 3.0, r * 0.91)
    spire = Spire(w, c, r, int(rng.choice([7, 8, 10, 12])), rng.uniform(-0.3, 0.3))
    # A broad boot intersects the eave and its supporting column.
    w.oval(c + [0.0, 0.0, 2.0], (r * 0.98, r * 0.98, 5.0), 43)
    h = rng.uniform(39.0, 58.0)
    spire.drum(h)
    spire.bell(h, 25.0)
    style = str(rng.choice(["lantern", "iris", "crescent", "spire"]))
    tip = spire.hood(h + 26.0, rng.uniform(45.0, 71.0), style)
    vane(w, tip, side)
    # Paired small roof vents appear over the two ends of the nave.
    for i, u in enumerate([tr.start + 13.0, tr.end - 14.0]):
        if abs(s - u) < 43.0:
            continue
        c = tr.point(u, tr.middle(u), tr.crown(u) - 4.0)
        rr = rng.uniform(8.5, 11.6)
        small = Spire(w, c, rr, 8, 0.16)
        small.drum(17.2)
        q = small.hood(19.0, rng.uniform(18.0, 31.0), "spire")
        if i == 0:
            pennant(w, q, 17, 23, 83, -1)
        else:
            pearl(w, q + [0, 0, 5.7], 0.92)
    return dict(tip=tip, base=spire.o, style=style)
