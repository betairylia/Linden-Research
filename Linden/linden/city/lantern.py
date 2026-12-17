"""Build tall landmarks on the *measured* inner boundary of a market.

The shaft is a stack of intervals along a rising axis. Layers can be
enclosed by lancets, opened into an arch or tied by a deep cornice.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau

import numpy as np

from ..ink import Pens
from ..port.spine import coords, stamp
from ..volume import norm, polar


def up(z):
    return np.array([0.0, 0.0, z])


def vertical(axis, advance, z):
    """Coordinates along a horizontal ray, including height."""
    return coords(axis[0] * advance, axis[1] * advance, z)


def trace(p, q, width, color):
    """Join a polyline at a spacing independent of the drawing scale."""
    v = norm(np.diff(q, axis=0))
    s = np.r_[0.0, np.cumsum(v)]
    t = np.linspace(0, s[-1], max(2, 1 + int(s[-1] * 1.74)))
    line = np.stack([np.interp(t, s, x) for x in q.T], axis=1)
    radius = width if np.ndim(width) == 0 else np.interp(t, s, width)
    p.scatter(line, radius, color)


def arch(u, point=0.33):
    """Height of a pair of circular arcs above a springing line."""
    return np.sqrt(np.maximum(0.0, ((1.0 + point) ** 2 - (np.abs(u) + point) ** 2) / (1.0 + 2 * point)))


@dataclass
class Shaft:
    pen: Pens
    radius: float
    count: int
    azimuth: float
    origin: np.ndarray
    aspect: float = 1.0

    @property
    def facets(self):
        return self.azimuth + np.arange(self.count) * tau / self.count

    @property
    def angle(self):
        n = max(161, int(13 * self.radius * max(1.0, self.aspect)))
        return np.linspace(0.0, tau, n)

    def local(self, a, r=1.0, z=0.0):
        # Angle zero looks straight out through the centre of a bay.
        k = (a + pi / self.count) % (tau / self.count) - pi / self.count
        scale = self.radius * r * np.cos(pi / self.count) / np.cos(k)
        u, v = np.cos(a) * scale, np.sin(a) * scale * self.aspect
        c, s = polar(self.azimuth)
        return self.origin + coords(c * u - s * v, s * u + c * v, z)

    def ring(self, z, r, ink, width=1.62):
        a = self.angle
        q = self.local(a, r, z)
        # Thick rings on large shafts are already sampled densely enough
        # in angle. Thin wires need uniform steps in world coordinates.
        if width > 1.8 and min(self.aspect, 1.0) * self.radius > 46 * r:
            self.pen.scatter(q, width, ink)
        else:
            trace(self.pen, q, width, ink)

    def collar(self, z, r=1.0, *, stone=False, lip=1.0):
        # Cap, undercut and gilded shadow line.
        for dz, dr, th, ink in [
            (-6.0, -0.056, 2.43, 33 if stone else 43),
            (-3.8, 0.016, 2.21, 36 if stone else 45),
            (-1.8, 0.055, 1.71, 103),
            (0.0, 0.07, 1.75, 105),
            (2.35, 0.028, 1.97, 37 if stone else 44),
            (4.34, 0.058, 1.58, 106),
        ]:
            self.ring(z + dz * lip, r + dr, ink, th * lip)

    def plate(self, z, radius=1.0, t=3.0, ink=44):
        a = self.angle[:, None]
        d = np.linspace(0.018, radius, max(14, round(self.radius * radius * 0.99)))[None, :]
        stamp(self.pen, self.local(a, d, z), t, ink)

    def tracery(self, z, h, *, opening=False, swell=0.0, hue=25, rose=130, point=0.26, division=3):
        p = self.pen
        n = self.count
        delta = pi / n
        a = self.angle[:, None]
        z0 = np.linspace(0.0, 1.0, max(33, int(h * 1.54)))[None, :]
        e = ((a + delta) % (delta * 2) - delta) / delta
        u = e / 0.76
        s = 1.0 - 0.082 * z0**2 + swell * np.sin(pi * z0) ** 2
        foot = min(0.16, 6.5 / h)
        apex = 0.589 + 0.315 * arch(u, point)
        pane = (np.abs(u) < 1.0) & (z0 < apex) & (z0 > foot)
        if opening:
            pane = (np.abs(u) < 1.0) & (z0 < apex) & (z0 > 0.001)
        # Stagger voussoirs above the head, long panels along the jambs.
        course = np.floor(z0 * h / 5.03)
        block = np.floor((e + 1.0) * 2.15 + 0.5 * (course % 2))
        tone = hue + np.round(np.cos(course * 7.8 + block * 6.14 + a * n * 0.23) * 0.93)
        tone = np.where((np.abs(e) > 0.91) | (z0 > 0.948), 44, tone)
        rim = (np.abs(u) < 1.17) & (z0 > foot - 0.018) & (z0 < apex + 0.048)
        tone = np.where(rim, np.where(z0 < apex + 0.024, 103, 45), tone)
        stone = self.local(a, s, z + h * z0)
        mask = ~pane
        p.scatter(stone[mask], 1.64, tone[mask])
        if not opening:
            glass = rose - 1 + np.floor(z0 * 2.11)
            mullion = np.abs((u * 0.5 + 0.5) * division - np.rint((u * 0.5 + 0.5) * division)) < 0.082
            join = (np.abs(z0 - 0.586) < 0.018) | (np.abs(z0 - 0.31) < 0.019)
            light = np.where(mullion | join, 44, glass)
            diamond = np.abs(np.abs(u) * 0.25 - np.abs(z0 - 0.337))
            light = np.where((diamond < 0.014) & (z0 < 0.59), 105, light)
            p.scatter(self.local(a, s * 0.976, z + h * z0)[pane], 1.48, light[pane])
        t = np.linspace(0.0, 1.0, round(h * 1.56))
        for i, theta in enumerate(np.arange(n) * tau / n):
            # Vertical ribs survive even where both adjacent arches are open.
            r = 1.0 - 0.082 * t**2 + swell * np.sin(pi * t) ** 2
            column = self.local(theta - delta, 1.025 * r, z + h * t)
            trace(p, column, 2.37 if opening else 2.12, 36 if opening else 45)
            trace(p, self.local(theta - delta, 1.07 * r, z + h * t), 1.08, 105)
            for at in (0.059, 0.557, 0.941):
                d = int(at * (len(column) - 1))
                p.oval(column[d], [3.55, 3.55, 2.23], 105)
            u = np.linspace(-1.0, 1.0, max(65, round(self.radius * 3)))
            top = 0.589 + 0.315 * arch(u, point)
            r = 1.0 - 0.082 * top**2 + swell * np.sin(pi * top) ** 2
            q = self.local(theta + u * 0.76 * delta, 1.028 * r, z + h * top)
            trace(p, q, 1.19, 105)
            mid = q[len(q) // 2]
            p.oval(mid, (1.93, 1.93, 3.34), 106)
            if not opening and h > 42.0 and self.radius * delta > 12.0:
                # The rose lies inside the same angular interval as its arch.
                phi = np.linspace(0, tau, 94)
                a = theta + delta * 0.29 * np.cos(phi)
                t1 = 0.721 + np.sin(phi) * min(0.103, delta * self.radius * 0.251 / h)
                r1 = (1.0 - 0.082 * t1**2 + swell * np.sin(pi * t1) ** 2) * 1.018
                trace(p, self.local(a, r1, z + h * t1), 1.07, 106)
        self.collar(z, stone=True)
        self.collar(z + h, 0.947, stone=True)


def frame(site, *, n=8, theta=None, limit=54.0, aspect=1.0):
    plan = site.plan
    rng = np.random.default_rng([plan.seed, 8461])
    t = np.linspace(plan.start, plan.end, 1584)
    inner = plan.inner(t)
    radius = min((float(inner.min()) - 10.6) / max(1.0, aspect), limit)
    if radius < 14:
        raise ValueError("Small market cannot accept a landmark")
    if theta is None:
        options = plan.way.angle
        theta = options[np.argmax(-np.sin(options))] + rng.uniform(-0.149, 0.149)
    # The hidden join is broad enough to reach every supporting rib.
    p = Pens()
    body = Shaft(p, radius, n, theta, np.zeros(3), aspect)
    body.plate(-24.0, 1.043, 3.6)
    body.collar(-24.0, 1.07)
    w = plan.way
    posts = max(4, round(plan.span / 68.0))
    for i in range(posts):
        s = plan.start + plan.span * (i + 0.5) / posts
        d = s / w.pitch
        anchor = body.local(d - theta, 0.77, -24.0)
        end = w.at(s, 6.0, -17.0)
        span = norm(end - anchor)
        mid = (anchor + end) * 0.5 - up(min(14.0, span * 0.18))
        p.tube([anchor, mid, end], [5.18, 4.63, 5.77], 44)
        p.tube([anchor, mid - up(4.0), end], [1.94, 1.67, 1.92], 105)
        base = w.polar(s, plan.inner(s) + 6.0, -6.0)
        p.tube([anchor, mid + up(8.0), base], [4.31, 3.31, 4.22], 45)
    for j, seat in enumerate(site.seats - site.o):
        a = np.arctan2(seat[1], seat[0])
        start = body.local(a - theta, 0.76, -25.0)
        elbow = start * 0.42 + seat * 0.58 - up(6.8)
        p.tube([start, elbow, seat], [9.29, 6.44, 8.96], 43)
        p.tube([start, elbow - up(5.9), seat], [2.08, 2.33, 2.83], 104)
    return body, rng


def loft(body, z, h, r, *, r0=1.0, ink=34):
    """Smoothly widen into a ledge with one bracket at each corner."""
    p = body.pen
    d = r / body.radius
    a = body.angle[:, None]
    q = np.linspace(0.0, 1.0, max(43, int(max(h, abs(body.radius - r)) * 2.55)))[None, :]
    scale = r0 + (d - r0) * q**1.98
    v = body.local(a, scale, z + h * q)
    stamp(p, v, 1.84, ink + np.round(np.cos(q * 19.0 + a * body.count)))
    for x in np.arange(body.count) * tau / body.count:
        t = x - pi / body.count
        path = body.local(t, scale[0] * 1.026, z + h * q[0])
        trace(p, path, 3.31, 45)
        trace(p, body.local(t, scale[0] * 1.087, z + h * q[0]), 1.35, 105)
    upper = Shaft(p, r, body.count, body.azimuth, body.origin, body.aspect)
    upper.plate(z + h, 1.03, 2.95)
    upper.collar(z + h, 1.02)
    return upper


def face(p, center, d, r, time, *, pattern=8):
    """A dial, a ring of inset colored lancets and two clock hands."""
    x = np.r_[d[1], -d[0], 0.0]
    y = up(1.0)
    normal = np.r_[d, 0.0]

    def pos(a, size=r, depth=0.0):
        return center + (np.cos(a) * size)[..., None] * x + (np.sin(a) * size)[..., None] * y + normal * depth

    a = np.linspace(0.0, tau, max(150, int(r * 12)))
    t = np.linspace(0, r, round(r * 2))
    ink = np.where(t < r * 0.71, 92, 73)
    stamp(p, pos(a[:, None], t[None, :], 0.0), 1.76, ink)
    for rad, h, c, size in [
        (1.07, 0.0, 44, 2.74),
        (1.027, 1.49, 105, 1.65),
        (0.919, 2.11, 106, 1.14),
        (0.69, 1.87, 103, 1.18),
        (0.267, 2.0, 106, 1.21),
    ]:
        trace(p, pos(a, r * rad, h), size, c)
    q = np.linspace(0, pi, 45)
    for j in range(pattern):
        u = tau * j / pattern
        for sign in (-1, 1):
            scale = r * (0.181 + 0.435 * q / pi)
            petal = pos(u + sign * 0.285 * np.sin(q), scale, 1.92)
            trace(p, petal, 1.01, 98 if j % 2 else 131)
    for j in range(12):
        phi = j * pi / 6
        p.line(pos(phi, r * (0.73 if j % 3 else 0.654), 2.0), pos(phi, 0.89 * r, 2.0), 1.08, 132)
    for phi, length in ((time[0], 0.54), (time[1], 0.806)):
        a = pos(phi, r * length, 3.4)
        p.line(center + 3.4 * normal, a, 1.31, 105)
        p.oval(a, 1.73, 106)
    p.oval(center + 3.8 * normal, 2.76, 130)
    p.oval(center + 5.33 * normal, 1.63, 132)
