"""Inflatable envelopes, with a chart for tailoring and actual displaced volumes.

The long axis can run from neck to crown, or from tail to nose. The same
radius, seam and volume functions apply in either frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau

import numpy as np
from scipy import ndimage as nd

from .ink import Patch, Pens
from .pinion import pennant


@dataclass(frozen=True)
class Cut:
    long: bool
    aspect: float
    skew: float
    exponent: float
    gores: int
    crease: float
    pitch: float
    motif: int

    @classmethod
    def tailor(cls, seed, long=False, number=0, style=None):
        rng = np.random.default_rng([seed, 2527, number])
        n = int(rng.integers(6, 11)) * 2
        if style is None:
            style = int(np.random.default_rng([seed, 2528]).integers(4))
        return cls(
            long,
            rng.uniform(2.31, 2.87) if long else rng.uniform(0.89, 1.181),
            rng.uniform(0.18, 0.36) if long else rng.uniform(0.115, 0.285),
            rng.uniform(0.43, 0.59) if long else rng.uniform(0.39, 0.55),
            n,
            rng.uniform(0.027, 0.054),
            rng.uniform(0, tau / n),
            style,
        )

    def width(self, t):
        return np.maximum(0.0, 1 - t * t) ** self.exponent * (1 + self.skew * t)

    def ripple(self, angle):
        return 1.0 - self.crease * np.cos((angle + self.pitch) * self.gores * 0.5) ** 4

    def measure(self):
        """Unit volume and center of buoyancy along the axis."""
        t = np.linspace(-1, 1, 2049)
        w = self.width(t) ** 2
        a = np.linspace(0, tau / self.gores, 512, endpoint=False)
        area = pi * np.mean(self.ripple(a) ** 2)
        return self.aspect * area * (w.sum() / 1024.0), np.average(t, weights=w)

    def shape(self, volume):
        v, c = self.measure()
        r = (volume / v) ** (1.0 / 3.0)
        return Bag(self, float(r), float(self.aspect * r * c))


def brocade(t, a, c):
    """Design in the surface chart. Ornament sizes scale with the envelope."""
    f = (a + c.pitch) * c.gores / tau
    u = f % 1
    g = np.floor(f).astype(int)
    valley = 2 * abs(u - 0.5)
    stripe = (g % 2) == 0
    lit = valley < 0.65
    shade = (lit & (valley < 0.34)).astype(int)
    scaled = t * 1.03
    # Strong alternating colours over the mid section.
    ink = np.where(stripe, 126 + shade, 122 + (valley < 0.76).astype(int))
    if c.motif == 1:
        ink = np.where(stripe, 124 + shade, 121 + lit)
        ink = np.where(t < -0.08, np.where(stripe, 126, 123 + lit), ink)
    if c.motif == 2:
        ink = np.where(g % 4 == 0, 126 + shade, np.where(stripe, 136 + shade, 121 + lit))
    if c.motif == 3:
        ink = np.where(stripe, 121 + lit, 125 + shade)
    # Broad scallops picked out by two hairlines, a painted cord, a warm band.
    v = scaled - 0.11 * valley**1.74
    if c.motif == 1:
        v = scaled - 0.127 * valley
    for lo, col in [(0.443, 121), (0.465, 124), (0.5, 125), (0.542, 123), (0.565, 122), (0.636, 121)]:
        ink = np.where(v > lo, col, ink)
    cap = np.abs(t)
    top = cap + 0.042 * np.cos(tau * f)
    for lo, col in [
        (0.76, 124),
        (0.79, 125),
        (0.815, 120),
        (0.845, 121),
        (0.865, 123),
        (0.887, 125),
        (0.927, 134),
        (0.96, 135),
        (0.98, 133),
    ]:
        ink = np.where(top > lo, col, ink)
    low = t + 0.085 * valley**1.6
    for hi, col in [
        (-0.42, 124),
        (-0.46, 125),
        (-0.49, 122),
        (-0.53, 121),
        (-0.642, 120),
        (-0.72, 134),
        (-0.772, 135),
        (-0.824, 134),
        (-0.885, 133),
    ]:
        ink = np.where(low < hi, col, ink)
    at = t + 0.095
    # An embroidered belt. Secondary diamonds bridge the valleys.
    band = abs(at)
    ink = np.where(band < 0.093, 134, ink)
    ink = np.where(band < 0.052, 139, ink)
    ink = np.where(band < 0.026, 135, ink)
    diamond = band + 0.154 * valley
    if c.motif == 3:
        diamond = np.hypot(band, 0.149 * valley)
    for size, color in [(0.182, 120), (0.158, 134), (0.121, 136), (0.10, 139), (0.068, 127)]:
        ink = np.where(diamond < size, color, ink)
    bead = band + 0.158 * (1 - valley)
    ink = np.where(bead < 0.059, 125, ink)
    ink = np.where(bead < 0.029, 120, ink)
    # Tabs along the seams above and below the broad swag.
    ink = np.where(((0.26 < t) & (t < 0.638)) & (valley > 0.923), 124, ink)
    ink = np.where(((t < -0.275) & (t > -0.699)) & (valley > 0.91), 121, ink)
    ink = np.where((abs(t - 0.314) + 0.3 * (1 - valley)) < 0.063, 125, ink)
    return ink.astype(np.uint8)


def scales(t, a, c):
    """Staggered scales and streamers follow an elongated bag."""
    f = (a + c.pitch) * c.gores / tau
    line = f % 1 - 0.5
    ridge = np.cos(pi * 2 * line)
    # Cream underside, dark dorsal silhouette.
    high = np.sin(a)
    ink = np.where(high > -0.25, 122 + (ridge > 0.3), 126 + (ridge > 0.6))
    if c.motif == 2:
        ink = np.where(high > -0.3, 135 + (ridge > 0.0), 126 + (ridge > 0.6))
    if c.motif == 3:
        ink = np.where(high > -0.6, 123 + (ridge > 0.0), 126 + (ridge > 0.6))
    turn = t + 0.074 * high
    for j in range(7):
        lo = -0.694 + j * 0.166
        d = turn - lo - 0.053 * np.cos((f + (j % 2) * 0.5) * tau)
        tint = 121 + ((j + 1) % 3) if c.motif != 2 else 134 + (j + 1) % 3
        ink = np.where((abs(d) < 0.064) & (high > -0.52), tint + (d < -0.019), ink)
        ink = np.where((abs(d) < 0.022) & (high > -0.57), 125, ink)
        ink = np.where((d < -0.034) & (d > -0.059) & (high > -0.52), 120 if c.motif != 2 else 133, ink)
    # A cream streak along either flank.
    axis = high - 0.08 - 0.18 * np.cos(t * 4)
    for lo, col in [(0.195, 120), (0.168, 125), (0.12, 127), (0.077, 136), (0.047, 135)]:
        ink = np.where((abs(axis) < lo) & (t < 0.415), col, ink)
    # Sweeping head plate.
    bow = t - 0.16 * high**2 + 0.092 * high
    for lo, col in [(0.36, 134), (0.4, 139), (0.43, 121), (0.462, 122), (0.572, 123)]:
        ink = np.where((bow > lo) & (high > -0.64), col, ink)
    eye = np.hypot((t - 0.644) * c.aspect, (high - 0.043) * 1.04)
    for k, col in [(0.274, 121), (0.244, 125), (0.213, 127), (0.163, 136), (0.145, 133)]:
        ink = np.where(eye < k, col, ink)
    ink = np.where(np.hypot((t - 0.673) * c.aspect, high - 0.098) < 0.05, 127, ink)
    mouth = high - 0.32 * (1 - t) + 0.35
    ink = np.where((t > 0.727) & (abs(mouth) < 0.043), 121, ink)
    ink = np.where((t > 0.727) & (mouth < -0.02), 126, ink)
    tip = t - 0.044 * ridge
    for v, col in [
        (-0.611, 120),
        (-0.641, 124),
        (-0.665, 126),
        (-0.72, 136),
        (-0.764, 135),
        (-0.83, 134),
        (-0.896, 125),
        (-0.923, 123),
        (-0.966, 133),
    ]:
        ink = np.where(tip < v, col, ink)
    ink = np.where((high > 0.741) & (ridge < -0.82), 139, ink)
    return ink.astype(np.uint8)


@dataclass(frozen=True)
class Bag:
    cut: Cut
    r: float
    bias: float

    @property
    def length(self):
        return self.cut.aspect * self.r

    @property
    def breadth(self):
        return self.r * self.cut.width(np.linspace(-1.0, 1.0, 601)).max()

    def at(self, t, angle, offset=0.0):
        t, angle = np.broadcast_arrays(t, angle)
        d = self.r * self.cut.width(t) * self.cut.ripple(angle) + offset
        along = self.length * t
        u, v = d * np.cos(angle), d * np.sin(angle)
        return np.stack((along, u, v) if self.cut.long else (u, v, along), -1)

    def inflate(self):
        """Local chart, centered on the middle section, independent of position."""
        breadth = int(np.ceil(self.breadth)) + 1
        length = int(np.ceil(self.length)) + 1
        s = np.arange(-breadth, breadth + 1)
        a = np.arctan2(s[None, :], s[:, None])
        radial = np.hypot(s[None, :], s[:, None]) / (self.r * self.cut.ripple(a))
        t = np.arange(-length, length + 1) / self.length
        cross = self.cut.width(t)
        solid = (radial[:, :, None] <= cross) & (cross > 0)
        # Two erosions preserve edge-adjacent material even in saddle regions.
        skin = solid & ~nd.binary_erosion(solid, iterations=2)
        ijk = np.nonzero(skin)
        pattern = scales if self.cut.long else brocade
        paint = pattern(t[ijk[2]], a[ijk[:2]], self.cut)
        box = np.zeros_like(solid, dtype=np.uint8)
        box[ijk] = paint
        if self.cut.long:
            solid, box = solid.transpose(2, 0, 1), np.ascontiguousarray(box.transpose(2, 0, 1))
        low = -np.array(box.shape) // 2 + 1
        volume = int(solid.sum())
        center = low + np.array(nd.center_of_mass(solid))
        return Patch(low, box), volume, center

    def trim(self, seed):
        """Relief at poles and around the crown, within the bag's own frame."""
        w = Pens()
        if not self.cut.long:
            cap(self, w, seed)
        else:
            tails(self, w, seed)
        return w.finish()


def bead(b, w, t, s, ink, angle=0.0, flute=0.0):
    u = np.linspace(0, tau, max(100, int(2 * tau * b.r)))
    v = t + flute * np.cos((u + b.cut.pitch) * b.cut.gores + angle)
    w.scatter(b.at(v, u, 0.22), s, ink)


def cap(b, w, seed):
    """A separate crown, finial, scalloped collar and a ring for suspension."""
    rng = np.random.default_rng([seed, 2532])
    scale = b.r / 76.0
    n = b.cut.gores
    for t, s, col, ripple in [
        (0.757, 1.23, 105, -0.025),
        (0.875, 1.68, 106, -0.032),
        (-0.759, 1.31, 104, 0.026),
        (-0.861, 1.69, 105, 0.0),
    ]:
        bead(b, w, t, s, col, flute=ripple)
    for j in range(n):
        a = tau * j / n - b.cut.pitch
        v = np.linspace(-0.75, -0.203, 126)
        w.scatter(b.at(v, a, 0.36), 1.07, 105)
        w.oval(b.at(-0.259, a, 0.98), 1.73, 106)
    p = np.array([0.0, 0.0, b.length])
    # Brass button and dark fabric tied at the cap.
    for h, r, c in [(-2.4, 14, 133), (-0.5, 12.9, 136), (1.2, 10.61, 134), (2.73, 9, 105), (4.83, 5, 44)]:
        w.oval(p + [0, 0, h], (r * scale, r * scale, 2.41), c)
    pennant(w, p + [0, 0, 3.0], max(13, 22 * scale), max(14, scale * rng.uniform(24, 37)), 122)
    bottom = -p
    w.oval(bottom + [0, 0, 1.1], (15 * scale, 15 * scale, 5.0), 133)
    for off, ink, s in [(0, 105, 2.34), (-3, 44, 1.62), (-5, 104, 1.92)]:
        t = np.linspace(0, tau, 161)
        at = bottom + np.c_[np.cos(t), np.sin(t), t * 0] * 14.5 * scale + [0, 0, off]
        w.scatter(at, s, ink)
    for a in np.linspace(0, tau, n, endpoint=False):
        w.line(bottom, bottom + [14 * scale * np.cos(a), 14 * scale * np.sin(a), -3], 1.36, 45)
    w.oval(bottom + [0, 0, -3.8], (7.61 * scale, 7.61 * scale, 5.23), 105)
    w.oval(bottom + [0, 0, -6], (6.31 * scale, 6.31 * scale, 4.71), 129)


def tails(b, w, seed):
    bead(b, w, -0.645, 1.6, 105, flute=-0.038)
    bead(b, w, -0.863, 1.7, 105)
    bead(b, w, 0.82, 1.36, 105)
    p = np.array([-b.length, 0.0, 0.0])
    w.oval(p, 6, 105)
    rng = np.random.default_rng([seed, 2535])
    for i, a in enumerate([0.58, pi - 0.58, pi + 0.58, -0.58]):
        x, y = np.cos(a), np.sin(a)
        scale = rng.uniform(0.92, 1.08) * b.r
        prev = None
        for j in range(3):
            t = np.linspace(0.0, 1.0, 133)
            bend = 0.88 * (1 - j * 0.32)
            r = scale * (0.11 + t * bend + np.sin(pi * t) * 0.147)
            s = b.length * (0.16 - (0.57 - j * 0.027) * t) - scale * 0.213 * np.sin(t * pi)
            p0 = p + np.stack([s, x * r + 0.21 * y * scale * t**2, y * r - 0.21 * x * scale * t**2], -1)
            w.scatter(p0, 1.3 + (0.039 + 0.011 * j) * scale * np.sin(t * pi), 134 + j)
            w.scatter(p0, 1.48, 105)
            w.oval(p0[-1], 2.7, 106)
            if prev is not None:
                u = np.linspace(0.0, 1.0, 37)[None, :, None]
                fin = prev[:, None, :] * (1 - u) + p0[:, None, :] * u
                w.scatter(fin.reshape(-1, 3), 1.14, 122 if j == 1 else 124)
            prev = p0
    # Dorsal crest and pennant.
    o = b.at(-0.34, pi * 0.5)
    w.tube([o, b.at(-0.51, pi * 0.5, 15.0), b.at(-0.76, pi * 0.5, 19.0)], [7.14, 5.22, 2.32], 135)
    pennant(w, o, 22, 29, 122)
