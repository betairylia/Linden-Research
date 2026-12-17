"""Follow the grain of a curved tenement or span the grain with cross gables."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau

import numpy as np

from ..ink import Pens
from ..interlace import pearl
from ..pinion import pennant
from ..port.spine import stamp
from ..port.towers import Spire, vane
from .ruler import Strip


@dataclass
class Cover:
    row: Strip
    left: float
    width: float
    height: float
    trim: float
    power: float
    warp: float
    skew: float
    arc: float
    axis: bool

    @property
    def length(self):
        return self.row.length if self.axis else self.row.depth

    @property
    def ceiling(self):
        return self.row.levels[-1]

    def at(self, s, x, z):
        u = self.left + np.asarray(x)
        if self.axis:
            return self.row.at(s, u, z)
        return self.row.at(u, s, z)

    def crest(self, s):
        t = np.asarray(s) / self.length
        return self.width * (0.5 + self.skew * np.cos(pi * t))

    def height_at(self, s, x):
        base = self.crest(s)
        v = x - base
        t = np.asarray(s) / self.length
        ratio = np.abs(v) / np.where(v > 0, self.width - base, base)
        reverse = np.clip(1.0 - ratio, 0, 1)
        end = np.abs(2 * t - 1.0)
        if self.row.top == "vault":
            profile = np.sqrt(np.maximum(0.0, 1 - (0.935 * ratio) ** 2))
            profile = np.maximum(0, profile - 0.354) / 0.646
        elif self.row.top == "garden":
            profile = np.sin(reverse * pi * 0.5)
        else:
            profile = reverse**self.power
        fall = self.arc * (0.33 + 0.67 * profile) * (end**2 - 0.18)
        wave = np.sin(t * 2 * pi) * self.warp
        point = self.height * (1 + 0.102 * np.sin(t * 1.37 * pi)) * profile
        edge = np.maximum(0, np.abs(v) - np.where(v > 0, self.width - base, base))
        lip = 0.088 * edge**2 - 0.29 * edge
        if self.row.top == "fan":
            lip = lip + (1 - reverse) ** 2 * (2 + 2 * np.cos(round(self.length / 29) * t * tau))
        if self.row.top == "tent":
            folds = round(self.length / 22)
            wave = wave + 1.45 * np.cos(t * tau * folds) - 2.37 * np.cos(t * tau * folds) * reverse
        return self.ceiling + 2.5 + point + fall + wave + lip

    def pos(self, s, x, dz=0):
        return self.at(s, x, self.height_at(s, x) + dz)


def roofs(row):
    """A row may share one curved ridge, or split into projecting bays."""
    rng = row.rng(404)
    axis = row.form == "parallel"
    size = row.depth if axis else row.length
    total = 1 if axis else max(1, round(row.length / rng.uniform(60, 93)))
    cuts = np.linspace(0.0, size, total + 1)
    if total > 1:
        cuts[1:-1] += rng.uniform(-0.09, 0.09, total - 1) * size / total
    for i, left in enumerate(cuts[:-1]):
        w = cuts[i + 1] - left
        high = row.rise * rng.uniform(0.76, 1.14)
        if row.top in ("spire", "spired", "lantern"):
            high *= 0.69
        yield Cover(
            row,
            left,
            w,
            high,
            rng.uniform(7, 11),
            rng.uniform(1.12, 1.68),
            rng.uniform(-3.5, 3.5),
            rng.uniform(-0.118, 0.118),
            rng.uniform(3, 8),
            axis,
        )


def walls(p, r):
    for s in [0, r.length]:
        v = np.linspace(0, r.width, round(r.width * 2.2) + 1)[:, None]
        top = r.height_at(s, v)
        z = np.arange(max(1, round(top.max() - r.ceiling + 1)))[None, :]
        ok = z <= top - r.ceiling
        tile = np.floor(((v // 4) + (z // 9)) % 3)
        half = abs(v - r.crest(s))
        bar = (half % 12 < 2.54) | (half < 1.8)
        dye = np.where(bar, 44, r.row.wall + tile)
        points = r.at(s, v, r.ceiling + z)
        p.scatter(points[ok], 1.34, dye[ok])
        p.scatter(r.pos(s, v[:, 0], -2.6), 1.98, 44)
        p.scatter(r.pos(s, v[:, 0], -0.44), 1.43, 105)
        # A rose is set into the actual gable at its local peak.
        x = r.crest(s)
        y = r.height_at(s, x)
        gap = y - r.ceiling
        radius = min(r.width * 0.186, (gap - 6) * 0.242)
        if radius > 4.8:
            sign = 1 if s > 0 else -1
            z = r.ceiling + radius + 5.0
            disk(p, lambda u, v, d: r.at(s + d * sign, x + u, z + v), radius, r.row.hue)
    for x in [0, r.width]:
        s = np.linspace(0, r.length, round(r.length * 2.6) + 1)[:, None]
        dz = r.height_at(s, x) - r.ceiling
        z = np.arange(min(0, int(np.floor(dz.min()))), max(1, round(dz.max() + 1)))[None, :]
        ok = z <= dz + 0.4
        decoration = np.where(z > dz - 2.34, 44, np.where(z > dz - 3.8, 104, 45)) + 0 * s
        p.scatter(r.at(s, x, r.ceiling + z)[ok], 1.51, decoration[ok])


def disk(p, at, r, ink):
    t = np.linspace(0, tau, max(69, round(r * 16)))
    v = np.linspace(0, r, round(1.6 * r) + 1)[:, None]
    glow = np.where(v < r * 0.31, 132, np.where(np.cos(t * 8) > 0, 130, 131))
    stamp(p, at(v * np.cos(t), v * np.sin(t), 1.87), 0.98, glow)
    for rad, h, w, c in [(r, 2.1, 1.93, 43), (r, 3.24, 1.15, 105), (r * 0.35, 3, 1, 104)]:
        p.scatter(at(rad * np.cos(t), rad * np.sin(t), h), w, c)
    for a in np.arange(8) * pi * 0.25:
        p.line(
            at(0.31 * r * np.cos(a), 0.31 * r * np.sin(a), 3), at(r * np.cos(a), r * np.sin(a), 3), 0.86, 44
        )
    p.oval(at(0, 0, 3.1), 1.51, 132)


def tile(p, r, rng):
    course = rng.uniform(4.2, 5.6)
    colors = rng.uniform(4.67, 5.65)
    run = r.length
    width = r.width
    cover = r.trim
    s = np.linspace(-6.0, run + 6, round((run + 12) * 2.4))
    full_s = s[:, None]
    x = np.linspace(-cover, width + cover, round((width + 2 * cover) * 2.53))
    peak = r.crest(full_s)
    points = r.pos(full_s, x)
    # Lay alternating courses by the arc length up the sloping section,
    # measured at every station along the road. The hips remain continuous.
    length = np.linalg.norm(np.diff(points, axis=1), axis=2)
    u = np.c_[np.zeros(len(s)), np.cumsum(length, axis=1)]
    from_ridge = np.take_along_axis(u, np.argmin(abs(x - peak), axis=1)[:, None], axis=1)
    border = np.where(x < peak, -from_ridge, u[:, -1:] - from_ridge)
    q = (u - from_ridge) / border
    line = q * max(5, round(np.mean(abs(border)) / course))
    step = np.floor(line)
    slot = np.floor(full_s / (course * 1.47) + 0.5 * (step % 2))
    ripple = 0.53 * np.sin(slot * 8.73 + step * 35) + 0.74 * np.sin(slot * 1.734 - step * 14.18)
    lip = line % 1 > 0.77
    shade = np.floor(colors + ripple + 0.73 * lip - 0.43 * np.cos(s[:, None] * 0.194) + 0.61 * (1 - q))
    ink = np.clip(shade, 2, 8)
    if r.row.top == "fan":
        ink = np.where(line < 0.7, 7, ink)
        ink = np.where(q > 0.81 + (np.cos(full_s * 0.171) * 0.039), 73 + np.floor(shade * 0.45), ink)
    if r.row.top == "tent":
        folds = round(run / 22)
        pattern = full_s / run * folds * 2
        ink = np.where(np.floor(pattern) % 2 == 0, 27, r.row.hue + 2) + np.floor(ripple * 0.9)
        ink = np.where(abs(pattern % 1 - 0.5) > 0.462, 105, ink)
        ink = np.where(q > 0.87 + 0.031 * np.sin(pi * pattern) ** 2, ink - 1, ink)
        lip = 0.0
    if r.row.top == "garden":
        ink = 172 + np.floor(shade * 0.86)
        ink = np.where(q > 0.89, 174 + np.floor(shade * 0.41), ink)
        ink = np.where(ripple > 1.189, rng.choice([185, 215, 183]), ink)
    points[:, :, 2] += lip * 0.68
    stamp(p, points, 1.41, ink)
    for sign, x0 in [(1, r.width + cover), (-1, -cover)]:
        for dz, a, c in [(-2.0, 2.62, 43), (-0.5, 2.21, 104), (1.0, 1.34, 106)]:
            p.scatter(r.pos(s, x0, dz), a, c)
        n = max(3, round(run / 17))
        for j, k in enumerate(np.linspace(0, run, n + 1)):
            xx = x0 - sign * cover
            e = r.pos(k, x0, -2)
            a = r.at(k, xx, r.ceiling - 5)
            p.line(a, e, 1.68, 44)
            p.oval(e, 2.53, 105)
            if j in (0, n):
                p.line(e, e - [0, 0, 4.59], 1.27, 104)
                pearl(p, e - [0, 0, 7.72], 1.04)
    if r.row.top in ("tent", "garden"):
        for k in np.linspace(0, run, max(3, round(run / 22) + 1)):
            p.scatter(r.pos(k, x, -2.1), 1.92, 45)
            p.scatter(r.pos(k, x, 1.23), 1.19, 105 if r.row.top == "tent" else 152)
            c = r.pos(k, r.crest(k))
            if r.row.top == "garden":
                for sign in [-1, 1]:
                    mid = r.pos(k, r.crest(k) + r.width * 0.29 * sign, 1.0)
                    p.line(mid, mid + [0, 0, 6], 1.32, 173)
                    p.oval(mid + [0, 0, 3.95], (3.6, 3.7, 3.1), int(rng.choice([184, 215, 176])))
            else:
                p.oval(c + [0, 0, 3.3], (1.74, 1.74, 3.47), 105)
    for v in [-6, run + 6]:
        for dz, a, c in [(-1.7, 2.84, 43), (0.51, 2.33, 104), (1.86, 1.57, 106)]:
            p.scatter(r.pos(v, x, dz), a, c)
        p.scatter(r.pos(v, x, 3.08), 0.94, 44)
    p.scatter(r.pos(s, r.crest(s)), 2.93, 44)
    p.scatter(r.pos(s, r.crest(s), 1.69), 2.14, 105)
    for v in [-6, run + 6]:
        q = r.pos(v, r.crest(v), 2.66)
        p.oval(q, 3.06, 105)
        p.oval(q + [0, 0, 3.15], 2.31, 106)


def spire(p, r, rng):
    a = r.row
    x = a.doors[a.king]
    if not r.axis and not r.left <= x <= r.left + r.width:
        return
    s = np.clip(x, 19, r.length - 19) if r.axis else r.length * rng.uniform(0.43, 0.6)
    rad = min(rng.uniform(19.5, 29.5), r.width * 0.43)
    o = r.at(s, r.crest(s), r.ceiling - 0.3)
    q = Spire(p, o, rad, int(rng.choice([6, 7, 8, 9, 11])), rng.random())
    p.oval(o, (rad, rad, 4.95), 44)
    h = max(r.height_at(s, r.crest(s)) - r.ceiling, 21) + rng.uniform(18, 46)
    q.drum(h)
    style = str(rng.choice(["spire", "crescent", "lantern", "iris"]))
    if a.top == "lantern":
        q.bell(h, 26)
        h += 26
    v = q.hood(h + 1.04, rng.uniform(44, 88), style)
    if a.top == "spired":
        vane(p, v, 1)
    elif a.plan.style == "garden":
        pearl(p, v + [0, 0, 7], 1.14)
    else:
        pennant(p, v, 22, 24, a.hue, 1)


def cover(row):
    p = Pens()
    for i, r in enumerate(roofs(row)):
        rng = row.rng(502 + i)
        if row.top not in ("garden", "tent"):
            walls(p, r)
        tile(p, r, rng)
        if row.top in ("spire", "spired", "lantern"):
            spire(p, r, rng)
    return p
