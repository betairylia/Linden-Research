"""Growth by axes. Branch order, persistence and shoot fate define the habit.

This is an alternative to point competition in arbor. Both emit one Arbor,
so the support, survey, bending and cambium stages can use the same queries.
"""

from __future__ import annotations

from math import pi, tau
import numpy as np

from .arbor import Arbor
from .volume import C, unit, norm, polar, spline


SPECIES = ("cedar", "willow", "pine", "banyan", "blossom")


class Branches:
    def __init__(self, seed, kind):
        self.kind = kind
        self.seed = seed
        self.draw = np.random.default_rng([seed, 1300, SPECIES.index(kind)])
        self.xyz = []
        self.parent = []

    def root(self, xy):
        self.xyz.append(np.r_[xy, 14.0])
        self.parent.append(0)

    def axis(self, k, points, step=9.2, noise=0.85):
        """Keep each axis continuous while small bends vary along its length."""
        rng = self.draw
        points = spline([self.xyz[k], *points], step)
        path = [k]
        drift = np.zeros(3)
        for a in points[1:]:
            drift = 0.57 * drift + rng.normal(0, noise, 3)
            q = a + drift
            if norm(q - self.xyz[path[-1]]) < 1.3:
                continue
            self.parent.append(path[-1])
            path.append(len(self.xyz))
            self.xyz.append(q)
        return np.array(path)

    def tip(self, k, angle, extent, rise, fall=0.0, twist=0.0, noise=0.68):
        """A lateral can rise at first yet fall below its starting point."""
        p = self.xyz[k]
        d = polar(angle)
        n = np.array([-d[1], d[0]])
        t = np.array([0.28, 0.64, 1.0])
        side = twist * np.sin(pi * t) * 0.93
        u = t[:, None] * extent * d + side[:, None] * n
        v = t * rise + 4 * fall * t * (1 - t)
        return self.axis(k, p + np.c_[u, v], step=max(5.4, extent * 0.19), noise=noise)

    def finish(self, girth, power, offset=0.0):
        par = np.asarray(self.parent, dtype=int)
        pts = np.array(self.xyz)
        # Large botanical variation has to fit a finite render domain. Keep
        # each axis linear under the scale, without slicing the crown.
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        center = (lo + hi) * 0.5
        s = min(1.0, 310.0 / np.max(hi - lo))
        xy = (pts[:, :2] - center) * s
        xy[:, 1] += offset
        xy[:, 1] *= min(1.0, (C - 36) / max(1.0, np.max(np.abs(xy[:, 1]))))
        pts[:, :2] = xy + C
        pts[:, 2] = 14 + (pts[:, 2] - 14) * min(1.0, 331.0 / (pts[:, 2].max() - 14))
        children = np.bincount(par[1:], minlength=len(pts))
        tips = np.flatnonzero(children == 0)
        size = np.zeros(len(par))
        size[tips] = self.draw.uniform(0.81, 1.21, len(tips))
        for j in range(len(par) - 1, 0, -1):
            size[par[j]] += size[j] + 0.043
        r = girth * (size / size[0]) ** power
        r *= 1 + 0.22 * np.exp(-(pts[:, 2] - 14) / 28.0)
        return Arbor(pts, par, r, tips, self.seed, self.kind)


def cedar(g, offset):
    """A persistent leader with intermittent whorls and planar side sprays."""
    rng = g.draw
    h = rng.uniform(299, 354)
    lean = polar(rng.uniform(-pi, pi)) * rng.uniform(8, 43)
    g.root(np.array([C, C]))
    stem = []
    drift = rng.uniform(-5, 6, 2)
    for t in np.linspace(0.1, 1, 10):
        drift = 0.68 * drift + rng.normal(0, 3, 2)
        stem.append(np.r_[C + lean * t**1.54 + drift, 14 + (h - 14) * t])
    track = g.axis(0, stem, 7.3, 0.39)
    start = rng.uniform(73, 137)
    sectors = rng.integers(7, 11)
    a = rng.uniform(-pi, pi)
    radii = rng.uniform(105, 150)
    for j in range(sectors):
        f = j / sectors
        z = start + (h - start) * f + rng.uniform(-4, 5)
        at = np.argmin(abs(np.array(g.xyz)[track, 2] - z))
        rays = int(rng.integers(4, 8) if j < sectors * 0.76 else rng.integers(3, 6))
        a += rng.uniform(0.53, 1.84)
        mass = radii * (1 - f) ** 0.69 * (0.97 + 0.14 * np.sin(f * pi * 2))
        for m in range(rays):
            angle = a + m * tau / rays + rng.uniform(-0.30, 0.30)
            root = track[np.clip(at + rng.integers(-1, 2), 1, len(track) - 2)]
            w = rng.uniform(0.65, 1.17) * mass
            grade = rng.uniform(-0.28, -0.01) + 0.43 * f
            branch = g.tip(
                root,
                angle,
                w,
                w * grade - 3,
                rng.uniform(-0.19, -0.043) * w,
                rng.uniform(-0.14, 0.14) * w,
                0.88,
            )
            # Lateral sprigs on either side of the axis form a fan.
            for q in range(1, len(branch) - 1):
                if q == 1 and w > 65:
                    continue
                t = q / (len(branch) - 1)
                for sign in (-1, 1):
                    if rng.random() < 0.13:
                        continue
                    side = angle + sign * rng.uniform(0.51, 1.10)
                    span = rng.uniform(0.74, 1.15) * min(44, w * (0.44 - 0.31 * t) + 4)
                    rise = rng.uniform(-0.26, 0.39) * span + f * 2.9
                    g.tip(branch[q], side, span, rise, -0.13 * span, rng.uniform(-2, 2), 0.57)
    # A few small shoots and a visible apical bud.
    for i in range(7):
        if i + 2 >= len(track):
            break
        g.tip(track[-2 - i % 3], i * 2.4, rng.uniform(6, 15), rng.uniform(1, 15), -1, noise=0.3)
    return g.finish(rng.uniform(17, 26), 0.545, offset)


def crown(g, offset):
    """Repeated forked shoots on the upper side of bent scaffolds."""
    rng = g.draw
    kind = g.kind
    willow = kind == "willow"
    plum = kind == "blossom"
    low = rng.uniform(42, 81) if not willow else rng.uniform(65, 110)
    leader = rng.uniform(-pi, pi)
    origin = np.array([C, C])
    curve = polar(leader) * rng.uniform(9, 40)
    side = polar(leader + pi * 0.5)
    g.root(origin)
    stem = g.axis(
        0,
        [
            np.r_[origin + curve * 0.36 + side * rng.uniform(-8, 8), low * 0.52],
            np.r_[origin + curve, low],
            np.r_[origin + curve * 1.28 + side * rng.uniform(-14, 18), low + 41],
            np.r_[origin + curve * 0.56 + side * 22, low + 78],
        ],
        8.7,
        1.22,
    )
    count = int(rng.integers(5, 8))
    spread = rng.uniform(132, 182)
    lift = rng.uniform(238, 278) if willow else rng.uniform(193, 243)
    low_angle = rng.uniform(-pi, pi)
    for j in range(count + 2):
        upper = j >= count
        angle = low_angle + j * tau / count + rng.uniform(-0.42, 0.42) + 0.46 * upper
        d = polar(angle)
        n = polar(angle + pi / 2)
        # The nearest fork is lower on one side than the other, asymmetry
        # that can be inherited by later generations.
        k = stem[-1] if upper else stem[int(rng.uniform(0.31, 0.97) * len(stem))]
        foot = g.xyz[k]
        reach = spread * (rng.uniform(0.14, 0.40) if upper else rng.uniform(0.64, 1.06))
        crest = lift + (0.59 if upper else -0.16) * 100 + rng.uniform(-34, 29)
        if plum:
            crest -= 21.0
        end = np.r_[origin + d * reach + curve * 0.41, crest]
        u = end - foot
        sweep = np.r_[n * rng.uniform(-50, 49), 0]
        knee = foot + u * 0.31 + sweep * 0.42 + np.array([0, 0, rng.uniform(-19, 16)])
        elbow = foot + u * 0.62 + sweep * 0.38 + np.array([0, 0, rng.uniform(9, 34)])
        main = g.axis(k, [knee, elbow, end], 9.1, 1.6)
        children = int(rng.integers(4, 8))
        if len(main) < 3:
            continue
        for m in range(children):
            f = (m + rng.uniform(0.19, 0.86)) / children
            j0 = int(np.clip(round((0.37 + 0.63 * f) * (len(main) - 1)), 1, len(main) - 1))
            a = angle + (1 if m % 2 else -1) * rng.uniform(0.57, 1.72)
            span = rng.uniform(38, 72) * (1.0 - 0.32 * f)
            rise = rng.uniform(17, 63) - f * (25 if not plum else 5)
            whorl = g.tip(main[j0], a, span, rise, span * rng.uniform(0.03, 0.33), rng.uniform(-21, 21), 1.21)
            n_shoot = int(rng.integers(5, 9))
            for h in range(n_shoot):
                idx = int(np.clip(np.floor(rng.uniform(0.32, 1.01) * len(whorl)), 1, len(whorl) - 1))
                # Alternate side and axis continuation differ in orientation.
                f = idx / (len(whorl) - 1)
                direct = a + (-1 if h % 2 else 1) * rng.uniform(0.31, 1.85)
                length = rng.uniform(12, 32)
                rise = rng.uniform(-16, 16) + (4 if not plum else 14) - f * (8 if willow else 0)
                g.tip(whorl[idx], direct, length, rise, rng.uniform(1, 13), rng.uniform(-8, 8), 0.96)
    girth = (rng.uniform(25, 35) if willow else rng.uniform(33, 45)) if not plum else rng.uniform(18, 28)
    return g.finish(girth, 0.541 if not plum else 0.54, offset)


def pine(g, offset):
    """Repeated direction changes, low windswept scaffolds and level sprays."""
    rng = g.draw
    sign = rng.choice([-1, 1])
    az = rng.uniform(-0.64, 0.42) + (np.pi if sign < 0 else 0)
    wind = polar(az)
    side = polar(az + np.pi / 2)
    h = rng.uniform(219, 293)
    g.root(np.array([C, C]))
    sway = rng.uniform(28, 64)
    shift = rng.uniform(52, 116)
    depth = rng.uniform(-39, 46)
    t = [0.13, 0.30, 0.47, 0.60, 0.76, 0.89, 1.0]
    bends = np.array([-0.4, -1, -0.23, 0.46, 0.29, 0.67, 0.21]) * sway
    points = []
    for u, d in zip(t, bends):
        xy = C + wind * (d + shift * u**1.61) + side * (depth * u + rng.normal(0, 13))
        points.append(np.r_[xy, 14 + (h - 14) * u])
    leader = g.axis(0, points, 8.7, 1.6)
    n = rng.integers(9, 14)
    ang = rng.uniform(-1.2, 1.6)
    for i in range(n):
        u = (i + rng.uniform(0.1, 0.97)) / n
        k = leader[min(len(leader) - 1, round((0.29 + 0.71 * u) * (len(leader) - 1)))]
        a = ang + i * 2.39996 + rng.uniform(-0.3, 0.3)
        dir = unit(polar(a) + wind * 0.34)
        heading = np.arctan2(dir[1], dir[0])
        length = rng.uniform(85, 151) * (1 - 0.59 * u)
        p = g.xyz[k]
        mid = p + np.r_[length * (0.56 * dir - 0.17 * wind), rng.uniform(-24, 22)]
        up = rng.uniform(-21, 14) + (17 if u > 0.55 else 0)
        end = p + np.r_[dir * length + wind * length * 0.25, up]
        q = mid + np.r_[polar(heading + pi * 0.5) * rng.uniform(-19, 17), -6]
        arm = g.axis(k, [mid, (q + end) * 0.5, end], 8.1, 1.06)
        for j in range(int(rng.integers(3, 6))):
            off = heading + (-1 if j % 2 else 1) * rng.uniform(0.63, 1.92)
            kg = arm[int(rng.uniform(0.46, 0.98) * len(arm))]
            span = rng.uniform(26, 53)
            ray = g.tip(kg, off, span, rng.uniform(6, 32), -rng.uniform(2, 11), rng.uniform(-10, 10), 1.03)
            for m in range(int(rng.integers(3, 7))):
                angle = off + rng.uniform(-1.93, 1.98)
                length = rng.uniform(11, 34)
                parent = ray[int(rng.uniform(0.41, 0.99) * len(ray))]
                g.tip(parent, angle, length, rng.uniform(2, 15), rng.uniform(-3, 4), rng.uniform(-3, 4), 0.76)
    return g.finish(rng.uniform(22, 33), 0.548, offset)


def banyan(g, offset):
    """Wide low scaffolds that recur as new upright crowns well away from the bole."""
    rng = g.draw
    origin = np.array([C, C])
    g.root(origin)
    d = polar(rng.uniform(-pi, pi))
    h = rng.uniform(73, 123)
    sway = d * rng.uniform(16, 38)
    n = np.r_[d[1], -d[0]]
    bend = n * rng.uniform(-27, 25)
    trunk = g.axis(
        0,
        [
            np.r_[origin + 0.26 * sway - 0.37 * bend, h * 0.35],
            np.r_[origin + 0.71 * sway + 0.32 * bend, h * 0.63],
            np.r_[origin + sway + bend, h],
            np.r_[origin + sway * 0.84, h + 39],
        ],
        8.9,
        1.36,
    )
    count = int(rng.integers(5, 9))
    phase = rng.uniform(-pi, pi)
    spread = rng.uniform(167, 235)
    cap = rng.uniform(187, 246)
    for j in range(count + 2):
        leader = j >= count
        a = j * tau / count + phase + rng.uniform(-0.33, 0.33) + 0.41 * leader
        d, n = polar(a), polar(a + 0.5 * pi)
        k = trunk[-1] if leader else trunk[int(rng.uniform(0.41, 0.91) * len(trunk))]
        f = g.xyz[k]
        extent = spread * (rng.uniform(0.09, 0.44) if leader else rng.uniform(0.69, 1.04))
        arm = origin + sway * 0.56 + d * extent - f[:2]
        z = max(f[2] - 8.0, cap + (rng.uniform(-3, 28) if leader else rng.uniform(-104, -57)))
        chest = np.r_[
            f[:2] + 0.31 * arm + n * rng.uniform(-18, 18), f[2] + 0.57 * (z - f[2]) + rng.uniform(-10, 24)
        ]
        mid = np.r_[f[:2] + 0.58 * arm + n * rng.uniform(-34, 34), z + rng.uniform(-24, 16)]
        end = np.r_[f[:2] + arm, z + rng.uniform(-14, 17)]
        ribs = g.axis(k, [chest, mid, end], 9.4, 1.51)
        stems = int(rng.integers(3, 6))
        if len(ribs) < 3:
            continue
        for t in range(stems):
            j0 = int((len(ribs) - 1) * (0.28 + 0.72 * (t + rng.random()) / stems))
            start = ribs[-1] if t + 1 == stems else ribs[max(1, j0)]
            b = a + (-1 if t % 2 else 1) * rng.uniform(0.69, 1.94)
            size = rng.uniform(26, 73)
            tip = g.xyz[start]
            up = cap - tip[2] + rng.uniform(-40, 16) - size * 0.051 + leader * 24
            up = max(16, up)
            arch = tip + np.r_[size * polar(b) * 0.33, up * 0.51]
            near = tip + np.r_[size * polar(b + rng.uniform(-0.46, 0.46)) * 0.84, up * 0.65]
            out = tip + np.r_[size * polar(b), up]
            twigs = g.axis(start, [arch, near, out], 9, 1.15)
            for m in range(int(rng.integers(3, 6))):
                child = twigs[int(rng.uniform(0.51, 0.99) * len(twigs))]
                aa = b + (1 if m % 2 else -1) * rng.uniform(0.3, 2.19)
                span = rng.uniform(13, 43)
                fans = g.tip(
                    child, aa, span, rng.uniform(-13, 37), rng.uniform(2, 16), rng.uniform(-8, 11), 1.21
                )
                for _ in range(int(rng.integers(2, 5))):
                    p = fans[int(rng.uniform(0.41, 1) * len(fans))]
                    g.tip(
                        p,
                        aa + rng.uniform(-2.05, 2.05),
                        rng.uniform(11, 27),
                        rng.uniform(-14, 18),
                        rng.uniform(-1, 8),
                        rng.uniform(-5, 5),
                        0.89,
                    )
    return g.finish(rng.uniform(22, 35), 0.511, offset)


def grow(seed, kind, offset=0.0):
    g = Branches(seed, kind)
    return dict(pine=pine, cedar=cedar, willow=crown, banyan=banyan, blossom=crown)[kind](g, offset)
