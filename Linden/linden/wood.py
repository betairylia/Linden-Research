"""Curved skeletal trees. Foliage and the house both exert a load on limbs.

The skeleton is continuous before voxelization. A radius is solved backwards
from the twigs. The longitudinal ridges use a rotation-minimizing frame, so a
bend doesn't flip their direction at a coordinate axis.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from math import pi, tau

import numpy as np
from scipy.ndimage import distance_transform_edt

from .runs import index
from .volume import Canvas, C, N, polar, spline, norm, unit


@dataclass
class Limb:
    points: np.ndarray
    end: float
    swell: float
    role: str
    children: list = field(default_factory=list)
    radii: np.ndarray | None = None

    def at(self, t):
        return self.points[int(np.clip(round(t * (len(self.points) - 1)), 0, len(self.points) - 1))]

    def tangent(self, t):
        return unit(self.at(t + 0.027) - self.at(t - 0.027))

    def child(self, t, knots, tip, swell, role):
        c = Limb(spline([self.at(t), *knots], 1.52), tip, swell, role)
        self.children.append((t, c))
        return c

    def all(self):
        yield self
        for _, child in self.children:
            yield from child.all()

    def solve(self):
        # Share the cross section among descendants. Smooth the transfer over
        # a collar rather than stepping the radius at the fork.
        t = np.linspace(0.0, 1.0, len(self.points))
        exponent = 2.32
        area = (self.end + self.swell * (1 - t) ** 1.1) ** exponent
        for joint, child in self.children:
            cost = child.solve()
            if child.role == "root":
                continue
            if child.role == "beam":
                cost *= 0.68
            length = min(0.21, max(0.065, (cost * 1.5 + 3) / (len(t) * 1.5)))
            u = np.clip((joint + length - t) / (2 * length), 0, 1)
            area += cost**exponent * u * u * (3 - 2 * u)
        self.radii = area ** (1 / exponent)
        if self.role == "leader":
            self.radii *= 1.0 + 0.22 * np.exp(-t * 13)
        return self.radii[0]

    def records(self, parent=-1, rows=None):
        if rows is None:
            rows = []
        i = len(rows)
        sel = np.unique(np.r_[np.arange(0, len(self.points), 4), len(self.points) - 1])
        rows.append(
            dict(
                parent=parent,
                kind=self.role,
                curve=np.round(np.c_[self.points[sel], self.radii[sel]], 2).tolist(),
            )
        )
        for _, c in self.children:
            c.records(i, rows)
        return rows


def moving_frame(points):
    v = unit(np.gradient(points, axis=0))
    # Projection of the previous normal on the next normal plane is stable at
    # the small step sizes used here.
    n = np.empty_like(v)
    prev = np.eye(3)[abs(v[0]).argmin()]
    for j, d in enumerate(v):
        u = prev - d * (prev @ d)
        n[j] = prev = u / max(1e-9, np.sqrt(u @ u))
    return n, np.cross(v, n)


def carve(w, limb, rng, straight=False):
    p = limb.points
    rad = limb.radii.copy()
    if straight:
        # Preserve the joints and end positions for a controlled comparison.
        key = np.unique([0, len(p) - 1] + [round(t * (len(p) - 1)) for t, _ in limb.children])
        p = np.column_stack([np.interp(np.arange(len(p)), key, p[key, i]) for i in range(3)])
    t = np.linspace(0, 1, len(p))
    if limb.role == "leader":
        rad *= 1.0 + 0.069 * np.sin(t * 17 + 1.5) + 0.047 * np.sin(t * 46 + 0.7)
    w.scatter(p, np.maximum(rad, 1.09), 163)
    if rad.min() < 2.4:
        last = np.flatnonzero(rad < 2.4)[0]
        tail = spline(p[max(0, last - 1) :], step=0.64, smooth=False)
        w.scatter(tail, 1.12, 163)
    if rad.max() < 3.1:
        return
    normal, side = moving_frame(p)
    distance = np.r_[0, norm(np.diff(p, axis=0)).cumsum()]
    ribs = 11 if rad.max() > 17 else 7 if rad.max() > 8 else 4
    twist = rng.uniform(0.012, 0.033) * rng.choice([-1.0, 1.0])
    for i in range(ribs):
        phase = rng.uniform(0, tau)
        angle = (i * tau / ribs + twist * distance + 0.18 * np.sin(phase + distance * 0.072))[:, None]
        d = normal * np.cos(angle) + side * np.sin(angle)
        width = rad * (0.215 + 0.056 * np.sin(phase + distance * 0.091)) * (1.0 if ribs > 7 else 1.26)
        section = rad * (0.847 + 0.045 * np.sin(phase + distance * 0.064))
        q = p + d * section[:, None]
        ok = width > 0.73
        ink = (164, 163, 165, 163, 162, 164, 165)[i % 7]
        w.scatter(q[ok], width[ok], ink)
        # Sporadic lichen follows the upper, slower-turning side of the crook.
        high = (width > 1.47) & (d[:, 2] > 0.52) & (np.cos(distance * 0.161 + phase) > 0.08)
        w.scatter((q + 0.71 * d * width[:, None])[high], width[high] * 0.55, 167 + i % 3)


def tassels(w, p, rng, length, count=4, color=180, *, attach=False, spine=False):
    """A wisteria raceme has short divergent flowers above the long tip."""
    for j in range(count):
        origin = p + rng.uniform([-5, -5, -1], [5, 5, 3])
        h = rng.uniform(0.52, 1.15) * length
        t = np.arange(0, h, 1.28) / h
        a = rng.uniform(0.07, 0.14) * h * t + j * 1.9
        pts = origin + np.c_[np.sin(a) * 1.64, np.cos(a) * 1.21, -h * t]
        if attach:
            w.line(p, pts[0], 1.11, 169)
        radius = (3.22 - 2.36 * t) * rng.uniform(0.78, 1.14)
        ink = color + np.floor((1.0 - t) * 3.25 + 1.25 + rng.random(len(t))).astype(int)
        if spine:
            w.tube(pts, 1.03, color + 2, smooth=False)
        w.scatter(pts, radius, ink)
        side = pts + np.c_[np.cos(13 * t), np.sin(21 * t), t] * radius[:, None] * 0.89
        if spine:
            w.scatter((pts + side) * 0.5, 1.06, ink)
            w.tube(side, 1.04, color + 2, smooth=False, step=0.48)
        w.scatter(side, radius * 0.69, ink + 1)


def spray(w, c, r, rng, tint):
    """A pad is made of overlapping sprays. Tips fan out in a preferred plane."""
    ag = rng.uniform(0, tau)
    leaf = rng.choice([0, 0, 0, 1])
    n = int(max(7, r * 0.55))
    a = ag + np.arange(n) * 2.39996
    d = np.sqrt(np.arange(n) / n)
    v = polar(ag)
    side = np.array([-v[1], v[0]])
    offsets = d[:, None] * (np.cos(a)[:, None] * v + np.sin(a)[:, None] * side * 0.72)
    pos = c + np.c_[offsets, (1 - d) * 0.39 + rng.normal(0, 0.089, n)] * r
    widths = r * rng.uniform(0.36, 0.53, n)
    base = int(tint + leaf)
    w.oval(c, (r * 0.86, r * 0.73, r * 0.43), base)
    order = np.argsort(pos[:, 2])
    for j in order:
        q = pos[j]
        size = widths[j]
        shade = int(np.clip(base + (q[2] - c[2]) / 7 + 1, 171, 176))
        w.oval(q, (size, size * 0.94, size * 0.74), shade)
        # Serration is modeled, so it remains visible in clay.
        count = 8
        a = rng.uniform(0, tau, count)
        d = rng.uniform(0.21, 0.91, count)
        pos2 = q + size * np.c_[np.cos(a) * d, np.sin(a) * d * 0.92, rng.uniform(0.16, 0.63, count)]
        k = rng.integers(-1, 2, count)
        radius = rng.uniform(0.22, 0.43, count) * size
        w.scatter(pos2, np.c_[radius, radius * 0.87, radius * 0.76], np.clip(shade + k + 1, 171, 178))
    if rng.random() < 0.68:
        j = order[rng.integers(0, max(1, len(order) // 2))]
        tassels(w, pos[j], rng, r * rng.uniform(1.05, 2.18), int(rng.integers(3, 7)))


def _aim(parent, t, target, rng, curl=1.0, clear=None):
    """Depart along the inherited tangent, bow out, turn upwards to light."""
    start = parent.at(t)
    length = norm(target - start)
    d = unit(target - start)
    v = np.array([-d[1], d[0], 0.0])
    turn = v * rng.uniform(-0.26, 0.26) * curl * length
    inherit = parent.tangent(t)
    a = start + (0.148 * d + 0.183 * inherit) * length + turn * 0.35
    b = start + (target - start) * 0.57 + turn - [0, 0, 0.11 * length * curl]
    c = 0.18 * start + 0.82 * target + 0.53 * turn - [0, 0, 0.165 * length * curl]
    if clear is not None:
        a, b, c = [clear(p) for p in (a, b, c)]
    return [a, b, c, target]


def _fan(parent, t, target, rng, pads, scale, clear=None):
    """Split a small cloud by the largest horizontal variance of its demand."""
    base = parent.child(t, _aim(parent, t, target, rng, clear=clear), 2.2 * scale, 3.3 * scale, "fan")
    pads.append((target, 21.5 * scale))
    count = int(rng.integers(3, 6))
    phase = rng.uniform(0, tau)
    goal = []
    for i in range(count):
        az = phase + i * tau / count + rng.uniform(-0.34, 0.34)
        radius = rng.uniform(23, 48) * scale
        point = np.clip(
            target + [*polar(az) * radius, rng.uniform(-18, 15) * scale], [32, 32, 96], [352, 352, 346]
        )
        if clear is not None:
            point = clear(point)
        goal.append(point)
    extent = np.ptp(goal, axis=0)
    split = int(np.argmax(extent[:2]))
    for group in np.array_split(np.asarray(goal)[np.argsort(np.array(goal)[:, split])], 2):
        q = np.mean(group, axis=0)
        joint = rng.uniform(0.31, 0.72)
        half = 0.33 * target + 0.67 * q - [0, 0, 16 * scale]
        branch = base.child(joint, _aim(base, joint, half, rng, 0.76), 1.45, 1.96 * scale, "fork")
        for i, tip in enumerate(group):
            f = 0.56 + 0.39 * i / max(1, len(group) - 1)
            branch.child(f, _aim(branch, f, tip, rng, 0.94), 1.03, 1.2 * scale, "twig")
            pads.append((tip, rng.uniform(16.5, 26.0) * scale))


def _skirt(root, rng):
    source = root.at(0)
    for i in range(10):
        t = rng.uniform(0.075, 0.135)
        d = polar(tau * i / 10 + rng.uniform(-0.24, 0.24))
        v = np.array([-d[1], d[0]])
        run = rng.uniform(42, 101)
        p = source[:2]
        tip = np.clip(p + d * run + v * rng.uniform(-13, 17), 20, N - 21)
        arc = [
            [*np.clip(p + d * 18 + v * 5, 20, N - 20), 32.0],
            [*np.clip(p + d * 0.64 * run - v * 9, 20, N - 20), 17.0],
            [*tip, 9.0],
        ]
        root.child(t, arc, 2.3, rng.uniform(10.0, 17.0), "root")


def _cradles(root, rng, p, footprint):
    """Use farthest point placement on the house's load plane to grow props."""
    mask = distance_transform_edt(footprint)
    x, y = np.nonzero(mask > 7)
    goals = np.stack([x, y], axis=1)
    occupied = [root.at(0.16)[:2]]
    contacts = []
    available = [(root, t) for t in (0.069, 0.093, 0.13, 0.166)]
    for j in range(8):
        if not len(goals):
            break
        coverage = norm(goals[:, None] - occupied).min(1)
        i = (coverage + 0.64 * np.minimum(mask[x, y], 29) + rng.random(len(x)) * 5).argmax()
        if coverage[i] < 75:
            break
        q = goals[i]
        occupied.append(q)
        contacts.append(q.tolist())
        z = p.z - 6
        pick = [
            norm(limb.at(t)[:2] - q) + rng.uniform(-10, 10) + max(limb.at(t)[2] - 50, 0)
            for limb, t in available
        ]
        parent, t = available[int(np.argmin(pick))]
        a = parent.at(t)[:2]
        d = unit(q - a)
        side = np.array([-d[1], d[0]]) * rng.choice([-1, 1]) * rng.uniform(0.34, 1.0)
        length = norm(q - a)
        half = a + 0.59 * (q - a) + side * length * 0.18
        start = parent.at(t)[2]
        knots = [
            [*np.clip(0.76 * a + 0.24 * q - side * 8, 18, N - 18), start + rng.uniform(-5, 10)],
            [*np.clip(half, 18, N - 18), max(32.0, 0.65 * start + rng.uniform(8.0, 24.0))],
            [*np.clip(0.14 * a + 0.86 * q + side * 13, 18, N - 18), z - rng.uniform(19, 33)],
            [*q, z + 4],
        ]
        limb = parent.child(t, knots, 5.6, 4.8 + 0.022 * length, "beam")
        available.extend((limb, f) for f in (0.23, 0.48, 0.68))
        if length > 110:
            for off in (-1, 1):
                dest = np.clip(0.28 * a + 0.72 * q + off * side * 39, 22, N - 22)
                if mask[index(dest)] > 5:
                    limb.child(0.53, [[*0.5 * (half + dest), z - 31], [*dest, z + 4]], 4.6, 3.9, "beam")
    return contacts


def make_tree(p, footprint, roof, straight=False, leaves=True):
    r = p.rng(473)
    # Find a deep notch on the rear rim, preserving light on the front.
    side = r.choice([-1.0, -1.0, 1.0])
    target = p.origin + [side * 93, 51]
    rim = footprint & (distance_transform_edt(footprint) < 4)
    q = np.array(np.nonzero(rim)).T
    origin = q[(norm(q - target) + np.maximum(0, 214 - q[:, 1]) * 0.5).argmin()].astype(float)
    origin = np.clip(origin, [81, 208], [303, 292])
    wind = r.uniform(-1.0, 1.0)
    # Avoid the roof where there is already a keep. The first crook is a real
    # intersection. It will be surveyed in voxels, including the bark relief.
    cache = {}

    def clear(xyz, pad=19):
        xyz = np.asarray(xyz, float).copy()
        h = int((xyz[2] - pad) // 15) * 15
        if h not in cache:
            inside = roof > max(p.z + 13, h)
            # Expand the exclusion region by the branch thickness.
            if inside.any():
                inside = distance_transform_edt(~inside) < pad
                cache[h] = distance_transform_edt(inside, return_distances=False, return_indices=True)
            else:
                cache[h] = None
        if cache[h] is not None:
            x, y = index(xyz[:2])
            near = cache[h][:, x, y]
            xyz[:2] = near
        return np.clip(xyz, [42, 42, 18], [340, 341, 344])

    ztop = r.uniform(302, 333)
    main = origin + [r.uniform(-21, 21), r.uniform(-7, 18)]
    sweep = r.uniform(52, 156)
    top = origin + [-side * sweep, r.uniform(-45, 25)]
    drift = r.uniform(-36, 24)
    lead = np.array(
        [
            [*main, 16.0],
            [*(origin + [-side * 21.0, -14]), 60.0],
            [*origin, 103.0],
            clear([*(origin + [side * r.uniform(8.0, 44.0), -14]), 152.0]),
            clear([*(origin + [side * drift, 13 + 23 * wind]), ztop * 0.64]),
            clear([*(origin + [side * r.uniform(-24, 24), 7]), ztop * 0.84]),
            clear([*(0.68 * origin + 0.32 * top + [side * 10.0, 28 * wind]), ztop * 0.93]),
            clear([*top, ztop]),
        ]
    )
    root = Limb(spline(lead, 1.47), 4.1, 12.2, "leader")
    pads = []
    _skirt(root, r)
    contacts = _cradles(root, r, p, footprint)
    _fan(root, 0.90, clear([*(top + [-side * 24, 8]), ztop + 8]), r, pads, 1.09, clear)
    # Fork at different heights. Distribute lateral growth into unclaimed sky.
    for j in range(int(r.integers(3, 6))):
        t = r.uniform(0.48, 0.87)
        q = root.at(t)
        proposed = []
        for _ in range(12):
            a = r.uniform(-pi, pi)
            trial = clear(q + [*polar(a) * r.uniform(54, 119), r.uniform(34, 96)])
            distance = min(norm(trial - prev) for prev, _ in pads)
            proposed.append((min(distance, 83) - 0.3 * abs(norm(trial - q) - 89) + r.uniform(-10, 10), trial))
        tip = max(proposed, key=lambda pair: pair[0])[1]
        _fan(root, t, tip, r, pads, r.uniform(0.79, 1.14), clear)
    # A second leader may travel almost along the ground before turning up,
    # or split from the high crook. Keep multiple intermediate ramifications.
    style = r.choice(["low", "high", "twin", "swept"])
    anchor_t = {"low": 0.164, "high": 0.421, "twin": 0.25, "swept": 0.35}[style]
    rise = {"low": 0.62, "high": 0.91, "twin": 0.84, "swept": 0.74}[style]
    dest = clear([C - side * r.uniform(75, 131), r.uniform(212, 301), ztop * rise])
    joint = root.at(anchor_t)
    back = r.uniform(289, 336)
    offset = r.uniform(-48, 32)
    mid = clear(
        [C - side * offset, back + 0.12 * offset, 0.45 * dest[2] + 0.55 * joint[2] + r.uniform(-47, 26)]
    )
    k1 = clear([*(joint[:2] * 0.68 + mid[:2] * 0.32), joint[2] + r.uniform(13, 46)])
    k2 = clear([*(0.21 * mid[:2] + 0.79 * dest[:2]), dest[2] - r.uniform(47, 79)])
    other = root.child(anchor_t, [k1, mid, k2, clear(dest + [side * 18, -23, -23]), dest], 3.8, 7.1, "return")
    for j in range(4):
        f = 0.29 + 0.215 * j
        q = other.at(f)
        drift = polar(r.uniform(0, tau)) * r.uniform(37, 78)
        tip = clear(q + [*drift, r.uniform(35, 83)])
        _fan(other, f, tip, r, pads, r.uniform(0.65, 1.07), clear)
    # Fine, unladen forks break up the silhouette between leaf pads.
    for limb in (root, other):
        for t in r.uniform(0.41, 0.82, 3):
            start = limb.at(t)
            d = polar(r.uniform(0, tau))
            end = clear(start + [*d * 47, r.uniform(21, 46)])
            if norm(end - start) < 22:
                continue
            spur = limb.child(t, _aim(limb, t, end, r, 1.4), 1.1, 3.32, "spur")
            pt = clear(spur.at(0.66) + [-d[1] * 20, d[0] * 20, 19])
            spur.child(0.62, [pt], 1.0, 1.3, "twig")
            pads.append((pt, r.uniform(8, 16)))
    if r.random() < 0.85:
        side_tip = clear([C + side * 144, r.uniform(110, 182), r.uniform(140, 201)])
        _fan(root, 0.33, side_tip, r, pads, 0.93, clear)
    root.solve()
    w = Canvas()
    for limb in root.all():
        carve(w, limb, r, straight=straight)
    if leaves:
        # A removable canopy must never consume the wood beneath it.
        bare = w.a.copy()
        for q, radius in sorted(pads, key=lambda item: item[0][2]):
            spray(w, q, radius, r, int(r.choice([171, 172, 172, 173])))
        np.copyto(w.a, bare, where=bare != 0)
    return w, root, contacts
