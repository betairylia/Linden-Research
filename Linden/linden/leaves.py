"""Fold leaves and send lantern-bearing tendrils into the remaining light."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau
import numpy as np
from scipy.spatial import cKDTree
from .volume import Canvas, N, norm, unit, polar
from .wood import moving_frame
from .stem import flutes
from .joinery import hanging_lamp


@dataclass
class Blade:
    start: np.ndarray
    angle: float
    length: float
    rise: float
    arch: float
    width: float
    sweep: float
    roll: float
    phase: float
    curl: float

    def outline(self, t, x):
        """A rolling V cross section and two unequal, undulating margins."""
        u = np.r_[polar(self.angle), 0.0]
        v = np.r_[-u[1], u[0], 0.0]
        up = np.array([0.0, 0.0, 1.0])
        fold = np.sin(t * pi)
        advance = t * (1.0 - self.curl * t**3)
        line = (
            self.start
            + self.length * (advance * u + self.sweep * fold * v)
            + (self.rise * t + self.arch * fold - 0.35 * self.arch * t**4) * up
        )
        tangent = unit(
            self.length * ((1.0 - 4.0 * self.curl * t**3) * u + pi * self.sweep * np.cos(pi * t) * v)
            + (self.rise + pi * self.arch * np.cos(pi * t) - 1.4 * self.arch * t**3) * up
        )
        secondary = unit(v - tangent * ((v * tangent).sum(axis=-1, keepdims=True)))
        outer = unit(np.cross(tangent, secondary))
        angle = self.roll * (t * 1.3 - 0.16) + 0.21 * np.sin(t * 3.7 + self.phase)
        along = secondary * np.cos(angle) + outer * np.sin(angle)
        normal = outer * np.cos(angle) - secondary * np.sin(angle)
        # A narrow petiole gives way to two broad lobes, narrowing to a single tip.
        half = self.width * (0.015 + 0.985 * np.maximum(0.0, np.sin(t**0.91 * pi)) ** (0.7 + 0.48 * t))
        half *= np.clip((t + 0.025) / 0.18, 0.15, 1.0)
        wave = 1.0 + 0.053 * np.sin(t * 26.0 + x * 2.1 + self.phase) + 0.047 * x
        camber = 0.15 * np.abs(x) + 0.29 * x * x + 0.073 * x**4 * np.cos(t * 17.0 + self.phase)
        return line + wave * x * half * along + half * camber * normal


def unfold(w, b, rng):
    n = round(1.48 * (b.length + abs(b.rise) + 0.47 * b.arch))
    m = 2 * round(1.46 * b.width) + 1
    t = np.linspace(0.0, 1.0, n)[:, None, None]
    x = np.linspace(-1.0, 1.0, m)[None, :, None]
    q = b.outline(t, x)
    stem = q[:, m // 2]
    # Tapering central rib, secondary veins, lighter on the folded edges.
    t, x = t[:, :, 0], x[:, :, 0]
    vein = (t - 0.172 * abs(x) ** 1.38 + 0.023 * x) * rng.uniform(6.0, 8.0)
    stripes = np.sin(vein * pi) ** 2
    wash = 173.4 + 1.32 * t - 1.57 * np.abs(x) + 0.75 * np.cos(8.0 * x + t * 3.8) + 0.61 * np.cos(vein * tau)
    wash += np.where(stripes < 0.118, 1.15, 0.0)
    wash += np.where(abs(x) > 0.937, 2.22, 0.0)
    ink = np.clip(np.rint(wash), 171, 178)
    p = q.reshape(-1, 3)
    rad = np.minimum(1.64, b.width * 0.074 + 0.426)
    w.scatter(p - [0, 0, 1.14], np.full(len(p), rad), np.maximum(170, ink.ravel() - 1))
    w.scatter(p, np.full(len(p), rad * 0.91), ink.ravel())
    w.tube(stem, [2.84, 2.12, 1.07, 0.87], 176, False)
    w.tube(stem + [0, 0, 1.35], [1.36, 1.23, 0.62], 177, False)
    for edge in (q[:, 0], q[:, -1]):
        w.tube(edge, 1.03, 175, False)
    if b.width > 12:
        # A few droplets with bright shoulders.
        for _ in range(int(rng.integers(0, 4))):
            pt = q[int(n * rng.uniform(0.31, 0.83)), int(m * rng.uniform(0.22, 0.84))]
            s = rng.uniform(0.95, 1.84)
            w.oval(pt + [0, 0, 1.36], s, 196)
            w.oval(pt + [0, 0, s + 1.04], 0.93, 199)


class Light:
    """Use the real architecture, walking space and view of each gate for siting."""

    def __init__(self, b, heads, edges, dock):
        self.heads = heads
        self.dock = dock
        self.paths = cKDTree(np.vstack([e.path for e in edges]) + [0, 0, 8.0])
        self.used = []
        i, j, k = np.nonzero((b.canvas.a != 0) & (b.canvas.a < 160))
        bins = N // 4
        code = np.unique((i // 4 * bins + j // 4) * bins + k // 4)
        self.solid = cKDTree(np.array(np.unravel_index(code, (bins,) * 3)).T * 4.0 + 1.5)

    def cost(self, p, radius):
        p = p.reshape(-1, 3)
        margin = min(p[:, :2].min(), N - 1 - p.max(), p[:, 2].min() - 9)
        if margin < radius + 3.0:
            return 1.0e5
        d = self.paths.query(p, distance_upper_bound=radius + 22.0)[0].min()
        if d < radius + 17.0:
            return 1.0e5
        d = self.solid.query(p, distance_upper_bound=radius + 12.0)[0].min()
        if d < radius + 6.0:
            return 1.0e5
        if norm(p[:, :2] - self.dock.center).min() < self.dock.deck + radius + 6.0 and p[:, 2].min() < 39.0:
            return 1.0e5
        for h in self.heads:
            gap = np.maximum.reduce([norm(p[:, :2] - h.center) - h.deck, p[:, 2] - h.z - 21, h.z - p[:, 2]])
            if gap.min() < radius + 4.0:
                return 1.0e5
        # Save light at the broad windows, and leave more than one sky hole.
        occluded = 0.0
        for h in self.heads:
            rel = p[:, :2] - h.center
            front = -(rel @ polar(0.29 + pi * 0.5))
            side = rel @ polar(0.29)
            height = p[:, 2] - 0.31 * front - h.z
            behind = np.maximum.reduce([abs(side) - h.r - 8.0, -height - 4.0, height - h.peak + h.z, -front])
            occluded += np.mean(behind < radius) * 100.0
        if self.used:
            others = self.used[-34:]
            distance = np.min(norm(np.array(others) - p[-1]))
            occluded += max(0, 51.0 - distance) * 0.94
        return occluded


def propose(guard, rng, p, kind):
    """Select a leaf with a legible spread. Skip the node if every leaf collides."""
    best = None
    i = np.linspace(0.0, 1.0, 18)[:, None, None]
    j = np.linspace(-1.0, 1.0, 6)[None, :, None]
    for trial in range(25):
        angle = rng.uniform(0, tau)
        if kind == "reed":
            size = rng.uniform(45, 102)
            z = size * rng.uniform(0.74, 1.64)
            arch = size * rng.uniform(0.17, 0.42)
            width = size * rng.uniform(0.13, 0.31)
        elif kind == "fan":
            size = rng.uniform(66, 141)
            z = size * rng.uniform(-0.45, 0.64)
            arch = size * rng.uniform(0.26, 0.66)
            width = size * rng.uniform(0.16, 0.37)
        else:
            size = rng.uniform(28, 61)
            z = size * rng.uniform(-0.49, 0.84)
            arch = size * rng.uniform(0.18, 0.57)
            width = size * rng.uniform(0.15, 0.31)
        b = Blade(
            p,
            angle,
            size,
            z,
            arch,
            width,
            rng.uniform(-0.29, 0.3),
            rng.uniform(-1.11, 1.24),
            rng.uniform(0, tau),
            rng.uniform(-0.06, 0.27),
        )
        surface = b.outline(i, j)
        cost = guard.cost(surface, 2.0)
        if cost > 100.0:
            continue
        chord = surface[-1, 3] - p
        spread = np.hypot(chord[:2] @ polar(0.29), chord[2] + 0.3 * chord[:2] @ polar(0.29 + pi * 0.5))
        cost -= 0.121 * spread + 0.12 * width
        cost += max(0.0, size * 0.72 - spread) * 0.29
        if best is None or cost < best[0]:
            best = (cost, b, surface[-1, 3])
    if best and best[0] < 9.0:
        guard.used.append(best[2])
        return best[1]


def lantern(w, q, rng):
    """A young, unopened bell, hollow with a warm pendant below the petals."""
    r = rng.uniform(7.45, 12.9)
    h = r * rng.uniform(1.71, 2.63)
    n = int(rng.integers(6, 9))
    w.oval(q - [0, 0, h * 0.36], (r * 0.72, r * 0.72, h * 0.47), 3)
    shade = rng.uniform(0, tau)
    t = np.linspace(0.0, 1.0, 29)
    w.oval(q - [0, 0, h * 0.73], (r * 0.55, r * 0.55, r * 0.64), 130)
    for j in range(n):
        a = tau * j / n + shade
        for k in (-1, 0, 1):
            turn = a + 0.31 * t + k * 0.27 * np.sin(t * pi)
            coords = np.c_[
                polar(turn) * (r * (0.12 + 0.81 * np.sin(t * pi * 0.91) ** 0.71))[:, None],
                -(h * (1.0 - 0.13 * abs(k)) * t * (1.0 if j % 2 else 0.86)),
            ]
            col = np.clip(np.rint(3.0 + t * 5.3) - int(k != 0), 1, 8)
            w.scatter(q + coords, r * (0.089 + 0.117 * np.sin(t * pi)), col)
            if j % 2 and not k:
                w.oval(q + coords[-1] + [0, 0, 0.56], 1.64, 105)
        ends = q + np.r_[polar(a) * r * 0.89, -0.35 * h]
        w.line(q + [0, 0, 2], ends, [2.76, 2.45, 0.91], 165)
    hanging_lamp(w, q - [0, 0, h * 0.84], 4)


def bud(w, guard, rng, p):
    """A short elastic arch curling towards gravity with a terminal lamp."""
    best = None
    for j in range(56):
        a = rng.uniform(-pi, pi)
        length = rng.uniform(52, 126)
        height = rng.uniform(-31.0, 59.0)
        side = np.r_[polar(a), 0.0]
        lateral = np.r_[polar(a + pi * 0.5), 0.0]
        end = p + side * length + [0, 0, height]
        high = rng.uniform(32, 69)
        t = np.linspace(0, 1, 37)[:, None]
        v = 1.0 - t
        c1 = p + side * length * 0.14 + [0, 0, max(0, height) + 1.49 * high] + lateral * rng.uniform(-44, 44)
        c2 = end + side * 7 + [0, 0, 1.54 * high]
        line = p * v**3 + c1 * 3 * v**2 * t + c2 * 3 * v * t**2 + end * t**3
        cost = guard.cost(line, 4.1)
        if cost > 60:
            continue
        cost += guard.cost(np.array([end, end - [0, 0, 15], end - [0, 0, 35]]), 13.0)
        if cost > 60:
            continue
        projected = abs((end - p)[:2] @ polar(0.29))
        cost += max(0.0, 49.0 - projected)
        cost -= 0.11 * projected
        if best is None or cost < best[0]:
            best = (cost, line)
    if best and best[0] < 6.0:
        line = best[1]
        guard.used.append(line[-1])
        flutes(w, line, np.linspace(5.14, 2.11, len(line)), rng, False)
        lantern(w, line[-1], rng)
        return True
    return False


def necklaces(w, plant, rng):
    """Two soft bands on the downward arc, with luminous knots in between."""
    t = plant.tree
    for j, ix in enumerate(plant.paths):
        if j and rng.random() < 0.21:
            continue
        a = t.xyz[ix]
        n, v = moving_frame(a)
        arc = np.r_[0, norm(np.diff(a, axis=0)).cumsum()]
        crest = arc[a[:, 2].argmax()]
        fraction = rng.uniform(0.07, 0.39)
        index = int(np.argmin(abs(arc - (crest + fraction * (arc[-1] - crest)))))
        i = max(3, min(len(a) - 4, index))
        for k in (i - 1, i + 1):
            theta = np.linspace(0, tau, 66)
            around = np.cos(theta)[:, None] * n[k] + np.sin(theta)[:, None] * v[k]
            radius = t.radius[ix[k]]
            ring = a[k] + around * radius
            w.tube(ring, 1.23, 105, False)
            for q in ring[::8]:
                w.oval(q, 1.92, 106)
                w.oval(q + [0, 0, 1.14], 1.32, 131)


def canopy(b, plant, heads, edges, dock):
    """Generate behind the permanent scaffolding. Air routes are always reserved."""
    rng = b.plan.rng(3128)
    w = Canvas()
    guard = Light(b, heads, edges, dock)
    t = plant.tree
    shoots = []
    lamps = 0
    for path in plant.paths:
        start = np.rint(rng.uniform(0.24, 0.53) * len(path)).astype(int)
        pt = t.xyz[path[start]]
        if bud(w, guard, rng, pt):
            lamps += 1
    for j, path in enumerate(plant.paths):
        pts = t.xyz[path]
        high = pts[:, 2].argmax()
        for k in range(4 if j == 0 else 2):
            i = rng.integers(max(1, high // 9), max(2, high * 4 // 5))
            shots = propose(guard, rng, pts[i], "fan" if k < 2 else "short")
            if shots:
                unfold(w, shots, rng)
                shoots.append(shots)
    for i in range(9):
        p = t.xyz[0] + np.r_[polar(tau * i / 9.0) * 12.0, rng.uniform(5, 23)]
        shots = propose(guard, rng, p, "reed" if i < 6 else "short")
        if shots:
            unfold(w, shots, rng)
            shoots.append(shots)
    # Keep the gold collars on the outside of the axis.
    necklaces(w, plant, rng)
    np.copyto(b.canvas.a, w.a, where=(b.canvas.a == 0) & ~b.core)
    b.details["lamps"] = lamps
    b.details["foliage"] = len(shoots)
