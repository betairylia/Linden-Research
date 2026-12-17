"""Fold an inhabited bell from one wavy outline, a cup and two whorls.

Both the porch and the eave are measured from the same profile. The
petals are three-dimensional curved sheets: each has its own pose,
central vein, margins, tinge and free edge.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import pi, tau

import numpy as np
from .design import H
from .volume import Canvas, N, polar, norm, unit
from .runs import Frame
from .joinery import window, gate, hanging_lamp
from .shell import columns


@dataclass
class Bell:
    name: int
    center: np.ndarray
    r: float
    z: int
    floors: int
    shape: str
    lobes: int
    angle: float
    rise: float
    turn: float
    asymmetry: float
    open: float
    door: float
    weight: float = 0.0
    mass_center: np.ndarray | None = None

    @property
    def eave(self):
        return self.z + H * self.floors - 2

    @property
    def peak(self):
        return self.eave + self.rise

    @property
    def grip(self):
        return np.r_[self.center, self.peak - 2]

    @property
    def skirt(self):
        return self.r * self.open

    @property
    def deck(self):
        return self.r + 18.5

    def distance(self, angle):
        return self.r * (
            1.0
            + 0.037 * np.cos(self.lobes * (angle - self.angle))
            + self.asymmetry * np.cos(2.0 * angle + self.angle)
            + 0.022 * np.cos(3 * angle + 0.3)
        )

    def at(self, a, r, h):
        return np.r_[self.center + polar(a) * r, h]

    def frame(self, a):
        q = self.at(a, self.distance(a), self.z)
        before = self.at(a - 0.07, self.distance(a - 0.07), self.z)
        after = self.at(a + 0.07, self.distance(a + 0.07), self.z)
        dx, dy = unit(after[:2] - before[:2])
        return Frame(q[:2], np.array([dy, -dx]))

    def record(self):
        return dict(
            bell=self.name,
            center=self.center.round(2).tolist(),
            radius=round(self.r, 2),
            deck=self.z,
            eave=self.eave,
            grip=round(self.peak, 2),
            floors=self.floors,
            direction=round(self.door, 4),
            family=self.shape,
            petals=self.lobes,
            weight=round(self.weight, 3),
            mass_center=self.mass_center.round(3).tolist(),
        )


def cup(w, core, b, rng):
    """Hollow the fluted wall once. The closed underside cradles a level floor."""
    pad = b.deck + 7
    lo = np.maximum(0, (b.center - pad).astype(int))
    hi = np.minimum(N, (b.center + pad + 1).astype(int))
    x, y = np.ogrid[lo[0] : hi[0], lo[1] : hi[1]]
    u, v = x - b.center[0], y - b.center[1]
    r = np.hypot(u, v)
    angle = np.arctan2(v, u)
    dist = b.distance(angle)
    z0 = b.z
    footprint = r <= dist
    # A small dome underneath the overlapping petal sheets closes the interior.
    cap = b.eave + np.maximum(0.0, 1 - (r / (dist * 1.12)) ** 1.41) * b.rise * 0.86
    a = w.a[lo[0] : hi[0], lo[1] : hi[1]]
    inside = core[lo[0] : hi[0], lo[1] : hi[1]]
    i, j = np.nonzero(footprint)
    top = np.rint(cap[i, j]).astype(int)
    columns(inside, i, j, z0 - 4, top, True)
    rr = np.maximum(0.01, r / dist)
    phase = (angle - b.angle) * b.lobes
    thickness = dist - r
    seam = np.abs(np.sin(0.5 * phase)) * dist * 2.0 / b.lobes
    panels = 26 + (np.cos(phase * 2) > 0.03).astype(int)
    # The vertical load path through each post is explicitly present.
    for z in range(z0 - 2, round(b.peak) + 1):
        h = z - z0
        available = footprint & (z <= cap)
        wall = available & ((thickness <= 2.6) | (z >= cap - 3))
        a[:, :, z][wall] = panels[wall]
        a[:, :, z][wall & (z >= cap - 3)] = 3
        if z < b.eave:
            if h % H <= 0 or h % H >= H - 3:
                a[:, :, z][available] = np.where(thickness[available] < 3, 44, 55)
            rim = (thickness >= -2.0) & (thickness <= 2.2) & (seam < 1.7)
            a[:, :, z][rim] = 45
            a[:, :, z][rim & (thickness < -1)] = 48
            if h % H in [1, 2, 4, 25, 26, 28, 29]:
                a[:, :, z][rim] = 105 if h % H in [2, 26] else 44
            if h % H in [1, 2, 28, 29, 30]:
                a[:, :, z][(thickness <= 1) & (thickness >= -1.75)] = 44 if h % H != 2 else 105
    # Give the deck its own solid belly; the faded panels converge at the pendant.
    outer = b.deck + 0.72 * np.sin(phase + 0.1) + np.cos(3 * angle + b.angle) * 0.86
    for drop in range(5):
        ring = outer - r
        a[:, :, z0 - drop][ring >= 0] = 44
        if drop == 0:
            floor = np.where((r > dist + 2.0), 53 + (np.floor(angle * 14).astype(int) % 4), 54)
            a[:, :, z0][ring >= 0] = floor[ring >= 0]
        a[:, :, z0 - drop][(ring < 1.7) & (ring >= 0)] = [46, 105, 43, 46, 44][drop]
    depth = 0.54 * b.r + 8
    h = depth * (1 - np.clip(rr * 0.92, 0, 1) ** 1.84) ** 0.81
    for k in range(5, 6 + round(depth)):
        sl = a[:, :, z0 - k]
        body = (h >= k - 5) & (rr < 1.1)
        rib = (seam < 1.37) & body
        col = 82 + np.clip(np.round(3.72 - k / depth * 3 + np.cos(phase)), 0, 5)
        sl[body] = col[body]
        sl[rib] = 45
        if k in (6, 7, 10):
            sl[body] = 105 if k == 7 else 43
    # Tiny hanging lamp at the rounded bottom.
    pos = np.r_[b.center, z0 - depth - 4]
    w.oval(pos, [6, 6, 3], 44)
    if pos[2] > 21:
        w.oval(pos - [0, 0, 2], [4, 4, 1.72], 105)
        hanging_lamp(w, pos, 4)


def lights(w, b, rng):
    step = tau / b.lobes
    gates = []
    openings = []
    gate_idx = int(round((b.door - b.angle) / step - 0.5)) % b.lobes
    b.door = b.angle + (gate_idx + 0.5) * step
    for j in range(b.lobes):
        a = b.angle + (j + 0.5) * step
        f = b.frame(a)
        for k in range(b.floors):
            level = b.z + k * H
            if k == 0 and j == gate_idx:
                gate(w, f, level, lamp=29)
                gates.append([*f.center.tolist(), *f.out.tolist()])
                continue
            # Closer bays receive a single lancet, the broadest a doublet.
            width = min(9.7, b.distance(a) * step * 0.291)
            style = "pair" if width > 7.3 else "gothic"
            if k > 0 and rng.random() < 0.21:
                style = "rose"
            height = 2 * width if style == "rose" else rng.uniform(16.2, 20.1)
            bottom = level + 15 - height * 0.5
            window(w, f, bottom, width, height, style, tint=int(rng.choice([130, 130, 131, 132])))
            openings.append([*f.center.tolist(), level, *f.out.tolist(), style])
            if k == 0 and (j % 3 == 0):
                w.tube([f.at(0, 1, level + 28), f.at(0, 6, level + 30), f.at(0, 8, level + 28)], 1.13, 44)
                hanging_lamp(w, f.at(0, 8, level + 28), 2)
    # Compression ring and branching bracket above each post.
    for h, rad, col in [(-3, 1.44, 44), (-1, 1.9, 105), (1, 2.09, 44)]:
        w.tube([b.at(t, b.distance(t) + 0.6, b.eave + h) for t in np.linspace(0, tau, 160)], rad, col, False)
    for j in range(b.lobes):
        a = b.angle + j * step
        outer = b.distance(a) + 1.0
        for sign in (-1, 1):
            w.tube(
                [
                    b.at(a + sign * f * step, b.distance(a + sign * f * step) + 1, b.eave - h)
                    for f, h in [(0, 13), (0.04, 9), (0.17, 5), (0.33, 2)]
                ],
                1.17,
                45,
            )
        w.oval(b.at(a, outer, b.eave - 6), 1.93, 105)
    return gates[0], openings


def whorl(w, b, rng, layer):
    """Independent blades on nonlinear 3D profiles with veining and curled tips."""
    n = b.lobes
    sweep = tau / n
    inner = layer == 0
    # r/R, height above the cornice in relative units. The tip can turn back.
    profile = {
        "flared": ([0.04, 0.32, 0.54, 0.69, 0.81, 0.96, 1.04], [1.0, 0.91, 0.66, 0.30, 0.15, 0.12, 0.18]),
        "bell": ([0.04, 0.38, 0.58, 0.71, 0.82, 0.96, 1.02], [1.0, 0.94, 0.78, 0.56, 0.31, 0.13, 0.04]),
        "lily": ([0.04, 0.29, 0.48, 0.64, 0.78, 0.94, 1.05], [1.0, 0.89, 0.56, 0.36, 0.18, 0.14, 0.35]),
        "cup": ([0.04, 0.38, 0.63, 0.85, 0.97, 1.06, 0.99], [1.0, 0.96, 0.85, 0.62, 0.42, 0.23, 0.13]),
    }[b.shape]
    tt = [0.0, 0.19, 0.37, 0.57, 0.74, 0.91, 1.0]
    t = np.linspace(0, 1, round(b.rise * 2.55 + 24))[:, None]
    x = np.linspace(-1, 1, round(b.r * 2.56 + 21))[None, :]
    center = b.angle + layer * 0.51 * sweep
    for i in range(n):
        a = center + sweep * (i + rng.uniform(-0.045, 0.045))
        outset = 0.98 if inner else rng.uniform(0.96, 1.09)
        opening = np.interp(t, tt, profile[0]) * outset
        vertical = np.interp(t, tt, profile[1])
        twist = b.turn * (t - 0.27) * sweep
        if inner:
            # Cover every seam beneath the visible outer whorl.
            width = 1.34 - 0.44 * t**5
            vertical = 0.94 * vertical - 0.047 + 0.037 * t**3
            extra = t**6 * 0.1
        else:
            width = (1.38 - 0.22 * t) * np.clip((1.012 - t) / 0.27, 0.0, 1.0) ** 0.51
            extra = t**4 * rng.uniform(0.13, 0.34)
        angle = a + twist + 0.5 * sweep * width * x
        # Rounded margins retreat toward the base. At either side the
        # sheet curls differently, revealing the next petal.
        turn = rng.uniform(-0.046, 0.05) * t * x
        shoulder = (0.07 + 0.155 * t**3) * x**2
        r = b.skirt * opening * (1.0 - shoulder + 0.02 * np.cos(a * 3.1 + t * 5.0))
        lip = (-0.046 * np.cos(x * pi) + 0.038 * np.sin(2.6 * x + 1.2)) * np.sin(t * pi)
        lift = extra * x**2 + 0.029 * x**4 + turn + lip
        drop = 0.03 if inner else rng.uniform(-0.153, 0.09)
        z = b.eave + b.rise * (vertical + lift + drop * t**4)
        xx = b.center[0] + r * np.cos(angle)
        yy = b.center[1] + r * np.sin(angle)
        span = np.hypot(xx - b.center[0], yy - b.center[1])
        # Keep daylight at the windows, even below a particularly low petal.
        aperture = 0.5 - 0.5 * np.cos((angle - b.angle) * n)
        z = np.maximum(z, b.eave - 4 + aperture * 6.0 + 2.0 * np.maximum(0, 1.32 - span / b.r))
        q = np.stack([xx, yy, z], axis=2).reshape(-1, 3)
        channel = x + 0.012 * np.cos(t * 11.0 + a)
        veins = np.abs(np.sin((channel * 2.8 + t * 0.68) * pi)) < 0.092
        var = 0.57 * np.cos(7.0 * x + 2.15 * t) + 0.35 * np.sin(14 * x + 4.2 * t + a)
        wash = 4.05 + 1.35 * np.cos(t * pi * 1.82) + 0.77 * np.cos(x * 3.41) + var
        shade = np.clip(np.rint(wash + 1.43 * t**6 + 1.23 * veins), 1.0, 8.0).astype(int)
        edge = np.logical_or(abs(x) > 0.95, t > 0.965)
        shade = np.where(abs(channel) < 0.044, shade + 1, shade)
        shade = np.where(edge, 7 + np.rint(t), shade)
        if inner:
            shade = 70 + np.maximum(1, shade - 1)
        shade = shade.astype(int).ravel()
        w.scatter(q - [0, 0, 1.44], np.full(len(q), 1.33), np.maximum(71 if inner else 1, shade - 2))
        w.scatter(q, np.full(len(q), 1.12), shade)
        if not inner:
            q = q.reshape(*angle.shape, 3)
            tip = q[-1, q.shape[1] // 2]
            across = np.r_[q[:, 0, :], q[-1, 1:, :], q[-2::-1, -1, :]]
            w.tube(across, 1.09, 78, False)
            if i % 2 == 0:
                w.oval(tip, 1.91, 105)
                w.oval(tip - [0, 0, 1.77], 1.36, 131)


def sepal(w, b, rng):
    """The actual junction of the hanging stem and the soft roof."""
    c = b.grip
    r = b.r
    w.oval(c, (r * 0.33, r * 0.33, 7.4), 162)
    w.oval(c + [0, 0, 3], (r * 0.294, r * 0.294, 5.55), 164)
    for j in range(b.lobes):
        a = b.angle + tau * (j + 0.31) / b.lobes
        t = np.linspace(0, 1, 28)
        end = rng.uniform(0.56, 0.85)
        d = r * (0.116 + end * t)
        lines = []
        for q in (-0.12, 0.015, 0.11):
            spread = q * np.sin(t * pi)
            point = b.center + d[:, None] * polar(a + spread - 0.19 * t)
            stalk = np.c_[point, c[2] + 6 - 2.4 * np.sin(t * pi) - (0.20 * r + 7) * t**1.92]
            w.tube(stalk, [r * 0.115, r * 0.091, 1.03], 166 if q == 0.015 else 164, False)
            lines.append(stalk)
        w.tube(lines[1] + [0, 0, 2], 1.0, 167, False)


def rail(w, b, breaks):
    """Break the handrail wherever a path touches the *actual* outside rim."""
    n = round(tau * b.deck / 7.85)
    t = np.linspace(0, tau, n * 5, endpoint=False)
    line = np.array([b.at(a, b.deck - 1.64, b.z) for a in t])
    free = np.ones(len(t), bool)
    for q in breaks:
        free &= norm(line[:, :2] - q) > 12.0
    from .runs import spans

    for v in spans(free):
        if len(v) < 3:
            continue
        edge = line[v]
        if len(v) == len(line):
            edge = np.r_[edge, edge[:1]]
        for h, r, ink in [(2, 1.1, 44), (9, 1.12, 45), (10, 0.91, 105)]:
            w.tube(edge + [0.0, 0.0, h], r, ink, False)
        for j in np.rint(np.linspace(0, len(edge) - 1, max(2, 1 + round(len(edge) / 5)))).astype(int):
            q = edge[j]
            w.line(q - [0, 0, 2], q + [0, 0, 10], 1.07, 44)
            w.oval(q + [0, 0, 9], 1.38, 105)
            if j % 20 == 0:
                w.oval(q + [0, 0, 11], 1.72, 131)
                w.line(q - [0, 0, 4], q - [0, 0, 10], 0.98, 43)
                hanging_lamp(w, q - [0, 0, 9], 3)


def build(bell, seed, finish=True):
    """Return the physical blossom before the plant or footbridges exist."""
    rng = np.random.default_rng([seed, 1305, bell.name])
    w = Canvas()
    envelope = np.zeros((N, N, N), bool)
    cup(w, envelope, bell, rng)
    gate_xy, windows = lights(w, bell, rng) if finish else (None, [])
    whorl(w, bell, rng, 0)
    whorl(w, bell, rng, 1)
    sepal(w, bell, rng)
    i, j, k = np.nonzero(w.a)
    # Relative botanical materials. The petal skin is much lighter than tile.
    density = np.full(256, 0.081)
    density[1:21] = 0.021
    density[71:91] = 0.029
    density[101:120] = 0.18
    density[21:41] = 0.11
    weights = density[w.a[i, j, k]] * 0.001
    bell.weight = float(weights.sum())
    bell.mass_center = np.average(np.c_[i, j, k], axis=0, weights=weights)
    return w, envelope, gate_xy, windows
