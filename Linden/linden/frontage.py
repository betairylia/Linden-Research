"""Large-scale façade phrases on a curved border, anchored to the final walls.

The shape of a profile is described by reach from the wall and height above
the sill. The longitudinal coordinate is *arc length* on the measured surface.
A sheltered passage is costed as a whole before individual windows compete.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
import numpy as np
from scipy import ndimage as nd

from .runs import spans
from .volume import N, norm
from .joinery import hanging_lamp


@dataclass
class Style:
    stock: str
    pitch: float
    blank: float
    gap: float
    metal: int
    accent: int


def style(p):
    r = p.rng(728)
    stock = r.choice(["plaster", "hall", "open", "market"])
    accent = int(r.choice([212, 75, 4, 181, 83]))
    metal = 105 if stock in ("market", "open") else 47
    pitch = r.uniform(23, 32) if stock != "plaster" else r.uniform(30, 39)
    skip = {"plaster": 3.6, "hall": 1.4, "market": 0.57, "open": 0.94}[stock]
    return Style(str(stock), pitch, skip, r.uniform(0.14, 0.46), metal, accent)


@dataclass
class Stretch:
    line: object
    start: int
    length: int
    z: int
    reach: float

    def pt(self, u, d, h):
        i = np.rint(u).astype(int) + self.start
        k = i % len(self.line)
        xy = self.line.xy[k] + self.line.normal[k] * np.asarray(d)[..., None]
        return np.concatenate([xy, np.broadcast_to(self.z + h, (*xy.shape[:-1], 1))], axis=-1)

    def ribbon(self, w, d, h, radius, ink, begin=0, end=None):
        u = np.arange(begin, (self.length if end is None else end) + 0.01, 0.65)
        pos = self.pt(u, d, h)
        w.tube(pos, radius, ink, False)


def portico(w, bay, look, rng, kind):
    """A whole open walk or a glazed loggia, bent with the wall."""
    n = max(2, round(bay.length / rng.uniform(22, 29)))
    cuts = np.linspace(0, bay.length, n + 1)
    glass = kind == "glass"
    R = bay.reach
    for d in np.arange(-2, R + 2, 1.2):
        for h, col in [(-3, 44), (-1, 55 if d < R else 44)]:
            bay.ribbon(w, d, h, 1.28, col)
    for d, h, col, r in [
        (R + 1, -2, look.metal, 1.1),
        (R + 1, -4, 44, 1.14),
        (R, 20, 43, 1.58),
        (R, 22, 46, 1.41),
    ]:
        bay.ribbon(w, d, h, r, col)
    for i, u in enumerate(cuts):
        col = 44
        w.line(bay.pt(u, -1, 21), bay.pt(u, R + 1, 21), 1.59, 45)
        w.line(bay.pt(u, R, -3), bay.pt(u, R, 22), 1.48, col)
        w.tube(
            [bay.pt(u, R, 11), bay.pt(u, R - 1, 16), bay.pt(u, R - 6, 19), bay.pt(u, R - 11, 21)], 1.12, col
        )
        for h in (1, 16, 20):
            w.oval(bay.pt(u, R, h), (2.03, 2.03, 1.12), look.metal)
        if i % 2 == 0 and not glass:
            hanging_lamp(w, bay.pt(u, R + 1.78, 22), 3)
        if i < n:
            # Symmetric scrolled braces lie in the changing facade plane.
            L = cuts[i + 1] - u
            for sign in (-1, 1):
                edge = u + L * (sign + 1) / 2
                curve = [
                    bay.pt(edge - sign * L * a, R, h)
                    for a, h in [(0.0, 10), (0.07, 15), (0.19, 18), (0.35, 20), (0.5, 21)]
                ]
                w.tube(curve, 1.12, 45)
        # A load path down the outside face instead of a floating floor.
        if kind != "porch":
            w.tube([bay.pt(u, -4, -15), bay.pt(u, 0, -9), bay.pt(u, R * 0.5, -6), bay.pt(u, R, -3)], 1.86, 43)
            w.oval(bay.pt(u, 0, -9), (2.86, 2.86, 2), 46)
        else:
            w.line(bay.pt(u, R, -4), bay.pt(u, R, 3), 2.68, 35)
    if glass:
        # Outer curtain wall and two shorter returns.
        for h in range(3, 19):
            xs = np.arange(0, bay.length, 0.8)
            state = xs * n / bay.length
            inner = np.minimum(state % 1, 1 - state % 1)
            ok = (inner > 0.065) & (h < 13 + np.sqrt(np.clip(1 - (1 - 2 * inner) ** 2, 0, 1)) * 6)
            point = bay.pt(xs[ok], R - 1, h)
            if len(point):
                lattice = np.abs(((state[ok] * 3.5 + h * 0.169) % 1) - 0.5) < 0.101
                tint = np.where(h > 14, 129, 130)
                w.scatter(point, np.full(len(point), 0.96), np.where(lattice, 44, tint))
        for u in (0, bay.length):
            for h in range(2, 18):
                w.line(bay.pt(u, 0, h), bay.pt(u, R, h), 1.0, 129 if h != 10 else 46)
            w.line(bay.pt(u, R * 0.54, 1), bay.pt(u, R * 0.54, 20), 1.22, 44)
    if kind != "porch":
        for d, h in [(R + 0.37, 1), (R + 0.37, 7), (R + 0.4, 8.5)]:
            bay.ribbon(w, d, h, 1.12, 105 if h > 8 else 44)
        for u in np.linspace(0, bay.length, 1 + n * 5):
            w.line(bay.pt(u, R, 0), bay.pt(u, R, 8), 1.04, 44)
    # The canopy uses an extruded section. The hem has a different local
    # height at every column which creates the scallop over each bay.
    for d in np.arange(-1.5, R + 4, 0.81):
        t = (d + 1.5) / (R + 5.5)
        u = np.arange(-1, bay.length + 1, 0.68)
        h = 23 + 8.3 * (1 - t) ** 1.46 + 0.5 * t + 1.64 * np.cos(2 * pi * u * n / bay.length) * t
        top = bay.pt(u, d, h[:, None])
        var = np.where(((u + 0.18) % 5) < 1, 0, 1)
        ink = look.accent + var if look.stock == "market" else 4 + var
        if t > 0.94:
            ink = np.full(len(u), 105)
        if t > 0.84 and t < 0.94:
            ink = np.full(len(u), 13)
        w.scatter(top - [0, 0, 1.23], np.full(len(u), 1.22), 43)
        w.scatter(top, np.full(len(u), 1.04), ink)
    for j in cuts:
        w.oval(bay.pt(j, R + 3, 25), (1.72, 1.72, 2.45), look.metal)


def awning(w, bay, look):
    """Striped fabric taut between beams, gravity sag across the span."""
    R = bay.reach
    n = max(3, round(bay.length / 6))
    for u in (1, bay.length - 1):
        w.tube([bay.pt(u, -1, 10), bay.pt(u, 2, 13), bay.pt(u, R, 19)], 1.31, 44)
        w.line(bay.pt(u, -1, 26), bay.pt(u, R + 1, 19), 1.13, 44)
        w.oval(bay.pt(u, R + 1, 19), 1.88, 105)
    bay.ribbon(w, R - 1, 18, 1.03, 44)
    u = np.arange(0, bay.length, 0.68)
    stripe = u * n / bay.length
    ink = np.where((stripe % 2) < 1, look.accent, 28)
    for d in np.arange(-2, R + 1, 0.66):
        t = (d + 2) / (R + 3)
        h = 27 - 7 * t - 1.8 * np.sin(pi * t) - 0.89 * np.sin(pi * u / bay.length)
        w.scatter(bay.pt(u, d, h[:, None]), np.full(len(u), 1.11), ink)
    hem = -np.sin(pi * (stripe % 1)) * 2.63 + 16.8
    for i in np.arange(15, 21):
        ok = hem < i
        w.scatter(bay.pt(u[ok], R, i), np.full(ok.sum(), 1.11), ink[ok])


def clock(w, f, z, radius, stone=False):
    """A deeply moulded clock face. Centered in a band of the actual wall."""
    r = radius
    a, u, d, zz = f.patch(w, r + 3, 8, z - r - 5, z + r + 4)
    y = zz - z
    rho = np.hypot(u, y)
    theta = np.arctan2(y, u)
    rim = 35 if stone else 44
    a[(rho <= r + 3) & (d >= -2) & (d <= 3)] = rim
    a[(rho <= r + 1.47) & (d >= 0) & (d <= 4)] = 106
    a[(rho <= r + 0.4) & (d > 2) & (d < 5)] = 103
    metal = (abs(rho - 0.81 * r) < 0.62) | (abs(rho - 0.53 * r) < 0.57)
    figures = (abs(np.sin(theta * 6)) < 0.35) & (rho < 0.82 * r) & (rho > 0.60 * r)
    glass = (rho < r - 0.64) & (d >= 3) & (d <= 5)
    ink = np.where(metal | figures, 45, np.where(rho < 0.52 * r, 130, 131))
    a[glass] = ink[glass]
    for t, l in ((1.16, 0.67), (2.57, 0.48)):
        w.line(f.at(0, 6, z), f.at(l * r * np.cos(t), 6, z + l * r * np.sin(t)), 1.04, 41)
    w.oval(f.at(0, 6, z), 1.82, 104)


def zone(b, faces, entry, look):
    """Assign long features before breaking the remaining border into openings."""
    rng = b.plan.rng(729)
    candidates = []
    clock_sites = []
    for face in faces:
        run = face.run
        z = face.height
        # Inspect the real volume through 22 voxels of outward depth. A
        # representative at the center would miss eaves and adjacent towers.
        eligible = face.valid.copy()
        eligible &= run.curvature < 0.52
        if entry is not None:
            eligible &= norm(run.xy - entry.center) > (24 if face.level == 0 else 11)
        # Reject acute concave turns which would fold the canopy over itself.
        v = run.xy + run.normal * 17.0
        speed = norm(np.roll(v, 5, axis=0) - np.roll(v, -5, axis=0))
        eligible &= (speed > 7.9) & (speed < 14.6) & (np.minimum(v, N - v).min(axis=1) > 10.0)
        for reach in (7.0, 12.0, 17.0, 22.0):
            x, y = run.probe(reach)
            eligible &= ~b.canvas.a[x, y, z + 2 : z + 27].any(axis=1)
        eligible = nd.minimum_filter1d(nd.maximum_filter1d(eligible, 4, mode="wrap"), 5, mode="wrap")
        for arc in spans(eligible):
            if len(arc) < 36:
                continue
            length = min(127, len(arc) - 4)
            start = int((arc[len(arc) // 2] - length // 2) % len(run))
            j = (start + length // 2) % len(run)
            facing = -run.normal[j, 1] + 0.38 * run.normal[j, 0]
            merit = facing * 1.34 + length / 46 + rng.uniform(-0.67, 0.82)
            if face.level > 0 and run.curvature[j] < 0.32:
                clock_sites.append((merit + face.level * 0.18, face, j))
            if face.level > 0:
                x, y = run.probe(-4)
                if not b.core[x[arc], y[arc], z - 14].all():
                    continue
            candidates.append((merit, face, start, length))
    picks = []
    density = 1 + int(look.stock in ("market", "open")) + int(rng.random() < 0.42)
    for _, face, start, length in sorted(candidates, key=lambda t: -t[0]):
        if len(picks) >= density:
            break
        run = face.run
        j = (start + length // 2) % len(run)
        point = run.xy[j]
        if any(norm(point - other) < 0.53 * (length + longer) + 18 for other, longer in picks):
            continue
        if not face.level:
            kind = "awning" if length < 54 or rng.random() < 0.75 else "porch"
        else:
            kind = "glass" if rng.random() < 0.32 else "gallery"
        depth = rng.uniform(13, 18)
        bay = Stretch(run, start, length, face.height, depth)
        if kind == "awning":
            awning(b.canvas, bay, look)
        else:
            portico(b.canvas, bay, look, rng, kind)
        ids = (start + np.arange(-2, length + 3)) % len(run)
        face.valid[ids] = False
        # Long features own a more measured series of openings behind them.
        from .joinery import window

        for u in np.linspace(0, length, round(length / 26) + 1)[:-1]:
            j = int((start + u + length / (2 * round(length / 26))) % len(run))
            if kind != "glass":
                window(b.canvas, run.frame(j), face.height + 5, 6.25, 12, "square", tint=129)
        picks.append((point, length))
        b.details.setdefault("frontage", []).append([kind, int(face.level), int(length)])
    if look.stock != "plaster" and rng.random() < 0.72:
        for _, face, j in sorted(clock_sites, key=lambda t: -t[0]):
            arc = (j + np.arange(-17, 18)) % len(face.run)
            if not face.valid[arc].all():
                continue
            clock(b.canvas, face.run.frame(j), face.height + 15, 11.44, look.stock == "hall")
            ids = (j + np.arange(-19, 20)) % len(face.run)
            face.valid[ids] = False
            b.details.setdefault("frontage", []).append(["clock", int(face.level), 34])
            break
