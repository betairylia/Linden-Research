"""Find a route out from the measured threshold, then sweep a descending flight."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from .volume import Canvas, C, N, norm, polar, spline, unit
from .runs import index


@dataclass
class Approach:
    points: np.ndarray
    width: float
    score: float
    offset: np.ndarray
    station: np.ndarray
    end: int

    def deck(self):
        return self.points[self.station, 2]

    def side(self, i, sign, scale=1.0):
        n = len(self.points)
        mid = self.points[i]
        d = self.points[min(n - 1, i + 2)] - self.points[max(0, i - 2)]
        return mid + np.r_[unit(np.array([-d[1], d[0]])) * self.width * sign * scale, 0.0]


def route(b, entry, wood=None):
    """Compare candidate switchbacks against the full building and the tree."""
    p = b.plan
    if entry is None:
        return None
    if p.method == "perch" and wood is not None:
        result = wind(b, entry, wood)
        if result is not None:
            return result
    rng = p.rng(660)
    start = entry.center
    f = entry.out
    cost = distance_transform_edt(~b.core[:, :, p.z + 5])
    landing = {"knoll": 12, "elder": 15, "tide": 15}[p.site]
    width = 10.0 if p.site == "knoll" else 9.0
    # A candidate cost sees wall distance, edges, turning radius, slope and
    # occupied 3-D points. It is evaluated on the same clearance samples for all.
    best = None
    dmax = {"elder": 170, "knoll": 81, "tide": 174}[p.site]
    for side in (-1, 1):
        side_room = (C - start[0]) * side + C
        for j in range(12):
            w = min(side_room - 30, rng.uniform(0.57, 1.19) * dmax)
            if w < 14:
                continue
            extent = min(45.0, max(17.0, start[1] - 32))
            rollout = start + f * rng.uniform(18, extent + 3)
            turn = rollout + [side * rng.uniform(0.24, 0.42) * w, -rng.uniform(12, 36)]
            end = np.array([start[0] + w * side, rng.uniform(32.0, max(33, rollout[1] - 5))])
            mid = np.array([0.36 * turn[0] + 0.64 * end[0], rng.uniform(18, 34)])
            if p.site == "knoll" and j % 2 == 0:
                end[0] = start[0] + w * 0.48 * side
                end[1] = 21.0
                raw = [start, start + f * 12, rollout, end]
            else:
                raw = [start, start + f * 13, rollout, turn, mid, end]
            raw = np.clip(raw, 17, N - 18)
            a = spline(raw, 1.54)
            t = np.r_[0, norm(np.diff(a, axis=0)).cumsum()]
            u = np.clip((t - 14) / (max(1, t[-1] - 22)), 0, 1)
            z = p.z + (landing - p.z) * (u - 0.017 * np.sin(4 * np.pi * u))
            path = np.c_[a, np.rint(z / 2) * 2]
            path[:, 2] += landing - path[-1, 2]
            path[:10, 2] = p.z
            path[:, 2] = np.minimum.accumulate(path[:, 2])
            xy = index(a)
            gap = cost[xy]
            penalty = np.mean(np.maximum(0, width + 4 - gap)[10:] ** 1.6) * 1.62
            penalty += max(0, (12 - np.min(np.minimum(a, N - a)))) * 8
            penalty += np.mean(np.maximum(0, norm(a - C) - 171) ** 1.6) * 0.31
            tang = unit(np.gradient(a, axis=0))
            curve = norm(np.diff(tang, axis=0))
            penalty += np.percentile(curve, 97) * 29 + np.max(curve) * 35.0
            penalty += abs(t[-1] - dmax * 1.18) * 0.12
            if wood is not None:
                for h in (3, 12, 21):
                    for dx in (-6, 0, 6):
                        x, y = index(a + np.c_[tang[:, 1], -tang[:, 0]] * dx)
                        penalty += 28.0 * np.mean(wood[x, y, path[:, 2].astype(int) + h])
            if best is None or penalty < best[0]:
                best = (float(penalty), path)
    if best is None:
        return None
    return approach(*best, width, landing)


def approach(score, path, width, landing):
    visit = np.ones((N, N), bool)
    at = np.zeros((N, N), np.int16)
    cell = index(path[:, :2])
    visit[cell] = False
    at[cell] = np.arange(len(path))
    gap, near = distance_transform_edt(visit, return_indices=True)
    station = at[near[0], near[1]]
    return Approach(path, width, score, gap, station, landing)


def wind(b, entry, wood):
    """Explore both ways around the bole. Test clearance in three dimensions."""
    p = b.plan
    start = entry.center
    root = np.array(p.traces["natural"]["xyz"][0][:2])
    outward = entry.out
    rng = p.rng(662)
    width = 8.85
    aim = rng.uniform(2.18, 3.84) * (p.z - 15) + 42.0
    np.arctan2(*(start - root)[::-1])
    best = None
    for sign in (-1, 1):
        for j in range(63):
            toe = start + outward * rng.uniform(27, 42)
            bias = outward * rng.uniform(-34, 31) + entry.tangent * rng.uniform(-30, 30)
            center = root + bias
            angle = np.arctan2(*(toe - center)[::-1])
            radius = norm(toe - center)
            length = rng.uniform(0.81, 1.23) * aim
            angle_span = np.clip(length / max(radius, 77), 1.08, 4.17)
            end_radius = rng.uniform(81.0, 176.0)
            wave = rng.uniform(-35.0, 31.0)
            t = np.linspace(0, 1, 9)
            r = radius * (1.0 - t) + end_radius * t + wave * np.sin(np.pi * t)
            theta = angle + sign * t * angle_span
            arc = center + r[:, None] * polar(theta)
            controls = np.vstack([start, start + outward * 17.0, arc])
            a = spline(controls, 1.58)
            if np.min(np.minimum(a, N - 1 - a)) < 13:
                continue
            dist = np.r_[0, norm(np.diff(a, axis=0)).cumsum()]
            curve = unit(np.gradient(a, axis=0))
            turn = norm(np.diff(curve, axis=0))
            if turn.max() > 0.41 or dist[-1] < 112:
                continue
            # One rest partway down and a short horizontal landing.
            u = np.clip((dist - 24) / max(1.0, dist[-1] - 38), 0, 1)
            u = u + np.sin(u * 2 * np.pi) * 0.131
            z = p.z - np.round((p.z - 15) * u * 0.5) * 2
            z = np.maximum(z, 15.0)
            z[-3:] = 15
            side = np.c_[curve[:, 1], -curve[:, 0]]
            paths = a[:, None, :] + np.array([-7.0, -3.0, 0.0, 3.0, 7.0])[None, :, None] * side[:, None, :]
            x, y = index(paths[9:])
            sample = z[9:, None, None].astype(int) + np.arange(2, 25, 3)
            obstruct = wood[x[:, :, None], y[:, :, None], sample] | (
                b.canvas.a[x[:, :, None], y[:, :, None], sample] > 0
            )
            cost = np.mean(obstruct) * 430 + obstruct.any((1, 2)).mean() * 127
            cost += max(turn) * 27 + float(np.mean(turn**2)) * 250
            cost += np.mean(np.maximum(norm(a - C) - 167, 0) ** 2) * 0.24
            cost += abs(dist[-1] - aim) * 0.061
            cost += max(0.0, (p.z - 15) / max(1, dist[-1] - 38) - 0.5) * 50
            # Leave a view of the knee braces at the top of the flight.
            cost += max(0.0, 72.0 - norm(a[-1] - start)) * 0.16
            if best is None or cost < best[0]:
                best = (float(cost), np.c_[a, z])
    if best is None:
        return None
    return approach(*best, width, 15)


def trestles(w, p, a):
    """A curved pair of stringers on forked bents, sparsest at the crown."""
    rng = p.rng(663)
    for sign in (-1, 1):
        side = np.array([a.side(i, sign, 0.79) - [0, 0, 5] for i in range(10, len(a.points), 2)])
        w.tube(side, 2.03, 43, False)
        w.tube(side - [0, 0, 1], 1.08, 46, False)
    for j, i in enumerate(range(32, len(a.points), 36)):
        q = a.points[i]
        if q[2] < 26:
            continue
        toe = q.copy()
        toe[:2] += rng.uniform(-4.0, 4.0, 2)
        toe[2] = 9
        top = q - [0, 0, 7]
        rad = 2.6 + (q[2] - 24) * 0.016
        w.line(toe, top, rad, 43 + j % 2)
        w.oval(toe + [0, 0, 5], (rad + 3, rad + 3, 5.82), 34)
        for sign in (-1, 1):
            w.line(top - [0, 0, 13], a.side(i, sign, 0.95) - [0, 0, 4], 1.86, 45)
            k = min(len(a.points) - 1, max(11, i + sign * 13))
            w.line(top - [0, 0, min(q[2] - 16, 26)], a.points[k] - [0, 0, 4], 2.35, 44)
        for z in (19, top[2] - 10):
            if z > top[2] - 6:
                continue
            center = toe + (top - toe) * (z - toe[2]) / max(1, top[2] - toe[2])
            w.oval(center, (rad + 0.48, rad + 0.48, 1.26), 104)


def stair(w: Canvas, p, a: Approach):
    if a is None:
        return
    timber = p.site == "elder"
    radius = a.width
    z = a.deck().astype(int)
    material = a.offset < radius + 1.2
    x, y = np.nonzero(material)
    low = z[x, y]
    edge = a.offset[x, y] > radius - 1.8
    for k in range(6):
        color = 201 + (k % 2) if not timber else 42 + (k % 3)
        ink = np.full_like(x, color)
        if k <= 1:
            ink = 203 + (low // 2 + x // 11 + y // 11) % 3 if not timber else 54 + (a.station[x, y] // 2) % 3
            ink = np.where(edge, 205 if not timber else 46, ink)
        target = w.a[x, y, low - k]
        ok = (target == 0) | (target >= 140)
        w.a[x[ok], y[ok], low[ok] - k] = ink[ok]
    if p.method in ("perch", "workshop") and timber:
        trestles(w, p, a)
    if timber or p.site == "tide":
        for sign in (-1, 1):
            handrail = []
            for i in range(5, len(a.points), 2):
                pos = a.side(i, sign, 0.93)
                handrail.append(pos + [0, 0, 10.5])
            w.tube(handrail, 1.26, 46 if timber else 203, False)
            w.tube(np.array(handrail) + [0, 0, 1], 0.82, 106, False)
            for j, i in enumerate(range(6, len(a.points), 6)):
                pt = a.side(i, sign, 0.93)
                w.line(pt - [0, 0, 2], pt + [0, 0, 11], 1.17, 44 if timber else 202)
                if j % 4 == 0:
                    w.oval(pt + [0, 0, 11], 1.96, 105)
                    if (j // 4 + sign) % 3 == 0:
                        w.line(pt + [0, 0, 9], pt + [0, 0, 20], 1.32, 43)
                        w.oval(pt + [0, 0, 19], (2.16, 2.16, 3.38), 130)
                        w.oval(pt + [0, 0, 22], (2.67, 2.67, 1.13), 105)
                    if pt[2] > 29 and p.method not in ("perch", "workshop"):
                        under = a.side(i, sign, 0.64)
                        w.line(under - [0, 0, 4], [*under[:2], 9], 2.24, 43 if timber else 201)
                        w.line(under - [0, 0, 15], pt - [0, 0, 3], 1.8, 45 if timber else 202)
    else:
        for sign in (-1, 1):
            for i in (9, min(24, len(a.points) - 1)):
                q = a.side(i, sign, 1.04)
                w.line(q - [0, 0, 5], q + [0, 0, 4], 2.89, 203)
                w.oval(q + [0, 0, 4], (3.51, 3.51, 1.24), 205)
                w.oval(q + [0, 0, 8], (1.81, 1.81, 3.32), 130)
                w.oval(q + [0, 0, 11], (2.32, 2.32, 1.17), 105)
