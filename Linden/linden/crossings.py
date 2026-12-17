"""Route a spanning set of real stairways between irregularly spaced porches.

Bridge endpoints slide around both circular verandas. We can spend length
turning out into open space to climb, instead of making a vertical ladder.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import pi
import numpy as np

from .approach import approach
from .joinery import hanging_lamp
from .shell import columns
from .stem import cubic
from .volume import N, C, unit, norm, polar, spline


HALF = 8.6


@dataclass
class Landing:
    name: int
    center: np.ndarray
    deck: float
    z: int

    @property
    def door(self):
        return pi * 0.5


@dataclass
class Span:
    a: int
    b: int
    score: float
    path: np.ndarray

    def record(self):
        return dict(between=[self.a, self.b], cost=round(self.score, 3), xyz=self.path.round(3).tolist())


def quay(heads, rng):
    """A round landing over the water. Pick a clear, low entrance to the graph."""
    xy = rng.uniform([85, 34], [300, 64], (740, 2))
    width = rng.uniform(18, 28)
    cost = np.maximum(0, norm(xy - C) + width - 176.0) ** 2
    cost += np.abs(xy[:, 0] - rng.uniform(95, 289)) * 0.07
    connection = np.full(len(xy), 1.0e7)
    for h in heads:
        free = norm(xy - h.center) - h.deck - width
        cost += np.maximum(0, 53.0 - free) ** 2
        connection = np.minimum(connection, np.abs(free - 114.0) * 0.32 + np.maximum(0, h.z - 77) * 1.86)
    return Landing(-1, xy[(cost + connection).argmin()], width, 17)


def distances(raw):
    speed = norm(np.diff(raw, axis=1))
    return np.c_[np.zeros(len(raw)), np.cumsum(speed, axis=1)]


def ramp(length, z0, z1):
    u = np.clip((length - 5.0) / np.maximum(1.0, length[:, [-1]] - 10.0), 0.0, 1.0)
    # Slack in a short, almost horizontal crossing. Flat terrain meets both ends.
    slack = np.minimum(12.0, np.maximum(0.0, 0.086 * length[:, [-1]] - 0.14 * abs(z1 - z0)))
    return z0 + (z1 - z0) * u - slack * np.sin(pi * u) ** 1.8


def proposals(a, b, rng, count):
    d = b.center - a.center
    angle = np.arctan2(d[1], d[0])
    side = rng.uniform(-1.17, 1.17, count)
    bend = rng.uniform(-0.61, 0.61, count)
    bias = rng.uniform(-0.38, 0.38, count)
    n1 = polar(angle + side + bend)
    n2 = polar(angle + pi - side + bias)
    e1 = a.center + (a.deck - 2.35) * n1
    e2 = b.center + (b.deck - 2.35) * n2
    arm = norm(e2 - e1)
    r1 = polar(angle + side + bend + rng.uniform(-0.59, 0.59, count))
    r2 = polar(angle + pi - side + bias + rng.uniform(-0.59, 0.59, count))
    x1 = e1 + (arm[:, None] * rng.uniform(0.15, 0.66, (count, 1)) + 10.0) * r1
    x2 = e2 + (arm[:, None] * rng.uniform(0.15, 0.66, (count, 1)) + 10.0) * r2
    xy = cubic(e1, x1, x2, e2, n=47)
    return xy


def ranking(w, a, b, heads, rng, count):
    raw = proposals(a, b, rng, count)
    length = distances(raw)
    total = length[:, -1]
    # Reserve gentle slopes and a clear head height after rounding into voxels.
    loss = np.maximum(0.0, 1.78 * abs(a.z - b.z) + 13.0 - total) ** 2 * 0.57
    loss += np.maximum(0.0, 25.0 - total) ** 2
    loss += 0.082 * total
    target = 1.95 * abs(a.z - b.z) + 65.0
    loss += 0.026 * np.abs(total - target)
    dirs = np.diff(raw, axis=1)
    turn = norm(np.diff(unit(dirs), axis=1))
    curvature = turn / np.maximum(0.1, 0.5 * (norm(dirs[:, 1:]) + norm(dirs[:, :-1])))
    loss += np.maximum(curvature.max(axis=1) - 0.034, 0.0) ** 1.47 * 2200.0
    outside = np.minimum(raw, N - 1.0 - raw).min(axis=(1, 2))
    loss += 12.0 * np.maximum(0.0, 16.0 - outside) ** 2
    height = ramp(length, a.z, b.z)
    loss += np.maximum(0.0, norm(raw - C).max(axis=1) - 174.0) ** 2 * 0.16
    for h in heads:
        d = norm(raw - h.center)
        if h.name in (a.name, b.name):
            outward = length if h.name == a.name else length[:, [-1]] - length
            margin = np.clip(outward * 0.58, 0, 13.0) - 4.0
            loss += np.maximum(0, h.deck + margin - d).max(axis=1) ** 2
            if h.name != -1:
                end = 0 if h.name == a.name else -1
                loss += 0.017 * norm(raw[:, end] - (h.center + h.deck * polar(h.door)))
            continue
        gap = np.maximum.reduce([d - h.deck, h.z - height - 34, height - h.z - 91])
        loss += np.maximum(0.0, 15.0 - gap).max(axis=1) ** 2 * 2.0
    # Probe the actual plant, facade and lamps. Hard hits outweigh a long detour.
    tangent = unit(np.gradient(raw, axis=1))
    across = np.stack([-tangent[:, :, 1], tangent[:, :, 0]], axis=2)
    for x in (-7, 0, 7):
        i, j = np.rint(raw + x * across).clip(0, N - 1).astype(int).transpose(2, 0, 1)
        for dz in (4, 9, 16):
            hit = w.a[i, j, np.rint(height + dz).astype(int)] != 0
            loss += hit.sum(axis=1) * 8 + hit.any(axis=1) * 209
    return loss, raw, height


def build_graph(w, heads, rng):
    """Choose the next cheapest distinct connection after checking earlier links."""
    dock = quay(heads, rng)
    all_stops = [*heads, dock]
    groups = list(range(len(all_stops)))
    # The quay has one crossing; the remaining landings can form a chain or hub.
    candidates = []
    for a, b in combinations(all_stops, 2):
        score, raw, z = ranking(w, a, b, all_stops, rng, 405)
        best = np.argsort(score)[:68]
        for i in best:
            candidates.append(Span(a.name, b.name, float(score[i]), np.c_[raw[i], z[i]]))
    candidates.sort(key=lambda s: s.score)
    bridges = []
    to_water = False
    while len(bridges) < len(heads):
        best = None
        for bridge in candidates:
            if groups[bridge.a] == groups[bridge.b]:
                continue
            if bridge.b == -1 and to_water:
                continue
            cost = bridge.score
            if best is not None and cost >= best.score:
                break
            for other in bridges:
                # The 3-D separation also guards the doors in a shared veranda.
                apart = np.abs(bridge.path[::2, None, :] - other.path[None, ::2, :])
                gap = np.maximum(norm(apart[:, :, :2]), apart[:, :, 2] * 0.54).min()
                cost += max(0, 27.0 - gap) ** 2 * 2.0
            if best is None or cost < best.score:
                best = Span(bridge.a, bridge.b, cost, bridge.path)
        a = groups[best.a]
        b = groups[best.b]
        groups = [a if g == b else g for g in groups]
        if best.b == -1:
            to_water = True
        bridges.append(best)
    return bridges, dock


def flatten(edge):
    raw = spline(edge.path[:, :2], 0.63)
    z = ramp(distances(raw[None]), edge.path[0, 2], edge.path[-1, 2])[0]
    return np.c_[raw, z]


def walkable(w, edge):
    """Solid plank cores and warm trim follow the curvature of the risers."""
    path = flatten(edge)
    curve = approach(edge.score, path, HALF, path[-1, 2])
    i, j = np.nonzero(curve.offset < HALF + 1.0)
    z = np.rint(curve.deck()[i, j]).astype(int)
    margin = curve.offset[i, j] > HALF - 1.35
    stripe = curve.station[i, j] // 5
    planks = np.where(margin, 46, 54 + stripe % 3)
    columns(w.a, i, j, z - 4, z, 44)
    w.a[i, j, z] = planks
    w.a[i, j, z - 1] = np.where(margin, 104, 53)
    return path


def rails(w, path, rng):
    t = unit(np.gradient(path, axis=0))
    normal = np.c_[-t[:, 1], t[:, 0], np.zeros(len(t))]
    u = np.linspace(0.0, 1.0, len(path))
    n = max(3, round(len(path) * 0.064))
    posts = np.linspace(9, len(path) - 10, n + 1).astype(int)
    for sign in (-1, 1):
        side = path + sign * normal * (HALF - 0.4)
        b = side - [0, 0, 3.8]
        # Strongly curved underslung ribs bind the two edges of the deck.
        w.tube(b, 2.0, 43, False)
        w.tube(b - [0, 0, 1.24], 1.1, 105, False)
        beam = b.copy()
        beam[:, 2] -= 4.45 + 4.0 * np.sin(pi * u) ** 1.48
        w.tube(beam, 2.4, 163, False)
        for j, i in enumerate(posts):
            base = side[i]
            height = 11.0 + 1.63 * np.cos(pi * u[i] * 2)
            w.line(beam[i], base + [0, 0, height + 0.5], 1.21, 44)
            w.oval(base + [0, 0, height], 1.79, 105)
            if j % 4 == 2:
                w.oval(base + [0, 0, height + 1.84], (1.74, 1.74, 2.31), 130)
                w.oval(base + [0, 0, height + 3.63], (2.0, 2.0, 0.96), 104)
                hanging_lamp(w, beam[i], 2)
            if j == 0:
                continue
            k = posts[j - 1]
            q = side[k : i + 1].copy()
            f = (np.arange(k, i + 1) - k) / (i - k)
            q[:, 2] += 11.0 + 1.63 * np.cos(pi * u[k : i + 1] * 2) - 2.5 * np.sin(pi * f)
            w.tube(q, 1.08, 46, False)
            w.tube(q + [0, 0, 0.88], 0.79, 105, False)


def connect(b, heads, rng):
    from .bell import rail

    w = b.canvas
    edges, dock = build_graph(w, heads, rng)
    for h in heads:
        gaps = [e.path[0 if h.name == e.a else -1, :2] for e in edges if h.name in (e.a, e.b)]
        rail(w, h, gaps)
    for e in edges:
        path = walkable(w, e)
        rails(w, path, rng)
    center = np.r_[dock.center, dock.z]
    w.oval(center - [0, 0, 3], (dock.deck, dock.deck, 3.21), 171)
    i, j = np.nonzero(norm(np.indices((N, N)).transpose(1, 2, 0) - dock.center) < dock.deck)
    columns(w.a, i, j, 10, dock.z - 1, 171)
    x, y = i - dock.center[0], j - dock.center[1]
    angle = np.arctan2(y, x)
    r = np.hypot(x, y) / dock.deck
    rosette = np.abs(0.56 + 0.19 * np.cos(7.0 * angle) - r) < 0.034
    border = (r > 0.84) & (r < 0.90)
    planks = 53 + (((i + j) // 5) % 3)
    w.a[i, j, dock.z] = np.where(rosette | border | (r < 0.12), 105, np.where(r > 0.94, 45, planks))
    b.details["walks"] = [e.record() for e in edges]
    b.details["dock"] = [*dock.center.tolist(), dock.z, dock.deck]
    return edges, dock


def draw(b, heads, tries=5):
    """Retry just the bridges if an avatar cannot walk the finished geometry."""
    from .passage import porch_test

    rng = b.plan.rng(2053)
    scene = b.canvas.a.copy()
    log = []
    best = None
    for k in range(tries):
        if k:
            b.canvas.a[:] = scene
        edges, dock = connect(b, heads, rng)
        result = porch_test(b)
        tests = result["gates"]
        score = sum(e["reached"] for e in tests)
        log.append(score)
        if score == len(tests):
            b.details["routes_tried"] = log
            return edges, dock
        if best is None or score > best[0]:
            best = (score, b.canvas.a.copy(), edges, dock, b.details["walks"], b.details["dock"])
    _, b.canvas.a, edges, dock, b.details["walks"], b.details["dock"] = best
    b.details["routes_tried"] = log
    return edges, dock
