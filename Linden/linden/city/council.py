"""Reserve continuous sites and fan the portal directions before drawing shops.

Only the order of a local market is chosen in polar coordinates. The street
graph itself lives in the plane. Each elevation is free to move until the
actual gap between two gangway mouths becomes known.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path

from ..brief import corpus
from ..volume import norm

# Major destinations ask for a large well. Small streets can rest on limbs.
SERVICES = {
    "Landing": ("post", 78),
    "Inn": ("tea", 82),
    "Heart": ("silk", 115),
    "Mint": ("bells", 92),
    "Stage": ("silk", 109),
    "Belfry": ("chime", 95),
    "Scriptorium": ("bindery", 87),
    "Hothouse": ("herbs", 92),
    "Orchard": ("herbs", 63),
    "Apiary": ("tea", 67),
    "Observatory": ("bindery", 87),
    "Tailor": ("silk", 65),
    "Bakery": ("tea", 70),
    "Post": ("post", 68),
    "Quay": ("post", 55),
    "House": ("home", 55),
    "Chapel": ("bindery", 72),
    "Exchange": ("post", 76),
}


@dataclass
class Charter:
    seed: int
    uses: list[str]
    ids: list[int]
    edges: np.ndarray
    steps: np.ndarray
    radius: np.ndarray
    limits: np.ndarray
    links: list[np.ndarray]
    level: np.ndarray
    distances: np.ndarray

    @classmethod
    def make(cls, seed):
        doc = corpus("vespers")[seed % 512]
        names = doc["nodes"]
        rng = np.random.default_rng([seed, 7340])
        n = len(names)
        edges = np.array(doc["edges"])
        a, b = edges.T
        adj = np.zeros((n, n), bool)
        adj[a, b] = adj[b, a] = True
        steps = shortest_path(adj, unweighted=True)
        if not np.isfinite(steps).all():
            raise ValueError("Unreachable district")
        connections = [np.flatnonzero(neighbors) for neighbors in adj]
        radius = np.array([SERVICES[u][1] for u in names]) + rng.uniform(-9.5, 13.5, n)
        radius = np.maximum(radius, 51 + 8 * np.maximum(adj.sum(1) - 2, 0))
        # Set aside a band for services, a rear guard rail and projecting eaves.
        envelope = radius + 124.0
        end = names.index("Belfry")
        rank = 0.5 * (steps[0] - steps[end] + steps[0, end])
        rise = rng.uniform(100, 138)
        level = 258 + rank * rise + rng.normal(0.0, 28.0, n)
        level[0] = 210
        level[end] += 65
        lengths = envelope[a] + envelope[b] + rng.uniform(147, 234, len(a))
        lengths += np.maximum(0.0, np.abs(level[a] - level[b]) - 110) * 0.43
        return cls(seed, names, doc["ids"], edges, steps, radius, envelope, connections, level, lengths)

    @property
    def count(self):
        return len(self.uses)


def disjoint_pairs(edges):
    a, b = np.triu_indices(len(edges), 1)
    x, y = edges[a].T
    v, w = edges[b].T
    return np.stack([i[(x != v) & (x != w) & (y != v) & (y != w)] for i in (x, y, v, w)])


def wedge(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def crossed(p, pairs):
    a, b, c, d = (p[..., i, :] for i in pairs)
    side1 = wedge(b - a, c - a) * wedge(b - a, d - a)
    side2 = wedge(d - c, a - c) * wedge(d - c, b - c)
    return (side1 < 0) & (side2 < 0)


def stress_layout(g, starts=38, iterations=156):
    """Damp simultaneous length changes from many distinct initial folds."""
    rng = np.random.default_rng([g.seed, 7342])
    n = g.count
    # Partial power of distance shortens long branches as an initial guess.
    e = g.steps**1.54
    score = -0.5 * (e - e.mean(0) - e.mean(1)[:, None] + e.mean())
    _, vec = np.linalg.eigh(score)
    m = vec[:, -2:]
    a, b = g.edges.T
    scale = np.mean(g.distances) / np.mean(norm(m[a] - m[b]))
    x = m[None, :, :] * scale
    # Random low-frequency bending makes both sides of a branch available.
    p = x + rng.normal(size=(starts, n, 2)) * rng.uniform(43, 581, (starts, 1, 1))
    p[:, :, 0] += rng.uniform(-1, 1, (starts, 1)) * p[:, :, 1]
    p[starts * 2 // 3 :] = rng.normal(0, 749, (starts - starts * 2 // 3, n, 2))
    mass = np.zeros((n, n))
    mass[a, b] = mass[b, a] = 1.0
    limit = g.limits[:, None] + g.limits + 39.0
    rest = np.zeros((n, n))
    rest[a, b] = rest[b, a] = g.distances
    v = np.zeros_like(p)
    for j in range(iterations):
        u = p[:, :, None, :] - p[:, None, :, :]
        d = np.sqrt(np.einsum("...i,...i->...", u, u) + 1.0e-4)
        pad = limit + (42 if j > iterations // 3 else 0)
        # The weak all-pairs spring keeps unrelated branches from collapsing
        # into a knot. Only connected destinations receive a strong pull.
        aim = np.mean(g.distances) * g.steps**0.76
        f = np.maximum(pad - d, 0) * 1.46 + (rest - d) * mass
        f += (aim - d) * 0.103 / np.maximum(1, g.steps**1.57)
        scale = f / d
        push = np.einsum("ijk,ijkm->ijm", scale, u)
        v = v * 0.59 + push * 0.075
        v *= np.minimum(1.0, 97.0 / np.maximum(1e-5, norm(v)))[:, :, None]
        p += v
    return p - p.mean(axis=1, keepdims=True)


def mouths(g):
    pairs = []
    for i, nb in enumerate(g.links):
        pairs.extend((i, int(nb[a]), int(nb[b])) for a, b in zip(*np.triu_indices(len(nb), 1)))
    return np.array(pairs).T


def fan(x, turns):
    i, a, b = turns
    r = x[..., a, :] - x[..., i, :]
    t = x[..., b, :] - x[..., i, :]
    u = r / norm(r)[..., None]
    v = t / norm(t)[..., None]
    return np.einsum("...i,...i->...", u, v)


def choose(g, initial):
    a, b = g.edges.T
    costs = np.mean((norm(initial[:, a] - initial[:, b]) - g.distances) ** 2, axis=1)
    cross = crossed(initial, disjoint_pairs(g.edges)).sum(axis=1)
    worst = np.max(fan(initial, mouths(g)), axis=1)
    scores = costs**0.5 + np.sum(np.maximum(0, np.ptp(initial, axis=1) - 2980), axis=1) * 0.7
    scores += 5000.0 * cross + 620.0 * np.maximum(0, worst - 0.621)
    return np.argsort(scores)


def gaps(g):
    options = [(i, a, b) for i in range(g.count) for a, b in g.edges if i != a and i != b]
    return np.array(options).T


def separation(p, trips):
    i, a, b = trips
    q = p[i] - p[a]
    v = p[b] - p[a]
    t = np.einsum("ij,ij->i", q, v) / np.maximum(1.0e-7, np.einsum("ij,ij->i", v, v))
    t = np.clip(t, 0, 1)
    return q - t[:, None] * v, t


def refine(g, p):
    turns = mouths(g)
    trips = gaps(g)
    a, b = g.edges.T
    i, j = np.triu_indices(g.count, 1)
    pad = g.limits[i] + g.limits[j] + 40.0
    runway = g.limits[a] + g.limits[b] + 99.0

    def energy(y):
        y = y.reshape((-1, 2))
        gradient = np.zeros_like(y)
        cost = 0.0
        for lower, idx, other, expected, mul in [
            (False, a, b, g.distances, 1.0),
            (True, a, b, runway, 16.0),
            (True, i, j, pad, 21.0),
        ]:
            d = y[idx] - y[other]
            z = np.maximum(1e-7, norm(d))
            residual = z - expected
            if lower:
                residual = np.minimum(0, residual)
            cost += 0.5 * mul * (residual @ residual)
            delta = mul * (residual / z)[:, None] * d
            np.add.at(gradient, idx, delta)
            np.add.at(gradient, other, -delta)
        o, c, d = turns
        m, t = y[c] - y[o], y[d] - y[o]
        lm, lt = norm(m)[:, None], norm(t)[:, None]
        u = m / lm
        v = t / lt
        q = np.sum(u * v, axis=1)
        f = np.maximum(0.0, q - 0.59)
        strength = 520000.0
        cost += 0.5 * strength * (f @ f)
        da = (f * strength)[:, None] * (v - q[:, None] * u) / lm
        db = (f * strength)[:, None] * (u - q[:, None] * v) / lt
        np.add.at(gradient, c, da)
        np.add.at(gradient, d, db)
        np.add.at(gradient, o, -da - db)
        # A long bridge must miss a town on the far side of a bend.
        diff, w = separation(y, trips)
        r, s, k = trips
        length = np.maximum(1.0e-7, norm(diff))
        fail = np.minimum(0.0, length - g.limits[r] - 119.0)
        cost += 0.5 * 12.0 * (fail @ fail)
        dv = 12 * (fail / length)[:, None] * diff
        np.add.at(gradient, r, dv)
        np.add.at(gradient, s, (w - 1)[:, None] * dv)
        np.add.at(gradient, k, -w[:, None] * dv)
        return cost, gradient.ravel()

    ans = minimize(energy, p.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 112, "ftol": 1e-9})
    return ans.x.reshape((-1, 2)), ans.fun


def inspect(g, p):
    i, j = np.triu_indices(g.count, 1)
    a, b = g.edges.T
    checks = gaps(g)
    return dict(
        gap=float((norm(p[i] - p[j]) - g.limits[i] - g.limits[j]).min()),
        road=float((norm(p[a] - p[b]) - g.limits[a] - g.limits[b]).min()),
        fan=float(np.rad2deg(np.arccos(np.clip(fan(p, mouths(g)).max(), -1.0, 1.0)))),
        crossings=int(crossed(p, disjoint_pairs(g.edges)).sum()),
        verges=float((norm(separation(p, checks)[0]) - g.limits[checks[0]]).min()),
        extent=np.ptp(p, axis=0).astype(int).tolist(),
    )


def skyline(g, p, attempt):
    # Try both reflections. Prefer visible destinations with the arrival in
    # the foreground and the stage above the river.
    t = np.linspace(-pi, pi, 91)[:-1]
    c, s = np.cos(t), np.sin(t)
    rot = np.stack([np.stack([c, s], axis=1), np.stack([-s, c], axis=1)], axis=1)
    matrix = np.concatenate([rot, rot * np.array([[-1, 1], [-1, 1]])])
    q = p @ matrix
    x, y = np.moveaxis(q, -1, 0)
    u, v = np.ptp(x, axis=1), np.ptp(y, axis=1)
    z = g.level * 0.96 + y * 0.28
    i, j = np.triu_indices(g.count, 1)
    dist = ((x[:, i] - x[:, j]) / 435.0) ** 2 + ((z[:, i] - z[:, j]) / 302.0) ** 2
    mix = np.exp(-dist).sum(axis=1)
    score = mix * 0.81 + 0.0018 * abs(u - 1.27 * v)
    score += np.maximum(0.0, np.maximum(u, v) - 3110) * 0.094
    score += 0.001 * (y[:, 0] - y.min(axis=1))
    score += 0.0024 * (y.max(axis=1) - y[:, g.uses.index("Belfry")])
    score += 0.00077 * abs(x[:, 0] - x.min(axis=1))
    a = np.argmin(score)
    return q[a], score[a]


def layout(g):
    initial = stress_layout(g)
    best = None
    for order, id in enumerate(choose(g, initial)[:12]):
        if order > 2 and best[0] < 85:
            break
        p, energy = refine(g, initial[id])
        p, silhouette = skyline(g, p, order)
        center = 0.5 * (p.min(0) + p.max(0))
        p = np.rint(p - center + 2048.0).astype(int)
        rec = inspect(g, p)
        score = silhouette + np.sqrt(energy / len(g.edges))
        score += 1e4 * rec["crossings"] + max(0, 42 - rec["fan"]) * 88 + max(0, 24 - rec["gap"]) * 38
        score += max(0, max(rec["extent"]) - 3250) * 0.79 + max(0, 81 - rec["verges"]) * 14.0
        if best is None or score < best[0]:
            best = score, p, rec
    return best[1], best[2]
