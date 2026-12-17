"""Continuous embedding of a work graph around a standing tree.

A batch of independent, cooling chains searches over positions *and* facing
directions. The placement proxy sees a signed bark distance at working height.
Verification on exact installed furniture is independent of the proxy.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from scipy.sparse.csgraph import shortest_path

from .volume import N, C, X, Y
from .brief import Brief, Layout


def signed(x):
    return (nd.distance_transform_edt(~x) - nd.distance_transform_edt(x)).astype("f")


def branch_field(tree, low, high):
    """Project the part of each joint sphere that intersects the interval."""
    active = np.maximum(0.0, abs(tree.xyz[:, 2] - (high + low) * 0.5) - (high - low) * 0.5)
    present = tree.radius > active
    mask = np.zeros((N, N), bool)
    for (x, y, _), r, h in zip(tree.xyz[present], tree.radius[present], active[present]):
        a, b = max(0, int(x - r - 1)), min(N, int(x + r + 2))
        c, d = max(0, int(y - r - 1)), min(N, int(y + r + 2))
        mask[a:b, c:d] |= np.hypot(X[a:b] - x, Y[:, c:d] - y) <= np.sqrt(r * r - h * h)
    return signed(mask) if present.any() else np.full((N, N), N, "f")


@dataclass
class Site:
    root: np.ndarray
    height: int
    trunk: np.ndarray
    upper: np.ndarray

    @classmethod
    def survey(cls, wood, z, origin):
        trunk = wood[:, :, z - 2 : z + 31].any(2)
        crown = wood[:, :, z + 31 : z + 121].any(2)
        return cls(np.asarray(origin, "f"), z, signed(trunk), signed(crown))

    @classmethod
    def sketch(cls, tree, z):
        return cls(
            tree.xyz[0, :2].astype("f"),
            z,
            branch_field(tree, z - 2, z + 30),
            branch_field(tree, z + 31, z + 120),
        )

    def cylinder(self):
        """Use only the base center and a disk of the *same* projected area."""
        radius = np.sqrt(np.count_nonzero(self.trunk < 0) / np.pi)
        d = np.hypot(X - self.root[0], Y - self.root[1]) - radius
        return Site(self.root, self.height, d, d)

    def empty(self):
        free = np.full_like(self.trunk, N)
        return Site(self.root, self.height, free, free)


def penalty(x):
    return np.maximum(0, x) ** 2


def distance(x, y):
    return np.sqrt(x * x + y * y)


class Siting:
    def __init__(self, g: Brief, site: Site, seed, *, street=False):
        self.g = g
        self.site = site
        self.seed = seed
        self.street = street
        n = len(g.nodes)
        self.n = n
        self.half = np.array([f.half for f in g.furniture], "f")
        self.back = np.array([f.back for f in g.furniture], "f")
        self.weight = np.array([f.importance for f in g.furniture], "f")
        self.radius = np.hypot(self.half, self.back)
        self.radius[0] = 13
        self.reach = self.back + 6
        self.reach[0] = 0
        self.a, self.b = np.asarray(g.edges).T
        adj = np.zeros((n, n), "f")
        adj[self.a, self.b] = 1
        hops = shortest_path(adj, directed=False)
        assert np.isfinite(hops).all() and set(g.nodes[:2]) == {"Entrance", "Counter"}
        self.i, self.j = np.triu_indices(n, 1)
        m = hops[self.i, self.j]
        self.gap = np.select([m == 1, m == 2, m == 3], [22, 37, 47], default=58).astype("f")
        self.stops = self.radius[self.i] + self.radius[self.j] + 1.5
        self.rest = g.rest()
        rng = np.random.default_rng([seed, 510])
        self.spacing = rng.uniform(0.86, 1.21)
        self.rest[1:] *= self.spacing * rng.uniform(0.90, 1.13, len(self.rest) - 1)
        self.trigger = float(rng.uniform(-1, 1))
        self.front = site.root[1] - rng.uniform(102, 130)
        self.rootward = float(rng.uniform(56, 79))
        self.neighbors = [[k for k in range(n) if adj[k, i] or adj[i, k]] for i in range(n)]
        # Look for the bottleneck along each aisle. Stands and interior samples
        # are tested once, even at shared ends of several paths.
        t = np.arange(1, 6) / 6
        self.t = t[None, :, None].astype("f")
        self.important = np.array([k in ("Counter", "Furnace", "Desk", "Garden") for k in g.nodes])
        self.centroid = self.weight / self.weight.sum()
        self.left = site.root[0] + self.trigger * 55

    def initial(self, r, count):
        """Unfold the graph from the door, choosing a winding direction per chain."""
        a = np.empty((count, self.n, 3), np.float32)
        sign = r.choice([-1, 1], count)
        door_x = r.normal(self.left, 34, count)
        door_y = r.normal(self.front, 14, count)
        a[:, 0] = np.c_[door_x, door_y, np.full(count, -np.pi / 2)]
        a[:, 1] = np.c_[door_x + r.normal(0, 4, count), door_y + 35, np.pi * (0.5 + 0.5 * sign)]
        for k in range(2, self.n):
            prev = min(self.neighbors[k])
            if prev >= k:
                raise ValueError("Supply nodes in discovery order")
            angle = r.uniform(0, np.pi * 2, count)
            if k in (2, 3):
                angle = np.pi * 0.5 + sign * r.uniform(0.6, 1.9, count)
            dist = r.uniform(30, 59, count)
            v = np.c_[np.cos(angle), np.sin(angle)] * dist[:, None]
            a[:, k, :2] = a[:, prev, :2] + v
            a[:, k, 2] = angle + r.normal(0, 1, count)
        return a

    def terms(self, q):
        x, y, theta = q.transpose(2, 0, 1)
        u, v = np.cos(theta), np.sin(theta)
        cx = x + u * self.reach
        cy = y + v * self.reach

        def inside(d, ax, ay):
            return d[np.clip(np.rint(ax).astype(int), 0, N - 1), np.clip(np.rint(ay).astype(int), 0, N - 1)]

        def interpolate(x):
            return np.concatenate(
                [x, (x[:, None, self.a] * (1 - self.t) + x[:, None, self.b] * self.t).reshape(len(q), -1)],
                axis=1,
            )

        i, j = self.i, self.j
        # Projection to a disc overestimates the furniture-to-furniture test.
        overlap = penalty(self.stops - distance(cx[:, i] - cx[:, j], cy[:, i] - cy[:, j])).sum(1)
        path_x, path_y = interpolate(x), interpolate(y)
        offx = path_x[:, None, :] - cx[:, 1:, None]
        offy = path_y[:, None, :] - cy[:, 1:, None]
        forward = offx * u[:, 1:, None] + offy * v[:, 1:, None]
        across = offy * u[:, 1:, None] - offx * v[:, 1:, None]
        # L-infinity distance to each oriented rectangle. The actual body
        # check uses the disk-shaped walker on the finished world.
        clearance = np.maximum(abs(forward) - self.back[1:, None], abs(across) - self.half[1:, None])
        crowd = penalty(5.27 - clearance.min(axis=2)).sum(1)
        site = self.site
        outside = np.minimum(np.minimum(cx, cy), np.minimum(N - 1 - cx, N - 1 - cy))
        boundary = penalty(33 + self.radius - outside).sum(1)
        bark = penalty(14 + self.radius - inside(site.trunk, cx, cy)).sum(1)
        corridor = penalty(13 - inside(site.trunk, path_x, path_y)).sum(1)
        upper = penalty(28 - inside(site.upper, cx, cy))[:, self.important].sum(1)
        delta = distance(x[:, self.a] - x[:, self.b], y[:, self.a] - y[:, self.b]) - self.rest
        space = penalty(self.gap - distance(x[:, i] - x[:, j], y[:, i] - y[:, j]))
        # Leave a continuous landing beyond the public door.
        depth = cy[:, 1:] - y[:, :1]
        side = abs(cx[:, 1:] - x[:, :1])
        door_clear = penalty(np.minimum(28 + self.radius[1:] - side, 17 + self.radius[1:] - depth)).sum(1)
        if self.street:
            # A path between two otherwise legal counters can cross the landing
            # or even run across the space where the stairs must descend.
            approach = np.minimum(37 - abs(path_x - x[:, :1]), 23 - (path_y - y[:, :1]))
            aisle = approach[:, self.n :].reshape(len(x), 5, -1)[:, :, self.a != 0]
            door_clear += 1.4 * penalty(aisle.max(axis=(1, 2)))
            door_clear += 2.1 * penalty(approach[:, 1 : self.n].max(axis=1))
        opening = 0.013 * (x[:, 1] - x[:, 0]) ** 2 + 0.035 * (y[:, 1] - y[:, 0] - 35) ** 2
        edge = 0.8 * penalty(67 - y[:, 0]) + 0.35 * penalty(abs(x[:, 0] - C) - 102)

        # A softly chosen front and approximate moments draw the service side
        # towards the bark. Actual weights become known after roofing.
        dx, dy = cx - site.root[0], cy - site.root[1]
        arm = distance(dx, dy)
        reach = ((arm - self.rootward) ** 2 * self.centroid).sum(1)
        offset = (dx @ self.centroid) ** 2 + (dy @ self.centroid) ** 2
        prior = (x[:, 0] - self.left) ** 2 + 0.64 * (y[:, 0] - self.front) ** 2
        return {
            "aisle": overlap * 0.44 + crowd * 2.3,
            "bark": bark * 0.23 + corridor * 0.35,
            "site": 0.27 * boundary + edge,
            "entry": opening + door_clear * 0.27,
            "graph": 0.0074 * (delta**2).sum(1) + 0.02 * space.sum(1),
            "support": 0.0035 * reach + 0.00165 * offset,
            "light": upper * 0.004,
            "prior": prior * 0.00135,
        }

    def fit(self, count=28, steps=376, attempt=0):
        r = np.random.default_rng([self.seed, 511, attempt])
        q = self.initial(r, count)
        energy = sum(self.terms(q).values())
        best, score = q.copy(), energy.copy()
        ix = np.arange(count)
        for s in range(steps):
            next_q = q.copy()
            t = s / max(steps - 1, 1)
            sigma = 11 * (1 - 0.83 * t)
            action = r.random(count)
            scale = r.choice([0.46, 1.0, 3.4], count, p=(0.36, 0.52, 0.12))
            delta = r.normal(size=(count, 2)) * (scale * sigma)[:, None]
            k = r.integers(1, self.n, size=count)
            local = action < 0.73
            next_q[ix[local], k[local], :2] += delta[local] * ((action[local] < 0.51)[:, None])
            next_q[ix, k, 2] += r.normal(size=count) * (0.93 - 0.76 * t) * scale * (action < 0.73)
            # Move neighbouring nodes together and occasionally move all of them.
            group = ~local
            next_q[group, :, :2] += delta[group, None, :]
            pair = (action >= 0.73) & (action < 0.87)
            edge = r.integers(0, len(self.a), size=count)
            jj = ix[pair]
            next_q[pair, :, :2] = q[pair, :, :2]
            next_q[jj, self.a[edge[pair]], :2] += delta[pair]
            next_q[jj, self.b[edge[pair]], :2] += delta[pair]
            # Jumps give alternative branches a chance to pass one another.
            swap = action > 0.94
            h = r.integers(2, self.n, size=count)
            l = r.integers(2, self.n, size=count)
            jj = ix[swap]
            next_q[jj, h[swap]] = q[jj, l[swap]]
            next_q[jj, l[swap]] = q[jj, h[swap]]
            next_e = sum(self.terms(next_q).values())
            accept = next_e < energy - np.log(r.random(count)) * 11.0 * (0.004**t)
            q[accept] = next_q[accept]
            energy[accept] = next_e[accept]
            hit = energy < score
            best[hit] = q[hit]
            score[hit] = energy[hit]
        best[:, :, :2] = np.rint(best[:, :, :2])
        final = self.terms(best)
        costs = sum(final.values())
        winner = costs.argmin()
        parts = {k: round(float(v[winner]), 4) for k, v in final.items()}
        return Layout(self.g, best[winner].astype(float), float(costs[winner]), parts)
