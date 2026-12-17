"""Turn the verified standing positions into a bidirectional footpath graph.

The flood records one predecessor. For playing or rerouting we also need
non-tree edges, in particular doors at both ends of a shopping arcade.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from ..ferry import WALKABLE
from ..passage import walk

# These must agree with the travel audit. The four slots also appear in
# the field guide, in the order west, east, south, north.
RADIUS = 3
HEIGHT = 18
RISE = 2
REQUIRED = ("Landing", "Mint", "Scriptorium", "Hothouse", "Belfry")


def overhead(w, p, up):
    # Each standing pose has full headroom on its own. The only new
    # vertical space crossed by a step is above the lower endpoint.
    x, y = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1]
    disk = np.stack([x, y], axis=-1)[x * x + y * y <= RADIUS * RADIUS]
    delta = np.c_[disk, np.full(len(disk), HEIGHT + 1)]
    clear = np.ones(len(p), bool)
    for h in range(RISE):
        ids = np.flatnonzero((up > h) & clear)
        for j in range(0, len(ids), 16000):
            rows = ids[j : j + 16000]
            q = p[rows, None] + delta + [0, 0, h]
            clear[rows] = ~w.sample(q).reshape(len(rows), -1).any(axis=1)
    return clear


@dataclass
class Footpaths:
    size: int
    points: np.ndarray
    keys: np.ndarray
    steps: np.ndarray
    graph: csr_matrix

    @classmethod
    def roads(cls, w, reachable):
        n = w.size
        points = reachable.xyz
        keys = np.ravel_multi_index(points.T, (n,) * 3)
        order = np.argsort(keys)
        p = points[order]
        keys = keys[order]
        count = len(keys)
        if not count:
            raise ValueError("Empty street")
        steps = np.full((count, 4), -1, np.int32)
        for j, diff in enumerate([n * n, n]):
            # On adjacent columns two standing heights can agree within
            # two voxels at most once. A second floor needs full headroom.
            other = keys + diff
            dst = np.searchsorted(keys, other - RISE)
            src = np.flatnonzero(dst < count)
            dst = dst[src]
            ok = keys[dst] <= other[src] + RISE
            src, dst = src[ok], dst[ok]
            ids = np.flatnonzero(p[src, 2] != p[dst, 2])
            u, v = src[ids], dst[ids]
            delta = p[u, 2] - p[v, 2]
            lower = np.where(delta < 0, u, v)
            possible = overhead(w, p[lower], abs(delta))
            active = np.ones(len(src), bool)
            active[ids] = possible
            src, dst = src[active], dst[active]
            steps[src, 2 * j + 1] = dst
            steps[dst, 2 * j] = src
        active = steps >= 0
        starts = np.r_[0, active.sum(axis=1).cumsum()].astype("i4")
        edges = steps[active]
        graph = csr_matrix((np.ones(len(edges), np.uint8), edges, starts), shape=(count, count))
        return cls(n, p, keys, steps, graph)

    def at(self, xyz):
        key = np.ravel_multi_index(np.atleast_2d(xyz).T, (self.size,) * 3)
        i = np.searchsorted(self.keys, key)
        if i.max() >= len(self.keys) or not np.array_equal(self.keys[i], key):
            raise ValueError("Unknown standing point")
        return i

    def from_id(self, k):
        order, parent = breadth_first_order(self.graph, int(k), directed=True, return_predecessors=True)
        if len(order) != len(self.points):
            raise ValueError("Incomplete footpath graph")
        parent[k] = k
        return parent

    @staticmethod
    def route(parent, k):
        pos = [int(k)]
        while parent[k] != k:
            k = parent[k]
            if k < 0:
                raise ValueError("No route")
            pos.append(int(k))
        return np.array(pos[::-1], np.int32)

    def check(self, r):
        """Compare every single distance to a separate volumetric flood."""
        idx = self.at(r.xyz[0])[0]
        bfs = self.from_id(idx)
        back = depth(bfs)
        if len(r.xyz) != len(self.points):
            raise ValueError("Different set of standing points")
        volume = depth(r.parent)
        order = self.at(r.xyz)
        mismatch = back[order] != volume
        if mismatch.any():
            raise ValueError(f"Changed {mismatch.sum()} distances")
        return int(len(r.xyz))


def depth(parent):
    up = parent.astype("i4")
    dist = (np.arange(len(up)) != up).astype("i4")
    # Doubling the number of known ancestors also doubles the known sum.
    for _ in range(int(np.ceil(np.log2(len(parent)))) + 1):
        ancestor = up[up]
        if np.array_equal(up, ancestor):
            return dist
        dist += dist[up]
        up = ancestor
    raise ValueError("Cycle in parent array")


def visits(cost):
    return [
        (int(sum(cost[a, b] for a, b in zip(p, p[1:]))), p)
        for middle in permutations([1, 2, 3])
        for p in [(0, *middle, 4)]
    ]


def tour(town, *, verify=False):
    audit, reachable = town.audit(trees=True)
    if audit["missing"] or audit["changed"]:
        raise ValueError("Cannot play an unfinished city")
    g = town.map.graph
    required = [g.uses.index(k) for k in REQUIRED]
    # Routes start at the actual installed positions, not district centers.
    kiosks = [town.worker(i) for i in required]
    work = np.array([k.stand for k in kiosks])
    poses = Footpaths.roads(town.stage, reachable)
    marks = poses.at(work)
    routes = {}
    full = np.zeros((5, 5), int)
    nchecked = poses.check(reachable)
    for i, at in enumerate(marks):
        parent = poses.from_id(at)
        for j, k in enumerate(marks):
            path = poses.route(parent, k)
            full[i, j] = len(path) - 1
            routes[i, j] = path
        if i and verify:
            r = walk(town.stage, work[i], materials=WALKABLE)
            nchecked += poses.check(r)
    if not np.array_equal(full, full.T):
        raise ValueError("Asymmetric steps")
    hops = g.steps[np.ix_(required, required)].astype(int)
    order = visits(hops)
    trials = visits(full)
    table = [dict(route=list(b), hops=a, steps=n) for (a, b), (n, c) in zip(order, trials, strict=True)]
    best = min(table, key=lambda a: a["steps"])
    short = min(table, key=lambda a: a["hops"])
    return (
        poses,
        routes,
        dict(
            seed=g.seed,
            nodes=required,
            items=[k.item for k in kiosks],
            hits=nchecked,
            stances=len(poses.points),
            edges=poses.graph.nnz // 2,
            places=work.tolist(),
            distances=full.tolist(),
            hops=hops.tolist(),
            alternatives=table,
            best=best,
            by_hops=short,
        ),
    )
