"""Keep crossing streets distinct in space, with a bounded rise on both decks.

Use directed distance bounds between levels, including negative bounds for
the clearance from one span to another. Only curves in conflict receive
interior knots. All other roads contribute a single bound between landings.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import NegativeCycleError, floyd_warshall
from scipy.spatial import cKDTree

from ..volume import norm

WIDTH = 62.0
CLEAR = 84.0
STEP = 13.0
LEVEL = 11.0


def crossings(roads, edges):
    xy = [r.points[::8, :2] for r in roads]
    low = np.array([q.min(axis=0) for q in xy])
    high = np.array([q.max(axis=0) for q in xy])
    i, j = np.triu_indices(len(roads), 1)
    near = (low[i] <= high[j] + WIDTH + 11).all(1) & (low[j] <= high[i] + WIDTH + 11).all(1)
    a, b = edges[i].T
    c, d = edges[j].T
    near &= (a != c) & (a != d) & (b != c) & (b != d)
    for u, v in zip(i[near], j[near]):
        distance = cKDTree(xy[v]).query(xy[u], distance_upper_bound=WIDTH + 8.0)[0]
        if np.min(distance) < WIDTH + 8.0:
            yield int(u), int(v)


def bounds(roads, edges, n, contacts):
    # Use the full horizontal arclength. The first and last eleven units
    # of each street remain level with their two landings.
    idx = {}
    for j in sorted({k for pair in contacts for k in pair}):
        r = roads[j]
        s = np.linspace(LEVEL, r.length - LEVEL, max(5, 1 + int(np.ceil((r.length - 2 * LEVEL) / STEP))))
        ids = np.r_[edges[j, 0], np.arange(n, n + len(s) - 2), edges[j, 1]]
        idx[j] = s, ids
        n += len(s) - 2
    gap = np.full((n, n), np.inf)
    for j, r in enumerate(roads):
        s, at = idx.get(j, (np.array([LEVEL, r.length - LEVEL]), edges[j]))
        # Reserve a little slope for rounding the terminal levels.
        limit = 0.476 * np.diff(s)
        gap[at[:-1], at[1:]] = limit
        gap[at[1:], at[:-1]] = limit
    return gap, idx


def profile(roads, edges, sites):
    pairs = list(crossings(roads, edges))
    if not pairs:
        return sites, roads, []
    bounds0, loc = bounds(roads, edges, len(sites), pairs)
    start = sites[:, 2].astype(float)
    ideal = np.zeros(len(bounds0))
    ideal[: len(start)] = start
    for i, (s, ids) in loc.items():
        ideal[ids[1:-1]] = roads[i].at(s[1:-1])[:, 2]
    touching = []
    for i, j in pairs:
        u, m = loc[i]
        v, n = loc[j]
        p = roads[i].at(u)[:, :2]
        q = roads[j].at(v)[:, :2]
        a, b = np.nonzero(norm(p[:, None] - q[None]) < WIDTH + STEP)
        touching.append((m[a], n[b]))
    best = None
    # Each pair has two possible vertical orders. A negative cycle means
    # the chosen order demands more height than the slopes can provide.
    for order in product((False, True), repeat=len(pairs)):
        gap = bounds0.copy()
        for reverse, (a, b) in zip(order, touching):
            if reverse:
                a, b = b, a
            gap[a, b] = -CLEAR
        try:
            d = floyd_warshall(gap, directed=True)
        except NegativeCycleError:
            continue
        upper = (ideal[:, None] + d).min(0)
        lower = (ideal[None, :] - d).max(1)
        h = 0.5 * (upper + lower)
        h += start[0] - h[0]
        shift = h - ideal
        cost = np.dot(shift, shift) + 8 * np.dot(shift[: len(start)], shift[: len(start)])
        if best is None or best[0] > cost:
            best = cost, h, order
    if best is None:
        raise ValueError("No vertical order can serve the two crossings")
    _, h, order = best
    changed = sites.copy()
    changed[:, 2] = np.rint(h[: len(sites)]).astype(int)
    out = []
    for j, (r, (a, b)) in enumerate(zip(roads, edges)):
        if j not in loc and not np.any(changed[[a, b]] != sites[[a, b]]):
            out.append(r)
            continue
        s, ids = loc.get(j, (np.array([LEVEL, r.length - LEVEL]), np.array([a, b])))
        y = h[ids].copy()
        y[[0, -1]] = changed[[a, b], 2]
        points = r.points.copy()
        z = np.interp(r.s, s, y)
        z = gaussian_filter1d(z, 2.9 / r.s[1], mode="nearest", truncate=3.5)
        points[:, 2] = z
        out.append(replace(r, points=points))
    report = []
    for reverse, (a, b) in zip(order, pairs):
        high, low = (b, a) if reverse else (a, b)
        u, v = out[high].points, out[low].points
        # Search over the whole pair, not just the closest two samples.
        close = cKDTree(u[:, :2]).sparse_distance_matrix(cKDTree(v[:, :2]), WIDTH, output_type="coo_matrix")
        clear = (u[close.row, 2] - v[close.col, 2]).min(initial=1e5)
        if clear < 69:
            raise ValueError(f"Only {clear:.1f} vertical clearance left")
        report.append(
            dict(
                upper=high,
                lower=low,
                clearance=round(float(clear), 2),
                min_3d=round(float(cKDTree(u).query(v)[0].min()), 3),
            )
        )
    return changed, out, report
