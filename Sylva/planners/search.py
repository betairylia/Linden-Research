"""Discrete search over room assignments, circulation graphs and point sets."""

from itertools import combinations, permutations, product
from math import ceil

import numpy as np
from scipy.spatial.distance import cdist

from schema import Layout, Pod


def partitions(program):
    """Label rooms in first-appearance order so we visit each partition once."""
    for labels in product(range(4), repeat=len(program.tasks)):
        if any(v > max(labels[:i], default=-1) + 1 for i, v in enumerate(labels)):
            continue
        owners = dict(zip(program.tasks, labels))
        if any(owners[a] != owners[b] for a, b in program.pairs):
            continue
        groups = tuple(tuple(t for t in program.tasks if owners[t] == i) for i in range(max(labels) + 1))
        if len(groups) >= 2 and all(len(g) <= 3 for g in groups):
            yield groups


def itineraries(groups):
    """All rooted spanning trees in parent-first order, plus a three-room loop."""
    n = len(groups)
    seen = set()
    for order in permutations(range(1, n)):
        indices = (0,) + order
        for parents in product(*(range(i) for i in range(1, n))):
            edges = tuple((p, i) for i, p in enumerate(parents, 1))
            graph = frozenset((indices[p], indices[i]) for p, i in edges)
            if graph not in seen:
                seen.add(graph)
                yield tuple(groups[i] for i in indices), edges
    if n == 3:
        yield groups, ((0, 1), (0, 2), (1, 2))


def loads(program, groups, edges):
    """Each tree edge carries all trips across its cut. A loop offers direct trips."""
    owners = {task: i for i, group in enumerate(groups) for task in group}
    trips = [(owners[a], owners[b], weight) for a, b, weight in program.relations]
    total = sum(w for _, _, w in trips) or 1
    for i, j in edges:
        if len(edges) == len(groups):
            flow = sum(w for a, b, w in trips if {a, b} == {i, j})
        else:
            side = {j}
            for a, b in edges:
                if a in side:
                    side.add(b)
            flow = sum(w for a, b, w in trips if (a in side) != (b in side))
        yield (i, j), flow / total


def sharing_cost(groups, pressure):
    """Allow compact rooms when traffic savings justify the shared floor."""
    cost = 0.0
    for group in groups:
        for a, b in combinations(group, 2):
            # Bed privacy and separation of hot work from the counter.
            cost += pressure
            if "bed" in (a, b) or {a, b} == {"counter", "forge"}:
                cost += 20.0
    return cost


def sampling(site, rng, count):
    """An irregular low-discrepancy point set, augmented with actual anchors."""
    phase = rng.random(2)
    seq = np.arange(count)[:, None] * np.array([0.754877666, 0.569840291])
    xy = 25.0 + 205.0 * ((phase + seq) % 1.0)
    if site.anchors:
        xy = np.vstack((xy, site.anchors))
    clear = site.field[tuple(np.rint(xy).astype(int).T)]
    valid = (clear >= 23) & (cdist(xy, [site.lift])[:, 0] >= 40)
    return np.vstack((xy[valid], site.lift))


def visibility(xy, dist, field):
    """Straight links only. A 10-voxel test radius includes sampling error."""
    i, j = np.where(np.triu((dist >= 40) & (dist <= 108)))
    a, delta = xy[i], xy[j] - xy[i]
    clear = np.ones(len(i), dtype=bool)
    for t in np.arange(1, 32) / 32:
        x, y = np.rint(a + delta * t).astype(int).T
        clear &= field[x, y] >= 10
    links = np.zeros(dist.shape, dtype=bool)
    links[i, j] = links[j, i] = clear
    return links


def cross(a, b, c):
    x, y = (b - a).T
    u, v = (c - a).T
    return x * v - y * u


def geometry(xy, d, nodes, radii, edges, new_edges):
    """Check only conflicts introduced by the last placement."""
    last = max(nodes)
    ok = np.ones(len(nodes[last]), dtype=bool)
    for i, j in edges:
        a, b = nodes[i], nodes[j]
        for k, c in nodes.items():
            if k in (i, j) or (k != last and j != last):
                continue
            # Distance from third room to the interior of this span.
            ab, ac, bc = d[a, b], d[a, c], d[b, c]
            along = (ac**2 + ab**2 - bc**2) / (2 * ab)
            ok &= (along <= 0) | (along >= ab) | (ac**2 - along**2 >= (radii[k] + 9) ** 2)
        for u, v in new_edges:
            if (i, j) >= (u, v) and j == last:
                continue
            common = {i, j} & {u, v}
            if common:
                pivot = nodes[next(iter(common))]
                f, g = (nodes[t] for t in sorted({i, j} ^ {u, v}))
                # Keep separate openings, at least 53 degrees apart.
                ok &= d[f, g] ** 2 >= d[pivot, f] ** 2 + d[pivot, g] ** 2 - 1.2 * d[pivot, f] * d[pivot, g]
            else:
                A, B, C, D = xy[a], xy[b], xy[nodes[u]], xy[nodes[v]]
                ok &= (cross(A, B, C) * cross(A, B, D) >= 0) | (cross(C, D, A) * cross(C, D, B) >= 0)
    return ok


class Search:
    def __init__(self, site, xy, pressure):
        self.xy = xy
        self.d = cdist(xy, xy)
        self.links = visibility(xy, self.d, site.field)
        self.clear = site.field[tuple(np.rint(xy).astype(int).T)]
        self.visited = 0
        self.graphs = 0
        # Ordinary builds prefer existing supports. Growing branches can carry
        # rooms out towards the light, with space left around the roof.
        anchor = cdist(xy, site.anchors or [site.lift]).min(axis=1)
        if site.co:
            trunk = cdist(xy, [s[:2] for s in site.stems]).min(axis=1)
            self.cost = 0.22 * abs(trunk - 72) - 0.16 * np.minimum(self.clear, 53)
        else:
            self.cost = 0.23 * anchor
        self.cost += 0.36 * np.maximum(0.0, 72 - xy[:, 1])
        self.view = xy[:, 0] + 0.3 * xy[:, 1]
        self.pressure = pressure

    def solve(self, program, groups, edges, radii):
        """Keep the cheapest 320 partial assignments at each depth per graph."""
        self.graphs += 1
        flow = dict(loads(program, groups, edges))
        flow[-1, 0] = 0.28
        nodes = {-1: np.array([-1])}
        cost = np.array([sharing_cost(groups, self.pressure)])
        active = []
        for j in range(len(groups)):
            new_edges = [(a, b) for a, b in flow if b == j]
            valid = self.clear[None, :] >= radii[j] + 4
            for k, old in nodes.items():
                valid = valid & (self.d[old] >= radii[k] + radii[j] + 8)
            for i, _ in new_edges:
                valid &= self.links[nodes[i]]
            rows, points = np.where(valid)
            if not len(points):
                return None
            self.visited += len(points)
            nodes = {i: n[rows] for i, n in nodes.items()}
            nodes[j] = points
            active.extend(new_edges)
            ok = geometry(self.xy, self.d, nodes, radii, active, new_edges)
            if not ok.any():
                return None
            score = cost[rows] + self.cost[points]
            for i, _ in new_edges:
                distance = self.d[nodes[i], points]
                gap = distance - radii[i] - radii[j]
                score += 1.12 * flow[i, j] * distance + 0.23 * gap
            for k in range(j):
                overlap = radii[j] + radii[k] - abs(self.view[points] - self.view[nodes[k]])
                score += 0.18 * np.maximum(0.0, overlap)
            keep = np.flatnonzero(ok)
            if len(keep) > 320:
                keep = keep[np.argpartition(score[keep], 319)[:320]]
            cost = score[keep]
            nodes = {i: n[keep] for i, n in nodes.items()}
        best = cost.argmin()
        indices = [nodes[i][best] for i in range(len(groups))]
        return float(cost[best]), self.xy[indices], [(-1, 0), *edges]


def plan(site, program, seed):
    rng = np.random.default_rng([seed, 345])
    # A family of steep roofs swept by the same wind, above broad square eaves.
    wind = rng.uniform(-0.9, 0.9) + rng.choice([0.0, np.pi])
    lean = np.array([np.cos(wind), np.sin(wind)])
    power = float(rng.uniform(2.65, 3.5))
    pressure = np.random.default_rng([seed, 345, 1]).uniform(5, 31)
    for attempt, count in enumerate((640, 1200)):
        search = Search(site, sampling(site, rng, count), pressure)
        best = None
        sizes = {1: 21, 2: 24, 3: 28} if not attempt else {1: 19, 2: 22, 3: 26}
        for partition in partitions(program):
            for groups, edges in itineraries(partition):
                actual = [sizes[len(g)] for g in groups]
                # Circumscribe the superellipse for both bridge and site checks.
                radii = {i: ceil(r * 2 ** (0.5 - 1 / power)) for i, r in enumerate(actual)}
                radii[-1] = 13
                result = search.solve(program, groups, edges, radii)
                if result and (best is None or result[0] < best[0]):
                    best = (*result, groups, actual)
        if best:
            break
    if best is None:
        raise ValueError("Search exhausted both point sets without a clear bridge graph")
    score, xy, edges, groups, actual = best
    pods = []
    tower = max(range(len(groups)), key=lambda i: (len(groups[i]), i))
    for i, (pos, group, r) in enumerate(zip(xy, groups, actual)):
        main = i == tower
        roof = "spire" if main else ("hood" if i == 0 else "petal")
        rise = (1 if site.co else 2) if main else int(i == 0)
        off = tuple(map(float, lean * (7 if main else 4)))
        pods.append(Pod(*map(float, pos), r, group, roof, rise, power, off))
    return Layout(
        pods,
        edges,
        {
            "graphs": search.graphs,
            "points": len(search.xy) - 1,
            "expanded": search.visited,
            "score": round(score, 3),
            "sharing_pressure": round(search.pressure, 2),
            "retry": attempt,
        },
    )
