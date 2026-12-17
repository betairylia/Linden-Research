"""Clearance-constrained deck routing and independent readback tests."""

import numpy as np
from scipy.ndimage import minimum_filter, distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from environment import X, Y


def graph(cost, diagonal):
    """8-way for construction, stricter 4-way for the walk test."""
    cells = np.arange(cost.size).reshape(cost.shape)
    rows, cols, values = [], [], []
    for dx, dy in [(1, 0), (0, 1)] + ([(1, 1), (1, -1)] if diagonal else []):
        a = cells[: 256 - dx, max(0, -dy) : min(256, 256 - dy)]
        b = a + dx * 256 + dy
        c = cost.ravel()
        ok = (c[a] > 0) & (c[b] > 0)
        rows.append(a[ok])
        cols.append(b[ok])
        values.append((c[a[ok]] + c[b[ok]]) * 0.5 * np.hypot(dx, dy))
    return csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(65536, 65536)
    )


def raster(points):
    out = []
    for a, b in zip(points, points[1:]):
        out.extend(np.linspace(a, b, 2 + int(np.linalg.norm(np.subtract(a, b)) * 1.8)))
    return np.array(out).round().astype(int)


def connect(site, layout):
    centers = [(round(p.x), round(p.y)) for p in layout.pods] + [site.lift]
    routes = []
    for i, j in layout.edges:
        field = site.field.copy()
        for k, p in enumerate(layout.pods):
            if k not in (i, j):
                field = np.minimum(field, np.hypot(X - p.x, Y - p.y) - p.r - 3)
        if -1 not in (i, j):
            field = np.minimum(field, np.hypot(X - site.lift[0], Y - site.lift[1]) - 13)
        a, b = centers[i], centers[j]
        pts = [a, b]
        if field[tuple(raster(pts).T)].min() < 10:
            # A third house may share a hallway if no independent route exists.
            for attempt, clear in enumerate((field, site.field)):
                cost = np.where(clear >= 9, 1 + 0.012 * np.maximum(0, 17 - clear) ** 2, 0.0)
                u, v = [x * 256 + y for x, y in pts]
                dist, pred = dijkstra(graph(cost, True), directed=False, indices=u, return_predecessors=True)
                if np.isfinite(dist[v]):
                    break
            else:
                raise ValueError("Bridge has no passage")
            rev = [b]
            while v != u:
                v = pred[v]
                rev.append(divmod(int(v), 256))
            pts = [a]
            while len(rev) > 1:
                for idx, q in enumerate(rev[:-1]):
                    if clear[tuple(raster([pts[-1], q]).T)].min() >= 8:
                        pts.append(q)
                        rev = rev[: idx + 1]
                        break
                else:
                    raise ValueError("Route reduction")
        routes.append(dict(edge=[i, j], points=pts))
    return routes


def disk_line(points):
    mask = np.ones((256, 256), bool)
    mask[tuple(raster(points).T)] = False
    return distance_transform_edt(mask)


def walk(a, site, places, program, width=8):
    z = site.z
    # Require full sole support, full headroom and no stepping over the counter.
    free = (a[:, :, z] != 0) & ~a[:, :, z + 1 : z + 15].any(axis=2)
    valid = minimum_filter(free, size=width, mode="constant", cval=0)
    start = site.lift
    if not valid[start]:
        raise ValueError("Lift exit obstructed")
    labels = ["lift"] + list(program.tasks)
    goals = [start] + [tuple(places[t]["access"]) for t in program.tasks]
    ids = np.array([x * 256 + y for x, y in goals])
    d, pred = dijkstra(
        graph(valid.astype(float), False), directed=False, indices=ids, return_predecessors=True
    )
    path = d[:, ids]

    def steps(v):
        return int(v) if np.isfinite(v) else None

    entry = {name: steps(length) for name, length in zip(labels[1:], path[0, 1:])}
    workflow = []
    for x, y, weight in program.relations:
        i = labels.index(x)
        j = labels.index(y)
        n = steps(path[i, j])
        pts = []
        if n is not None:
            v = ids[j]
            while v != ids[i]:
                pts.append(divmod(int(v), 256))
                v = pred[i, v]
            pts.append(goals[i])
        workflow.append(dict(src=x, dst=y, steps=n, weight=weight, points=pts[::-1]))
    return dict(entry=entry, workflow=workflow, passed=all(v is not None for v in entry.values()))
