"""Test the realized graph on the final voxels, including the installation."""

from __future__ import annotations
from collections import defaultdict
import numpy as np

from .passage import walk
from .fixtures import stamp
from .volume import Canvas


# Neither sockets, trees nor blooms can act as a makeshift step through a wall.
FLOOR = [*range(31, 61), 104, 105, 106, *range(201, 209)]


def inspect(canvas, r):
    sl, mask, prefab = stamp(r)
    solid = prefab != 0
    view = canvas.a[sl][mask]
    lost = int(np.count_nonzero(prefab[solid] != view[solid]))
    extra = int(np.count_nonzero(view[~solid]))
    # Trace from the eye to a target near waist height.
    start = np.array(r["stand"])
    eye = start + [0.0, 0.0, 13.0]
    pos = np.array(r["socket"])
    u, v = r["look"]
    top = r["size"][2]
    test = np.linspace(0.15, 1, 80)
    # A single authored target per asset, snapped to the installed surface.
    # This still works for an open water trough and gaps between crank handles.
    x, y = np.nonzero(mask)
    c, k = np.nonzero(solid)
    hits = np.column_stack((x[c] + sl[0].start, y[c] + sl[1].start, k + sl[2].start))
    ideal = pos + [-u * 2, -v * 2, min(10.0, 0.66 * top)]
    aim = hits[np.sum((hits - ideal) ** 2, axis=1).argmin()]
    pts = np.rint(eye + (aim - eye) * test[:, None]).astype(int)
    occupied = canvas.a[tuple(pts.T)] != 0
    distance = None
    if occupied.any():
        hit = pts[occupied][0]
        x, y, z = hit - pos
        if abs(x * v - y * u) < r["size"][0] / 2 and abs(x * u + y * v) < r["size"][1] / 2 and 0 <= z < top:
            distance = round(float(np.linalg.norm(hit - eye)), 2)
    return dict(lost=lost, extra=extra, sight=distance, aim=aim.tolist())


def walking_surface(b):
    # Re-tag occupied furniture for the walker because a wooden desk may
    # share materials with the staircase. Keep empty parts of the asset open.
    blocked = Canvas(b.canvas.a.copy())
    for r in b.details["work"]["anchors"][1:]:
        sl, mask, contents = stamp(r)
        fixture = blocked.a[sl]
        cells = fixture[mask]
        cells[contents != 0] = 254
        fixture[mask] = cells
    return blocked


def audit(b, *, paths=False):
    records = b.details["work"]
    spots = records["anchors"]
    nodes = [s["stand"] for s in spots]
    links = records["graph"]["edges"]
    target = records["graph"]["rest"]
    failed = {j["index"] for j in records["rejected"]}
    results = [inspect(b.canvas, r) for r in spots[1:]]
    blocked = walking_surface(b)
    # In a single open field a reachability pass can prove connectivity, but
    # each graph edge deserves its own shortest length for the detour audit.
    group = defaultdict(list)
    for k, (a, _) in enumerate(links):
        group[a].append(k)
    audit = []
    reachable = []
    for a, indices in group.items():
        go = walk(blocked, nodes[a], materials=FLOOR)
        lookup = np.full(b.canvas.a.shape[:2], -1, int)
        at = go.xyz[:, 2] == nodes[0][2]
        lookup[tuple(go.xyz[at, :2].T)] = np.flatnonzero(at)
        mapping = {tuple(pt): int(lookup[tuple(pt[:2])]) for pt in nodes if lookup[tuple(pt[:2])] >= 0}
        if a == 0:
            reachable = [tuple(pt) in mapping and j not in failed for j, pt in enumerate(nodes)]
        for k in indices:
            j = links[k][1]
            end = mapping.get(tuple(nodes[j]))
            p = go.path(end)
            valid = a not in failed and j not in failed and bool(len(p))
            direct = sum(abs(x - y) for x, y in zip(nodes[a], nodes[j]))
            row = dict(
                edge=k,
                a=a,
                b=j,
                reached=valid,
                steps=len(p) - 1 if valid else None,
                direct=direct,
                preferred=target[k],
                extra=len(p) - 1 - direct if valid else None,
            )
            if paths and valid:
                row["path"] = p.tolist()
            audit.append(row)
    external = None
    if "approach" in b.details:
        first = b.details["approach"][-1]
        go = walk(blocked, first, materials=FLOOR)
        i, dist = go.nearest(nodes[0])
        route = go.path(i)
        external = dict(
            reached=bool(dist == 0), steps=int(len(route) - 1), error=round(dist, 2) if len(route) else None
        )
        if paths:
            external["path"] = route.tolist()
    return dict(
        nodes=reachable,
        seats=results,
        edges=sorted(audit, key=lambda v: v["edge"]),
        street=external,
        complete=all(reachable)
        and all(v["reached"] for v in audit)
        and all(v["sight"] is not None and not v["lost"] and not v["extra"] for v in results),
    )
