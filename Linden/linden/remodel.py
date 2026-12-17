"""A local graph edit in a furnished shop, preserving the entire host."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy import ndimage as nd

from .fixtures import instance, stamp
from .operate import audit, walking_surface, FLOOR
from .passage import walk
from .volume import N, norm, polar, Canvas


def distances(world, start):
    """Number of actual footsteps on this floor, including any detour."""
    result = walk(world, start, materials=FLOOR)
    parents = result.parent
    steps = (parents != np.arange(len(parents))).astype(int)
    while np.any(parents):
        steps += steps[parents]
        parents = parents[parents]
    out = np.full((N, N), np.inf)
    level = result.xyz[:, 2] == start[2]
    out[tuple(result.xyz[level, :2].T)] = steps[level]
    return out


def candidates(b, graph, which, empty, ground, *, attempts=8000):
    """Sample actual reachable floor points with many free orientations.

    A sparse quadrature of the oriented furniture footprint shortlists
    poses. Its full occupancy is checked at stamping, then all paths are
    checked again with the placed asset.
    """
    z = b.plan.z
    current = b.details["work"]["anchors"]
    slot = current[which]
    neighbors = []
    for edge, length in zip(graph.edges, graph.rest()):
        i, j = edge
        if which in edge:
            neighbors.append((i + j - which, length))
    if not neighbors:
        raise ValueError("A hanging node has no interaction to serve")
    f = graph.furniture[which]
    clear = (
        b.core[:, :, z] & np.isin(empty.a[:, :, z], FLOOR) & ~empty.a[:, :, z + 1 : z + f.height + 1].any(2)
    )
    feet = []
    occupied = np.zeros((N, N), bool)
    for i, a in enumerate(current):
        if i == which:
            continue
        feet.append(a["stand"][:2])
        if i:
            sl, mask, _, _ = instance(a["socket"], a["look"], a["size"])
            clear[sl[:2]] &= ~mask
            occupied[sl[:2]] |= mask
    point = np.zeros_like(clear)
    point[tuple(np.asarray(feet).T)] = True
    gap = nd.distance_transform_edt(~point)
    clear &= gap > 4
    accessible = b.core[:, :, z] & (gap > 16) & (nd.distance_transform_edt(~occupied) > 3)
    # Existing travel costs can be optimistic since the crate itself is absent.
    errors = np.zeros_like(gap)
    for i, rest in neighbors:
        step = distances(ground, current[i]["stand"])
        errors += (step - rest) ** 2
        accessible &= np.isfinite(step)
    pts = np.column_stack(np.nonzero(accessible))
    if not len(pts):
        return
    rng = np.random.default_rng([b.plan.seed, 713, which])
    err = errors[tuple(pts.T)]
    choices = rng.choice(
        len(pts), attempts, p=(0.07 + np.exp(-err / 2200)) / (0.07 + np.exp(-err / 2200)).sum()
    )
    stands = pts[choices]
    forward = polar(rng.uniform(-np.pi, np.pi, attempts))
    across = np.column_stack([forward[:, 1], -forward[:, 0]])
    reach = stands + forward * (f.back + 6)
    # Reject corners that touch the earlier installation before exact voxel checks.
    d = nd.distance_transform_edt(clear)
    x, y = np.meshgrid(np.linspace(-f.half, f.half, 6), np.linspace(-f.back, f.back, 4))
    q = (
        reach[:, None]
        + forward[:, None] * y.ravel()[None, :, None]
        + across[:, None] * x.ravel()[None, :, None]
    )
    x, y = np.clip(np.rint(q).astype(int), 0, N - 1).transpose(2, 0, 1)
    thick = d[x, y].min(1)
    near = norm(stands[:, None, :] - np.asarray(feet)[None]).min(1)
    key = err[choices] + 2 * np.maximum(0, 24 - near) ** 2 + 2 * np.maximum(0, 4 - thick) ** 2
    key += 0.0007 * norm(stands - np.array(slot["stand"][:2])) ** 2
    ids = np.flatnonzero(thick > 0)
    for k in ids[np.argsort(key[ids])]:
        r = dict(
            slot,
            look=forward[k].round(7).tolist(),
            stand=[*stands[k].tolist(), z],
            socket=[*reach[k].round(4).tolist(), z + 1],
        )
        sl, mask, _, _ = instance(r["socket"], r["look"], r["size"])
        if clear[sl[:2]][mask].all():
            yield r


def screened(trials, graph, which, ground, anchors, *, limit):
    """Check the occupied aisle before spending a full installation audit.

    The empty aisle can be a shortcut through the very place a crate will
    occupy. Rank with the installed solids, on all incident routes. Other
    interactions are tested by the subsequent complete audit.
    """
    edges = [(i + j - which, d) for (i, j), d in zip(graph.edges, graph.rest()) if which in (i, j)]
    lanes = np.zeros((N, N), bool)
    for i, j in graph.edges:
        if which in (i, j):
            continue
        route = walk(ground, anchors[i]["stand"], materials=FLOOR)
        end, dist = route.nearest(anchors[j]["stand"])
        if dist == 0:
            lanes[tuple(route.path(end)[:, :2].T)] = True
    near = nd.distance_transform_edt(~lanes) <= 3 if lanes.any() else lanes
    pending = []
    for k, pose in enumerate(trials, 1):
        if k > limit:
            break
        sl, mask, prefab = stamp(pose)
        view = ground.a[sl]
        cells = view[mask]
        if cells.any():
            continue
        view[mask] = np.where(prefab, 254, 0)
        result = walk(ground, pose["stand"], materials=FLOOR)
        view[mask] = 0
        score = 0.0
        for j, target in edges:
            found, dist = result.nearest(anchors[j]["stand"])
            if dist > 0:
                score = np.inf
                break
            score += (len(result.path(found)) - 1 - target) ** 2
        if not np.isfinite(score):
            continue
        # Bias against erasing an existing aisle. Its shortest path can
        # change sides, so still admit this pose if other solutions fail.
        obstructions = np.count_nonzero(near[sl[:2]][mask] & (prefab != 0).any(axis=1))
        score += 64 * obstructions
        if score <= 4:
            yield pose, k
        else:
            pending.append((score, k, pose))
    for _, k, pose in sorted(pending):
        yield pose, k


def relocate(b, graph, which, *, paths=True, budget=16, screen=0):
    """Return a changed instance. Refuse to move stacks or integral architecture."""
    current = b.details["work"]
    if not 0 < which < len(current["anchors"]) or current["anchors"][which]["role"] == "Furnace":
        raise ValueError("Expected movable furniture")
    if list(graph.nodes) != list(current["graph"]["nodes"]) or list(graph.ids) != list(
        current["graph"]["ids"]
    ):
        raise ValueError("Keep node identities for local edits")
    slot = current["anchors"][which]
    base = Canvas(b.canvas.a.copy())
    sl, mask, ink = stamp(slot)
    if not np.array_equal(ink, base.a[sl][mask]):
        raise ValueError("The old installation is obstructed or damaged")
    base.a[sl][mask] = 0
    ground = walking_surface(b)
    ground.a[sl][mask] = 0
    details = deepcopy(b.details)
    match = replace(b, canvas=base, details=details)
    work = details["work"]
    work["graph"] = graph.as_dict()
    # The old search scores and attachment estimate refer to the original placement.
    work["original_fit"] = {k: work.pop(k) for k in ("terms", "score", "adjustments") if k in work}
    work["adjustments"] = []
    best = None
    initial = candidates(b, graph, which, base, ground)
    pool = (
        screened(initial, graph, which, ground, current["anchors"], limit=screen)
        if screen
        else ((pose, k) for k, pose in enumerate(initial, 1))
    )
    for trial, (r, proposal) in enumerate(pool, 1):
        if trial > budget:
            break
        work["anchors"][which] = r
        area, select, sample = stamp(r)
        assert not base.a[area][select].any()
        base.a[area][select] = sample
        result = audit(match, paths=paths)
        base.a[area][select] = 0
        if not result["complete"] or not result["street"]["reached"]:
            continue
        cost = sum((t["steps"] - t["preferred"]) ** 2 for t in result["edges"] if which in (t["a"], t["b"]))
        if screen:
            old = {(e["a"], e["b"]): e["steps"] for e in b.details["audit"]["edges"]}
            for t in result["edges"]:
                pair = t["a"], t["b"]
                if which not in pair and pair in old:
                    cost += 4 * max(0, t["steps"] - old[pair]) ** 2
        if best is None or cost < best[0]:
            best = (cost, r, result, trial, proposal)
        if cost <= 4:
            break
    if best is None:
        raise ValueError("Could not refit the item on the preserved floor")
    cost, record, result, trial, proposal = best
    area, select, sample = stamp(record)
    base.a[area][select] = sample
    work["anchors"][which] = record
    details["edit"] = dict(
        which=which,
        before=slot,
        trial=trial,
        budget=budget,
        screen=screen,
        proposal=proposal,
        steps_squared=float(cost),
    )
    details["audit"] = result
    return match
