"""Arrange a weighted spring graph in continuous space. The tree pushes back."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from schema import Layout, Pod


def plan(site, program, seed):
    rng = np.random.default_rng([seed, 922])
    front, a, b, c = program.tasks
    if program.kind == "smith":
        groups = [(front,), (a, c), (b,)]
        if rng.random() < 0.35:
            groups = [(front,), (a, c, b)]
    elif program.kind == "inn":
        groups = [(front,), (b, c), (a, "chest")]
        if rng.random() < 0.45:
            groups.append(("flowers",))
    else:
        groups = [(front, c), (a, b)]
        if rng.random() < 0.6:
            groups = [(front,), (a, b), (c,)]
    n = len(groups)
    owners = {task: i for i, group in enumerate(groups) for task in group}
    links = {(-1, 0): 3.0}
    for src, dst, weight in program.relations:
        pair = tuple(sorted((owners[src], owners[dst])))
        if pair[0] != pair[1]:
            links[pair] = links.get(pair, 0) + weight
    if "flowers" in owners:
        links[owners[a], owners["flowers"]] = 1.0
    # Perturb the initial embedding, not the rules. Hard geometry is projected each step.
    radius = np.array([17 + 3 * len(g) + rng.integers(0, 6) for g in groups] + [13])
    force = np.stack(np.gradient(gaussian_filter(site.field, 2.0)), axis=-1)
    anchor = np.array(site.anchors)
    lo, hi = radius[:, None] + 6, 249 - radius[:, None]
    target = radius[:, None] + radius[None, :] + 13
    best = None
    for trial in range(24):
        xy = np.vstack((rng.uniform([41, 50], [217, 211], (n, 2)), site.lift))
        xy[0] = (rng.uniform(49, 206), rng.uniform(73, 118))
        if trial % 2 and len(anchor) >= n:
            xy[:n] = anchor[rng.choice(len(anchor), n, False)]
        for step in range(105):
            u, v = xy.round().astype(int).T
            dist = cdist(xy, xy)
            normals = (xy[:, None] - xy[None, :]) / np.maximum(dist[:, :, None], 0.01)
            move = (normals * np.maximum(0, target - dist)[:, :, None]).sum(axis=1) * 0.56
            grad = force[u, v]
            grad /= np.maximum(0.001, np.linalg.norm(grad, axis=1)[:, None])
            move += grad * np.maximum(0, radius + 7 - site.field[u, v])[:, None] * 0.98
            cool = max(0.0, 1 - step / 80)
            for (i, j), weight in links.items():
                f = normals[i, j] * (dist[i, j] - target[i, j] - 30 / weight) * 0.066 * cool
                move[i] -= f
                move[j] += f
            if len(anchor):
                snap = anchor[cdist(xy, anchor).argmin(axis=1)]
                move += (snap - xy) * cool * (0.018 if site.co else 0.082)
            xy = np.clip(xy + np.clip(move, -9, 9), lo, hi)
            xy[-1] = site.lift
        dist = cdist(xy, xy)
        if np.any((dist + np.eye(n + 1) * 999) < target - 3.9):
            continue
        if any(site.clear(*p) < r + 4 for p, r in zip(xy[:-1], radius)):
            continue
        cost = sum(weight * dist[i, j] for (i, j), weight in links.items())
        for i, j in links:
            u, v = np.linspace(xy[i], xy[j], 40).round().astype(int).T
            cost += np.maximum(0, 10 - site.field[u, v]).sum()
        if best is None or cost < best[0]:
            best = cost, xy, trial
        if best and trial >= 3:
            break
    if best is None:
        raise ValueError("Force relaxation jammed")
    cost, xy, trial = best
    pods = []
    for i, (tasks, r) in enumerate(zip(groups, radius)):
        apex = rng.uniform(-5.6, 5.6, 2)
        role = (
            "smith"
            if "forge" in tasks
            else "inn"
            if "bed" in tasks
            else "post"
            if "mail" in tasks
            else "hall"
        )
        shape = {"smith": "spire", "inn": "hood", "post": "petal", "hall": "bell"}[role]
        pods.append(
            Pod(*xy[i], int(r), tasks, shape, int(rng.integers(0, 2)), rng.uniform(2.1, 3.3), tuple(apex))
        )
    return Layout(
        pods, list(links), dict(score=cost, embedding=trial, steps=105, weights=list(links.values()))
    )
