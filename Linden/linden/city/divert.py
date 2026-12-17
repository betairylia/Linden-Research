"""Ease a branch around an obstruction after the path is sampled.

Move the nearby forks with it using distance *along* the wood. All joints
still have one position, fixed roots and house bearings stay where they were.
Run before new buds, load transfer, radius allocation and bark.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..volume import norm


def headings(n=44):
    j = np.arange(n)
    t = j * 2.399963229728653
    h = 1.0 - (j + 0.5) * 2.0 / n
    r = np.sqrt(1.0 - h * h)
    return np.vstack([np.eye(3), -np.eye(3), np.c_[np.cos(t) * r, np.sin(t) * r, h]])


def bend(frame, pins, *, gap=13.0, iterations=8):
    p = frame.xyz
    links = np.array(frame.links)
    fixed = np.r_[frame.roots, np.concatenate(pins)].astype(int)
    initial = p[fixed].copy()
    a, b = links.T
    span = norm(p[b] - p[a])
    graph = csr_matrix((span, (a, b)), shape=(len(p), len(p)))
    s = np.linspace(0.0, 1.0, 7)[None, None, :, None]

    def minimum(x):
        # Six intervals per segment. The full bark is also inspected
        # independently after drawing, before the city overlay.
        q = x[:, :, 0, None, :] * (1.0 - s) + x[:, :, 1, None, :] * s
        return frame.block.sample(q.reshape(-1, 3)).reshape(q.shape[:-1]).min(axis=2)

    free = minimum(p[links][None])[0]
    before = float(free.min())
    steps = []
    skip = np.zeros(len(free), bool)
    for _ in range(iterations):
        k = int(np.where(skip, np.inf, free).argmin())
        if skip[k] or free[k] >= gap:
            break
        at = np.argmin(frame.block.sample(p[links[k]]))
        node = links[k, at]
        distance = dijkstra(graph, directed=False, indices=node, limit=175.0)
        radius = np.clip(0.9 * distance[fixed].min(), 63.0, 164.0)
        factor = (1.0 - np.minimum(1.0, distance / radius) ** 2) ** 2
        factor[fixed] = 0.0
        touch = np.any(factor[links] > 0, axis=1)
        if not touch[k]:
            skip[k] = True
            continue
        edges = links[touch]
        u = p[edges]
        delta = factor[edges]
        offsets = (
            headings()[:, None, :] * np.array([9.0, 16.0, 23.0, 32.0, 46.0, 61.0])[None, :, None]
        ).reshape(-1, 3)
        candidates = u[None] + offsets[:, None, None, :] * delta[None, :, :, None]
        clearance = minimum(candidates)
        # Try slight bends first, and avoid a sharp kink or a collapsed
        # segment near a fixed fork. Never settle for a new penetration.
        strain = norm(candidates[:, :, 1] - candidates[:, :, 0]) / span[touch]
        change = np.max(abs(strain - 1.0), axis=1)
        need = np.maximum(gap - clearance, 0.0)
        score = need.max(1) + 0.57 * need.mean(1) + 0.04 * norm(offsets) + 2.8 * change
        score[change > 0.43] = np.inf
        previous = np.maximum(gap - free[touch], 0.0)
        j = int(score.argmin())
        if score[j] >= previous.max() + 0.57 * previous.mean():
            skip[k] = True
            continue
        steps.append(
            dict(
                node=int(node),
                position=p[node].tolist(),
                distance=float(radius),
                low=float(free[k]),
                offset=offsets[j].tolist(),
                count=int(touch.sum()),
            )
        )
        p += factor[:, None] * offsets[j]
        free[touch] = clearance[j]
    if not np.array_equal(p[fixed], initial):
        raise ValueError("Moved anchor")
    frame.positions = list(p)
    return dict(before=before, after=float(free.min()), steps=steps)
