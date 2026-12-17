"""Grow a branching waterside plant from the weights of the inhabited flowers."""

from __future__ import annotations

import numpy as np

from . import bell
from .design import Plan
from .shell import Building
from .volume import Canvas, N, C, polar, norm

COLORS = ("fuchsia", "irisblue", "saffron", "dawn")
FAMILIES = ("bell", "lily", "cup", "flared")


def flower(i, rng, count, shape):
    r = rng.uniform(36, 47 if count < 4 else 42) if i == 0 else rng.uniform(24, 35 if count < 4 else 30)
    old = i == 0 and rng.random() < 0.58 or i == 1 and count == 2 and rng.random() < 0.18
    if i > 0 and rng.random() < 0.33:
        shape = str(rng.choice(FAMILIES))
    opening = {"cup": 1.28, "bell": 1.46, "lily": 1.69, "flared": 1.53}[shape] + rng.uniform(-0.06, 0.09)
    petals = int(rng.integers(max(6, round(r / 5.3)), round(r / 3.8) + 2))
    return bell.Bell(
        i,
        np.zeros(2),
        r,
        0,
        1 + int(old),
        shape,
        petals,
        rng.uniform(0, 6),
        r * rng.uniform(0.9, 1.48),
        rng.uniform(-0.19, 0.19),
        rng.uniform(-0.053, 0.053),
        opening,
        rng.uniform(-1.68, -0.85),
    )


def inflorescence(seed):
    """Space ripening flowers by their skirts, visible separations and travel.

    Their position, count, heights and profiles are sampled together. There is
    no stored arrangement of the centers or of the connecting footbridges.
    """
    p = Plan("calyx", seed, "pond")
    rng = p.rng(1213)
    count = int(rng.choice([2, 3, 4], p=[0.20, 0.58, 0.22]))
    shape = str(rng.choice(FAMILIES))
    p.traces["theme"] = str(rng.choice(COLORS))
    heads = [flower(i, rng, count, shape) for i in range(count)]
    # Try arrangements, keeping the first flower near the mature top of the plant.
    k = 24000 if count == 4 else 6600
    pick = rng.uniform(0, 1, (k, count, 2))
    size = np.array([max(b.skirt * 1.19, b.deck + 3.0) for b in heads])
    low = np.c_[size + 10, np.maximum(size + 8, 82)]
    high = np.c_[N - 10 - size, np.minimum(N - 12 - size, 252)]
    low[0] = [132, 164]
    high[0] = [246, 232]
    xy = low + (high - low) * pick
    h = rng.uniform(0, 1, (k, count))
    h[:, 0] = 118 + h[:, 0] * 55
    h[:, 1:] = 60 + h[:, 1:] * 85
    # Always provide at least one short flight to the water.
    idx = np.argmin(h[:, 1:], axis=1) + 1
    h[np.arange(k), idx] = rng.uniform(59.0, 82.0, k)
    h = h.round().astype(int)
    # A camera guide favors readable silhouettes while leaving all axes continuous.
    right = polar(0.29)
    rear = polar(0.29 + np.pi * 0.5)
    lateral = xy @ right
    height = h + np.array([b.peak * 0.45 for b in heads]) + 0.305 * (xy @ rear)
    energy = np.zeros(k)
    closest = np.full((k, count), 10000.0)
    for j, b in enumerate(heads):
        q = xy[:, j]
        energy += np.maximum(0, norm(q - C) - 156.0) ** 2 * 0.08
        for i in range(j):
            a = heads[i]
            d = norm(q - xy[:, i])
            vertical = np.abs(h[:, i] - h[:, j])
            # Safe bridge landings at the two deck rims.
            free = d - a.deck - b.deck
            guard = a.skirt + b.skirt
            clearance = np.maximum(guard * 1.107 + 4.0, a.deck + b.deck + 26.0)
            energy += 8.0 * np.maximum(0.0, clearance - d) ** 2
            d2 = np.hypot(lateral[:, i] - lateral[:, j], (height[:, i] - height[:, j]) * 0.78)
            energy += 0.022 * np.maximum(0, a.skirt + b.skirt + 18.0 - d2) ** 2
            energy += 0.008 * np.maximum(0.0, vertical - 81.0) ** 2
            cost = 0.065 * np.abs(free - 61.0) + 0.005 * np.maximum(0.0, vertical * 1.35 - free - 40) ** 2
            closest[:, i] = np.minimum(closest[:, i], cost)
            closest[:, j] = np.minimum(closest[:, j], cost)
    energy += closest.sum(axis=1)
    energy += np.maximum(0.0, 146 - np.ptp(lateral, axis=1)) * 0.066
    energy += 0.00046 * np.maximum(0, xy[np.arange(k), idx, 1] - 127) ** 2
    # Give each seed a choice among good arrangements.
    candidates = np.argsort(energy)[:10]
    prob = np.exp(0.41 * (energy.min() - energy[candidates]))
    n = rng.choice(candidates, p=prob / prob.sum())
    p.traces["layout_cost"] = round(float(energy[n]), 3)
    for j, b in enumerate(heads):
        b.center = xy[n, j]
        b.z = int(h[n, j])
    p.datum = heads[0].z
    return p, heads


def blossom(p, heads, finish):
    w = Canvas()
    core = np.zeros_like(w.a, bool)
    owner = np.full((N, N), -1, np.int16)
    top = np.zeros_like(owner)
    openings = []
    doors = []
    overlaps = []
    for head in heads:
        shell, interior, door, windows = bell.build(head, p.seed, finish=finish)
        region = shell.a > 0
        overlaps.append(int(np.count_nonzero(region & (w.a > 0))))
        np.copyto(w.a, shell.a, where=region)
        core |= interior
        level = N - 1 - region[:, :, ::-1].argmax(axis=2)
        newer = region.any(axis=2) & (level > top)
        owner[newer] = head.name
        top[newer] = level[newer]
        if door is not None:
            doors.append(door)
            openings.extend(windows)
        del shell, region, interior
    details = dict(
        openings=openings,
        gates=doors,
        entry=doors[0] if doors else None,
        heads=[h.record() for h in heads],
        overlap=overlaps,
    )
    return Building(p, w, [], core, top, owner, np.zeros_like(top, bool), details)


def flowerbed(seed, o):
    p, heads = inflorescence(seed)
    b = blossom(p, heads, o.finish)
    if not o.surroundings:
        return b
    from .stem import bear

    stalks = bear(b, heads)
    from .crossings import draw

    edges, dock = draw(b, heads)
    if o.leaves:
        from .leaves import canopy

        canopy(b, stalks, heads, edges, dock)
    from .pond import nursery

    nursery(b, stalks, dock, edges, decoration=o.crops)
    return b
