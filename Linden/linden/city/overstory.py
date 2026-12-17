"""Continue load-bearing arms towards light, through wells or around the walls."""

from __future__ import annotations

from dataclasses import dataclass
from math import tau

import numpy as np

from ..volume import norm, polar, unit
from .aperture import StreetLight, probe


@dataclass
class Opening:
    district: int
    center: np.ndarray
    gap: float
    kind: str
    order: int


def corridors(block, candidates, low, high):
    z = np.linspace(low, high, 23)
    rows = candidates[:, None] + np.c_[np.zeros((len(z), 2)), z]
    return block.sample(rows.reshape(-1, 3)).reshape(len(candidates), len(z)).min(1)


def apt(frame, city, i, rng, priority):
    site = city.sites[i].astype(float)
    # Find the largest off-centre line through the actual ironwork. Apertures
    # are checked against every ledge, bridge and light fixture too.
    x = np.arange(-43.0, 45.0, 10.0)
    xy = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    well = site + np.c_[xy, np.zeros(len(xy))]
    free = corridors(frame.block, well, -95.0, 210.0)
    score = free - 0.22 * norm(xy)
    guide = isinstance(frame.block.sun, StreetLight) and frame.block.sun.relocate
    if guide:
        score -= probe(frame, well + [0, 32, 289]) * 134.0
    k = score.argmax()
    if free[k] > (42.0 if priority == 0 else 32.0) and (not guide or score[k] > 17) and rng.random() > 0.16:
        return Opening(i, well[k], float(free[k]), "well", priority)
    # Several directions can be equally free. Prefer a side which leaves
    # the roof silhouette visible from the approach to the city.
    a = np.arange(36) * tau / 36 + rng.uniform(-0.3, 0.3)
    r = rng.uniform(206.0, 309.0, len(a))
    c = site + np.c_[r[:, None] * polar(a), np.zeros(len(a))]
    safe = corridors(frame.block, c, -115.0, 215.0)
    cost = np.minimum(safe, 126.0) * 0.89 + np.sin(a) * 63 + rng.uniform(-21, 21, len(a)) - 0.13 * r
    if guide:
        cost -= 236.0 * probe(frame, c + [0.0, 0.0, 212.0]) + 68.0 * probe(frame, c + [0.0, 0.0, 49.0], 67.0)
        cost[safe < 53.0] -= 197.0
    k = cost.argmax()
    return Opening(i, c[k], float(safe[k]), "outside", priority)


def sweep(frame, a, b, scale, rng):
    """Prefer well-lit spaces without extending past the drawing volume."""
    d = unit(b - a)
    candidates = b + rng.normal(0, [64.0, 61.0, 39.0], (16, 3)) * scale
    candidates[0] = b
    candidates = np.clip(candidates, [228.0, 220.0, 100.0], [3868.0, 3868.0, 3600.0])
    t = np.linspace(0.16, 1, 13)[:, None]
    pts = a + t * (candidates[:, None, :] - a)
    free = frame.block.sample(pts.reshape(-1, 3)).reshape(len(candidates), -1)
    gap = np.minimum(free.min(1), 65.0) + 0.31 * np.minimum(free[:, -1], 167.0)
    sky = frame.block.sun.sample(candidates)
    score = gap + 0.45 * np.minimum(free[:, -1], 143.0) + 41.0 * sky
    score -= 0.29 * norm(candidates - b)
    score += 23.0 * (unit(candidates - a) @ d)
    if isinstance(frame.block.sun, StreetLight):
        score -= probe(frame, candidates, 122.0) * 180.0
    return candidates[score.argmax()]


def limb(frame, rng, start, offset, scale=1.0):
    pos = frame.positions[start]
    end = sweep(frame, pos, pos + offset, scale, rng)
    if norm(pos - end) < 20:
        return
    d = unit(end - pos)
    tilt = np.r_[d[:2], rng.uniform(0.2, 0.95)]
    up = unit(d + np.r_[0, 0, rng.uniform(-0.5, 0.55)])
    b = frame.node(end)
    branch = frame.join(start, b, up=up, arrive=tilt, variance=0.107, gap=30.0, role="limb")
    frame.bud(b, tilt)
    if len(branch.nodes) > 4:
        step = branch.joint(rng.uniform(0.36, 0.79))
        theta = np.arctan2(d[1], d[0]) + rng.choice([-1, 1]) * rng.uniform(0.7, 1.37)
        frame.bud(step, np.r_[polar(theta), rng.uniform(0.17, 0.89)])
    return branch


def reach(frame, city, groups, arms, style, seed):
    rng = np.random.default_rng([seed, 7567])
    openings = []
    for group in groups:
        ranked = sorted(group.indices, key=lambda i: city.sites[i, 2] + rng.normal(0, 72), reverse=True)
        for j, i in enumerate(ranked):
            trunk, arm, fingers = arms[i]
            # A few of the lower limbs reach sideways directly, leaving
            # complete openings between the larger crowns.
            if j >= 2 or (j and rng.random() < 0.39):
                elbow = arm.joint(rng.uniform(0.43, 0.8))
                d = unit(frame.positions[elbow] - frame.positions[arm.nodes[0]])
                side = d[:2] + polar(rng.uniform(0.05, 3.1)) * 0.79
                limb(frame, rng, elbow, np.r_[unit(side) * rng.uniform(132.0, 259.0), rng.uniform(-80, 94)])
                frame.bud(arm.joint(0.27), np.r_[unit(side), 0.35])
                continue
            opening = apt(frame, city, i, rng, j)
            if isinstance(frame.block.sun, StreetLight) and frame.block.sun.relocate:
                p = opening.center[None, :]
                risk = probe(frame, p + [0.0, 28.0, 202.0])[0]
                if risk > (0.39 if j == 0 else 0.23):
                    # A shaded side shoot under the street may become a
                    # separate crown without having to pierce the roofline.
                    start = arm.joint(rng.uniform(0.50, 0.71))
                    sign = rng.choice([-1.0, 1.0])
                    limb(frame, rng, start, np.array([sign * rng.uniform(118.0, 237.0), 122.0, 2.0]))
                    frame.bud(arm.joint(0.87), [sign * 0.8, 0.47, -0.11])
                    continue
            openings.append(opening)
            big = i == city.graph.uses.index("Belfry") or i == city.graph.uses.index("Heart")
            side = np.array([-1.0, 0.92])
            if opening.kind == "outside":
                side = unit(opening.center[:2] - city.sites[i, :2])
            # The bole and the fingers share a crook directly below the street.
            k = arm.joint(0.84 if opening.kind == "well" else rng.uniform(0.36, 0.74))
            below = opening.center - [0.0, 0.0, 93.0]
            start = frame.positions[k]
            d = unit(below - start)
            first = frame.node(below)
            knee = frame.join(
                k,
                first,
                up=0.62 * d + np.r_[side * 0.32, -0.27],
                arrive=[0.0, 0.0, 1.0],
                variance=0.072,
                gap=47.0,
                trials=14,
                role="leader",
            )
            well = opening.kind == "well"
            high = rng.uniform(114.0, 168.0) if well else rng.uniform(69.0, 159.0)
            offset = rng.normal(0.0, 6 if well else 23, 2)
            top = frame.node(opening.center + np.r_[offset, high])
            throat = frame.join(
                first,
                top,
                up=np.r_[0.12 * side, 1.0],
                arrive=np.r_[0.17 * side, 1.0],
                variance=0.027 if well else 0.089,
                gap=38.0,
                trials=12,
                role="leader",
            )
            tier = (1.36 if big else 1.0) * (0.71 if j else 1.0)
            high_axis = np.r_[rng.normal(0, 78), rng.uniform(52, 169), rng.uniform(150, 266)] * tier
            if not j:
                high_axis[2] *= style.crown
            dst = sweep(frame, frame.positions[top], frame.positions[top] + high_axis, tier, rng)
            end = frame.node(dst)
            pole = frame.join(
                top,
                end,
                up=np.r_[side * 0.18, 1.0],
                arrive=unit(high_axis),
                variance=0.102,
                gap=43.0,
                role="leader",
            )
            frame.bud(end, unit(high_axis))
            a = rng.uniform(0, tau)
            size = (6 if big else 4) if not j else 3
            for turn in range(size):
                angle = a + turn * 2.4
                t = rng.uniform(0.06, 0.91)
                xy = polar(angle)
                xy[1] = xy[1] * 0.75 + 0.29
                branch = limb(
                    frame,
                    rng,
                    pole.joint(t),
                    np.r_[xy * rng.uniform(130.0, 271.0), rng.uniform(-35.0, 102.0)] * tier,
                    tier,
                )
                if branch and len(branch.nodes) > 6 and rng.random() > 0.5:
                    sideward = polar(angle + rng.choice([-1.0, 1.0]) * rng.uniform(0.52, 1.21))
                    limb(frame, rng, branch.joint(0.54), np.r_[sideward * 108.0, 61.0] * tier, 0.73)
            if not well:
                frame.bud(throat.joint(0.44), np.r_[side, 0.3])
                limb(frame, rng, knee.joint(0.77), np.r_[side * 96.0, -75.0])
            if rng.random() < 0.74:
                stem = trunk.joint(rng.uniform(0.34, 0.81))
                cross = unit(frame.positions[stem][:2] - group.center + rng.normal(0, 22, 2))
                limb(frame, rng, stem, np.r_[cross * rng.uniform(127, 308), rng.uniform(39.0, 174.0)], 1.1)
    return openings
