"""Aerial roots in three stages. Only lignified columns carry extra load."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import tau

import numpy as np

from .elastic import Branches
from .volume import N, norm, polar, unit


@dataclass(frozen=True)
class Proposal:
    node: int
    head: np.ndarray
    foot: np.ndarray
    radius: float


def potential(tree):
    """Adventitious root clusters appear at old lateral limbs.

    Nearby buds compete on the same limb. The menu exists before a building
    arrives. Give each surviving cluster the same wood budget, as measured
    by a straight member in the elastic model.
    """
    rng = np.random.default_rng([tree.seed, 1340])
    xyz = tree.xyz
    radial = xyz[:, :2] - xyz[0, :2]
    r = tree.radius
    eligible = (xyz[:, 2] > 67) & (xyz[:, 2] < 210) & (norm(radial) > 49) & (r >= 5.1)
    keys = np.flatnonzero(eligible)
    spread = norm(radial[keys])
    rank = spread * 0.126 + r[keys] * 1.55 - abs(xyz[keys, 2] - 146) * 0.06 + rng.normal(0, 3, len(keys))
    sites = []
    for i in keys[np.argsort(-rank)]:
        start = xyz[i]
        if sites and min(norm(p.head[:2] - start[:2]) for p in sites) < 21:
            continue
        step = unit(radial[i]) * rng.uniform(-12, 17) + rng.normal(0, 6, 2)
        base = np.r_[np.clip(start[:2] + step, 19, N - 20), 14.0]
        if any(norm(p.foot - base) < 19 for p in sites):
            continue
        thick = 7.7 * np.sqrt(118.0 / norm(start - base))
        sites.append(Proposal(int(i), start, base, thick))
        if len(sites) >= 24:
            break
    return sites


class Grove:
    def __init__(self, tree, minimum=4.85):
        self.tree = tree
        self.limbs = Branches(tree, minimum)
        self.sites = potential(tree)
        if not self.sites:
            raise ValueError("No old lateral branch for aerial roots")
        ix = [s.node for s in self.sites]
        self.nodes = self.limbs.at[ix]
        self.props = self.limbs.frame.props(
            self.nodes, [s.foot for s in self.sites], [s.radius for s in self.sites]
        )
        self.own = self.limbs.weight()
        self.free = self.limbs.frame.loaded(self.own)

    def choices(self, count=2, spacing=37.0, exclude=()):
        keys = [i for i in range(len(self.sites)) if i not in exclude]
        feet = np.array([s.foot for s in self.sites])
        gap = norm(feet[:, None] - feet[None])
        return [
            ix
            for ix in combinations(keys, count)
            if all(gap[i, j] >= spacing for i, j in combinations(ix, 2))
        ]

    def best(self, load, count=3, spacing=39.0, exclude=()):
        """Take a first pair jointly, then grow a column at a time."""
        free = self.limbs.frame.loaded(load)
        n = min(count, 2)
        while n:
            pool = self.choices(n, spacing, exclude)
            if pool:
                break
            n -= 1
        if not n:
            return ()
        retain = pool[int(self.props.release(free, pool).argmax())]
        while len(retain) < count:
            pool = [
                (*retain, j)
                for j, s in enumerate(self.sites)
                if j not in exclude and all(norm(self.sites[i].foot - s.foot) >= spacing for i in retain)
            ]
            if not pool:
                break
            retain = pool[int(self.props.release(free, pool).argmax())]
        return retain

    def paint(self, w, chosen=None, *, fringe=True, blocked=None):
        if chosen is None:
            count = int(np.random.default_rng([self.tree.seed, 1345]).integers(3, 6))
            chosen = self.best(self.own, count)
        for i in chosen:
            s = self.sites[i]
            pillar(w, s, self.tree.seed)
        if fringe:
            rain(w, self.tree, blocked)
        return chosen


def pillar(w, site, seed):
    """Many roots descend from adjacent points and fuse above spreading toes."""
    rng = np.random.default_rng([seed, 1344, site.node])
    top, base, r = site.head, site.foot, site.radius
    direction = rng.uniform(0, tau)
    n = int(rng.integers(5, 10))
    t = np.linspace(0, 1, 15)
    shaft = (1.0 - t[:, None]) * top + t[:, None] * base
    turn = direction + np.sin(t * 6.28)
    lean = polar(turn) * np.sin(np.pi * t)[:, None] * r * rng.uniform(0.21, 0.93)
    shaft[:, :2] += lean
    # The woody core narrows between the two spreading ends.
    flare = 1.0 + 1.46 * np.exp(-t * 13) + 1.85 * np.exp((t - 1) * 10)
    w.tube(shaft, r * 0.51 * flare, 162)
    for j in range(n):
        a = direction + j * tau / n + rng.uniform(-0.25, 0.25)
        bearing = a + t * rng.uniform(-1.0, 1.2) + 0.21 * np.cos(10 * t + a)
        amp = flare * r * rng.uniform(0.43, 0.82)
        path = shaft.copy()
        path[:, :2] += polar(bearing) * amp[:, None]
        path[0] = top
        size = rng.uniform(0.22, 0.43) * r
        rad = size * (0.97 + 0.21 * np.cos(t * 10 + a) + 0.15 * flare)
        p = np.clip(path[-1, :2] + polar(bearing[-1]) * r * rng.uniform(1.43, 3), 8, N - 9)
        lower = np.r_[p, 6.0]
        color = int(rng.choice([162, 163, 163, 164, 165]))
        w.tube(np.vstack([path, lower]), np.r_[rad, 1.34], color)
        if j % 3 == 1:
            shifted = path.copy()
            shifted[:, :2] += polar(bearing + 0.2) * size * 0.92
            w.tube(shifted, rad * 0.56, color + 1)
    # Buttress spreading into the upper parent, with a hint of moss.
    w.oval((top + shaft[1]) * 0.5, [r * 1.31, r * 1.17, r * 1.52], 163)
    w.oval(top + [0, 0, r * 0.69], [r, r * 0.82, r * 0.41], 168)


def rain(w, tree, blocked=None):
    """Young hanging roots come in ragged curtains rather than evenly spaced rods."""
    rng = np.random.default_rng([tree.seed, 1341])
    xyz = tree.xyz
    xy = xyz[:, :2]
    eligible = np.flatnonzero(
        (tree.radius > 3.5)
        & (tree.radius < 12.0)
        & (xyz[:, 2] > 116)
        & (xyz[:, 2] < 237)
        & (norm(xy - xy[0]) > 55)
    )
    if not len(eligible):
        return
    rank = rng.random(len(eligible)) + 0.008 * (185 - xyz[eligible, 2])
    chosen = []
    for i in eligible[np.argsort(-rank)]:
        p = xyz[i]
        if chosen and norm(np.array(chosen)[:, :2] - p[:2]).min() < 22:
            continue
        if blocked is not None and blocked[tuple(np.rint(p[:2]).astype(int))]:
            continue
        chosen.append(p)
        height = (p[2] - 30) * rng.uniform(0.26, 0.95)
        n = int(rng.integers(3, 8))
        a = rng.uniform(0, tau)
        drift = polar(a) * rng.uniform(0, 6)
        for j in range(n):
            f = j / max(1, n - 1)
            length = height * rng.uniform(0.57, 1.08) * (1 - 0.55 * f)
            off = polar(a + 1.9) * rng.uniform(-8, 8)
            s = np.linspace(0, 1, 9)
            q = np.tile(p, (len(s), 1))
            q[:, :2] += s[:, None] * drift + (s[:, None] ** 0.45) * off
            q[:, :2] += rng.normal(0, 0.71, (len(s), 2)) * s[:, None] ** 0.65
            q[:, 2] -= s * length
            r = rng.uniform(1.35, 2.51) * (1 - 0.39 * s)
            w.tube(q, np.maximum(1.06, r), int(rng.choice([161, 162, 163, 164])))
            if j == 0 or j == 2:
                w.oval(q[1], (3.1, 2.7, 5.2), 168)
        if len(chosen) >= int(rng.integers(14, 23)):
            break
