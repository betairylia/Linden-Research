"""Carry a travelling load across two real tree crowns."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .balance import DENSITY
from .elastic import indices, member
from .interlace import draw
from .network import Network
from .volume import norm, polar


def landing(body, pose, end):
    """Pick two spread joints below a gate. Either end may load the same limb."""
    tree = body.tree.limbs
    xyz = pose.apply(tree.xyz)
    dz = end[2] - xyz[:, 2]
    r = tree.tree.radius[tree.kept]
    price = norm((xyz - end) * np.array([1.0, 1.0, 0.74])) + 225 / r + 0.086 * (dz - 31) ** 2
    price[(dz < 10) | (r < 5.35)] = np.inf
    i = int(price.argmin())
    if not np.isfinite(price[i]):
        raise ValueError("No wood below the landing")
    gap = norm(xyz - xyz[i])
    j = int(np.argmin(price + np.maximum(0.0, 32 - gap) * 3.4))
    if i == j:
        j = int(np.argmin(price + np.where(gap < 8, 500.0, 0.0)))
    if i == j or not np.isfinite(price[j]):
        raise ValueError("No other landing joint")
    return np.array([i, j]), xyz[[i, j]]


def tributaries(patches, nodes):
    """Weigh the rendered bridge. A voxel belongs to its nearest axial joint.

    The deck is painted last. Remove covered parts of the lower braid before
    weighing it, leaving the geometry used for the actual render untouched.
    """
    density = DENSITY.copy()
    density[160:170] = 0.030
    density[170:190] = 0.006
    density[200:210] = 0.91
    load = np.zeros((len(nodes), 6))
    find = cKDTree(nodes)
    base, deck = patches

    def add(points, ink):
        weight = density[ink] * 0.001
        lookup = find.query(points)[1]
        dx, dy = (points[:, :2] - nodes[lookup, :2]).T
        np.add.at(load[:, 2], lookup, -weight)
        np.add.at(load[:, 3], lookup, -dy * weight)
        np.add.at(load[:, 4], lookup, dx * weight)

    f = np.column_stack(np.nonzero(base.a))
    p = f + base.low
    q = p - deck.low
    possible = np.all((q >= 0) & (q < deck.a.shape), axis=1)
    possible[possible] = deck.a[tuple(q[possible].T)] != 0
    add(p[~possible], base.a[tuple(f[~possible].T)])
    g = np.column_stack(np.nonzero(deck.a))
    add(g + deck.low, deck.a[tuple(g.T)])
    return load


@dataclass
class Layout:
    sites: tuple
    piers: list
    peaks: np.ndarray
    work: np.ndarray
    reactions: np.ndarray
    curve: np.ndarray
    pressure: np.ndarray
    balance: float

    def summary(self):
        return dict(
            indices=list(self.sites),
            positions=[round(float(s), 3) for s, _, _ in self.piers],
            radii=[round(float(r), 4) for _, _, r in self.piers],
            max_sag=round(float(self.peaks.max()), 6),
            empty_sag=round(float(self.peaks[0]), 6),
            worst=int(self.peaks.argmax()),
            all_sag=self.peaks.round(5).tolist(),
            work=self.work.round(5).tolist(),
            equilibrium=float(self.balance),
            least_reaction=round(float(self.pressure.min()), 4),
            all_supports=round(float(self.reactions.min()), 4),
            ground=self.reactions[:, int(self.peaks.argmax())].round(5).tolist(),
        )


class Viaduct:
    def __init__(
        self,
        street,
        houses,
        seed,
        *,
        girth=5.7,
        interval=10.0,
        passengers=5,
        cargo=16.0,
        terrain=70.0,
        socket_count=13,
        fixtures=None,
    ):
        self.street = street
        self.girth = girth
        self.seed = seed
        self.fixtures = fixtures or {}
        near = street.at([0.0, street.length], 0, -10.0)
        ends = [landing(h, pose, p) for (h, pose), p in zip(houses, near)]
        self.anchors = [a[1] for a in ends]
        # Horizontal girder samples. Include both thresholds.
        self.s = street.stations(0, interval, count=24)
        xyz = street.at(self.s, 0, -10.0)
        self.patches = draw(street, seed, anchors=self.anchors, girth=girth, **self.fixtures)
        weight = tributaries(self.patches, xyz)
        self.mass = -np.sum(weight[:, 2])
        net = Network()
        decks = self.deck = net.nodes(xyz, weight)
        # Match bending inertia to two circular sections. Treat the deck
        # as mass, not additional stiffness.
        net.bars(decks[:-1], decks[1:], girth * 2**0.25)
        for (house, pose), (joints, _), end in zip(houses, ends, [decks[0], decks[-1]]):
            ids = net.mount(house, pose)
            net.bars(ids[joints], end, girth)
        body = self.body = net.build()
        point = self.passengers = np.rint(np.linspace(0, len(decks) - 1, passengers + 2)[1:-1]).astype(int)
        f = np.repeat(body.load.ravel()[:, None], passengers + 1, axis=1)
        f[decks[point] * 6 + 2, 1 + np.arange(passengers)] -= cargo
        self.loads = f
        self.free = body.apply(f)
        limit = max(2, round(0.10 * len(decks)))
        self.pos = np.unique(np.rint(np.linspace(limit, len(decks) - limit - 1, socket_count)).astype(int))
        ids = decks[self.pos]
        self.grid = body.candidates(ids)
        high = self.body.xyz[ids]
        rng = np.random.default_rng([seed, 1941])
        xy = high[:, :2] + polar(rng.uniform(0, 2 * np.pi, len(high))) * rng.uniform(3, 16, (len(high), 1))
        z = [terrain(x, y) if callable(terrain) else terrain for x, y in xy]
        self.bases = np.c_[xy, z]
        self.delta = high - self.bases
        self.available = (self.delta[:, 2] > 36) & np.isfinite(self.delta[:, 2])
        # One common budget in cross-sectional area times length.
        self.budget = 9.5**2 * np.median(norm(self.delta[self.available])) if self.available.any() else 0.0

    def paint(self, case):
        if not case.sites:
            return self.patches
        return draw(
            self.street, self.seed, anchors=self.anchors, piers=case.piers, girth=self.girth, **self.fixtures
        )

    def trial(self, sites=()):
        piers = []
        body = self.body
        selected = np.asarray(sites, int)
        n = len(selected)
        if n:
            d = self.delta[selected]
            if not np.all(self.available[selected]):
                raise ValueError("Unreachable street foundation")
            radius = np.sqrt(self.budget / n / norm(d))
            spring = member(d, radius)[:, 6:, 6:]
            piers = list(zip(self.s[self.pos[selected]], self.bases[selected], radius))
            moved, pressure = self.grid.change(self.free, sites, spring)
        else:
            moved = self.free
            pressure = np.empty((0, 6, moved.shape[1]))
        sag = -moved[6 * self.deck + 2, :]
        work = 0.5 * np.sum(self.loads * moved, axis=0)
        residual = body.k @ moved - self.loads
        residual = residual[indices(body.fixed).ravel()].reshape(-1, 6, moved.shape[1])
        up = np.vstack((residual[:, 2], pressure[:, 2]))
        peak = np.max(sag, axis=0)
        i = peak.argmax()
        balance = body.imbalance(
            moved[:, i].reshape(-1, 6),
            self.loads[:, i].reshape(-1, 6),
            self.grid.nodes[selected],
            pressure[:, :, i],
        )
        return Layout(
            tuple(int(j) for j in selected),
            piers,
            peak,
            work,
            up,
            sag,
            pressure[:, 2] if n else up,
            float(norm(balance)),
        )

    def search(self, count=1, *, allowed=None):
        ok = self.available.copy()
        if allowed is not None:
            ok &= allowed
        plans = []
        for ix in combinations(np.flatnonzero(ok), count):
            if count > 1 and min(np.diff(self.s[self.pos[list(ix)]])) < min(61.0, 0.21 * self.street.length):
                continue
            variant = self.trial(ix)
            negative = max(0, -float(variant.pressure.min()))
            score = variant.peaks.max() + negative * 0.3
            plans.append((score, variant))
        if not plans:
            raise ValueError("No usable root sites on this span")
        return min(plans, key=lambda a: a[0])[1]
