"""Small coastal trees, flowering shrubs, fern fronds and streamside plants."""

from dataclasses import replace
from math import tau

import numpy as np
from scipy import ndimage as nd

from ..crown.grain import bark
from ..crown.petiole import foliage, swatches
from ..crown.seasons import KINDS, Season
from ..garden import tuft
from ..ink import Pens
from ..palette import palette
from .strata import noise


def bloom(p, foot, rng, hue, scale):
    d = np.r_[rng.uniform(-0.42, 0.42, 2), 1.0]
    top = foot + scale * d * rng.uniform(8.6, 14.4)
    mid = (foot + top) * 0.5 + np.r_[rng.normal(0, 1.36, 2), 0.0]
    p.tube([foot, mid, top], 1.16, 174)
    for i in (-1, 1):
        v = np.r_[i * 3.0, i * 0.61, 1.31]
        p.tube([mid, mid + v * 0.6 + [0, 0, 1], mid + v], [1.34, 1.61, 1.12], 175 + i)
    r = scale * rng.uniform(1.87, 2.81)
    a = np.arange(5) * tau / 5.0 + rng.uniform(0, tau)
    petals = top + r * np.c_[np.cos(a), np.sin(a), 0.37 + np.sin(a) * 0.23]
    p.scatter(petals, r * 0.84, hue + rng.integers(0, 3, len(petals)))
    p.oval(top + (0, 0, 0.68 * r), (0.74 * r, 0.74 * r, 1.08 * r), 189 if hue < 200 else 106)


def fern(p, base, rng, size):
    n = int(rng.integers(6, 11))
    a = np.arange(n) * 2.39996 + rng.random() * tau
    delta = np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    side = np.c_[-np.sin(a), np.cos(a), np.zeros(n)]
    tilt = rng.uniform(0.53, 1.17, (n, 1))
    t = np.linspace(0, 1, int(size * 3.9))[None, :]
    along = t * size * rng.uniform(0.74, 1.12, (n, 1))
    z = size * (0.57 * np.sin(t * 2.93) + t * tilt * 0.83)
    center = base + delta[:, None, :] * along[:, :, None]
    center[:, :, 2] += z
    p.scatter(center.reshape(-1, 3), 1.12, 173)
    for j in (-1, 1):
        sprigs = center[:, 9::4]
        u = t[:, 9::4]
        w = size * 0.22 * np.sin(u * np.pi) ** 0.55
        r = np.maximum(1.13, w * 0.63)
        direction = j * side + delta * 0.62
        for f in (0.21, 0.61, 1.0):
            v = sprigs + direction[:, None, :] * (w * f)[:, :, None]
            p.scatter(
                v.reshape(-1, 3),
                np.tile(r * (1.43 - 0.43 * f), (n, 1)).ravel(),
                rng.integers(174, 178, v.shape[:2]).ravel(),
            )


class Meadow:
    """Choose irregular crowns that leave the spring and the landing readable."""

    def __init__(self, island, w, exclude=None):
        self.site = island
        g = island.g
        self.g = g
        self.u, self.v = g.plane()
        self.world = island.bed.raw
        self.low = g.low[:2]
        self.seed = g.seed
        self.shore = island.bed.shore
        anchor = g.uv(g.pier)
        # Give the landing its full travel column and room for the lift.
        jet = np.hypot(self.u - anchor[0], self.v - anchor[1])
        i, j = np.nonzero(island.live & (self.shore > 2.41) & (jet > 99.0))
        spots = np.c_[np.c_[i, j] + self.low, self.world[i, j].astype(int)]
        free = (w.sample(spots + [0, 0, 4]) == 0) & (w.sample(spots + [0, 0, 13]) == 0)
        self.valid = np.zeros(g.shape, bool)
        self.valid[i[free], j[free]] = True
        if exclude is not None:
            self.valid &= ~exclude
        self.spots = np.argwhere(self.valid)
        self.space = nd.distance_transform_edt(self.valid)
        self.stream = nd.distance_transform_edt(~island.wet)

    def at(self, k):
        return np.r_[k + self.low, self.world[tuple(k)]]

    def copse(self, w):
        if not len(self.spots):
            return []
        rng = np.random.default_rng([self.seed, 3292])
        g = self.g
        # A mixed canopy of smaller trees on the windward points. The
        # chosen site can move with the available ledges on either flank.
        form = [
            (g.spring - 72.0, -47.0, "cherry", "cherry", 0.58),
            (g.spring - 92.0, 7.0, "coast", "spring", 0.38),
            (g.spring + 43.0, -68.0, "cypress", "teal", 0.46),
            (g.port + 66.0, -11.0, "coast", "coast", 0.53),
            (g.port + 92.0, 46.0, "cypress", "teal", 0.51),
            (g.port + 40.0, 26.0, "cypress", "cypress", 0.35),
            (g.port - 48.0, -48.0, "cherry", "spring", 0.34),
        ]
        keep = (self.stream > 19.0) & (self.shore > 8.0) & (self.space >= 3.7)
        i, j = np.nonzero(keep)
        if not len(i):
            return []
        cost = -0.242 * self.space[i, j] - 0.127 * self.world[i, j]
        chosen = []
        for u, v, kind, leaf, scale in form:
            distance = np.hypot(self.u[i, j] - u, self.v[i, j] - v)
            evaluate = distance + cost
            k = int(evaluate.argmin())
            if distance[k] > 79.0 or evaluate[k] > 68.0:
                continue
            base = self.at([i[k], j[k]])
            base[2] -= 2.0
            n = int(rng.integers(7, 11))
            seed = int(rng.integers(1000, 10000000))
            scale *= rng.uniform(0.52, 0.59)
            style = replace(KINDS[kind], scale=scale, wind=(-0.11, 0.068), ratio=0.076)
            s = Season(seed, kind=kind, style=style, ground=base[2]).start(base)
            s.run(n)
            growth = s.ramify(3)
            # Project this species into the remaining height and spread.
            # The crown shares the same scale as the whole branching skeleton.
            tree = growth.tree
            relative = tree.xyz - base
            resize = min(
                1.0, 98.0 / relative[:, 2].max(), 69.0 / np.linalg.norm(relative[:, :2], axis=1).max()
            )
            tree.xyz[:] = base + relative * resize
            tree.radius *= resize
            leaves = foliage(growth, scale=scale * resize * 1.36)
            wood = bark(growth.tree, root=False)
            bank = w.add(swatches(leaf))
            leaves.draw(w, bank)
            wood.draw(w, bank)
            chosen.append(
                dict(
                    seed=seed,
                    kind=kind,
                    leaf=leaf,
                    base=base.astype(int).tolist(),
                    height=round(float(growth.tree.xyz[:, 2].max() - base[2]), 1),
                )
            )
            d = np.hypot(i - i[k], j - j[k])
            cost += np.where(d < 34.0, 150.0, 57.0 * np.exp(-((d / 57.0) ** 2)))
        return chosen

    def dress(self, w):
        rng = np.random.default_rng([self.seed, 3293])
        if not len(self.spots):
            return {}
        p = Pens()
        tint = noise(rng, self.g.shape, 58.0)
        # Generate colonies with a shared pigment and repeated flower type,
        # leaving larger expanses of unbroken grass on the upper plateaux.
        eligible = self.spots[self.space[tuple(self.spots.T)] > 2.43]
        rng.shuffle(eligible)
        chosen = []
        stats = dict(shrubs=0, flowers=0, fern=0)
        for i, j in eligible[:3900]:
            size = rng.uniform(6.0, 16.0)
            if any((i - x) ** 2 + (j - y) ** 2 < (0.93 * (size + a)) ** 2 for x, y, a in chosen):
                continue
            base = self.at([i, j])
            bush = rng.random() < 0.66
            if bush:
                ht = int(171 + np.clip(1.0 + tint[i, j] + 0.07 * size, 0.0, 3.66))
                tuft(p, base, size, rng, False, ht)
                stats["shrubs"] += 1
            elif self.stream[i, j] < 41.0 or rng.random() > 0.43:
                fern(p, base, rng, size * 0.92)
                stats["fern"] += 1
            else:
                # A dark, faceted pebble with moss over its back.
                p.oval(base, size * np.array([0.94, 0.87, 0.7]), int(rng.choice([144, 145, 146])))
                tuft(p, base + np.array([-0.85, 0.3, 1.1]) * size * 0.39, size * 0.54, rng, False, 173)
            if tint[i, j] > 0.27 or rng.random() < 0.48:
                hue = (213 if tint[i, j] > 0.71 else 183) if tint[i, j] > -0.41 else 216
                for k in range(int(rng.integers(4, 12))):
                    at = np.rint([i, j] + rng.normal(0, size * 0.69, 2)).astype(int)
                    if np.any(at < 0) or np.any(at >= self.valid.shape) or not self.valid[tuple(at)]:
                        continue
                    point = self.at(at)
                    bloom(p, point, rng, hue, rng.uniform(0.78, 1.23))
                    stats["flowers"] += 1
            chosen.append((i, j, size))
            if len(chosen) > 178:
                break
        p.draw(w, w.add(palette("lagoon")))
        return stats
