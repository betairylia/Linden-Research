"""Adapt the rock to a family of differently loaded root plates."""

from __future__ import annotations

from dataclasses import dataclass
from math import tau

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import ConvexHull

from ..palette import palette
from ..reef.heath import Meadow
from ..reef.soil import Bed
from ..reef.strata import Haven, ease, noise, oval
from ..reef.water import Spring, skin
from ..volume import polar
from ..world import World


class Headland(Haven):
    """A buttressed outcrop with off-centre arches and a free spillway."""

    def __init__(self, seed, root, radius, sea, right, size):
        super().__init__(seed, [root], [radius], root, sea, right=right)
        self.r = min(477, int(np.minimum(self.o, size - 1 - self.o).min()) - 8)
        if self.r < radius + 123.0:
            raise ValueError("No room for a shore around this root")
        self.low = np.r_[self.o - self.r, self.base]
        self.shape = (2 * self.r + 1,) * 2
        self.pad = radius
        self.mid = float(root[2] - self.base)
        self.spring = -max(self.r * 0.493, radius + 76.0)
        self.port = max(self.r * 0.51, radius + 62.0)
        # There is no dock here. Leave room at the far edge of the chart
        # for a garden to coexist with the spring and cave.
        self.pier = self.xy(self.r * 1.21, 0)
        self.setting.beds *= 1.48
        self.setting.along *= 1.25
        self.setting.across *= 1.4
        self.setting.shear_a *= 0.51
        self.setting.shear_b *= 0.63
        self.setting.scour = 1.32

    def chart(self):
        rng = np.random.default_rng([self.seed, 8134])
        u, v = self.plane()
        xi = noise(rng, self.shape, 66)
        zeta = noise(rng, self.shape, 46)
        n = noise(rng, self.shape, 15)
        micro = noise(rng, self.shape, 5.7)
        x = u + xi * 14.27 + n * 2.74 + micro
        y = v + zeta * 13.72 + n * 3.61
        scale = self.r / 460.0
        # Broad first masses, secondary spurs, and a family of smaller
        # terraces share strike, dip and two sets of fractures.
        mid = self.mid
        tide = self.setting.tide
        center = oval(x, y, 0.0, 0.0, max(self.pad + 93, 253 * scale), max(self.pad + 74, 183 * scale), 2.78)
        edge = center.copy()
        height = mid - rng.uniform(14.0, 57.0) + xi * 11.0 + n * 2.74
        for i, (cx, cy) in enumerate([(self.spring, -33.0), (self.port, -24.0)]):
            a, b = rng.uniform([120, 125], [146, 184]) * scale
            lobe = oval(x, y, cx, cy, a, b, rng.uniform(2.0, 3.67))
            z = mid * rng.uniform(0.63, 0.94) + (rng.uniform(-0.11, 0.13) * x - 0.05 * y) * scale + xi * 14.76
            z = np.maximum(tide + 66.0, z)
            height += ease((lobe + 38.0) / 51.0) * (z - height)
            edge = np.maximum(lobe, edge)
        for j in range(13):
            t = rng.uniform(0.0, tau)
            d = rng.uniform(181.0, 300.0) * scale
            cx, cy = d * np.cos(t), d * np.sin(t) * 0.873
            a, b = rng.uniform(57.0, 125.0, 2) * scale
            lip = oval(x, y, cx, cy, a, b, rng.uniform(1.98, 4.41))
            variation = rng.uniform(0.23, 0.78)
            if cy < 0 and rng.random() < 0.45:
                variation = rng.uniform(0.94, 1.24)
            z = tide + (mid - tide) * variation + 9.77 * zeta + 1.7 * n
            z = np.maximum(tide + 19.0, z)
            height += ease((lip + 6.0) / 33.0) * ease((46.0 - edge) / 68.0) * (z - height)
            edge = np.maximum(lip, edge)
        # Slender outer stacks with collapsed material at their bases.
        for j in range(10):
            t = tau * j / 10 + rng.uniform(-0.287, 0.287)
            d = rng.uniform(252.0, 385.0) * scale
            cx, cy = d * np.cos(t), d * np.sin(t) * 0.91
            a, b = rng.uniform(18.0, 48.0, 2) * scale
            spur = oval(x, y, cx, cy, a, b, rng.uniform(2.0, 4.0))
            z = tide + (mid - tide) * rng.uniform(0.09, 0.51) + 6.7 * n
            height += ease((spur + 17.0) / 15.0) * ease((12.0 - edge) / 35.0) * (z - height)
            edge = np.maximum(edge, spur)
        # Widen and flatten only the rock beneath the actual root plate.
        r = np.hypot(u, v)
        anchor = self.pad
        tie = 1.0 - ease((r - anchor * 0.91) / max(66.0, 0.87 * anchor))
        height += tie * (mid + 1.41 + 1.03 * n - height)
        edge = np.maximum(edge, anchor + 72.0 - r)
        height -= ease((46.0 - edge) / 49.0) * 17.3 * (1.0 - tie)
        height += micro * 1.24
        edge += n * 1.51 + micro * 1.13
        rim = self.r - np.maximum(*map(np.abs, np.ogrid[-self.r : self.r + 1, -self.r : self.r + 1]))
        edge = np.minimum(edge, rim - 43.0)
        height = np.clip(height, tide + 6, mid * 1.29 + 5)
        surf = np.clip(0.65 + 0.41 * np.tanh(v / 92.0) + 0.051 * xi, 0.1, 1.0)
        a = rng.uniform(-0.76, 0.66)
        b = a + rng.uniform(0.84, 1.9)
        strike = u * np.cos(a) + v * np.sin(a) + 0.93 * xi + 0.33 * n
        cross = u * np.cos(b) + v * np.sin(b) + 1.35 * zeta + 0.22 * micro
        dip = (
            u * rng.uniform(-0.125, 0.141)
            + v * rng.uniform(-0.167, 0.084)
            + 3.19 * xi
            + 1.1 * n
            + 0.31 * micro
        )
        passage = abs(u - self.path(v))
        gap = min(0.132 * self.r, (self.port - anchor) * 0.74)
        span = gap + 4.3 * np.sin(0.035 * v + self.phase) + 2.38 * xi + 1.83 * n
        ceiling = np.clip(height - tide - 29.0, 44.0, mid * 0.56) + 3.71 * zeta
        influence = ease((self.r - abs(v)) / 124.0) * (1.0 - tie)
        return np.stack(
            [height, edge, tie, strike, cross, dip, surf, micro, passage, span, ceiling, influence],
            axis=-1,
            dtype=np.float32,
        )


class Cascade(Spring):
    """Find where a brook leaving the rock will meet the sea."""

    def __init__(self, g, q):
        super().__init__(g, q)
        self.pool = round((g.mid - g.setting.tide) * 0.736 + g.setting.tide)
        self.start = -72.0
        v = np.arange(0.0, g.r * 0.71)
        uv = g.xy(self.line(v), v)
        depth = nd.map_coordinates(q[:, :, 1], (uv - g.low[:2]).T, order=1)
        shore = np.flatnonzero(depth < 17.0)
        self.brink = np.clip((shore[0] if len(shore) else 156.0) - 2.0, 62.0, g.r * 0.49)

    def width(self, v):
        return 1.41 * super().width(v)


@dataclass
class Reef:
    g: Headland
    bed: Bed
    wet: np.ndarray
    live: np.ndarray
    spring: Cascade | None
    report: dict

    @classmethod
    def form(cls, g, world, *, cascade=True):
        field = g.chart()
        spring = None
        if cascade:
            spring = Cascade(g, field)
            spring.channel(field)
        shape, report = g.rock(field)
        wet = spring.carve(shape) if spring else np.zeros(g.shape, bool)
        heights, green = skin(g, shape, wet)
        bed = Bed(g, heights, wet)
        bank = world.add(palette("lagoon"))
        shape.place(world, bank, "under")
        report.update(
            height=round(g.mid + g.base),
            radius=round(g.pad),
            center=g.o.tolist(),
            cave=round(g.port),
            drop=(spring.pool - g.setting.tide) if spring else 0,
        )
        return cls(g, bed, wet, green, spring, report)

    def water(self, world):
        if self.spring:
            ink = self.spring.paint().finish()
            ink.place(world, world.add(palette("lagoon")), "paint")

    def plant(self, world):
        garden = Meadow(self, world)
        self.report["trees"] = garden.copse(world)
        self.report["gardens"] = garden.dress(world)


class Coast:
    """One terrain and a different local ground query at each natural anchor."""

    def __init__(self, forest, sea=25):
        w = World(forest.town.stage.size)
        w.banks = forest.town.stage.banks.copy()
        self.rocks = w
        self.sea = sea
        seed = forest.town.map.seed
        self.seed = seed
        d = forest.design
        net = d.network
        rng = np.random.default_rng([seed, 8193])
        self.heads = []
        for j, k in enumerate(net.roots):
            radius = d.growth.radius[(net.links == k).any(1)].max() * 1.26
            root = net.xyz[k]
            aim = rng.uniform(-0.52, 0.62) + np.clip((root[0] - 2048) * 0.00032, -0.41, 0.41)
            g = Headland(7853 * seed + j + 133, root, radius, sea, polar(aim), w.size)
            self.heads.append(Reef.form(g, w, cascade=(j % 3 != 1 and g.r > 355)))

    def embed(self, lines, origin, radius, block):
        for part in self.heads:
            if np.allclose(part.g.roots[0], origin):
                return part.bed.embed(lines, origin, radius, block)
        raise ValueError("No island at this root")

    def record(self):
        return [dict(**a.report, roots=a.bed.report()) for a in self.heads]

    def tide(self):
        """Fill one lagoon around the whole archipelago in strips."""
        w = self.rocks
        bank = w.add(palette("lagoon"))
        n = w.size
        at = self.sea
        rng = np.random.default_rng([self.seed, 8194])
        s = 4
        shape = (n // s,) * 2
        land = w.patch([0, 0, at], [n, n, 1])[:, :, 0] > 0
        feet = w.patch([0, 0, 7], [n, n, 1])[:, :, 0] > 0
        base = (feet | land).reshape(n // s, s, n // s, s).any(axis=(1, 3))
        near = nd.distance_transform_edt(~base).astype("f") * s
        x, y = np.ogrid[:n:s, :n:s]
        roots = np.array([r.g.o for r in self.heads])
        # Follow the contour of the islands, allowing deep inlets between
        # stacks. Retain a core among the roots to connect the seaways.
        inner = np.full(shape, -2000.0, np.float32)
        if len(roots) > 2:
            inner.fill(3000.0)
            for a, b, d in ConvexHull(roots).equations:
                np.minimum(inner, -(a * x + b * y + d), out=inner)
        signal = (
            np.maximum(182.0 - near, 232.0 + inner)
            + noise(rng, shape, 36.0) * 39.0
            + noise(rng, shape, 9.7) * 8.0
        )
        signal = nd.gaussian_filter(signal, 6.7)
        signal = np.maximum(signal, 53.0 - near)
        signal = np.minimum(signal, np.minimum.reduce([x.ravel(), n - x.ravel()])[:, None] - 11.0)
        signal = np.minimum(signal, np.minimum.reduce([y.ravel(), n - y.ravel()])[None, :] - 11.0)
        body = nd.label(signal > 0)[0]
        main = body[tuple((roots[0] // s).T)]
        if main == 0 or not np.all(body[base] == main):
            raise ValueError("The sea does not join the islands")
        signal[(body != main) & (signal > 0.0)] = -8.0
        distance = nd.distance_transform_edt(~land).astype("f")
        great = noise(rng, shape, 14.0)
        small = noise(rng, shape, 2.54)
        # Fixed phase in global coordinates avoids seams between strips.
        water = 0
        y = np.arange(n, dtype="f")[None, :]
        shoreline = np.empty((n, n), np.float32)
        for start in range(0, n, 128):
            x = np.arange(start, start + 128, dtype="f")[:, None]
            ij = np.broadcast_arrays((x - 1.5) / s, (y - 1.5) / s)

            def sample(a):
                return nd.map_coordinates(a, ij, order=1, mode="nearest")

            shoreline[start : start + 128] = sample(signal) + 1.44 * sample(small)
        # The high-frequency perturbation can detach the tip of a wave.
        # Establish the seaway after the last perturbation, before filling
        # it downwards. Every submerged column has a path to this surface.
        regions = nd.label(shoreline > 0.0)[0]
        inside = regions[tuple(roots[0])]
        if not inside or np.any(regions[feet | land] != inside):
            raise ValueError("An island is separated from the final shoreline")
        shoreline[regions != inside] = -1.0
        del regions
        for start in range(0, n, 128):
            x = np.arange(start, start + 128, dtype="f")[:, None]
            ij = np.broadcast_arrays((x - 1.5) / s, (y - 1.5) / s)

            def interp(a):
                return nd.map_coordinates(a, ij, order=1, mode="nearest")

            near = distance[start : start + 128]
            broad = interp(great)
            tiny = interp(small)
            stripe = np.cos(0.406 * y + 1.13 * np.cos(0.094 * x) + 1.09 * broad) + 0.51 * np.cos(
                0.198 * y - 0.213 * x + tiny
            )
            banked = ease((146.0 - near) / 137.0)
            base = 192.29 + banked * 1.51 + 0.619 * broad + 0.53 * stripe + 0.32 * tiny
            edge = shoreline[start : start + 128]
            sparkle = (np.sin(y * 0.583 + 1.72 * np.sin(x * 0.09)) > 0.96) & (stripe > 0.64)
            fine = (near < 5.0 + 1.57 * tiny + 1.77 * stripe) | (
                (np.abs(near - 13.0 - 3.0 * tiny) < 1.52) & (stripe > 0.27)
            )
            foam = np.where(near < 3.76 + 2.18 * stripe + 0.62 * tiny, 198, 196)
            hue = np.where(fine, foam, np.where(sparkle, 196, np.clip(np.rint(base), 190, 196)))
            depth = np.arange(at - 6, -1, -1, dtype="f")
            q = np.where(edge[:, :, None] > 0.61 * depth, 191, 0).astype("u1")
            q[:, :, -1] = np.where(edge > 0, hue, 0)
            water += int(np.sum((edge > 0) & ~land[start : start + 128]))
            w.stamp(q, [start, 0, 6], bank, "under")
        return water

    def place(self, world, *, plants=True):
        """Soil surrounds the natural flare. All streets stay above the rock."""
        stone = self.rocks
        sea = self.tide()
        for r in self.heads:
            r.water(stone)
        sea_palette = palette("lagoon")
        which = world.add(sea_palette)
        source = stone.add(sea_palette)
        for k, part in stone.tiles.items():
            tile = world.tiles.get(k)
            if tile is None:
                dst = part if which == source else np.where(part, part % 256 + 256 * which, 0).astype("u2")
                world.tiles[k] = dst
            else:
                good = (tile == 0) & (part != 0)
                tile[good] = part[good] % 256 + 256 * which
        if plants:
            for part in self.heads:
                part.plant(world)
        return sea
