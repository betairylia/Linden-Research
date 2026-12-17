"""A spring bed, a ballistic sheet of water and tide lines around a fractured island."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from ..ink import Pens
from .strata import ease, noise, oval, top


class Spring:
    def __init__(self, g, q):
        self.g = g
        self.source = g.spring - 9.0
        self.phase = g.phase
        self.start = -53.0
        self.pool = round(g.setting.tide + 25.0 + 5.0 * np.cos(self.phase))
        v = np.linspace(0.0, 141.0, 142)
        ij = g.xy(self.line(v), v) - g.low[:2]
        depth = nd.map_coordinates(q[:, :, 1], ij.T, order=1)
        shore = np.flatnonzero(depth < 12.0)
        self.brink = np.clip((shore[0] if len(shore) else 110.0) - 6.0, 39.0, 118.0)

    def line(self, v):
        # Freeze the lateral slope when the sheet leaves the shore.
        v = np.asarray(v)
        return self.source + 10.0 * np.sin(v * 0.047 + self.phase) + 5.0 * np.sin(v * 0.083 + 1.7)

    def width(self, v):
        return 10.7 + 8.3 * np.exp(-(((v - self.start) / 24.0) ** 2)) + 1.6 * np.sin(0.08 * v + self.phase)

    def level(self, v):
        return self.pool + np.rint(3.0 * np.clip((self.brink - v) / (self.brink - self.start), 0, 1))

    def channel(self, q):
        """Resolve the height of banks and the scoured lip before sampling layers."""
        g = self.g
        u, v = g.plane()
        s = np.clip(v, self.start, self.brink)
        d = np.hypot(u - self.line(s), v - s) - self.width(s)
        edge = self.brink - v
        apron = ease((36.0 - d) / 29.0) * (1.0 - q[:, :, 2]) * ease((edge + 7.0) / 14.0)
        q[:, :, 0] += apron * (self.level(s) + 4.8 + 0.34 * np.maximum(0.0, d) - q[:, :, 0])
        q[:, :, 1] = np.maximum(q[:, :, 1], np.minimum(38.0 - d, edge + 16.0))
        q[:, :, 2] = np.maximum(q[:, :, 2], 0.93 * apron)
        # Give the falling water an opening even if a downstream outcrop lies beyond.
        exposure = ease((19.0 - abs(u - self.line(self.brink))) / 6.0) * ease((v - self.brink + 9.0) / 8.0)
        q[:, :, 1] -= exposure * np.clip(q[:, :, 1] - (self.brink - v - 9.0), 0.0, 120.0)

    def carve(self, p):
        g = self.g
        u, v = g.plane()
        s = np.clip(v, self.start, self.brink)
        local = u - self.line(s)
        rim = np.hypot(local, v - s) - self.width(s)
        mask = (rim < 3.8) & (v < self.brink + 1.0)
        i, j = np.nonzero(mask)
        dx = rim[mask, None]
        z = np.arange(p.a.shape[2])[None, :]
        level = self.level(s[mask, None])
        bed = level - 5 + np.maximum(dx + 2.0, 0.0) * 0.7
        row = p.a[i, j]
        dry = np.where((row > 0) & (z < bed), row, 144)
        dye = 194 + np.rint(
            1.2 * np.sin(0.69 * local[i, j, None] + 0.044 * s[i, j, None]) + np.cos(0.81 * s[i, j, None])
        )
        water = np.where(dx > -1.0, 197.0, dye)
        a = np.where(z <= bed, dry, np.where(z <= level, water, 0))
        edge = np.where(z <= level + 3.0, np.maximum(row, 145), row)
        p.a[i, j] = np.where(dx < 0, a, edge)
        return (rim < 4.0) & (v < self.brink + 5.0)

    def paint(self):
        g = self.g
        rng = np.random.default_rng([g.seed, 3220])
        w = Pens()
        z0 = self.pool + g.base
        leap = z0 - g.sea
        v = self.brink
        span = self.width(v)
        # Vary the takeoff speed across the lip. A sheet of adjacent
        # ballistic arcs maintains a continuous edge without a planar slab.
        x = np.linspace(-span, span, 1 + round(2.0 * span))
        phase = rng.uniform(0.0, 6.0)
        dx = x[:, None]
        t = np.linspace(0, 1, max(92, int(leap * 1.96)))[None, :]
        jet = 0.53 * leap + 1.56 * np.sin(dx * 0.39 + phase) + 2.63 * np.sin(dx * 0.134)
        reach = v - 2.0 + t * jet
        u = self.line(v) + dx * (1.0 - 0.21 * t) + 0.63 * np.cos(t * 8.3 + dx * 0.23)
        z = z0 - 0.35 - leap * t**2 - 1.02 * t + 0.46 * np.sin(0.85 * dx + t * 7.0)
        hit = self.g.xy(u[:, -1], reach[:, -1])
        flip = np.cos(dx * 0.9 + phase + 1.32 * t)
        ink = 194 + np.rint(2.17 * flip + np.sin(dx * 0.38))
        ink = np.where((t > 0.81) | (np.abs(dx) > span - 1.3), 198.0, ink)
        ink = np.where(t < 0.16, 197.0, ink)
        p = np.c_[g.xy(u, reach).reshape(-1, 2), z.ravel()]
        w.scatter(p, 1.87, ink.ravel())
        for i in range(0, len(dx), 3):
            b = hit[i]
            w.oval([*b, g.sea + 0.54], (5.31, 5.74, rng.uniform(2.0, 4.36)), 198)
            for _ in range(5):
                shift = rng.normal(0.0, 5.3, 2)
                w.oval([*(b + shift), g.sea + 0.71], (3.2, 3.1, 1.83), rng.choice([196, 197, 198, 199]))
        return w


def ocean(g, p, *, banks=True):
    """Keep depressions connected to the incoming tide, preserving the tunnel floor."""
    a = p.a
    t = g.sea - g.base
    if t < 4 or t + 3 >= a.shape[2]:
        raise ValueError("The ocean floor and tide must lie inside the draw volume")
    u, v = g.plane()
    rng = np.random.default_rng([g.seed, 3221])
    broad = noise(rng, g.shape, 46.0)
    grit = noise(rng, g.shape, 6.0)
    border = oval(u, v, 8.0, 15.0, g.r * 0.899, g.r * 0.768, 2.27)
    signal = border + 9.4 * broad + 1.81 * grit
    # Always encompass the bottom of detached sea stacks and the full dock.
    rock = a[:, :, : t + 1].any(axis=2)
    coast = nd.distance_transform_edt(~rock)
    signal = np.maximum(signal, 16.0 - coast)
    dock = g.uv(g.pier)
    signal = np.maximum(signal, oval(u, v, dock[0], dock[1] - 5.0, 70.0, 68.0))
    x, y = np.ogrid[-g.r : g.r + 1, -g.r : g.r + 1]
    signal = np.minimum(signal, g.r - 3 - np.maximum(abs(x), abs(y)))
    # Filter only the outer diorama silhouette. Tiny false islands of
    # water at its edge would otherwise hang without any seabed.
    signal = nd.gaussian_filter(signal, 3.6)
    body = np.zeros_like(signal, dtype=bool)
    body[g.r, g.r] = True
    keep = nd.binary_propagation(body, mask=signal > 0.0)
    if banks and np.any(rock & ((signal < 0.51 * t + 1.0) | ~keep)):
        # Sometimes a chip reaches farther than the initial waterline.
        # A submerged spit links those outliers back to the nearest bed.
        body0 = keep & (signal > 0.51 * t + 1.0)
        distance, near = nd.distance_transform_edt(~body0, return_indices=True)
        rays = rock & ~body0
        ribbon = np.zeros_like(rays)
        i, j = np.nonzero(rays)
        dst = near[:, i, j]
        steps = int(np.ceil(distance[rays].max() * 1.6))
        for u0 in np.linspace(0.0, 1.0, steps + 1):
            k, l = np.rint(np.array([i, j]) * (1.0 - u0) + dst * u0).astype(int)
            ribbon[k, l] = True
        signal = np.maximum(signal, 0.51 * t + 5.0 - nd.distance_transform_edt(~ribbon))
        keep = nd.binary_propagation(body, mask=signal > 0.0)
    signal[~keep] = -1.0
    top_water = (signal > 0) & (a[:, :, t] == 0)
    dist = nd.distance_transform_edt(a[:, :, t] == 0)
    ripple = np.cos(0.46 * v + 0.76 * np.cos(u * 0.114) + 1.42 * broad) + 0.53 * np.cos(0.44 * v + 0.271 * u)
    shallow = 1.25 * ease((46.0 - dist) / 39.0)
    base = 192.11 + shallow + 0.61 * broad + 0.61 * ripple + 0.25 * grit
    foam = np.where(dist < 2.3 + 1.36 * ripple + 0.7 * grit, 198, 196)
    breaker = (dist < 4.0 + 1.29 * grit + 1.66 * ripple) | ((abs(dist - 9.0 - grit) < 1.26) & (ripple > 0.6))
    flare = (np.sin(v * 0.521 + 1.7 * np.sin(0.111 * u)) > 0.92) & (ripple > 0.58)
    hue = np.where(breaker, foam, np.where(flare, 196, np.clip(np.rint(base), 190, 196)))
    for z in range(t + 1):
        available = (signal > 0.51 * (t - z)) & (a[:, :, z] == 0)
        a[:, :, z][available] = 191 if z < t else hue[available]
    return top_water


def skin(g, p, wet):
    """Grass hugs the shallow upper crust. Steep rock keeps its exposed bands."""
    rng = np.random.default_rng([g.seed, 3222])
    a = p.a
    h = top(a)
    m = nd.gaussian_filter(h.astype(np.float32), 1.7)
    std = np.hypot(*np.gradient(m))
    n = noise(rng, h.shape, 14.0)
    fine = noise(rng, h.shape, 4.0)
    level = g.sea - g.base
    live = (h > level + 6) & ~wet
    ok = live & (std < 1.23 + 0.37 * n) & (n + 0.36 * fine + 0.032 * (h - level) > 0.13)
    k = 154.0 + 1.11 * n + 0.71 * fine - 0.96 * std
    for t in range(5):
        hit = ok & ((3.5 + n * 0.7 + fine - std) > t)
        i, j = np.nonzero(hit)
        z = h[hit] - t
        take = (a[i, j, z] >= 140) & (a[i, j, z] < 150)
        a[i[take], j[take], z[take]] = np.clip(np.rint(k[hit][take] - 1.31 * t), 150, 158)
    return h, ok
