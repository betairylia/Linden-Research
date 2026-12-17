"""Surfaces grown around the actual loading areas, retaining the negative space."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from .volume import C, N, X, Y


def noise(rng, n):
    rough = rng.normal(size=(n, n)).astype("f")
    return nd.zoom(rough, N / n, order=3, mode="reflect")[:N, :N]


def setting(foot, walk, rng):
    distance = nd.distance_transform_edt(~foot).astype("f")
    inside = nd.distance_transform_edt(foot).astype("f")
    r = np.hypot(X - C, (Y - C) * 1.07)
    broad = noise(rng, 9)
    bump = noise(rng, 26)
    grit = noise(rng, 70)
    rim = 154 - r + 10 * broad + 3.5 * bump + 1.1 * grit
    rim = np.maximum(rim, 18 - distance)
    if walk is not None:
        rim = np.maximum(rim, 24 - walk.offset)
    rim = np.minimum(rim, np.minimum(np.minimum(X, Y), np.minimum(N - X, N - Y)) - 6)
    return distance - inside, broad, bump, grit, rim


def stack(w, surface, rock, grass, rng, thick=3):
    """Tile stepped slopes in horizontal bands without filling the empty sky."""
    layers = surface.astype(int)
    for k in range(3, int(layers.max()) + 1):
        x, y = np.nonzero(layers >= k)
        dz = layers[x, y] - k
        ink = np.clip(rock[x, y] + ((k + x // 16 + y // 13) % 13 < 3), 141, 148)
        ink = np.where(dz < thick, np.clip(grass[x, y] - dz, 150, 158), ink)
        w.a[x, y, k] = ink


def knoll(w, p, foot, walk):
    r = p.rng(670)
    d, broad, bump, grit, rim = setting(foot, walk, r)
    scale = 13 if p.site == "elder" else 27
    raw = scale + 4 * broad + 1.6 * bump + grit * 0.71
    raw = np.minimum(raw, 8 + np.maximum(0, rim) * 0.84)
    if p.site == "elder":
        raw = np.maximum(raw, 12 + 1.6 * bump)
        raw = np.minimum(18, raw)
    else:
        raw = np.maximum(raw, p.z - 3 - np.maximum(d - 4, 0) * 0.44)
        raw = np.minimum(raw, p.z + 1.6)
    if walk is not None:
        cap = walk.deck() - 2 + np.maximum(0, walk.offset - walk.width) * 0.84
        raw = np.minimum(raw, cap)
        if p.site == "knoll":
            raw = np.maximum(raw, walk.deck() - 4 - np.maximum(0, walk.offset - walk.width) * 0.9)
    height = np.where(rim > 0, np.rint(raw), 0).astype(np.int16)
    stone = np.rint(144 + broad + grit * 0.41)
    grass = np.rint(154 + broad + bump + grit * 0.38)
    stack(w, height, stone, grass, r)
    return height


def island(w, p, foot, walk):
    """Fluted sea stacks. An inclined bore removes rock under the saddle."""
    r = p.rng(673)
    d, broad, bump, grit, rim = setting(foot, walk, r)
    edge = np.minimum(np.minimum(X, Y), np.minimum(N - X, N - Y))
    rho = np.hypot(X - C, (Y - C) * 1.04)
    water = np.maximum(173 - rho + 4 * broad + 1.1 * bump, 18 - d)
    water = np.maximum(water, 19 - walk.offset) if walk else water
    water = np.minimum(water, edge - 3)
    # Water and the shallow surf share the same irregular perimeter.
    for k in range(3, 10):
        sl = w.a[:, :, k]
        ok = water > abs(7 - k) * 1.4
        stripe = (np.sin(Y * 0.63 + 0.7 * bump + 0.45 * broad) > 0.82) & (grit > 0.19)
        col = 192 + (k - 3) // 3 + np.rint(0.6 * broad + 0.38 * bump + 1.6 * stripe)
        sl[ok] = np.clip(col[ok], 191, 196)
    topz = p.z - 4
    shaped = nd.gaussian_filter(d, 6.0)
    ridge = nd.gaussian_filter(noise(r, 37), 1.5)
    width = 17 + broad * 4 + bump * 3.8 + ridge * 2.3 + grit * 1.1
    land = np.zeros((N, N), np.int16)
    xcenter = C + r.uniform(-32, 32)
    length = r.uniform(37, 63)
    if p.voids:
        main = max(p.voids, key=lambda a: a["width"])
        xcenter = main["center"][0]
        length = max(33, main["width"] * 0.88)
    tilt = r.uniform(-0.22, 0.22)
    peak = r.uniform(54, 77)
    # Each lower contour recedes and returns. Different stone bands have
    # independent fractures, making the wet foot wider than the shaft.
    for k in range(5, topz + 1):
        u = k / topz
        slip = (1 - u) * 11
        drift = nd.shift(
            shaped, (slip * np.sin(u * 3.7), -slip * 0.55), order=1, mode="nearest", prefilter=False
        )
        allowance = width + 17 * np.exp(-u * 7) - 14 * np.sin(u * np.pi) ** 0.85
        allowance += (
            np.sin(0.048 * X + k * 0.15)
            + 2 * np.sin(k * 0.06 + Y * 0.078)
            + np.floor((k + 17 * broad) / 18) % 2 * 2.13
        )
        stone = drift < allowance
        # Leave enough stone at the top for the true load-bearing footprint.
        if k > topz - 17:
            stone |= d < 5
        x = (X - xcenter + (Y - C) * tilt + 4 * np.sin(k * 0.073) + bump * 3) / length
        portal = x * x + ((k - 11) / peak) ** 2 < 1.0 + 0.16 * broad + 0.045 * grit
        stone &= ~portal
        if walk is not None:
            # A retaining ramp follows the stairs down the sea stack.
            deck = walk.deck()
            stone |= (walk.offset < walk.width + 5 + 2 * bump + (deck - k) * 0.082) & (k < deck - 3)
            stone &= k <= deck - 2 + np.maximum(walk.offset - walk.width, 0) * 0.79
        stone &= edge > 6.0
        sl = w.a[:, :, k]
        rock = np.rint(144 + broad * 0.82 + ridge * 0.8 + grit * 0.35 + np.sin(k * 0.21 + Y * 0.04))
        sl[stone] = np.clip(rock[stone], 140, 148)
        land[stone] = k
    # A grass lip above sea level and a chalky foam line where rock meets water.
    x, y = np.nonzero(land > 23)
    for dz in range(3):
        w.a[x, y, land[x, y] - dz] = np.clip(154 + bump[x, y] + broad[x, y] - dz, 151, 157)
    coast = nd.distance_transform_edt(land < 9)
    sl = w.a[:, :, 9]
    sel = (coast > 0) & (sl >= 190) & (coast < 9)
    sl[sel] = np.clip(197 - coast[sel] * 0.35 + bump[sel] + 0.6 * grit[sel], 194, 199)
    return land


def landform(w, b, walk, wood=None):
    floor = b.core[:, :, b.plan.z + 4]
    if wood is not None:
        floor = floor | wood[:, :, :20].any(axis=2)
    if b.plan.site == "tide":
        return island(w, b.plan, floor, walk)
    return knoll(w, b.plan, floor, walk)
