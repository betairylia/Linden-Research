"""A little lateen rig for scale. Its hull and sail are independent sweeps."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd
from .runs import index
from .volume import N, C, norm, polar


def berth(w, p, station=None):
    """Test the full keel and mast against the actual port."""
    rng = p.rng(282)
    grid = w.a
    sea = (grid[:, :, 8] >= 190) & (grid[:, :, 8] <= 199)
    mask = sea & ~np.any(
        (grid[:, :, 9:78] > 0) & ((grid[:, :, 9:78] < 190) | (grid[:, :, 9:78] > 199)), axis=2
    )
    if station:
        mask[station.x - 42 : station.x + 43, station.y - 49 : station.y + 27] = False
    free = nd.distance_transform_edt(mask)
    cells = np.column_stack(np.nonzero(mask & (free > 15.0) & (np.arange(N)[None, :] < 166)))
    if len(cells) == 0:
        return
    groups = rng.integers(0, len(cells), size=360)
    base = cells[groups]
    heading = rng.uniform(-0.63, 0.59, len(base))
    d = polar(heading)
    direction = -1 if rng.random() < 0.47 else 1
    d *= direction
    samples = np.linspace(-1.05, 1.06, 14)
    scale = rng.uniform(25.5, 42.0, len(base))
    keel = base[:, None, :] + d[:, None, :] * samples[None, :, None] * scale[:, None, None]
    margin = free[index(keel)] - np.maximum(5.0, 13.6 * (1.0 - samples**2))
    valid = np.min(margin, axis=1) > 1
    if not valid.any():
        return
    target = C + np.array([-43.0 * station.side, -117.0]) if station else np.array([161.0, 73.0])
    best = np.argmax(np.where(valid, scale - 0.26 * norm(base - target) - abs(heading) * 4, -1e9))
    draw(w, base[best], d[best], scale[best], rng)
    return dict(center=base[best].tolist(), bow=d[best].round(3).tolist(), length=round(scale[best] * 2, 3))


def draw(w, center, d, half, rng):
    n = np.array([-d[1], d[0]])
    k = half / 35.0

    def at(u, v, h):
        return np.r_[center + k * (d * u + n * v), 9.0 + h * k]

    a, x, y, z = w.patch([*(center - half - 9), 5], [*(center + half + 9), 26])
    u = ((x - center[0]) * d[0] + (y - center[1]) * d[1]) / k
    v = ((x - center[0]) * n[0] + (y - center[1]) * n[1]) / k
    h = (z - 9) / k
    length = np.maximum(0.02, 33.0 + 0.31 * h)
    width = (1 - abs(u / length) ** 2.6) * 10.85 - 0.057 * (h - 5.7) ** 2
    top = 7.8 + 6.3 * (abs(u) / 35.0) ** 3
    body = (width > abs(v)) & (h < top) & (h >= -2.3)
    rim = body & ((width - abs(v) < 2.3) | (h < 4))
    a[rim] = 45
    a[body & (h >= 3) & (h < 5.4)] = 55
    a[rim & (h > 1.0) & (h < 3.1)] = 3
    a[rim & (h > top - 2.0)] = 105
    for i in (-1, 1):
        w.line(at(0, 0, 5), at(0, i * 9, 8), 1.3, 44)
        w.line(at(i * 22, 0, 3), at(i * 22, 0, 9), 1.27, 42)
        w.line(at(i * 22, -6.7, 8), at(i * 22, 6.7, 8), 1.21, 55)
    w.tube([at(26, 0, 6), at(35.0, 0, 13.0), at(38.0, 0, 18.0), at(36.0, 0, 20.0)], [2.1, 1.7, 1.3, 1.12], 45)
    w.oval(at(36, 0, 20), 1.88, 105)
    w.line(at(3, 0, 4), at(3, 0, 61), 1.25, 43)
    w.oval(at(3, 0, 61), 1.67, 106)
    flag = [at(3 - 15 * t, 1.54 * np.sin(t * 6), 59 - 2 * t) for t in np.arange(0.0, 1.0, 0.05)]
    w.tube(flag, [2.78, 1.0], 212)
    var = rng.choice([212, 3, 73])
    # A leech curves in two dimensions under the apparent wind.
    for sign in (-1, 1):
        reach = 30 if sign < 0 else 26
        span = 37 if sign < 0 else 30
        for row, t in enumerate(np.linspace(0, 1, 75)):
            v = np.linspace(0, 1, 55)
            u = 3.0 + sign * (0.2 + v * reach * (1.0 - t) ** 0.84)
            height = 15 + span * t + 0.084 * abs(u - 3)
            billow = np.sin(v * np.pi) * (1.0 - t**1.58) * (-6 if sign < 0 else -4)
            cloth = np.array([at(a, b, c) for a, b, c in zip(u, billow, height)])
            ink = (var + row % 2) if (row < 9 or 17 < row < 24) else (28 if sign < 0 else 27)
            w.scatter(cloth, 0.97, ink)
        w.line(at(3, 0, 15), at(3 + sign * reach, 0, 17.5), 1.13, 46)
        w.line(at(3, 0, 14), at(3 + sign * reach * 0.74, 0, 9), 0.99, 43)
    # A little foam where the keel meets the tide.
    for sign in [-1, 1]:
        for j in range(29):
            u = rng.uniform(-29, 29)
            edge = sign * ((1.0 - abs(u / 33.0) ** 2.6) * 10.6 + rng.uniform(0.3, 3.1))
            w.oval(at(u, edge, 0.23), (1.44, 1.3, 0.98), int(rng.choice([196, 197, 198])))
