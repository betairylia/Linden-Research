"""Rigid market fittings. Their local +Y faces away from the passenger."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..brief import Fixture
from ..fixtures import Block, asset, counter, instance, stamp
from ..volume import unit


def desk(tea=False):
    p = Block(Fixture("茶摊" if tea else "票窗", 15, 7, 31))
    counter(p)
    for side in (-1, 1):
        x = side * 13
        p.box(x - 1, -3, 8, x + 1, -1, 26, 44)
        p.box(x - 1, 4, 10, x + 1, 6, 26, 45)
        for z in (13, 23):
            p.box(x - 1, -4, z, x + 1, -1, z, 105)
        # A small glass lamp overhangs each corner.
        p.box(x, -6, 23, x, -3, 24, 103)
        p.oval(x, -5, 21, 2.0, 2.0, 2.6, 130)
        p.oval(x, -5, 21, 1.65, 1.76, 1.75, 132)
        p.box(x - 1, -6, 19, x + 1, -4, 19, 105)
        p.box(x - 1, -6, 24, x + 1, -4, 24, 105)
    p.box(-14, 4, 12, 14, 6, 17, 52)
    p.box(-14, 4, 18, 14, 5, 19, 44)
    p.box(-15, -5, 25, 15, 6, 26, 44)
    p.box(-15, -6, 26, 15, -6, 27, 105)
    for i in range(-15, 16):
        peak = round(30 - 3 * (abs(i) / 15.0) ** 1.5)
        c = 84 if tea else 74
        p.box(i, -5, 27, i, 6, peak, c + ((i // 3) % 2))
        p.box(i, -7, 24 + abs(i % 6 - 3) // 2, i, -6, 25, c + 2 * ((i // 3) % 2))
        p.box(i, -5, peak, i, 6, peak, c + 2)
    # A shelf busy with ticket rolls or a little row of tea canisters.
    for i, x in enumerate(range(-9, 11, 4)):
        if tea:
            p.oval(x, 4, 21, 1.56, 1.76, 2.6, 73 + 2 * (i % 3))
            p.oval(x, 4, 23, 1.75, 1.84, 0.78, 105)
        else:
            p.box(x - 1, 3, 20, x + 1, 5, 23, 113 + i)
            p.box(x, 2, 20, x, 3, 23, 105)
    if tea:
        p.box(-6, -4, 12, 6, 2, 13, 52)
        p.oval(-2, -2, 16, 3.15, 2.54, 2.66, 72)
        p.oval(-2, -2, 18, 2.23, 1.91, 0.96, 105)
        p.oval(-5, -2, 17, 2.0, 1.26, 1.0, 73)
        p.oval(4, -1, 14, 1.55, 1.47, 2.0, 29)
    return p.a


@lru_cache(maxsize=None)
def display(name):
    if name == "tickets" or name == "tea":
        return desk(name == "tea")
    return asset({"luggage": "Crates", "seats": "Bench"}[name])


def solid_at(data, look):
    center = np.array([48, 48, 1])
    record = dict(socket=center, look=look)
    sl, mask, g = stamp(record, data=data)
    grid = np.argwhere(mask) + [sl[0].start, sl[1].start] - center[:2]
    return grid, g


def fit(patch, tr, stop):
    # Search alternatives in order of proximity to the planned activity.
    a = display(stop.role)
    h = a.shape[2]
    origin = -patch.low
    route = tr.center(np.arange(tr.run + 1))
    best = None
    for ds in (0, -3, 3, -7, 7, -11, 11, -15, 15):
        s = stop.s + ds
        if not tr.start + 12 < s < tr.end - 12:
            continue
        for turn in (1.0, 0.43, 0.0):
            d = stop.side * unit(np.array([1.0, -turn * tr.center(s, 1)]))
            # Work in socket coordinates until every addressed voxel fits.
            sl, mask, _, _ = instance([48, 48, 1], d, a.shape)
            shift = np.argwhere(mask) + [sl[0].start - 48, sl[1].start - 48]
            for margin in (23.0, 20.0, 26.0, 17.0, 29.0, 15.0, 32.0, 13.0):
                trial = abs(margin - 24.0) + 0.77 * abs(ds) + 3.0 * (1 - turn)
                if best is not None and trial >= best[0]:
                    continue
                place = np.rint(tr.point(s, stop.side * margin)[:2]).astype(int)
                stand = np.rint(place - d * ((a.shape[1] + 1) * 0.5 + 5.0)).astype(int)
                cells = shift + place
                along = cells[:, 1] - tr.low
                if np.any((along < 0) | (along > tr.run)):
                    continue
                gap = (cells[:, 0] - route[along]) * stop.side
                if np.min(gap) < 6.4:
                    continue
                points = cells + origin[:2]
                if np.any(points < 0) or np.any(points >= patch.a.shape[:2]):
                    continue
                x, y = points.T
                floor = origin[2]
                if np.any(patch.a[x, y, floor] == 0):
                    continue
                if patch.a[x, y, floor + 1 : floor + 1 + h].any():
                    continue
                j, k = stand + origin[:2]
                if patch.a[j - 3 : j + 4, k - 3 : k + 4, floor + 1 : floor + 19].any():
                    continue
                best = (trial, place, stand, d)
        if best is not None and best[0] < 3.0:
            break
    if best is None:
        raise ValueError(f"Blocked {stop.role} on branch {tr.seed}")
    score, place, stand, d = best
    xy, occupancy = solid_at(a, d)
    x, y = (xy + place + origin[:2]).T
    patch.a[x, y, origin[2] + 1 : origin[2] + 1 + h] = occupancy
    return dict(
        stand=np.r_[stand, 0],
        face=d,
        center=np.r_[place, 1],
        size=np.array(a.shape),
        score=round(float(score), 2),
    )
