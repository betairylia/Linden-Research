"""Fit the original rigid market objects in the built shell.

All stations are expressed in the same 1:1 world coordinates as the roads
and support tree. Occupancy includes empty space inside the reservation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ink import Patch
from ..operate import FLOOR
from ..port.stalls import solid_at
from ..volume import unit
from .ledger import object_for


@dataclass
class Kiosk:
    row: int
    number: int
    business: str
    item: str
    front: np.ndarray
    stand: np.ndarray
    socket: np.ndarray
    look: np.ndarray
    bank: int
    adjust: float

    def reservation(self):
        v = object_for(self.item)
        footprint, ink = solid_at(v, self.look)
        return footprint + self.socket[:2], ink

    def check(self, w):
        foot, ink = self.reservation()
        z = self.socket[2]
        lo = np.r_[foot.min(axis=0), z]
        extent = np.r_[np.ptp(foot, axis=0) + 1, ink.shape[1]]
        box = w.patch(lo, extent)
        got = box[tuple((foot - lo[:2]).T)]
        ref = np.where(ink == 0, 0, ink.astype("u2") + 256 * self.bank)
        lost = int(np.count_nonzero(got != ref))
        eye = self.stand + [0, 0, 14]
        i, j = np.nonzero(ink)
        points = np.c_[foot[i], j + z]
        target = self.socket + np.r_[-3.0 * self.look, min(9, ink.shape[-1] * 0.56)]
        aim = points[np.argmin(np.sum((points - target) ** 2, axis=1))]
        ray = np.rint(np.linspace(eye, aim, 115)).astype(int)
        hit = ray[np.flatnonzero(w.sample(ray))[0]] if not lost else np.array([-1, -1, -1])
        sight = bool(np.any(np.all(hit == points, axis=1)))
        return lost, sight


def fit(w, o, bank, row, k, *, place=True, stair=None, accept=None):
    order = row.run.orders[k]
    item = order.item
    v = object_for(item)
    u = row.doors[k]
    entry = row.at(u, 0)
    stand = row.at(u, row.depth * (0.56 if stair is None else 0.388))
    at = np.rint(o + stand).astype(int)
    low = at - [44, 44, 0]
    a = w.patch(low, (89, 89, max(19, v.shape[-1]) + 1))
    row_bisector = unit(stand[:2] - entry[:2])
    direction = unit(entry[:2])
    A, B = np.mgrid[-3:4, -3:4]
    front = np.rint(o + entry).astype(int)
    options = [(abs(x) + abs(y), x, y) for x in [0, -3, 3, -6, 6, -9, 9] for y in [0, -4, 4, 8, -8, 12, -12]]
    options.sort()
    for mix in (1.0, 0.0, 0.51):
        look = unit(mix * row_bisector + (1 - mix) * direction)
        right = np.array([look[1], -look[0]])
        footprint, content = solid_at(v, look)
        for cost, x, y in options:
            candidate = stand[:2] + x * right + y * look
            center = np.rint(candidate).astype(int) + o[:2]
            position = np.rint(center - look * ((v.shape[1] - 1) / 2 + 6.5)).astype(int)
            I, J = (footprint + center - low[:2]).T
            if I.min() < 0 or J.min() < 0 or I.max() >= 89 or J.max() >= 89:
                continue
            if np.any(a[I, J, 1 : content.shape[1] + 1]) or np.any(a[I, J, 0] == 0):
                continue
            i, j = position - low[:2]
            if not (3 <= i < 86 and 3 <= j < 86):
                continue
            if a[i + A, j + B, 1:19].any() or not np.isin(a[i + A, j + B, 0] & 255, FLOOR).all():
                continue
            kiosk = Kiosk(
                row.id,
                k,
                order.trade,
                item,
                front,
                np.r_[position, o[2]],
                np.r_[center, o[2] + 1],
                look,
                bank,
                float(cost),
            )
            if place or accept is not None:
                p = Patch.blank(low + [0, 0, 1], low + [89, 89, content.shape[1] + 1])
                p.a[I, J] = content
                if accept is not None and not accept(kiosk, p):
                    continue
                if place:
                    p.place(w, bank, "strict")
            return kiosk
    raise ValueError(f"No space for {item} at {row.id}/{k}")
