"""Test the foyer, stair exits and front of a rigid object together."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from ..ink import Patch
from ..operate import FLOOR
from ..port.stalls import solid_at
from ..volume import norm, unit
from .ledger import object_for
from .stall import Kiosk


def floor_mask(w, flight, o, level, h):
    row = flight.row
    v = np.linspace(0, row.length, round(1.5 * row.length) + 1)
    points = np.vstack([row.at(v, k) for k in (0, row.depth)])[:, :2] + o[:2]
    lower = np.r_[np.floor(points.min(axis=0) - 7).astype(int), o[2] + flight.floors[level]]
    size = np.r_[np.ceil(points.max(axis=0) + 8).astype(int) - lower[:2], h + 1]
    box = w.patch(lower, size)
    valid = np.isin(box[:, :, 0] & 255, FLOOR) & ~box[:, :, 1:19].any(axis=2)
    center = [flight.route(level - 1)[-1, :2]]
    if level < len(flight.floors) - 1:
        center.append(flight.route(level)[0, :2])
    goals = np.rint(np.array(center) + o[:2]).astype(int) - lower[:2]
    return lower, box, valid, goals


def on_landing(lo, free, goals, disk):
    """Allow the nominal end of a stair to slide inside its own landing.

    A projected center can round just inside the body clearance of a rail.
    Require a complete footprint within one body radius and retain both
    landings. Full three-dimensional travel is checked again after fitting.
    """
    mask = nd.binary_erosion(free, disk)
    if np.all(mask[tuple(goals.T)]):
        return goals, []
    room = np.argwhere(mask)
    result = goals.copy()
    moved = []
    for k, p in enumerate(goals):
        if mask[tuple(p)] or not len(room):
            continue
        d2 = ((room - p) ** 2).sum(1)
        j = np.argmin(d2)
        if d2[j] > 9:
            continue
        result[k] = room[j]
        moved.append(
            dict(item="landing", end=k, before=(lo + [*p, 0]).tolist(), after=(lo + [*room[j], 0]).tolist())
        )
    return result, moved


def upper(w, origin, bank, flight, level, *, repairs=None):
    """One selected asset per upper destination, trial orientation and access."""
    row = flight.row
    rng = row.rng(814 + level)
    item = str(rng.choice(["Bench", "Shelf", "Desk", "Showcase"]))
    data = object_for(item)
    h = data.shape[-1]
    lo, box, free, goals = floor_mask(w, flight, origin, level, max(h, 19))
    whole = (box[:, :, 0] != 0) & ~box[:, :, 1 : h + 1].any(axis=2)
    disk = np.arange(-3, 4) ** 2
    foot = disk[:, None] + disk <= 9
    if repairs is not None:
        goals, shifted = on_landing(lo, free, goals, foot)
        repairs.extend(dict(row=row.id, level=level, **event) for event in shifted)
    reach = (data.shape[1] - 1) / 2 + 6.5
    columns = np.arange(len(row.doors))
    columns = columns[np.argsort(abs(row.doors - row.doors[row.king]))]
    offsets = [
        (abs(x) + abs(y), x, y) for x in [0, -5, 5, -10, 10, -16, 16] for y in [0, -3, 3, -6, 6, -9, 9]
    ]
    offsets.sort()
    trade = row.run.orders[row.king].trade
    shift = origin[:2] - lo[:2]
    for slot in columns:
        u = row.doors[slot]
        entry = row.at(u, 0)[:2]
        bisect = unit(row.at(u, row.depth * 0.388)[:2] - entry)
        face = unit(entry)
        for mix, sign in [(1, 1), (0, -1), (0, 1), (0.5, -1)]:
            d = unit((mix * bisect + (1 - mix) * face) * sign)
            across = np.array([d[1], -d[0]])
            target = row.at(u, row.depth * 0.388 if sign == 1 else 13)[:2]
            xy, c = solid_at(data, d)
            for cost, x, y in offsets:
                loc = np.rint(target + d * y + across * x).astype(int) + shift
                z = np.rint(loc - reach * d).astype(int)
                a, b = (xy + loc).T
                if (
                    min(*z, a.min(), b.min()) < 0
                    or max(z[0], a.max()) >= len(box)
                    or max(z[1], b.max()) >= box.shape[1]
                ):
                    continue
                if not (whole[a, b].all() and free[tuple(z)]):
                    continue
                # Pretend the entire socket is occupied, including the
                # space between the legs. Both stairs must remain reachable.
                clear = free.copy()
                clear[a, b] = False
                cells = nd.binary_erosion(clear, foot)
                if not cells[tuple(z)]:
                    continue
                ids = nd.label(cells)[0]
                region = ids[tuple(z)]
                if not np.all(ids[tuple(goals.T)] == region):
                    continue
                low = np.r_[a.min(), b.min(), 1]
                p = Patch.blank(lo + low, lo + [a.max() + 1, b.max() + 1, h + 1])
                p.a[a - low[0], b - low[1]] = c
                p.place(w, bank, "strict")
                stand = lo + [*z, 0]
                socket = lo + [*loc, 1]
                initial = row.at(row.doors[row.king], row.depth * 0.388)[:2] + origin[:2]
                adjustment = (
                    round(float(norm(initial - socket[:2])), 2)
                    if cost or mix != 1 or slot != row.king
                    else 0.0
                )
                return Kiosk(
                    row.id, -level, trade, item, lo + [*goals[0], 0], stand, socket, d, bank, adjustment
                )
    raise ValueError(f"Unreachable {item} in {row.id} on gallery {level}")
