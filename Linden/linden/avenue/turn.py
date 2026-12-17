"""Trace an inaccessible goal to the object obstructing its approach."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..ferry import WALKABLE
from ..passage import walk
from .ruler import scheme
from .stall import fit


def blocked(w, d):
    pts = d.landmarks()
    state = walk(w, pts[0], materials=WALKABLE)
    keys = np.ravel_multi_index(state.xyz.T, (w.size,) * 3)
    ids = np.ravel_multi_index(pts.T, (w.size,) * 3)
    return np.flatnonzero(~np.isin(ids, keys))


def without(w, kiosk):
    """Remove only the object's own ink. The caller retains the original."""
    v = w.copy()
    pts, colors = kiosk.reservation()
    i, z = np.nonzero(colors)
    xyz = np.c_[pts[i], kiosk.socket[2] + z]
    if np.any(v.sample(xyz) != colors[i, z].astype(np.uint16) + 256 * kiosk.bank):
        raise ValueError("The fitting was overwritten")
    a = xyz.min(0)
    patch = v.patch(a, xyz.max(0) - a + 1)
    patch[tuple((xyz - a).T)] = 0
    v.stamp(patch, a, None, "overwrite")
    return v


def clear_landing(w, d):
    """Leave working streets alone. Refit one object only if taking it out helps."""
    missing = blocked(w, d)
    if len(missing) == 0:
        return d, None
    for j, k in enumerate(d.stalls):
        if k.number < 0:
            continue
        floor = without(w, k)
        # Removing this object should restore access to *all* targets. Keep
        # its old stand in the check, so an obstructed stand is not dropped.
        if len(blocked(floor, d)):
            continue

        def accept(item, patch):
            stalls = d.stalls.copy()
            stalls[j] = item
            test = replace(d, stalls=stalls)
            v = floor.copy()
            patch.place(v, k.bank, "strict")
            return not len(blocked(v, test)) and all(q.check(v) == (0, True) for q in stalls)

        row = scheme(d.plan, k.row)
        stair = next((q for q in d.stairs if q.row.id == k.row), None)
        try:
            new = fit(floor, d.o, k.bank, row, k.number, stair=stair, accept=accept)
        except ValueError:
            continue
        record = dict(
            item=k.item,
            index=j,
            before=k.socket.tolist(),
            after=new.socket.tolist(),
            blocked=missing.tolist(),
        )
        w.tiles = floor.tiles
        d.stalls[j] = new
        return d, record
    raise ValueError(f"Unreachable landmarks {missing.tolist()} on {d.plan.seed}")
