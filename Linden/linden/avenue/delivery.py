"""Change the circulation while holding every fixture and goal still."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..balance import DENSITY
from ..ink import Patch
from ..palette import palette
from . import crest, promenade, window
from .district import District
from .ledger import outline
from .ruler import scheme

BULK = DENSITY.copy()
BULK[151:160] = 0.11
BULK[170:190] = 0.04
BULK[201:210] = 1.13
BULK[210:220] = 0.04


def load(w):
    hist = np.zeros(256, np.int64)
    for a in w.tiles.values():
        hist += np.bincount((a & 255).astype(np.uint8).ravel(), minlength=256)
    return dict(filled=int(hist[1:].sum()), weight=round(float(BULK @ hist) * 0.001, 5))


def rebuild(d, world, run, extra):
    """Retain flight length on the original inner stringer."""
    if not 0 <= extra <= 32:
        raise ValueError("Invalid displacement")
    index = run.row.id
    old = d.plan
    bar = old.runs[index]
    orders = [replace(q, depth=q.depth + extra) for q in bar.orders]
    bars = old.runs.copy()
    bars[index] = replace(bar, orders=orders)
    plan = replace(old, runs=bars, outer=outline(old.way, bars))
    bank = world.add(palette(plan.theme))
    o = d.o
    seats = promenade.erect(plan, world, o, bank)
    # Just one continuous facade moves out. No fitting is stretched.
    stairs = []
    for i in range(len(plan.runs)):
        row = scheme(plan, i)
        window.walls(row).draw(world, bank, o)
        crest.cover(row).draw(world, bank, o)
        for st in d.stairs:
            if st.row.id == i:
                q = replace(st, row=row, widening=extra) if i == index else st
                q.install(world, o, bank)
                stairs.append(q)
    kept = []
    for k in d.stalls:
        foot, ink = k.reservation()
        a = np.r_[foot.min(0), k.socket[2]]
        b = np.r_[foot.max(0) + 1, k.socket[2] + ink.shape[-1]]
        contents = world.patch(a - [0, 0, 1], b - a + [0, 0, 1])
        xy = tuple((foot - a[:2]).T)
        test = contents[xy]
        if test[:, 1:].any() or np.any(test[:, 0] == 0):
            raise ValueError(f"Conflicting {k.item} at {k.row}/{k.number}")
        patch = Patch.blank(a, b)
        patch.a[xy] = ink
        patch.place(world, bank, "strict")
        kept.append(replace(k, bank=bank))
    return District(plan, o, seats, kept, bank, stairs)
