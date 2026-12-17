"""Market streets assembled in the same sparse field as the finished city."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..ferry import WALKABLE
from ..palette import palette
from ..passage import walk
from . import crest, promenade, window
from .gallery import upper
from .ledger import Plan
from .ruler import scheme
from .stair import Stair
from .stall import Kiosk, fit


@dataclass
class District:
    plan: Plan
    o: np.ndarray
    seats: np.ndarray
    stalls: list[Kiosk]
    bank: int
    stairs: list[Stair]

    @property
    def gates(self):
        p = self.plan
        pts = p.outside(p.way.mouths, move=-8.0)
        return self.o + np.rint(pts).astype(int)

    def landmarks(self):
        return np.vstack([self.gates, *[x.stand[None, :] for x in self.stalls]])

    def local_walk(self, w):
        goals = self.landmarks()
        f = walk(w, goals[0], materials=WALKABLE)
        dist = []
        for g in goals:
            i, d = f.nearest(g)
            dist.append(None if d else len(f.path(i)) - 1)
        return dist


def fit_row(world, origin, bank, row, flight, furnish, repairs):
    if flight:
        flight.install(world, origin, bank)
    if not furnish:
        return []
    booths = [fit(world, origin, bank, row, i, stair=flight) for i in range(len(row.run.orders))]
    if flight:
        for level in range(1, len(flight.floors)):
            booths.append(upper(world, origin, bank, flight, level, repairs=repairs))
    return booths


def landings(world, origin, bank, row, flight, repairs):
    """A turn at the top of a stair can pinch shut on a curved wall.

    Give both landings another voxel before reversing the flight. Install
    every level again on a clean copy. The district flood remains mandatory.
    """
    original = None
    for inset in (0, 1, 2, 4, 6):
        length = flight.length - 2 * inset
        if length < 1.7 * max(np.diff(flight.floors)):
            break
        for reverse in (flight.reverse, not flight.reverse):
            trial = replace(flight, start=flight.start + inset, length=length, reverse=reverse)
            layer = world.copy()
            moves = []
            try:
                stalls = fit_row(layer, origin, bank, row, trial, True, moves)
            except ValueError as exc:
                if original is None:
                    original = exc
                continue
            if reverse != flight.reverse or inset:
                repairs.append(
                    dict(
                        item="stair",
                        row=row.id,
                        inset=inset,
                        reverse=reverse,
                        before=flight.length,
                        after=length,
                    )
                )
            repairs.extend(moves)
            world.tiles = layer.tiles
            return trial, stalls
    if original is None:
        raise ValueError("Stair run too short")
    raise original


def build(plan, world, o, *, shell=True, furnish=True, upstairs=True, repairs=None):
    origin = np.asarray(o, int)
    bank = world.add(palette(plan.theme))
    seats = promenade.erect(plan, world, origin, bank)
    rows = [scheme(plan, i) for i in range(len(plan.runs))]
    for row in rows:
        window.walls(row).draw(world, bank, origin)
        if shell:
            crest.cover(row).draw(world, bank, origin)
    stalls = []
    stairs = []
    for row in rows:
        flight = Stair.for_strip(row) if upstairs else None
        if flight and furnish and repairs is not None:
            flight, booths = landings(world, origin, bank, row, flight, repairs)
        else:
            booths = fit_row(world, origin, bank, row, flight, furnish, repairs)
        if flight:
            stairs.append(flight)
        stalls.extend(booths)
    return District(plan, origin, seats, stalls, bank, stairs)
