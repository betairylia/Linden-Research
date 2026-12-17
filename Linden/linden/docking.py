"""Approach, fold down, release passengers and reverse the sequence."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from .aerostat import Airship, stack
from .gangway import Plank
from .gantry import gantry, gate
from .ink import Patch
from .operate import FLOOR
from .palette import palette
from .passage import walk
from .turning import Corridor, Vehicle
from .world import World

PIVOT = np.array([512, 242, 182])
DISTANCE = 320


def ease(t):
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


@cache
def controls(run):
    plank = Plank(run)
    return plank, plank.mechanism(0.0), plank.mechanism(1.0)


@cache
def arcs(run):
    """Union of 181 half-degree plank poses, including the attached rails."""
    from .turning import deposit

    board = controls(run)[0]
    full = board.rotate(0.0)
    for i in range(1, 181):
        deposit(full, board.rotate(i / 180.0))
    ropes = stack([board.cables(t) for t in np.linspace(0.0, 1.0, 181)])
    bars = stack([board.grille(t) for t in np.linspace(0.0, 1.0, 25)])
    return full, ropes, bars


@dataclass
class Landing:
    vehicle: Vehicle
    board: Plank
    tower: Patch
    span: Corridor
    tries: list
    spindle: np.ndarray
    theme: str = "lagoon"
    length: int = DISTANCE

    @property
    def offset(self):
        return self.spindle + [0, self.board.run + 1, 0] - self.vehicle.flight.ship.board

    @property
    def door(self):
        return gate(self.spindle)

    def install(self, w, t=None, *, strict=True):
        bank = w.add(palette(self.theme))
        w.stamp(self.tower.a, self.tower.low + self.spindle, bank, "strict" if strict else "paint")
        if t is not None:
            self.put(w, t, bank)
        return bank

    def put(self, w, t, bank):
        if t == 0.0 or t == 1.0:
            p = controls(self.board.run)[1 + int(t)]
        else:
            p = self.board.mechanism(t)
        w.stamp(p.a, self.spindle + p.low, bank)

    def arrive(self, w, t=1.0, angle=0.0, *, strict=True):
        bank = self.install(w, t, strict=strict)
        other = self.vehicle.install(w, self.offset, angle=angle, strict=strict)
        return bank, other

    def measure(self, w, *, rotations=0, paths=False):
        """Use an empty berth in an existing city, or a fresh volume."""
        air = self.vehicle
        ship = air.flight.ship
        before = w.copy()
        self.install(before, 0.0)
        swept = self.span.overlaps(before, self.offset)
        if swept:
            return dict(approach=swept)
        bare = w.copy()
        tower = self.install(bare)
        visitor = air.install(bare, self.offset, angle=None)
        blade = air.rotor.audit(bare, self.offset, count=rotations)
        rotor = air.rotor.initial
        bare.stamp(rotor.a, rotor.low + self.offset, visitor)
        # Compare the detached rotor and shaft with the original isolated
        # hull, before any neighbouring leaves or outer stays enter the box.
        restored = np.where(rotor.a != 0, rotor.a, air.rotor.body.a)
        blade["changed"] = int(np.count_nonzero(restored != ship.canvas.a[air.rotor.sl]))
        start = self.door.stand
        goal = ship.dock.stand + self.offset
        results = {}
        for name, time in [("closed", 0.0), ("lowered", 0.77), ("open", 1.0)]:
            trial = bare.copy()
            self.put(trial, time, tower)
            out = walk(trial, start, materials=FLOOR)
            j, d = out.nearest(goal)
            records = dict(
                steps=(len(out.path(j)) - 1 if d == 0 else None),
                reach=len(out.xyz),
                furthest=int(out.xyz[:, 1].max() - self.spindle[1]) if len(out.xyz) else None,
            )
            if time == 1:
                if paths:
                    records["path"] = out.path(j).tolist()
                inbound = walk(trial, goal, materials=FLOOR)
                dest, err = inbound.nearest(start)
                records["returnSteps"] = len(inbound.path(dest)) - 1 if err == 0 else None
                records["inside"] = ship.travel(model=trial, offset=self.offset, paths=paths)
                if paths:
                    records["back"] = inbound.path(dest).tolist()
                merged = trial.pieces()
                records["pieces"] = len(merged)
                records["outsideMain"] = int(merged[1:, 0].sum())
            results[name] = records
        return dict(approach=swept, propeller=blade, run=self.board.run, choices=self.tries, **results)

    def moving_clearance(self, w):
        """Measure all intermediate parts against both the old site and the hull."""
        test = w.copy()
        bank = self.vehicle.install(test, self.offset)
        panel, cables, lift = arcs(self.board.run)

        def hits(p):
            return test.stamp(p.a, p.low + self.spindle, bank, "check")

        data = dict(panel=hits(panel), rope=hits(cables), grille=hits(lift))
        self.install(test)
        data["gantry"] = hits(panel) - data["panel"]
        return data

    def sequence(self, progress):
        """Parametric motion, with zero travel while the ramp is moving."""
        translate = round(self.length * (1.0 - ease(progress / 0.56)))
        t = ease((progress - 0.58) / 0.4)
        return self.offset + [0, translate, 0], t


def reserve(
    flight: Airship,
    *,
    pivot=PIVOT,
    prior=None,
    runs=(52, 66, 81, 96, 112, 130),
    pad=1,
    travel=DISTANCE,
    shifts=((0, 0, 0),),
):
    air = Vehicle(flight)
    lane = air.corridor(travel, pad)
    trials = []
    for shift, length in ((d, r) for d in shifts for r in runs):
        plank, fixed, _ = controls(length)
        tower = gantry(plank, flight.ship.seed)
        where = np.asarray(pivot, int) + shift
        mooring = Landing(air, plank, tower, lane, trials, where, flight.ship.theme, travel)
        probe = dict(run=length, shift=list(map(int, shift)))
        trials.append(probe)
        w = prior.copy() if prior is not None else World(1152)
        if prior is not None:
            frame = stack([tower, fixed, *arcs(length)])
            cover = w.stamp(frame.a, frame.low + where, w.add(palette(mooring.theme)), "check")
            if cover:
                probe["pier"] = cover
                continue
        mooring.install(w, 0.0)
        try:
            collisions = lane.overlaps(w, mooring.offset)
        except ValueError:
            probe["outside"] = True
            continue
        probe["count"] = collisions
        if collisions == 0:
            return mooring
    raise ValueError(f"No space on approach {trials}")
