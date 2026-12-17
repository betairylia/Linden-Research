"""Pair living shopfronts with an independently inspectable walking span."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bower import Pose, bower
from .causeway import crossing
from .operate import FLOOR
from .palette import palette
from .passage import walk
from .piers import Viaduct
from .volume import norm
from .world import World


@dataclass
class Twins:
    seed: int
    first: tuple
    second: tuple

    @property
    def ends(self):
        return [self.first, self.second]

    @property
    def mouths(self):
        return [p.door(h.door) for h, p in self.ends]

    @property
    def goals(self):
        return [p.apply(h.destination) for h, p in self.ends]

    def garden(self):
        w = World(1088)
        banks = []
        for k, (h, p) in enumerate(self.ends, 1):
            _, ink = h.plant(w, p, k)
            banks.append(ink)
        return w, banks

    def plan(self, attempt=0):
        a, b = self.mouths
        if attempt == 0 and self.seed == 0:
            return crossing(a, b, pull=(0.42, 0.565), sag=0.053)
        r = np.random.default_rng([self.seed, 1962, attempt])
        separation = norm((a.rim - b.rim)[:2])
        ratio = abs(a.center[2] - b.center[2]) / separation
        sag = r.uniform(0.024, 0.098) * max(0.08, 1 - ratio * 2.85)
        shift = r.uniform(-0.12, 0.13) * separation
        if attempt:
            shift = r.uniform(-0.37, 0.16) * separation
        return crossing(
            a,
            b,
            pull=r.uniform(0.32, 0.65, 2),
            sag=sag,
            width=r.uniform(10.7, 13.4),
            drift=shift,
            phase=r.uniform(-3, 3),
        )

    def road(self, attempts=30):
        options = []
        for i in range(attempts):
            t = self.plan(i)
            measures = t.stats()
            steep = measures["steep"]
            curl = measures["curvature"]
            if steep < 0.46 and curl < 0.60:
                return t, i
            price = max(0, steep - 0.45) * 7 + max(0, curl - 0.5)
            options.append((price, i, t))
        _, i, t = min(options, key=lambda row: row[0])
        return t, i

    def design(self, street, **kwargs):
        return Viaduct(street, self.ends, 83 if self.seed == 0 else self.seed, **kwargs)

    def install(self, design, choice, *, world=None, paths=False, keep_braid=False):
        w, banks = self.garden() if world is None else world
        bank = w.add(palette("juniper"))
        tr = design.street
        root, deck = design.paint(choice)
        leaves, blocked = tr.band().clear(w, range(170, 190), low=1, high=23)
        # Keep original wood, and by default let new roots stop at the
        # underside of the deck. The first trial kept both indiscriminately.
        part = deck.read(w)
        root.place(w, bank, "under")
        if keep_braid:
            part = deck.read(w)
        below = ((part & 255) >= 160) & ((part & 255) < 170)
        contact = (deck.a != 0) & below
        w.stamp(np.where(contact, 0, deck.a), deck.low, bank)
        travel = []
        for a, b in [self.goals, self.goals[::-1]]:
            go = walk(w, a, materials=FLOOR)
            k, d = go.nearest(b)
            route = go.path(k)
            row = dict(
                reached=bool(d == 0),
                miss=round(float(d), 3) if len(route) else None,
                last=route[-1].tolist() if len(route) else None,
                steps=len(route) - 1 if d == 0 else None,
                explored=len(go.xyz),
            )
            if paths:
                row["route"] = route.tolist()
            travel.append(row)
        report = dict(
            leaf=leaves,
            contacts=blocked,
            wood_below=int(contact.sum()),
            routes=travel,
            reached=all(v["reached"] for v in travel),
        )
        return w, banks, report


def pair(i):
    if i == 0:
        a = bower(83, 1)
        b = bower(53, -1)
        p = Pose(np.array([250, 524, 56]))
        q = Pose(np.array([682, 541, 56]))
    else:
        a = bower(i, 1)
        b = bower(i + 128, -1)
        r = np.random.default_rng([i, 1951])
        p = Pose(np.array([252, 617, 56]), i % 2)
        q = Pose(
            np.array([252 + r.integers(403, 514), 617 + r.integers(-88, 88), r.integers(35, 105)]),
            -((i // 2) % 2),
        )
    return Twins(i, (a, p), (b, q))
