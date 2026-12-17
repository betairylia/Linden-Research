"""Combine a tidal passage, the footprint of a settlement, and a planted headland."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..palette import palette
from .fairway import Envelope
from .shingle import dredge
from .skiff import Passage
from .soil import Bed
from .strata import Haven
from .water import Spring, ocean, skin


@dataclass
class Island:
    g: Haven
    bed: Bed
    p: object
    wet: np.ndarray
    live: np.ndarray
    spring: Spring
    report: dict
    passage: Passage
    mast: int

    @classmethod
    def around(cls, host, seed, *, sea=26, mast=56, right=(0.758, 0.652), landing=None):
        r = host.net.roots
        foot = np.array([host.design.radius[(host.net.links == t).any(1)].max() for t in r]) * 1.26
        t = host.garden.scene
        g = Haven(seed, host.net.xyz[r], foot, t.lift.shore, sea, right=right)
        return cls.make(g, mast, landing=landing)

    @classmethod
    def make(cls, g, mast=56, *, landing=None):
        q = g.chart()
        spring = Spring(g, q)
        spring.channel(q)
        if landing is not None:
            landing.channel(g, q)
        voyage = Passage.follow(g)
        Envelope.fit(g, mast, voyage=voyage).apply(g, q)
        part, record, log = g.rock(q, record=True)
        record["dredged"] = dredge(g, part, q, log)
        wet = spring.carve(part)
        ocean(g, part)
        floor, live = skin(g, part, wet)
        bed = Bed(g, floor, wet)
        return cls(g, bed, part, wet, live, spring, record, voyage, mast)

    def place(self, w):
        bank = w.add(palette("lagoon"))
        self.p.place(w, bank, "under")
        self.spring.paint().draw(w, bank)
        return bank

    def boat(self, w, t=0.888):
        p = self.passage.at(t, self.mast)
        bank = w.add(palette("lagoon"))
        ink = p.read(w) % 256
        if np.any((ink > 0) & ((ink < 190) | (ink >= 200)) & (p.a > 0)):
            raise ValueError("Boat cannot displace solid material")
        p.place(w, bank)

    def plant(self, w, exclude=None):
        from .heath import Meadow

        garden = Meadow(self, w, exclude)
        self.report["trees"] = garden.copse(w)
        self.report["gardens"] = garden.dress(w)
