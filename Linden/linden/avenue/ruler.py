"""Local coordinates on a curved, widening strip of street front.

u follows the street. v runs from the entrance toward the outside view.
A Wall measures its own length after deformation, so opposite sides have
their own mullion spacing without having to stretch rigid decorations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np

from ..port.spine import coords
from ..volume import norm, unit
from .ledger import Plan, Run


@dataclass
class Strip:
    plan: Plan
    run: Run
    id: int
    depth: float
    lean: float
    bend: float
    offset: float
    levels: np.ndarray
    form: str
    top: str
    rise: float
    king: int
    wall: int
    hue: int
    frontage: str

    @property
    def length(self):
        return self.run.length

    @property
    def doors(self):
        return self.run.centers - self.run.first

    def at(self, u, v, z=0.0):
        x = np.asarray(u)
        f = np.asarray(v) / self.depth
        cross = x / self.length
        k = np.sin(pi * cross)
        s = self.run.first + x + (self.lean * f + self.bend * np.sin(f * pi)) * (0.48 + 0.52 * k)
        # Every aisle is unchanged at v=0, despite the changing outer profile.
        d = self.run.depth(self.run.first + x)
        r = self.plan.way.lane(s) + self.run.inset + f * d + self.offset * k * (0.39 + 0.61 * f)
        return self.plan.way.polar(s, r, z)

    def trace(self, side):
        if side == "street":
            return Wall.make(lambda u: self.at(u, 0), self.length, -1)
        if side == "water":
            return Wall.make(lambda u: self.at(u, self.depth), self.length, 1)
        if side == "left":
            return Wall.make(lambda v: self.at(0, v), self.depth, 1)
        if side == "right":
            return Wall.make(lambda v: self.at(self.length, v), self.depth, -1)
        raise ValueError(f"Unknown edge {side!r}")

    def rng(self, k):
        return np.random.default_rng([self.plan.seed, self.id, 6200 + k])


def scheme(plan, i):
    rng = np.random.default_rng([plan.seed, i, 6199])
    r = plan.runs[i]
    avg = np.mean([q.depth for q in r.orders])
    h = max(max(q.loft for q in r.orders), rng.uniform(36, 45))
    # The high part can shift to a span next to the busy one. The sum
    # of the demands, rather than the number of rooms, sets the range.
    loads = np.array([q.crowded for q in r.orders])
    king = int(np.argmax(loads))
    lead = i == plan.lead
    extra = int(rng.random() < 0.16 + 0.37 * loads[king])
    if lead:
        extra += int(rng.random() < 0.81)
        extra += int(plan.style == "steeple" and r.length < 140)
    frontage = "shop"
    if not lead:
        frontage = str(rng.choice(["shop", "shop", "porch", "stalls", "stalls", "bower"]))
        if frontage in ("stalls", "bower"):
            extra = 0
            h *= 0.94
    elif len(r.orders) == 1 and rng.random() < 0.55:
        frontage = "lodge"
        extra = int(extra > 0)
    levels = np.r_[0, h, h + np.cumsum(rng.uniform(29, 38, extra))]
    pool = {
        "lantern": ["spired", "gable", "gable", "spire", "spire", "fan", "vault"],
        "wing": ["vault", "gable", "gable", "gable", "fan", "fan", "spire"],
        "garden": ["vault", "vault", "gable", "spire", "fan", "spire", "lantern"],
        "steeple": ["spire", "spire", "gable", "fan", "lantern", "spired"],
    }[plan.style]
    top = (
        str(rng.choice(pool))
        if lead
        else str(rng.choice(["fan", "gable", "gable", "vault", "gable", "spire"]))
    )
    if frontage in ("stalls", "bower"):
        top = "tent" if frontage == "stalls" else "garden"
    if frontage == "lodge":
        top = "lantern"
    if len(r.orders) > 1:
        form = str(rng.choice(["parallel", "parallel", "parallel", "cross"]))
    else:
        form = str(rng.choice(["parallel", "cross", "cross", "cross"]))
    if top in ("fan", "tent", "garden"):
        form = "parallel"
    if r.length > 165 and form == "cross":
        form = "parallel"
    high = rng.uniform(31, 63) if top != "vault" else rng.uniform(20, 41)
    if frontage in ("stalls", "bower"):
        high = rng.uniform(13, 28)
    if not lead:
        high *= rng.uniform(0.77, 0.94)
    wall = int(rng.choice([23, 24, 25, 26]))
    hue = int(rng.choice([73, 83, 113, 4]))
    return Strip(
        plan,
        r,
        i,
        avg,
        rng.uniform(-4, 4),
        rng.uniform(-3, 3),
        rng.uniform(-5, 6),
        levels,
        form,
        top,
        high,
        king,
        wall,
        hue,
        frontage,
    )


@dataclass
class Wall:
    t: np.ndarray
    d: np.ndarray
    p: np.ndarray
    n: np.ndarray

    @classmethod
    def make(cls, curve, length, sign):
        t = np.linspace(0, length, round(length * 2.4) + 1)
        p = curve(t)
        along = unit(np.gradient(p[:, :2], axis=0))
        # The (u,v) chart runs counterclockwise then outward.
        n = sign * np.c_[along[:, 1], -along[:, 0]]
        d = np.r_[0, np.cumsum(norm(np.diff(p, axis=0)))]
        return cls(t, d, p, n)

    @property
    def length(self):
        return self.d[-1]

    def s(self, t):
        return np.interp(t, self.t, self.d)

    def at(self, s, out=0.0, z=0.0):
        x, y = [
            np.interp(s, self.d, a) + np.interp(s, self.d, b) * out for a, b in zip(self.p[:, :2].T, self.n.T)
        ]
        return coords(x, y, z)

    def margin(self, step=0.73):
        return np.linspace(0, self.length, max(3, round(self.length / step) + 1))
