"""Search vacant volumes and the small set of usable supports together."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .lantern import Seat, pressures, vacant, all_sites
from .volume import norm


@dataclass
class Choice:
    place: Seat
    roots: tuple
    work: float
    reaction: np.ndarray
    sag: float
    slope: float
    score: float

    def record(self):
        return dict(
            at=self.place.loc.tolist(),
            roots=self.roots,
            energy=round(self.work, 6),
            score=round(self.score, 4),
            down=round(self.sag, 6),
            angle=round(self.slope, 6),
            reach=round(float(self.place.arms.mean()), 4),
            vertical=self.reaction.round(4).tolist(),
        )


class Market:
    """For one tree, score each candidate pose with the same root allowance."""

    def __init__(self, g):
        self.g = g
        self.pairs = g.choices(2, 37.0)
        if not self.pairs:
            raise ValueError("No pair of supporting roots")
        self.head = np.array([s.head for s in self.g.sites])

    def score(self, seat):
        g = self.g
        forces = pressures(g, seat)
        net = g.limbs.frame
        loads = g.own + forces
        free = net.loaded(loads)
        mass = seat.weights.weight
        total = -loads[:, 2].sum()
        release, r = g.props.screen(free, self.pairs)
        work = free.energy - release
        vertical = r[:, :, 2]
        supported = np.c_[total - vertical.sum(1), vertical]
        pressure = supported.min(1) / total
        # A low-energy but one-sided solution can hang on a tension root.
        # Under steady gravity prefer each contact to carry at least a little.
        pull = np.maximum(0, -pressure)
        idle = np.maximum(0, 0.045 - pressure)
        score = work * 2.0 / mass + 270.0 * pull + 24.0 * idle
        j = int(np.argmin(score))
        which = self.pairs[j]
        result = g.props.support(free, which)
        fall = float(np.sum(forces * result.u) / mass)
        slope = float(np.max(norm(result.u[:, 3:])))
        arm = seat.arms
        price = score[j] + 0.00065 * np.mean(arm**2) + 0.004 * max(seat.score, 0.0)
        price += 0.028 * max(0, seat.loc[1] - 162) + max(0, slope - 0.06) * 17
        return Choice(seat, which, float(work[j]), supported[j], fall, slope, float(price))

    def alternatives(self, w, house, side, limit=32):
        """Spatially thin near duplicates before comparing elastic responses."""
        proposals = all_sites(self.g, house, side)
        accepted = []
        next_places = vacant(self.g, w, house, proposals)
        for q in next_places:
            if accepted and norm(q.loc - np.array(accepted)).min() < 9.0:
                continue
            yield self.score(q)
            accepted.append(q.loc)
            if len(accepted) >= limit:
                break
