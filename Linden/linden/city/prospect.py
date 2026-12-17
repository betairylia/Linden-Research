"""Look for crown space above a city while retaining its useful landmarks."""

from __future__ import annotations

from copy import copy

import numpy as np
from scipy.spatial import cKDTree

from ..crown.light import Sun
from ..volume import norm
from ..world import TILE
from .aperture import VIEWS, Daylight, Window, probe
from .overstory import reach


def markers(town, pitch):
    banks = {v.bank: v.center[2] + 45 for v in town.works}
    if not banks:
        return np.empty((0, 3))
    n = TILE // pitch
    cells = []
    heights = np.full(256, town.stage.size)
    for k, v in banks.items():
        heights[k] = v
    for k, t in town.stage.tiles.items():
        if (k[2] + 1) * TILE < min(banks.values()):
            continue
        if not any(np.any(t // 256 == b) for b in banks):
            continue
        visible = heights[t // 256] < (np.arange(TILE) + k[2] * TILE)
        mask = visible.reshape(n, pitch, n, pitch, n, pitch).any(axis=(1, 3, 5))
        if mask.any():
            cells.append(np.argwhere(mask) + np.array(k) * n)
    return (np.concatenate(cells) + 0.5) * pitch if cells else np.empty((0, 3))


class Landmarks(Daylight):
    """A separate, stronger request for the four places a visitor must find."""

    def __init__(self, block, town, *, reserve=0.34):
        super().__init__(block.p, pitch=block.pitch, power=3.67, reserve=reserve)
        core = markers(town, block.pitch)
        self.places = [Window(core, v, pitch=8.0, halo=27.0) for v in VIEWS] if len(core) else []

    def veil(self, p):
        if not self.places:
            return np.zeros(len(p))
        z = np.array([v.cost(p) for v in self.places])
        return np.maximum(0.88 * z[0] + 0.12 * z.mean(0), 0.69 * z.mean(0) + 0.24 * z.max(0))

    def risk(self, p):
        return 0.839 * super().risk(p) + 1.47 * self.veil(p)

    def sample(self, p):
        # Apical vigour in true sun lets the principal crown fan out above
        # the city. Keep that screen softer on the side and rear approaches.
        direct = Sun.sample(self, p)
        veil = self.veil(p)
        hold = self.reserve * (1.0 - 0.62 * veil)
        risk = 0.85 * super().risk(p) + 1.37 * veil
        return direct * (hold + (1 - hold) * np.exp(-self.power * risk))


def clone(frame):
    fork = copy(frame)
    for field in ("positions", "strands", "links", "germs", "headings"):
        setattr(fork, field, getattr(frame, field).copy())
    return fork


def weigh(frame, openings, street_end):
    """A cheap test before simulating every young shoot and growing bark."""
    sky = frame.block.sun
    tips = frame.xyz[frame.germs]
    leader = []
    span = []
    for s in frame.strands[street_end:]:
        branch = np.array([frame.positions[k] for k in s.nodes])
        span.extend(norm(np.diff(branch, axis=0)))
        if s.role == "leader":
            leader.extend(branch)
    leader = np.array(leader)
    cost = probe(frame, tips, 147.0)
    side = []
    for s in frame.strands[street_end:]:
        side.extend(s.nodes[1:])
    free = frame.block.sample(frame.xyz[side])
    # Long crossing branches on the wrong side of a dial matter even
    # when all the fresh shoots emerge into open sky above it.
    hard = np.maximum(15.0 - free, 0.0)
    blade = sky.veil(leader) if len(leader) else np.zeros(1)
    unlit = 0.68 * cost.mean() + 0.32 * np.mean(np.partition(cost, len(cost) * 3 // 4)[len(cost) * 3 // 4 :])
    nearest = cKDTree(tips).query(tips, k=2)[0][:, 1]
    crowd = np.maximum(1.0 - nearest / 134.0, 0.0).mean()
    wells = sum(1 for q in openings if q.kind == "well")
    # Avoid rewarding the degenerate case of omission. Reward open
    # courtyards with a living tree, and space for independent growth.
    score = (
        1.16 * unlit
        + 0.98 * blade.mean()
        + 0.076 * blade.max()
        + 0.69 * crowd
        + 0.052 * hard.max()
        + 0.45 * hard.mean()
        - 0.033 * wells
        - 0.0034 * len(openings)
        + 0.0000014 * sum(span)
    )
    return dict(
        cost=float(score),
        veil=float(blade.mean()),
        shoot=float(unlit),
        crowd=float(crowd),
        worst=float(free.min()),
        wells=wells,
        paths=len(openings),
        length=float(sum(span)),
    )


def propose(frame, town, groups, arms, style, tries):
    candidates = []
    for i in range(tries):
        f = clone(frame)
        openings = reach(f, town.map, groups, arms, style, town.map.seed + i * 51367)
        result = weigh(f, openings, len(frame.strands))
        candidates.append((f, openings, result))
    which = min(range(tries), key=lambda i: candidates[i][-1]["cost"])
    f, openings, _ = candidates[which]
    details = dict(trial=which, candidates=[r[-1] for r in candidates])
    return f, openings, details
