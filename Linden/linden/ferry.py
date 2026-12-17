"""A ride joins two actual paths on the finished dock to a moving platform."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .volume import N, Canvas
from .hoist import CAR, WEIGHT, TETHERS
from .operate import FLOOR
from .passage import walk

WALKABLE = (*FLOOR, *CAR)


def centered(route, goal, deck):
    """Prefer the centre of the plankway on the same level, away from rails."""
    from scipy import ndimage as nd
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    direct = route.path(goal)
    if len(direct) < 2 or not np.all(direct[:, 2] == deck):
        return direct
    points = route.xyz[route.xyz[:, 2] == deck]
    cells = np.full((N, N), -1, int)
    cells[tuple(points[:, :2].T)] = np.arange(len(points))
    distance = nd.distance_transform_edt(cells >= 0)
    cost = 1 + 12 / (0.2 + distance) ** 2
    lines = []
    for neighbor in ((1, 0), (0, 1)):
        i, j = (points[:, :2] + neighbor).T
        other = cells[i, j]
        valid = other != -1
        weight = cost[i, j] + cost[tuple(points[:, :2].T)]
        lines.append(np.c_[np.flatnonzero(valid), other[valid], weight[valid]])
    a, b, w = np.vstack(lines).T
    gr = coo_matrix((w, (a.astype(int), b.astype(int))), shape=(len(points), len(points))).tocsr()
    start = cells[tuple(direct[0, :2])]
    index = cells[tuple(direct[-1, :2])]
    _, parent = dijkstra(gr, indices=[start], directed=False, return_predecessors=True)
    ids = [index]
    while index != start:
        index = parent[0, index]
        if index < 0:
            return direct
        ids.append(index)
    return points[ids[::-1]]


@dataclass
class Crossing:
    lower: np.ndarray  # From the low landing into the car
    upper: np.ndarray  # From the car to the top gate
    error: float

    @property
    def complete(self):
        return len(self.lower) > 0 and len(self.upper) > 0 and self.error <= 3.0

    def record(self):
        return dict(
            lower=self.lower.tolist(),
            upper=self.upper.tolist(),
            error=round(float(self.error), 3) if np.isfinite(self.error) else None,
            complete=bool(self.complete),
        )


class Ferry:
    """Invert the two-car linkage and regenerate the two varying cable runs."""

    def __init__(self, b):
        a = b.canvas.a
        info = b.details["lift"]
        self.info = info
        self.gate = b.details["entry"]
        self.fixed = Canvas(a.copy())
        self.fixed.a[(a >= CAR.start) & (a <= TETHERS[-1])] = 0
        self.low, self.high, self.home = info["low"], info["high"], info["home"]
        self.parts = []
        for ids, sign in ((CAR, 1), (WEIGHT, -1)):
            indices = np.flatnonzero((a >= ids.start) & (a < ids.stop))
            self.parts.append((indices, a.ravel()[indices], sign))
        x, y, other = info["x"], info["y"], info["return_x"]
        self.spindle = (x * N + y) * N
        self.return_line = (other * N + y) * N
        self.cabin = (x, y)

    def pose(self, height):
        if int(height) != height or not self.low <= height <= self.high:
            raise ValueError("No stop at that height")
        index = []
        colors = []
        for at, ink, sign in self.parts:
            index.append(at + (height - self.home) * sign)
            colors.append(ink)
        for top, axis, c in [
            (height + 36, self.spindle, 233),
            (self.low + self.high - height + 24, self.return_line, 234),
        ]:
            run = np.arange(top, self.info["apex"]) + axis
            index.append(run)
            colors.append(np.full(len(run), c, np.uint8))
        return np.concatenate(index), np.concatenate(colors)

    def stop(self, height):
        points, colors = self.pose(height)
        out = Canvas(self.fixed.a.copy())
        if out.a.ravel()[points].any() or len(points) != len(np.unique(points)):
            raise ValueError("Collision during ride")
        out.a.ravel()[points] = colors
        return out

    def seats(self, radius=3, height=18):
        """Test the same full standing volume at every intermediate position."""
        dx, dy = np.nonzero(
            np.add.outer(np.arange(-radius, radius + 1) ** 2, np.arange(-radius, radius + 1) ** 2)
            <= radius**2
        )
        ix = dx + self.cabin[0] - radius
        iy = dy + self.cabin[1] - radius
        empty = self.fixed.a[ix, iy, self.low : self.high + height + 1]
        start = self.stop(self.low).a[ix, iy, self.low : self.low + height + 1]
        # Entire cylinder rides with a rigid car in a shaft disjoint from
        # return and cables. The static part of its sweep is one tall cylinder.
        return bool(
            (start[:, 0] != 0).all()
            and not start[:, 1:].any()
            and not empty.any()
            and abs(self.info["return_x"] - self.cabin[0]) > radius + 5
            and height < 36
        )

    def plan(self, prefer_center=False):
        x, y = self.cabin
        low = walk(self.stop(self.low), (x, y - 29, self.low), materials=WALKABLE)
        index, error = low.nearest([x, y, self.low])
        lower = low.path(index) if error == 0 else np.empty((0, 3), int)
        gate = np.array(self.gate)
        target = gate[:2] + 9.0 * gate[2:]
        high = walk(self.stop(self.high), (x, y, self.high), materials=WALKABLE)
        index, error = high.nearest([*target, self.high])
        upper = centered(high, index, self.high) if prefer_center else high.path(index)
        return Crossing(lower, upper, error)
