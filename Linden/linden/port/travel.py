"""Walk a measured deck, with a soft preference for the middle of the lane."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from ..ferry import WALKABLE
from ..passage import walk


def ease(t, first, last):
    q = np.clip((np.asarray(t) - first) / (last - first), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def accelerate(t, first, last, margin=0.58):
    """Reach full speed after a short ramp and brake for the same duration."""
    total = last - first
    assert total > 2 * margin
    u = np.clip(np.asarray(t) - first, 0.0, total)
    head = np.minimum(u, margin)
    tail = np.maximum(0.0, u - total + margin)
    return (0.5 * (head**2 - tail**2) / margin + u - head) / (total - margin)


class Deck:
    """The reference walking pass already checked body width, floor and headroom."""

    def __init__(self, w, start, center=None):
        reach = walk(w, start, materials=WALKABLE)
        xyz = reach.xyz[reach.xyz[:, 2] == start[2]]
        self.z = int(start[2])
        self.lo = xyz[:, :2].min(axis=0) - 2
        self.points = xy = xyz[:, :2] - self.lo
        self.cells = cells = np.full(xy.max(axis=0) + 3, -1, int)
        cells[tuple(xy.T)] = np.arange(len(xy))
        distance = nd.distance_transform_edt(cells >= 0)
        cost = 1 + 17 / (0.22 + distance) ** 2
        if center is not None:
            x, y = xyz[:, :2].T
            cost[tuple(xy.T)] += 0.002 * (x - center(y)) ** 2
        lines = []
        for step in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            i, j = (xy + step).T
            other = cells[i, j]
            valid = other >= 0
            # A diagonal step needs both alternative Manhattan steps.
            if step[0] and step[1]:
                valid &= (cells[i, xy[:, 1]] >= 0) & (cells[xy[:, 0], j] >= 0)
            weight = (cost[i, j] + cost[tuple(xy.T)]) * np.linalg.norm(step)
            lines.append(np.c_[np.flatnonzero(valid), other[valid], weight[valid]])
        a, b, r = np.vstack(lines).T
        self.graph = coo_matrix((r, (a.astype(int), b.astype(int))), shape=(len(xy), len(xy))).tocsr()

    def index(self, p):
        pt = np.asarray(p)
        if np.any(pt[..., 2] != self.z):
            raise ValueError("Deck mismatch")
        return self.cells[tuple((np.rint(pt[..., :2]).astype(int) - self.lo).T)]

    def path(self, a, b):
        first, last = self.index([a, b])
        if min(first, last) < 0:
            raise ValueError("No footing")
        _, link = dijkstra(self.graph, indices=first, directed=False, return_predecessors=True)
        ids = [last]
        while ids[-1] != first:
            parent = link[ids[-1]]
            if parent < 0:
                raise ValueError("Unreachable")
            ids.append(parent)
        xy = self.points[ids[::-1]] + self.lo
        for smooth in [5.0, 3.0, 2.0, 1.0, 0.0]:
            p = xy.astype(float)
            if smooth:
                # Fade the smoothing out at the two exact interaction points.
                s = np.arange(len(p))
                q = np.minimum(s, s[::-1])
                w = ease(q, 0.0, smooth * 1.7)
                p += (nd.gaussian_filter1d(p, smooth, axis=0, mode="nearest") - p) * w[:, None]
            route = Lane(np.c_[p, np.full(len(p), self.z)])
            sample = route.at(np.linspace(0.0, 1.0, int(route.length * 10) + 2))
            if np.all(self.index(sample) >= 0):
                return route
        raise ValueError("Rounded path leaves the walkable deck")


@dataclass
class Lane:
    xyz: np.ndarray

    def __post_init__(self):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.xyz, axis=0), axis=1))]
        self.length = float(s[-1])
        if not self.length:
            raise ValueError("Stationary lane")
        self.s = s / self.length

    def at(self, u):
        return np.stack([np.interp(u, self.s, col) for col in self.xyz.T], axis=-1)

    def face(self, u, ahead=12):
        ds = ahead / self.length
        d = self.at(u + ds)[:2] - self.at(u - 0.31 * ds)[:2]
        return d / max(np.linalg.norm(d), 0.01)


class Trip:
    def __init__(self, h):
        t = h.terminal
        self.keys = keys = t.layout()
        keys["wait"] = t.pivot - [0, 54, 0]
        self.height = t.lift.span
        self.travel = t.dock.length
        self.tickets = t.hall.kiosks["tickets"]["center"] + t.pivot
        tr = t.hall.tr

        def center(y):
            return tr.center(np.clip(y - t.pivot[1] - tr.low, 0, tr.run)) + t.pivot[0]

        quay = Deck(h.display(car=0, settled=False, passenger=None), keys["quay"])
        hall = Deck(h.display(car=self.height, settled=False, passenger=None), keys["upper"], center)
        onward = Deck(h.display(passenger=None), keys["wait"], center)
        self.steps = [
            (4.23, 7.7, quay.path(keys["quay"], keys["lower"])),
            (13.55, 17.35, hall.path(keys["upper"], keys["tickets"])),
            (18.78, 26.47, hall.path(keys["tickets"], keys["wait"])),
            (31.87, 39.3, onward.path(keys["wait"], keys["desk"])),
        ]

    def car(self, t):
        return np.rint(self.height * accelerate(t, 8.02, 13.14, 1.18)).astype(int)

    @staticmethod
    def dock(t):
        arrival = ease(t, 18.76, 27.02) - ease(t, 43.57, 49.5)
        release = np.clip((t - 27.28) / 4.23, 0, 1) - np.clip((t - 39.82) / 3.54, 0, 1)
        angles = 2 * np.pi * (0.23 * t + 3.72 * ease(t, 15.5, 27.25) + 4.02 * ease(t, 43.24, 51.0))
        return arrival, release, angles

    def at(self, t):
        j = int(np.searchsorted([13.4, 18.54, 31.67], t))
        a, b, lane = self.steps[j]
        u = accelerate(t, a, b)
        pos = lane.at(u)
        look = lane.face(u)
        gait = int(round(u * lane.length * 1.17)) if a < t < b else None
        if j == 0:
            pos[2] += self.car(t)
            angle = np.pi * (ease(t, 7.67, 8.83) - ease(t, 11.94, 13.39))
            look = np.array([np.sin(angle), np.cos(angle)])
        elif j in (1, 2):
            w = ease(t, 16.25, 17.53) - ease(t, 18.35, 19.54)
            target = self.tickets[:2] - pos[:2]
            look = (1 - w) * look + w * target / max(np.linalg.norm(target), 1)
        elif j == 3:
            pos[1] += self.travel * ease(t, 43.57, 49.5)
        return pos, look, gait
