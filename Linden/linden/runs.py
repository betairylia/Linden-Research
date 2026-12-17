"""Arc-length charts for irregular walls. Every trace is a measured result."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .volume import N, norm, unit


def loops(mask):
    """Directed borders of occupied squares, interior on the left.

    The keys are corners on the lattice. At a diagonal contact, take the left
    turn to stay on the same solid. No marching-squares dependency.
    """
    out = {}
    # neighbour offset, then start and end corner inside the unit square
    for axis, offset, ax, ay, bx, by in (
        (1, 1, 0, 0, 1, 0),
        (0, -1, 1, 0, 1, 1),
        (1, -1, 1, 1, 0, 1),
        (0, 1, 0, 1, 0, 0),
    ):
        x, y = np.nonzero(mask & ~np.roll(mask, offset, axis))
        for i, j in zip(x.tolist(), y.tolist()):
            out.setdefault((i + ax, j + ay), []).append((i + bx, j + by))
    while out:
        a = start = next(iter(out))
        line = []
        while a in out:
            options = out[a]
            if len(options) > 1 and line:
                dx, dy = a[0] - line[-1][0], a[1] - line[-1][1]
                opt = max(
                    range(len(options)),
                    key=lambda i: dx * (options[i][1] - a[1]) - dy * (options[i][0] - a[0]),
                )
            else:
                opt = 0
            b = options.pop(opt)
            if not options:
                del out[a]
            line.append(a)
            a = b
            if a == start:
                break
        if len(line) > 22:
            yield np.array(line, float) - 0.5


def index(p):
    a = np.clip(np.rint(p).astype(int), 0, N - 1)
    return a[..., 0], a[..., 1]


@dataclass
class Run:
    xy: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    curvature: np.ndarray

    def __len__(self):
        return len(self.xy)

    def frame(self, j):
        j = j % len(self)
        return Frame(self.xy[j], self.normal[j], self, j)

    def probe(self, offset):
        return index(self.xy + self.normal * offset)


@dataclass
class Frame:
    center: np.ndarray
    out: np.ndarray
    run: Run | None = None
    station: int = 0

    @property
    def tangent(self):
        return np.array([-self.out[1], self.out[0]])

    def at(self, u, d, z):
        return np.r_[self.center + self.tangent * u + self.out * d, z]

    def patch(self, canvas, width, depth, low, high, flat=False):
        """Map a relief into the measured local wall, keeping its curve."""
        a = self.center
        span = width + depth + 3
        view, x, y, z = canvas.patch([*(a - span), low], [*(a + span), high])
        t = self.tangent
        u = (x - a[0]) * t[0] + (y - a[1]) * t[1]
        v = (x - a[0]) * self.out[0] + (y - a[1]) * self.out[1]
        if self.run is not None and not flat:
            k = np.arange(-int(width * 1.4) - 2, int(width * 1.4) + 3)
            sec = self.run.xy[(self.station + k) % len(self.run)] - a
            along = sec @ t
            height = sec @ self.out
            valid = np.r_[True, np.diff(along) > 0.1]
            if np.count_nonzero(valid) > 0.80 * len(k):
                at = np.argsort(along[valid])
                v -= np.interp(u, along[valid][at], np.clip(height[valid][at], -5.0, 5.0)).astype("f")
        return view, u, v, z


def runs(mask):
    for line in loops(mask):
        path = gaussian_filter1d(line, 1.74, mode="wrap", axis=0)
        path = np.vstack([path, path[0]])
        dist = np.r_[0, np.cumsum(norm(np.diff(path, axis=0)))]
        count = int(round(dist[-1]))
        if count < 24:
            continue
        stations = np.arange(count) * dist[-1] / count
        pts = np.array([np.interp(stations, dist, path[:, k]) for k in (0, 1)]).T
        t = unit(np.roll(pts, -3, axis=0) - np.roll(pts, 3, axis=0))
        normal = np.column_stack((t[:, 1], -t[:, 0]))
        curvature = norm(np.roll(t, 6, axis=0) - np.roll(t, -6, axis=0))
        yield Run(pts, t, normal, curvature)


def spans(valid):
    """Returns maximal runs of true samples on a closed loop."""
    if np.all(valid):
        yield np.arange(len(valid))
    else:
        start = int(np.argmin(valid))
        edges = np.diff(np.r_[0, np.roll(valid, -start), 0].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            yield (np.arange(a, b) + start) % len(valid)
