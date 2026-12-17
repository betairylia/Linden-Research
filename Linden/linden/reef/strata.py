"""Geological coordinates, a protected foundation and a free water route."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from math import tau

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import ndimage as nd

from ..ink import Patch
from ..volume import _native, norm, unit

_draw = _native.geology
_draw.argtypes = [
    ndpointer(np.uint8, ndim=3, flags=("C_CONTIGUOUS", "WRITEABLE")),
    *([ct.c_size_t] * 3),
    ndpointer(np.float32, ndim=3, flags="C_CONTIGUOUS"),
    ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS"),
    ndpointer(np.uint64, ndim=1, shape=(4,), flags=("C_CONTIGUOUS", "WRITEABLE")),
    ndpointer(np.uint64, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE")),
    ct.c_size_t,
]
_draw.restype = None


def ease(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def noise(rng, shape, wave):
    # Sample one octave on its own lattice. This only perturbs the planes.
    size = np.ceil(np.array(shape) / wave).astype(int) + 3
    grid = rng.normal(0.0, 1.0, size).astype(np.float32)
    x, y = np.indices(shape, dtype=np.float32)
    return nd.map_coordinates(grid, [1 + x / wave, 1 + y / wave], order=3)


def oval(x, y, cx, cy, a, b, p=2.33):
    return (1.0 - (abs((x - cx) / a) ** p + abs((y - cy) / b) ** p) ** (1.0 / p)) * min(a, b)


@dataclass
class Geology:
    seed: int
    tide: int
    beds: float
    along: float
    across: float
    shear_a: float
    shear_b: float
    relief: float = 1.0
    scour: float = 1.0
    tunnel: float = 1.0
    simultaneous: float = 1.0

    def run(self, field, origin, *, record=False):
        q = np.ascontiguousarray(field, dtype=np.float32)
        if q.ndim != 3 or q.shape[2] != 12 or not np.isfinite(q).all():
            raise ValueError("An x,y grid of 12 finite parameters is required")
        if min(self.beds, self.along, self.across) < 1.0 or abs(self.tide) > 4096:
            raise ValueError("Geological planes have to be at least one unit apart")
        height = int(np.ceil(q[:, :, 0].max())) + 17
        if not 0 < height < 4096:
            raise ValueError("Rock height outside the supported range")
        args = np.array(list(vars(self).values()), np.float32)
        args.view(np.uint32)[0] = self.seed
        dst = np.zeros((*q.shape[:2], height), np.uint8)
        result = np.zeros(4, np.uint64)
        entries = np.empty((65536 if record else 0, 2), np.uint64)
        _draw(dst, *dst.shape, q, args, result, entries, len(entries))
        if record and result[1] > len(entries):
            entries = np.empty((int(result[1]), 2), np.uint64)
            dst.fill(0)
            _draw(dst, *dst.shape, q, args, result, entries, len(entries))
        fall = dict(zip(("fragments", "dropped", "biggest", "lost"), map(int, result)))
        patch = Patch(np.asarray(origin, int), dst)
        if record:
            log = entries[: int(result[1] - result[3])]
            return patch, fall, log.astype(np.int64)
        return patch, fall


class Haven:
    """A local chart. The island can attach to arbitrary supports in the world."""

    def __init__(self, seed, roots, foot, jetty, sea, *, right=(0.758, 0.652), base=6):
        self.seed = seed
        self.roots = np.asarray(roots, float)
        self.foot = np.asarray(foot, float)
        self.pier = np.asarray(jetty, float)
        self.sea = sea
        self.base = base
        self.o = np.rint(self.roots[:, :2].mean(0)).astype(int)
        u = unit(np.asarray(right, float))
        self.axes = np.array([u, [u[1], -u[0]]])
        xy = self.uv(self.roots)
        self.port = xy[:, 0].max() + 143.0
        self.spring = xy[:, 0].min() - 131.0
        # The grid bounds contain the rock plus a rim of shallow water.
        size = max(self.port + 206.0, -self.spring + 188.0, norm(self.pier[:2] - self.o) + 128.0)
        self.r = round(size)
        self.low = np.r_[self.o - self.r, base]
        self.shape = (2 * self.r + 1,) * 2
        rng = np.random.default_rng([seed, 3211])
        self.setting = Geology(
            int(rng.integers(1, 1 << 30)),
            sea - base,
            rng.uniform(11.0, 26.0),
            rng.uniform(16.0, 37.0),
            rng.uniform(23.0, 49.0),
            rng.uniform(-0.195, 0.216),
            rng.uniform(-0.41, 0.32),
        )
        self.phase = rng.uniform(0.0, tau)
        self.front = rng.uniform(73.0, 98.0)
        self.head = rng.uniform(65.0, 89.0)
        self.gap = rng.uniform(29.0, 41.0)
        self.course = rng.uniform(-0.14, 0.113)

    def uv(self, p):
        return (np.asarray(p)[..., :2] - self.o) @ self.axes.T

    def xy(self, u, v):
        return self.o + np.stack(np.broadcast_arrays(u, v), axis=-1) @ self.axes

    def path(self, v):
        v = np.asarray(v)
        return self.port + self.course * v + 8.0 * np.sin(0.023 * v + self.phase)

    def track(self):
        t = np.linspace(-181.0, 175.0, 374)
        return self.xy(self.path(t), t)

    def plane(self):
        x, y = np.ogrid[-self.r : self.r + 1, -self.r : self.r + 1]
        x = x.astype(np.float32)
        y = y.astype(np.float32)
        a, b = self.axes[0].astype(np.float32)
        return x * a + y * b, x * b - y * a

    def chart(self):
        rng = np.random.default_rng([self.seed, 3212])
        u, v = self.plane()
        tide = self.setting.tide
        xi = noise(rng, self.shape, 47.0)
        n = noise(rng, self.shape, 13.0)
        micro = noise(rng, self.shape, 5.0)
        x = u + xi * 7.39 + micro * 1.3
        y = v + noise(rng, self.shape, 27.0) * 7.8 + n * 1.74
        mid = self.roots[:, 2].mean() - self.base
        margin = oval(x, y, -7.0, -13.0, 208.0, 135.0, 2.58)
        upper = oval(x, y, self.port - 5.0, -8.0, 116.0, self.front, 2.76)
        lower = oval(x, y, self.spring, -31.0, 96.0, 102.0, 2.92)
        margin = np.maximum.reduce([margin, upper, lower])
        # Fewer, larger promontories set the outline. Faults break up their faces.
        height = mid - 9.0 + xi * 6.5 + n * 1.75
        shoulder = self.head + tide - (0.046 * (x - self.port) + 0.075 * y) + n * 2.1 + xi * 6.7
        head = ease((upper + 48.0) / 55.0)
        height = height * (1.0 - head) + head * shoulder
        for anchor in [self.spring, self.port]:
            sign = np.sign(anchor)
            for i in range(5):
                cx = anchor + sign * rng.uniform(12.0, 106.0)
                cy = rng.uniform(-104.0, 96.0)
                a = rng.uniform(29.0, 66.0)
                b = rng.uniform(22.0, 81.0)
                lip = oval(x, y, cx, cy, a, b, rng.uniform(1.85, 4.3))
                z = tide + rng.uniform(22.0, 79.0)
                height += ease((lip + 2.0) / 21.0) * (z - height) * ease((15.0 - margin) / 26.0)
                margin = np.maximum(margin, lip)
        # A landing needs real air at low tide and room for the moving return.
        dock = self.uv(self.pier)
        cut = oval(u, v, dock[0], dock[1] - 39.0, 83.0, 97.0, 2.36)
        margin = np.minimum(margin, -cut - 5.0)
        roots = self.uv(self.roots)
        tie = np.zeros(self.shape, np.float32)
        pull = np.zeros_like(tie)
        for (x0, y0), r, p in zip(roots, self.foot, self.roots, strict=True):
            d = np.hypot(u - x0, v - y0)
            floor = p[2] - self.base
            clear = 1.0 - ease((d - r * 0.97) / (r * 1.51))
            height = height * (1.0 - clear) + clear * (floor + 1.22 + 0.84 * n)
            # Never remove the soil supporting a root plate.
            margin = np.maximum(margin, r + 39.0 - d)
            pull += (floor + 1.35 - height) * clear
            tie = np.maximum(tie, clear)
        height += 0.24 * pull
        height -= ease((39.0 - margin) / 42.0) * 10.8 * (1.0 - tie)
        height += micro * 1.13
        margin += 1.85 * n + micro * 1.2
        surf = np.clip(0.68 + 0.38 * np.tanh(v / 53.0) + 0.051 * xi, 0.1, 1.0)
        phase = rng.uniform(-0.67, 0.54)
        second = phase + rng.uniform(1.05, 1.94)
        along = u * np.cos(phase) + v * np.sin(phase) + 0.66 * xi + 0.39 * n
        transverse = u * np.cos(second) + v * np.sin(second) + 0.78 * xi + 0.28 * micro
        dip = (
            u * rng.uniform(-0.119, 0.163)
            + v * rng.uniform(-0.13, 0.07)
            + 2.91 * xi
            + 1.07 * n
            + 0.35 * micro
        )
        # The tide tunnel is a swept void. The protected channel sits inside it.
        passage = abs(u - self.path(v))
        span = self.gap + 2.8 * np.sin(0.06 * v + self.phase) + 1.62 * xi + 1.53 * n
        ceiling = np.clip(height - tide - 17.0, 38.0, 51.0) + 2.8 * xi
        influence = 1.0 - ease((abs(v) - 159.0) / 64.0)
        q = np.stack(
            [height, margin, tie, along, transverse, dip, surf, micro, passage, span, ceiling, influence],
            axis=-1,
        )
        return np.ascontiguousarray(q, np.float32)

    def rock(self, chart=None, *, record=False):
        field = self.chart() if chart is None else chart
        return self.setting.run(field, self.low, record=record)


def top(a):
    h = a.shape[2] - 1
    return np.where(a.any(axis=2), h - (a[:, :, ::-1] != 0).argmax(axis=2), -1).astype(np.int16)
