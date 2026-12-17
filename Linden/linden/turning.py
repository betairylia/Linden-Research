"""Rigid parts and their swept reservations, expressed in the craft's frame."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import ndimage as nd

from .aerostat import Airship
from .ink import Patch, Pens
from .pinion import axle, wheel
from .world import TILE


def sparsify(patch):
    local = np.nonzero(patch.a)
    return np.column_stack(local) + patch.low, patch.a[local]


def deposit(patch, part, *, check=False):
    start = part.low - patch.low
    end = part.stop - patch.low
    if (start < 0).any() or (end > patch.a.shape).any():
        raise ValueError("Patch extends outside the destination")
    sl = tuple(slice(a, b) for a, b in zip(start, end))
    a = patch.a[sl]
    if check and ((a != 0) & (part.a != 0)).any():
        raise ValueError("Overlapping patches")
    np.copyto(a, part.a, where=part.a != 0)


def crop(patch):
    x, y, z = np.nonzero(patch.a)
    if len(x) == 0:
        raise ValueError("Empty patch")
    lo = np.array([x.min(), y.min(), z.min()])
    hi = np.array([x.max(), y.max(), z.max()]) + 1
    return Patch(patch.low + lo, np.ascontiguousarray(patch.a[tuple(slice(a, b) for a, b in zip(lo, hi))]))


class Rotor:
    def __init__(self, flight: Airship):
        q = flight.ship
        self.center = axle(q.form)
        self.seed = q.seed
        if q.bearing is None:
            raise ValueError("This hull has no engine")
        sl, background = q.bearing
        self.low = np.array([int(s.start) for s in sl])
        self.shape = background.shape
        self.sl = sl
        # Only replace the rotating part. Other ornament may enter the
        # surrounding box after the axle and propeller have been painted.
        initial = self.frame(0.0)
        original = q.canvas.a[sl]
        moving = (initial.a != 0) & (initial.a == original)
        self.body = Patch(self.low, np.where(moving, background, original))
        self.mask = moving
        self.initial = initial

    def frame(self, angle):
        paths = Pens()
        wheel(paths, self.center, self.seed, angle)
        # Use the same numerical origin as the full hull painting. A shifted
        # f32 centre can change which side of a thin brass rim a sample is on.
        full = Patch.blank(np.zeros(3, int), self.low + self.shape)
        paths.add_to(full)
        return Patch(self.low, np.ascontiguousarray(full.a[self.sl]))

    @cached_property
    def swept(self):
        """Conservative cylinder for every angle, excluding the common bearing.

        Blade center radius is bounded by length plus transverse width in
        quadrature. Include the rasterization radius. The radius 10 coupling
        and the stationary shaft intentionally overlap.
        """
        rng = np.random.default_rng([self.seed, 2513])
        rng.choice([3, 4, 5])
        radius = rng.uniform(26, 36)
        # At length fraction s, the lateral half width is evaluated at the
        # same stations used by wheel(). Angle does not affect radial reach.
        a = np.linspace(0.0, 1.0, 76)
        width = 9.2 * np.sin(np.pi * a**1.33) ** 0.52 + 1.0
        maximum = np.max(np.hypot(radius * a, width)) + 1.7
        lo = self.low - self.center
        x, y, z = np.ogrid[tuple(slice(b, b + n) for b, n in zip(lo, self.shape))]
        r = np.hypot(y, z)
        mask = (abs(x) < 5.6) & (r > 10.0) & (r <= maximum)
        return Patch(self.low, mask.astype("u1"))

    def audit(self, world, offset, *, count=0):
        w = Patch(self.swept.low + offset, self.swept.a)
        hits = w.place(world, mode="check")
        clips = 0
        outside = 0
        for angle in np.linspace(0.0, np.pi * 2, count, endpoint=False):
            part = self.frame(angle)
            x, y, z = np.nonzero(part.a)
            r = np.hypot(y + self.low[1] - self.center[1], z + self.low[2] - self.center[2])
            actual = r > 10.0
            outside += np.count_nonzero(actual & (w.a[x, y, z] == 0))
            if hits:
                clips += np.count_nonzero(actual & (w.read(world)[x, y, z] > 0))
        return dict(swept=int(hits), samples=count, contacts=int(clips), outside=int(outside))


@dataclass
class Corridor:
    """Sweep a volume along positive Y and conservatively close inner voids."""

    xz: np.ndarray
    start: np.ndarray
    finish: np.ndarray

    @classmethod
    def from_parts(cls, parts, travel=320, pad=0):
        keys = []
        for p in parts:
            i, j, k = np.nonzero(p.a)
            keys.append(np.stack((i, j, k), axis=1) + p.low)
        xyz = np.concatenate(keys)
        x, y, z = xyz.T
        xz = xyz[:, [0, 2]]
        origin = xz.min(0) - pad
        bounds = xz.max(0) + pad - origin + 1
        imin = np.full(bounds, 1 << 26, np.int32)
        imax = np.full(bounds, -1 << 26, np.int32)
        np.minimum.at(imin, (x - origin[0], z - origin[1]), y)
        np.maximum.at(imax, (x - origin[0], z - origin[1]), y)
        if pad:
            imin = nd.minimum_filter(imin, 1 + 2 * pad) - pad
            imax = nd.maximum_filter(imax, 1 + 2 * pad) + pad
        hit = imin <= imax
        pts = np.column_stack(np.nonzero(hit)) + origin
        return cls(pts, imin[hit], imax[hit] + travel)

    def overlaps(self, world, offset):
        x, z = (self.xz + np.asarray(offset)[[0, 2]]).T
        low = self.start + offset[1]
        high = self.finish + offset[1]
        if len(low) == 0:
            return 0
        if min(x.min(), z.min(), low.min()) < 0 or max(x.max(), z.max(), high.max()) >= world.size:
            raise ValueError("Approach extends outside the available world")
        # Test existing tiles against intervals indexed by the other two axes.
        x0, z0 = x.min(), z.min()
        x1, z1 = x.max(), z.max()
        imin = np.full((x1 - x0 + 1, z1 - z0 + 1), world.size, int)
        imax = np.full_like(imin, -1)
        imin[x - x0, z - z0] = low
        imax[x - x0, z - z0] = high
        y0, y1 = low.min(), high.max()
        count = 0
        for (u, v, w), tile in world.tiles.items():
            i, j, k = u * TILE, v * TILE, w * TILE
            if i > x1 or i + TILE <= x0 or j > y1 or j + TILE <= y0 or k > z1 or k + TILE <= z0:
                continue
            a, b, c = np.nonzero(tile)
            dx, dz = a + i - x0, c + k - z0
            where = (dx >= 0) & (dz >= 0) & (dx <= x1 - x0) & (dz <= z1 - z0)
            addr = dx[where], dz[where]
            along = b[where] + j
            count += np.count_nonzero((along >= imin[addr]) & (along <= imax[addr]))
        return int(count)


class Vehicle:
    """The bearing, moving rotor and remainder of the flyer share a local frame."""

    def __init__(self, flight: Airship):
        self.flight = flight
        self.rotor = Rotor(flight)
        hull = flight.ship.canvas.a.copy()
        hull[self.rotor.sl] = self.rotor.body.a
        self.hull = crop(Patch(np.zeros(3, int), hull))
        self.parts = [self.hull, flight.crown]
        self.door = flight.ship.dock
        self.seed = flight.ship.seed

    def corridor(self, travel=320, pad=0):
        return Corridor.from_parts([*self.parts, self.rotor.initial, self.rotor.swept], travel, pad)

    def install(self, w, offset, *, angle=0.0, strict=True):
        bank = w.add(self.flight.material())
        for p in self.parts:
            w.stamp(p.a, p.low + offset, bank, "strict" if strict else "paint")
        if angle is not None:
            f = self.rotor.frame(angle)
            w.stamp(f.a, f.low + offset, bank)
        return bank

    @cached_property
    def fixed(self):
        p, a = zip(*(sparsify(q) for q in self.parts))
        return np.vstack(p), np.concatenate(a)

    def motion(self, offset, bank, angle):
        p, a = self.fixed
        x, v = sparsify(self.rotor.frame(angle))
        return np.vstack([p, x]) + offset, np.concatenate([a, v]).astype(np.uint16) + bank * 256
