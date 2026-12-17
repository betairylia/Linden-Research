"""Place a living treehouse at an oriented street address. Z is up."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fig import Grove
from .foliage import swatches
from .habits import grow
from .lantern import lantern
from .operate import FLOOR
from .passage import walk
from .training import GrowAround
from .volume import C, unit


@dataclass
class Door:
    center: np.ndarray
    out: np.ndarray
    # Where the deck overlaps the ledge, measured from the wall.
    lip: float = 13.0
    inner: float = 5.0

    @property
    def along(self):
        return np.r_[unit(self.out), 0.0]

    def at(self, d=0, side=0, h=0):
        x, y = self.out
        return self.center + self.along * d + np.array([-y * side, x * side, h])

    @property
    def stand(self):
        return np.rint(self.at(-self.inner)).astype(int)

    @property
    def rim(self):
        return self.at(self.lip)


@dataclass
class Pose:
    """A rigid turn of an already rasterized model. The base is at local (192,192,0)."""

    base: np.ndarray
    quarter: int = 0
    mirror: bool = False

    @property
    def matrix(self):
        q = self.quarter % 4
        a = [1, 0, -1, 0][q]
        b = [0, 1, 0, -1][q]
        flip = -1 if self.mirror else 1
        return np.array([[a * flip, b * flip, 0], [-b, a, 0], [0, 0, 1]])

    def apply(self, point):
        return (np.asarray(point) - [C, C, 0]) @ self.matrix + self.base

    def revert(self, point):
        return (np.asarray(point) - self.base) @ self.matrix.T + [C, C, 0]

    def box(self, a, low=(0, 0, 0)):
        p = self.apply(low)
        r = self.apply(np.array(low) + np.array(a.shape) - 1)
        part = np.rot90(a[::-1] if self.mirror else a, self.quarter, axes=(0, 1))
        return part, np.minimum(p, r)

    def door(self, d):
        return Door(self.apply(d.center), d.out @ self.matrix[:2, :2], d.lip, d.inner)


@dataclass
class Bower:
    seed: int
    house: object
    tree: object
    choice: object
    model: np.ndarray
    door: Door
    destination: np.ndarray

    @property
    def loc(self):
        return self.choice.place.loc

    def plant(self, w, pose: Pose, tag=0, *, mode="strict"):
        """Tag selected structures for ray counts, using transparent index zero."""
        f = swatches("banyan", self.house.theme)
        bank = w.add(f)
        part, low = pose.box(self.model)
        w.stamp(part, low, bank, mode)
        if tag:
            f[0, :3] = [tag % 256, tag // 256, 133]
            bank = w.add(f)
            sl = self.house.extent(self.loc)
            own = self.model[sl]
            ok = (own != 0) & (own == self.house.part)
            part, low = pose.box(np.where(ok, own, 0), self.house.low + self.loc)
            w.stamp(part, low, bank, "paint")
        return pose.door(self.door), bank


def open_arch(a, d):
    """Part the door leaves and keep a flat sill through the reveal."""
    x, y, z = np.rint(d.center).astype(int)
    inset = 18
    local = a[x - inset : x + inset + 1, y - inset : y + inset + 1, z : z + 24]
    i, j, k = np.ogrid[-inset : inset + 1, -inset : inset + 1, :24]
    u, v = i + x - d.center[0], j + y - d.center[1]
    h, t = d.out
    along = u * h + v * t
    side = v * h - u * t
    arch = np.hypot(side, np.maximum(k - 14, 0)) < 8.04
    opening = arch & (along > -6.3) & (along < 6.3)
    local[opening & (k > 0)] = 0
    local[opening & (k == 0)] = 36


def bower(seed, side, *, admit=True):
    h = lantern(seed, clean_foliage=True)
    t = GrowAround(Grove(grow(seed, "banyan")), h)
    found, trace = t.fit(side, tries=12)
    if found is None:
        raise ValueError(f"No perch {seed} {side}: {trace['failed']}")
    w, g, choice = found
    loc = choice.place.loc
    if not h.door:
        raise ValueError("No address")
    d = Door(loc + np.r_[h.door[:2], 0], np.array(h.door[2:]))
    if admit:
        open_arch(w.a, d)
    go = walk(w, d.stand, materials=FLOOR)
    # Report how deeply a visitor can enter by walking in through the gate.
    i, _ = go.nearest(loc)
    end = go.xyz[i] if i is not None else d.stand
    return Bower(seed, h, g, choice, w.a, d, end)
