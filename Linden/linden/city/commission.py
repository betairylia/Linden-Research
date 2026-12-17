"""Fit each civic work to its own street before calculating the payload."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..palette import palette
from ..world import TILE
from .chimes import belfry
from .scriptorium import make as observatory
from .vivarium import greenhouse
from .windmill import Wind, mint

FORMS = {"Belfry": belfry, "Hothouse": greenhouse, "Mint": mint, "Scriptorium": observatory}


@dataclass
class Monument:
    district: int
    center: np.ndarray
    bank: int
    facts: dict
    rise: int
    join: int
    touches: int
    gross: int
    volume: int
    summit: int
    moving: bool = False

    def wind(self):
        if "motion" not in self.facts:
            return None
        local = Wind(**self.facts["motion"])
        return replace(local, hub=self.center + local.hub)


def space(world, wind):
    """Return the fixed solids inside a conservative swept annulus.

    Every point on the feathered vanes lies within this annulus or the
    inner hub. The latter is designed to rotate around the fixed axle.
    Test voxel centres in this region, keeping a margin on each face.
    """
    c = wind.hub
    d = wind.axis
    radius = wind.radius + 6.71
    depth = 11.54
    bound = radius * np.sqrt(np.maximum(0.0, 1.0 - d * d)) + abs(d) * depth + 1.0
    keys = np.array(list(world.tiles))
    k = (np.abs((keys + 0.5) * TILE - c) <= bound + TILE * 0.5).all(axis=1)
    blocked = 0
    for at in keys[k]:
        tile = world.tiles[tuple(at)]
        xyz = np.argwhere(tile) + TILE * at
        q = xyz - c
        axial = q @ d
        clear = abs(axial) < depth
        radial = np.sum(q[clear] ** 2, axis=1) - axial[clear] ** 2
        blocked += int(np.sum((radial > 21.5**2) & (radial < radius**2)))
    return blocked


def shape(site, kind, rise, moving):
    maker = FORMS[kind]
    if kind == "Mint":
        return maker(site, rise=rise, spinning=moving)
    return maker(site, rise=rise)


def stamp(site, layer, index, kind, *, moving=False):
    color = {"Hothouse": "fuchsia", "Mint": "lagoon", "Scriptorium": "iris"}.get(kind, site.plan.theme)
    table = palette(color)
    # Reserve this palette's unused zero entry as a stable tag. Even when
    # roof colours match, a camera can count the actual visible landmark.
    table[0, 0] = 1 + index
    bank = layer.add(table)
    raised = []
    for rise in (0, 46, 99, 157, 232):
        # Generate a fixed mill first to inspect the *whole* swept zone.
        pen, record = shape(site, kind, rise, True)
        patch = pen.finish()
        patch.low += site.o
        del pen
        original = patch.read(layer)
        conflict = (original != 0) & (patch.a != 0)
        at = site.o[2] + 1 - patch.low[2]
        low = int(conflict[:, :, :at].sum())
        upper = int(conflict[:, :, at:].sum())
        if low < 111:
            raise ValueError(f"Detached foundation for {kind}")
        del original, conflict
        volume = int(np.count_nonzero(patch.a))
        peak = int(patch.stop[2] - site.o[2] - 1)
        item = Monument(index, site.o, bank, record, rise, low, upper, volume, volume - low - upper, peak)
        rotor = item.wind()
        if upper:
            raised.append((rise, upper))
            continue
        if rotor is not None:
            if space(layer, rotor):
                raised.append((rise, "vanes"))
                continue
        patch.place(layer, bank, "under")
        if rotor is not None:
            if space(layer, rotor):
                raise ValueError("Rotating sails foul their own housing")
            wheel = rotor.wheel().finish()
            ink = int(np.count_nonzero(wheel.a))
            fixed = wheel.place(layer, bank, "check")
            item.gross += ink
            item.volume += ink - fixed
            item.moving = moving
            item.summit = max(item.summit, int(wheel.stop[2] - site.o[2] - 1))
            if not moving:
                wheel.place(layer, bank, "paint")
        item.facts["obstructions"] = raised
        return item
    raise ValueError(f"No clear elevation for {kind}: {raised}")
