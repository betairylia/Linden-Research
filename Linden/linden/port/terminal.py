"""Install a passenger terminal from the waterline to the airship's desk."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..aerostat import fly
from ..balance import DENSITY
from ..courier import courier
from ..crown.light import Sun
from ..crown.relief import Relief, box, occupied
from ..docking import reserve
from ..ferry import WALKABLE
from ..ink import Pens
from ..palette import palette
from ..passage import walk
from ..world import World
from .lift import Lift
from .salon import Spine, build


@dataclass(frozen=True)
class Route:
    hall: int = 3
    run: int = 273
    shift: int = 68
    theme: str = "juniper"
    rig: str = "twin"
    ship: int = 35
    fore: bool = True
    queue: int = 1
    market: bool = True
    spindle: tuple = (880, 870, 311)
    space: int = 1920
    length: int = 86
    stroke: int = 320
    lift_base: int = 17

    def ship_model(self):
        q = courier(self.ship)
        hold = [0.0, 0.0]
        hold[int(self.fore)] = q.empty * 0.81
        return fly(q, self.rig, hold)


def fill_columns(points, axis=2):
    """Seal internal gaps along one axis in a coarse set of occupied cells."""
    horizontal = [i for i in range(3) if i != axis]
    pairs = points[:, horizontal]
    first = pairs.min(0)
    size = pairs.max(0) - first + 1
    a = np.full(size, 1 << 20, int)
    b = np.full(size, -1 << 20, int)
    addr = tuple((pairs - first).T)
    np.minimum.at(a, addr, points[:, axis])
    np.maximum.at(b, addr, points[:, axis])
    x, y = np.nonzero(a <= b)
    lo = a[x, y]
    span = b[x, y] - lo + 1
    k = np.repeat(np.arange(len(span)), span)
    pos = np.arange(len(k)) - np.repeat(np.r_[0, np.cumsum(span)[:-1]], span)
    q = np.zeros((len(k), 3), int)
    q[:, horizontal] = np.c_[x[k], y[k]] + first
    q[:, axis] = lo[k] + pos
    return q


def patch_load(patch, points):
    """Divide the drawn architecture among nearest supports in plan view."""
    density = DENSITY.copy()
    density[200:210] = 0.47
    weight = np.zeros(patch.a.shape[:2], float)
    # Avoid materializing an entire volume of f64.
    for i in range(0, patch.a.shape[2], 12):
        weight += density[patch.a[:, :, i : i + 12]].sum(axis=2) * 0.001
    live = weight > 0
    xy = np.argwhere(live) + patch.low[:2]
    k = cKDTree(np.array(points)[:, :2]).query(xy)[1]
    share = np.bincount(k, weights=weight[live], minlength=len(points))
    center = np.c_[[np.bincount(k, weights=x * weight[live], minlength=len(points)) for x in xy.T]].T
    return share, center / np.maximum(share[:, None], 1.0e-9)


class Terminal:
    def __init__(self, route: Route = Route(), flight=None):
        self.route = route
        p = self.pivot = np.array(route.spindle)
        h = self.hall = build(
            Spine(route.hall, route.run, route.shift, queue=route.queue, market=route.market), route.theme
        )
        self.lift = Lift(p + h.tr.lift, route.theme, side=1 if route.shift >= 0 else -1, base=route.lift_base)
        site = World(route.space)
        self.install(site)
        ship = route.ship_model() if flight is None else flight
        self.dock = reserve(
            ship, pivot=p, prior=site, runs=tuple(sorted({route.length, 112, 130, 154})), travel=route.stroke
        )
        self.points = np.vstack([h.bearings, [0, -55, -38]]) + p
        force, center = patch_load(h.patch, h.bearings)
        a, b = patch_load(self.dock.tower, [[0, -55, -38]])
        # The bridge pivots on the pier. Check its extended case with the
        # full panel supported here, even when its far edge touches the ship.
        c, d = patch_load(self.dock.board.panel, [[0, 0, 0]])
        b = (b * a[:, None] + d * c[:, None]) / (a + c)[:, None]
        self.weight = np.r_[force, a + c]
        self.centers = np.vstack([center, b]) + p[:2]

    def install(self, w):
        self.hall.install(w, self.pivot)
        self.lift.install(w)
        # Keep braces entirely outside the sweep, then enter the sill.
        brace = Pens()
        for j in [-1, 1]:
            v = self.lift.upper
            brace.tube(
                v + np.array([[20 * j, 14, -33], [19 * j, 17, -18], [11 * j, 21, -9]]), [2.59, 2.44, 2.17], 45
            )
            brace.line(v + [20 * j, 16, -28], v + [11 * j, 25, -9], 1.51, 104)
        brace.draw(w, w.add(palette(self.route.theme)))

    def static(self, *, pier=False):
        w = World(self.route.space)
        self.install(w)
        if pier:
            self.dock.install(w)
        return w

    def constraints(self, *, pitch=4, moving=False):
        """A sun-blocking skin, and a larger volume that must stay unoccupied."""
        w = self.static(pier=True)
        hard = occupied(w, pitch)
        shell = fill_columns(hard, 2)
        u = self.dock
        clear = [shell, self.lift.cells(pitch)]
        # Air above the exposed deck, the hoisted ramp and the gate.
        p = self.pivot
        clear.append(box(p + [-46, -107, 0], p + [46, 7, max(126, u.board.run + 20)], pitch))
        clear.append(box(p + [-31, 0, -12], p + [31, u.board.run + 7, 42], pitch))
        if moving:
            from ..docking import arcs
            from ..turning import sparsify

            # The cable forms a high fan ahead of the building. Its true
            # sweep need not evict an entire box of nearby green shoots.
            for part in arcs(u.board.run):
                xyz, _ = sparsify(part)
                clear.append(np.unique((xyz + p) // pitch, axis=0))
        # The exact final check uses the full approach. The search far from
        # the pier needs just the leading part of that air lane.
        x, z = (u.span.xz + u.offset[[0, 2]]).T
        y = u.span.start + u.offset[1]
        end = np.minimum(u.span.finish + u.offset[1], self.pivot[1] + 308)
        keep = y <= end
        a = np.c_[x[keep], y[keep], z[keep]] // pitch
        b = np.c_[x[keep], end[keep], z[keep]] // pitch
        clear.append(fill_columns(np.vstack([a, b]), axis=1))
        grid = Relief.cells(np.vstack(clear), pitch)
        sun = Sun(hard * pitch + 0.5 * (pitch - 1), pitch=pitch)
        return grid, sun

    def layout(self):
        ship = self.dock.vehicle.flight.ship
        order = {"quay": self.lift.shore, "lower": self.lift.lower, "upper": self.lift.upper}
        for name in ("tickets", "seats", "tea", "luggage"):
            if name in self.hall.kiosks:
                order[name] = self.pivot + self.hall.kiosks[name]["stand"]
        order.update(gate=self.dock.door.stand, board=ship.dock.stand + self.dock.offset)
        for role, r in zip(("cargoA", "desk", "cargoB"), ship.kit, strict=True):
            order[role] = np.array(r["stand"]) + self.dock.offset
        return order

    def audit(self, prior, *, rotations=48):
        """The given map contains everything except the pier, flyer and lift car."""
        lift = self.lift.check(prior)
        d = self.dock
        frames = d.measure(prior, rotations=rotations)
        clearance = d.moving_clearance(prior)
        nodes = self.layout()
        # Test both directions at each landing with the same body.
        steps = {}
        for k, labels in [(0, ["quay", "lower"]), (self.lift.span, list(nodes)[2:])]:
            scene = prior.copy()
            self.lift.put(scene, k)
            if k:
                d.arrive(scene)
            for role in (labels[0], labels[-1]):
                tree = walk(scene, nodes[role], materials=WALKABLE)
                for name in labels:
                    if role != name:
                        i, gap = tree.nearest(nodes[name])
                        steps[role + "-" + name] = len(tree.path(i)) - 1 if gap == 0.0 else None
        return dict(lift=lift, steps=steps, dock=frames, clearance=clearance)
