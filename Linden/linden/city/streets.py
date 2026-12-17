"""The usable city, measured on the finished sparse voxels at actual scale."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..avenue.delivery import BULK
from ..avenue.district import build as district
from ..avenue.turn import clear_landing
from ..ferry import WALKABLE
from ..interlace import draw
from ..palette import palette
from ..passage import walk
from ..world import TILE, World
from .council import SERVICES
from .vespers import City


@dataclass
class Bearer:
    xyz: np.ndarray
    load: np.ndarray
    gravity: np.ndarray


WEIGHT = BULK.copy()
WEIGHT[140:150] = 1.66
WEIGHT[160:167] = 0.52
WEIGHT[167:170] = 0.11
WEIGHT[190:200] = 0.13
WEIGHT[220:230] = 0.46
WEIGHT[230:235] = 0.85
WEIGHT[235:] = 0.05


def columns(layer, world=None):
    """Paint a layer and measure its net contribution to every column.

    It may touch tiles from the next district. At bridge landings transfer
    the *change* in weight, including replaced material, to the supports.
    """
    tiles = list(layer.tiles)
    start = np.min(tiles, axis=0)[:2] * TILE
    shape = (np.ptp(tiles, axis=0)[:2] + 1) * TILE
    total = np.zeros(shape)
    if world is not None:
        world.banks = layer.banks.copy()
    for k, tile in layer.tiles.items():
        i, j = np.array(k[:2]) * TILE - start
        portion = WEIGHT[tile.astype("u1")]
        if world is not None:
            previous = world.tiles.get(k)
            if previous is None:
                world.tiles[k] = tile
            else:
                written = tile != 0
                filled = written & (previous != 0)
                portion[filled] -= WEIGHT[previous[filled].astype("u1")]
                np.copyto(previous, tile, where=written)
        total[i : i + TILE, j : j + TILE] += portion.sum(axis=2)
    cells = np.nonzero(total)
    return np.stack(cells, axis=1) + start, total[cells] * 0.001


def weigh(xy, mass, seats):
    """Send each occupied column to its nearest bearing."""
    delta = xy[:, None, :] - seats[None, :, :2]
    piece = np.argmin(np.einsum("ijk,ijk->ij", delta, delta), axis=1)
    values = np.bincount(piece, weights=mass, minlength=len(seats))
    if np.any(values < 0.1):
        raise ValueError("Unsupported bearing")
    c = np.vstack([np.bincount(piece, weights=m * mass) for m in xy.T]).T / values[:, None]
    return Bearer(seats, values, c)


def reactions(center, load, ends):
    """Simple vertical reactions and the off-axis lever of a curved deck."""
    axis = ends[1] - ends[0]
    t = (center - ends[0]) @ axis / (axis @ axis)
    if not 0 < t < 1:
        raise ValueError("Bridge center beyond both landings")
    residual = center - (ends[0] + t * axis)
    return load * np.array([1 - t, t]), ends + residual


def lookup(w, reach, points):
    keys = np.ravel_multi_index(np.atleast_2d(points).T, (w.size,) * 3)
    at = np.ravel_multi_index(reach.xyz.T, (w.size,) * 3)
    where = np.flatnonzero(np.isin(at, keys, kind="sort"))
    got = {at[i]: int(i) for i in where}
    return [got.get(k) for k in keys]


@dataclass
class Town:
    map: City
    stage: World
    streets: list
    weight: list[Bearer]
    loads: np.ndarray
    fittings: list
    bridge_center: np.ndarray
    moves: list = field(default_factory=list)
    works: list = field(default_factory=list)

    def bearings(self):
        """Return loads and gravity centers at every joint, including the spans."""
        values = [b.load.copy() for b in self.weight]
        moment = [b.load[:, None] * b.gravity for b in self.weight]
        for j, ((a, b), attachments) in enumerate(zip(self.map.graph.edges, self.fittings)):
            ends = np.array([self.map.entrance(a, b), self.map.entrance(b, a)])[:, :2]
            force, arm = reactions(self.bridge_center[j], self.loads[j], ends)
            for (i, k), mass, where in zip(attachments, force, arm):
                values[i][k] += mass
                moment[i][k] += mass * where
        return [Bearer(s.xyz, v, first / v[:, None]) for s, v, first in zip(self.weight, values, moment)]

    def worker(self, i):
        name = self.map.graph.uses[i]
        kind = SERVICES[name][0]
        return next(k for k in self.streets[i].stalls if k.business == kind and k.number == 0)

    @property
    def origin(self):
        return self.worker(0).stand

    def audit(self, *, trees=False, find_pieces=False):
        w = self.stage
        marks = []
        tags = []
        visible = []
        for i, st in enumerate(self.streets):
            pts = st.landmarks()
            marks.extend(pts)
            tags.extend((i, j - len(st.gates)) for j in range(len(pts)))
            for j, f in enumerate(st.stalls):
                loss, sight = f.check(w)
                if loss or not sight:
                    visible.append((i, j, loss, sight))
        route = walk(w, self.origin, materials=WALKABLE)
        hit = lookup(w, route, marks)
        missing = [tags[j] for j, i in enumerate(hit) if i is None]
        result = dict(
            stands=sum(len(d.stalls) for d in self.streets),
            exits=sum(len(d.gates) for d in self.streets),
            reaches=len(route.xyz),
            missing=missing,
            changed=visible,
        )
        centers = np.array([self.worker(i).stand for i in range(len(self.streets))])
        steps = [len(route.path(k)) - 1 if k is not None else None for k in lookup(w, route, centers)]
        result.update(steps=steps)
        if find_pieces:
            active = w.pieces()
            result.update(mass=int(active[:, 0].sum()), outside=int(active[1:, 0].sum()), parts=len(active))
        if trees:
            return result, route
        return result


def span(m, j):
    r = m.road[j]
    return draw(
        r, 7919 * m.seed + 303 + j, girth=min(8.9, 5.7 + r.length * 0.006), gardens=True, recessed=True
    )


def streets(m, *, bridges=True, verbose=False, refit=True, monuments=False):
    w = World(4096)
    sites = []
    info = []
    moves = []
    works = []
    for i, plan in enumerate(m.plots):
        layer = World(w.size)
        layer.banks = w.banks.copy()
        try:
            events = [] if refit else None
            site = district(plan, layer, m.sites[i], repairs=events)
            if refit:
                moves.extend(dict(district=i, **event) for event in events)
                site, change = clear_landing(layer, site)
                if change:
                    moves.append(dict(district=i, **change))
            if monuments:
                from .commission import FORMS, stamp

                kind = m.graph.uses[i]
                if kind in FORMS:
                    works.append(stamp(site, layer, i, kind))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{m.seed}:{i} {m.graph.uses[i]} · {exc}") from exc
        sites.append(site)
        portion = weigh(*columns(layer, w), site.seats)
        info.append(portion)
        if verbose:
            print(
                i, m.graph.uses[i], len(site.stalls), len(layer.tiles), round(portion.load.sum()), flush=True
            )
    weights = []
    centers = []
    fittings = []
    if bridges:
        for j, (a, b) in enumerate(m.graph.edges):
            bridge = span(m, j)
            layer = World(w.size)
            layer.banks = w.banks.copy()
            bank = layer.add(palette(m.theme))
            for patch in bridge:
                patch.place(layer, bank)
            xy, delta = columns(layer, w)
            weights.append(float(delta.sum()))
            centers.append(np.average(xy, weights=delta, axis=0))
            # The nearest saddle at each threshold takes the first design load.
            ends = []
            for x, y in [(a, b), (b, a)]:
                delta = info[x].xyz - m.entrance(x, y)
                ends.append((x, int(np.argmin(np.sum(delta**2, axis=1)))))
            fittings.append(ends)
    town = Town(m, w, sites, info, np.array(weights), fittings, np.array(centers), moves, works)
    for i in range(m.graph.count):
        town.worker(i)
    return town
