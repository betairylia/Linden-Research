"""From a settlement programme to a solid and a collection of moving parts."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from ..ink import Patch
from ..palette import palette
from ..reef.island import Island
from ..world import World
from .grove import Host, Nursery, Variety, overlap
from .terminal import Route, Terminal


def piles(terminal, base):
    """Extend posts into the seabed. The underwater foot is wider than the post."""
    slab = terminal.lift.slab
    root = (slab.a[:, :, :6] != 0).any(axis=2)
    start = slab.low.copy()
    start[2] = base
    p = Patch.blank(start, [*slab.stop[:2], slab.low[2] + 6])
    p.a[root, :] = 43
    for k in range(5):
        shell = nd.binary_dilation(root, iterations=6 - k)
        p.a[:, :, k][shell] = 143 + k % 3
    return p


class Inlet:
    """Fit the rock face behind the actual low landing and moving return."""

    def __init__(self, lift):
        a = lift.slab
        fixed = np.argwhere((a.a[:, :, :129] > 0).any(2)) + a.low[:2]
        p = lift.lower
        # All lift parts translate vertically. At the lower stop the car
        # is at its lowest, and at the upper stop the counterweight is.
        moving = [lift.pose(j)[0][:, :2] for j in [0, lift.span]]
        self.points = np.unique(np.vstack([fixed, *moving]), axis=0)
        self.lower = p

    def channel(self, g, q):
        keep = np.ones(g.shape, dtype=bool)
        keep[tuple((self.points - g.low[:2]).T)] = False
        d = nd.distance_transform_edt(keep)
        self.free = d
        # Leave space for individual ridges on the cut face and for
        # vegetation at the edge. Pile toes can still key into bedrock.
        q[:, :, 1] = np.minimum(q[:, :, 1], d - 22.0)


@dataclass
class Harbor:
    stage: World
    terminal: Terminal
    host: Host
    site: Island
    footprint: dict

    @classmethod
    def build(
        cls,
        seed=1,
        route=Route(),
        habit=Variety(),
        *,
        terminal=None,
        island=None,
        mast=56,
        plant=True,
        guarded=True,
    ):
        t = terminal if terminal is not None else Terminal(route)
        n = Nursery(t, moving=guarded)
        host = n.train(seed, habit)
        return cls.onshore(host, seed if island is None else island, mast=mast, plant=plant, guarded=guarded)

    @classmethod
    def onshore(cls, host, island, *, mast=56, plant=True, guarded=True):
        t = host.garden.scene
        landing = Inlet(t.lift) if guarded else None
        site = Island.around(host, island, mast=mast, landing=landing)
        w = host.art(bed=site.bed)
        test = t.static(pier=True)
        pier = piles(t, site.g.base)
        f = site.p
        state = dict(wood=int(overlap(w, test)), approach=int(t.dock.span.overlaps(w, t.dock.offset)))
        # The submerged section of the piles intentionally displaces water.
        for k, p in [("piles", pier), ("landing", t.lift.slab)]:
            v = Patch.blank(p.low, p.stop)
            z = min(p.stop[2] - p.low[2], f.stop[2] - p.low[2])
            if z > 0:
                source = p.low - f.low
                a, b = source[:2]
                if a < 0 or b < 0 or np.any(p.stop[:2] > f.stop[:2]):
                    raise ValueError("Landing leaves the island chart")
                v.a[:, :, :z] = f.a[a : a + p.a.shape[0], b : b + p.a.shape[1], source[2] : source[2] + z]
            state[k] = int((((v.a < 190) | (v.a >= 200)) & (v.a > 0) & (p.a > 0)).sum())
        t.install(w)
        pier.place(w, w.add(palette(t.route.theme)), "under")
        host.attach(w)
        site.place(w)
        if plant:
            site.plant(w, exclude=landing.free < 39.0 if guarded else None)
        return cls(w, t, host, site, state)

    def audit(self, *, rotations=24):
        w = self.stage
        t = self.terminal
        row = t.audit(w, rotations=rotations)
        roots = self.site.bed.report()
        total = self.site.passage.audit(w, self.site.mast)
        row.update(
            plants=self.host.report(),
            roots=roots,
            rocks=self.site.report,
            skiff=total,
            overlap=self.footprint,
            hall=t.hall.tower["style"],
        )
        return row

    def display(self, *, car=None, passenger=0.888, angle=0.0, settled=True):
        """Return an independent stage with a complete set of stopped vehicles."""
        w = self.stage.copy()
        t = self.terminal
        t.lift.put(w, t.lift.span if car is None else car)
        if settled:
            t.dock.arrive(w, angle=angle)
        else:
            t.dock.install(w, 0.0)
        if passenger is not None:
            self.site.boat(w, passenger)
        return w
