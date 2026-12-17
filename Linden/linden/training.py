"""Look for a perch while secondary shoots are still free to turn.

The woody scaffold, potential vertical supports, available material, house,
link lengths and parents are shared with the adult placement trials. A local
distance volume makes it cheap to compare sites before growing the shoots.
"""

from __future__ import annotations
import numpy as np

from .bend import Barrier, Reorient
from .coupled import Market
from .fig import Grove
from .lantern import all_sites, scene
from .volume import norm


class Clearance:
    """A translated distance sample for a cabin, padded beyond the largest bud."""

    def __init__(self, house, pitch=3):
        self.pitch = pitch
        k = house.size.max()
        size = int(np.ceil((k + 94) / pitch)) * pitch
        n = size // pitch
        start = (size - house.size) // 2
        self.offset = start - house.low
        volume = np.zeros((size,) * 3, bool)
        volume[house.extent(self.offset)] = house.occupied
        low = volume.reshape((n, pitch, n, pitch, n, pitch)).any(axis=(1, 3, 5))
        self.shape = Barrier.from_mask(low, pitch)
        # A second field at the same scale tests front daylight. Scroll the
        # roof silhouette toward the lower Y half-space.
        y = np.arange(n)[None, :]
        z = np.arange(n)[None, None, :]
        top = (low * (z + 1)).max(axis=2)
        h = np.where(top > 0, top + y * 0.37, -n)
        limit = np.maximum.accumulate(h[:, ::-1], axis=1)[:, ::-1] - y * 0.37
        wedge = (z < limit[:, :, None]) & (z * pitch > self.offset[2] + 4)
        self.day = Barrier.from_mask(wedge, pitch)
        self.length = (n - 1) * pitch

    def approx(self, xyz, loc):
        ix = np.rint((xyz + self.offset - loc + 0.5) / self.pitch - 0.5).astype(int)
        return self.shape.volume[tuple(np.clip(ix, 0, self.shape.volume.shape[0] - 1).T)]

    def offset_fields(self, loc):
        return [Translated(b, self.offset - loc) for b in (self.shape, self.day)]


class Translated:
    def __init__(self, field, delta):
        self.field = field
        self.delta = delta

    def sample(self, xyz):
        world = xyz + self.delta
        lower = 0.5 * self.field.pitch - 0.5
        upper = lower + (self.field.volume.shape[0] - 1) * self.field.pitch
        edge = np.clip(world, lower, upper)
        value, gradient = self.field.sample(edge)
        # The contact distance is positive at the padded margin. Stop
        # extrapolating once outside. For daylight only extend the near face.
        return value, gradient * (world == edge)


class GrowAround:
    def __init__(self, g, h):
        self.g = g
        self.h = h
        self.tree = g.tree
        self.market = Market(g)
        self.test = Clearance(h)
        # No support can move. A nominal diameter alone does not tell us
        # whether a length of woody stem serves a planned attachment.
        self.held = np.zeros(len(g.tree.radius), bool)
        self.held[g.limbs.kept] = True

    def rank(self, side, limit=104):
        t = self.tree
        kept = self.held
        fixed = t.xyz[kept]
        girth = t.radius[kept]
        branch = t.xyz[~kept]
        best = []
        used = []
        proposed = 0
        for seat in all_sites(self.g, self.h, side):
            proposed += 1
            if used and norm(seat.loc - np.array(used)).min() < 11:
                continue
            d = self.test.approx(fixed, seat.loc)
            if (d < girth * 1.06 + 3).any():
                continue
            used.append(seat.loc)
            gap = self.test.approx(branch, seat.loc)
            invasion = np.maximum(0, 6 - gap)
            depth = invasion.max()
            # A deep contact is much harder for a shoot to avoid than many
            # grazes at the perimeter. Retain the counts for the audit.
            blow = np.sqrt(invasion @ invasion)
            r = self.market.score(seat)
            price = r.score + 0.084 * depth + 0.013 * blow
            price += max(0, -r.reaction.min()) * 6
            best.append((price, r, int((invasion > 0).sum()), int((gap < 0).sum())))
            if len(used) >= limit:
                break
        return sorted(best, key=lambda v: v[0]), proposed

    def fit(self, side, tries=4):
        ranked, proposed = self.rank(side)
        trace = dict(tried=proposed, retained=len(ranked), failed=[])
        for score, r, touch, buried in ranked[:tries]:
            pose = r.place
            avoid = self.test.offset_fields(pose.loc)
            task = Reorient(self.tree, avoid, 0, light=0.6, flex=1.3, fixed=self.held)
            task.weight *= 2.25
            task.clear += 1.15
            bent, stat = task.solve(steps=69)
            np.testing.assert_array_equal(self.tree.xyz[self.held], bent.xyz[self.held])
            np.testing.assert_allclose(self.tree.lengths(), bent.lengths(), atol=1.0e-9)
            assert np.array_equal(self.tree.tips, bent.tips)
            fresh = Grove(bent)
            assert np.array_equal(self.g.nodes, fresh.nodes)
            # Changing shoot positions changes the gravity moments.
            final = Market(fresh).score(pose)
            try:
                w = scene(fresh, self.h, pose, final.roots)
            except ValueError as e:
                trace["failed"].append(str(e))
                continue
            record = final.record()
            record.update(
                early_cost=round(float(score), 5),
                edges=len(bent.xyz) - 1,
                near=touch,
                inside=buried,
                motion=stat,
            )
            trace["result"] = record
            return (w, fresh, final), trace
        return None, trace
