"""A dimensionless load surrogate for comparing game layouts.

All quantities use voxel coordinates and relative weights. A vertical force
carried through a joint has both a magnitude and a horizontal first moment.
Retaining the two moment components lets opposite sides counterbalance. This is
a design heuristic, not a structural analysis or a prediction for real timber.
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from .volume import norm

# Relative mass / 1,000 voxels. Unused material ranges have zero mass.
DENSITY = np.zeros(256)
DENSITY[1:21] = 0.64
DENSITY[21:31] = 0.82
DENSITY[31:41] = 1.66
DENSITY[41:71] = 0.41
DENSITY[71:91] = 0.57
DENSITY[91:101] = 0.28
DENSITY[101:128] = 0.86
DENSITY[128:133] = 0.29


@dataclass
class Mass:
    centers: np.ndarray  # actual horizontal centers of gravity of tributary patches
    seats: np.ndarray  # the nearest sound deck point to each center
    loads: np.ndarray  # total per patch
    height: float

    @property
    def weight(self):
        return float(self.loads.sum())

    @property
    def center(self):
        return np.average(self.centers, axis=0, weights=self.loads)

    def pose(self, rotate, shift):
        return Mass(self.centers @ rotate + shift, self.seats @ rotate + shift, self.loads, self.height)

    def scale(self, multiplier):
        return Mass(self.centers, self.seats, self.loads * multiplier, self.height)


def weigh(b, n=6):
    """Weigh the realized shell. Partition the projection for discrete supports.

    No weight is assigned to an empty room, the surrounding landscape or the
    bearing tree. The compressed points preserve mass and the first moment.
    """
    a = b.canvas.a
    x, y, z = np.nonzero((a > 0) & (a < 133))
    mass = DENSITY[a[x, y, z]] * 0.001
    projected = np.bincount(x * a.shape[1] + y, weights=mass, minlength=a.shape[0] * a.shape[1])
    active = projected > 0
    xy = np.column_stack(np.unravel_index(np.flatnonzero(active), a.shape[:2]))
    weights = projected[active]
    center = np.average(xy, axis=0, weights=weights)
    # Lloyd iteration on the mass field, preserving the total moment exactly.
    centers = [center]
    gap = norm(xy - center)
    for _ in range(n - 1):
        q = xy[np.argmax(gap * np.sqrt(weights))]
        centers.append(q)
        gap = np.minimum(gap, norm(xy - q))
    for _ in range(7):
        k = cKDTree(centers).query(xy)[1]
        load = np.bincount(k, weights=weights, minlength=n)
        centers = (
            np.array([np.bincount(k, weights=v * weights, minlength=n) for v in xy.T]).T
            / np.maximum(load, 1e-9)[:, None]
        )
    use = load > 0
    centers = centers[use]
    pad = np.column_stack(np.nonzero(b.core[:, :, b.plan.z + 1]))
    which = cKDTree(pad).query(centers)[1]
    return Mass(centers, pad[which], load[use], float(np.average(z, weights=mass)))


def ratio(force, moment, r):
    """Empirical combination of axial and bending terms, using relative units."""
    return force / (1.36 * r * r) + 2.12 * moment / (r * r * r)


def gravity(tree, radii):
    """Return downward load and first moment at each branch saddle.

    A frustum between adjacent nodes contributes weight at its midpoint.
    """
    ends = tree.parent
    fraction = (radii**2 + radii * radii[ends] + radii[ends] ** 2) / 3.0
    weight = fraction * np.pi * tree.lengths() * 0.000030
    weight[tree.tips] += 0.008
    moment = (tree.xyz[ends, :2] + tree.xyz[:, :2]) * 0.5 * weight[:, None]
    for i in range(len(ends) - 1, 0, -1):
        weight[ends[i]] += weight[i]
        moment[ends[i]] += moment[i]
    return weight, moment


@dataclass
class Evaluation:
    nodes: np.ndarray
    gaps: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    demand: np.ndarray
    anchors: np.ndarray

    @property
    def peak(self):
        return float(self.demand.max())

    def summary(self):
        k = int(np.argmax(self.demand))
        return dict(
            peak=round(self.peak, 5),
            node=int(self.anchors[k]),
            root_bend=round(float(self.moment[0]), 3),
            node_bend=round(float(self.moment[k]), 3),
            nodes=self.nodes.tolist(),
            gaps=self.gaps.round(2).tolist(),
            above=int(np.sum(self.demand > 1.0)),
        )


class LoadPath:
    """Restrict the repeated pose evaluations to the subtree of legal contacts."""

    def __init__(self, tree, ceiling=155):
        self.tree = tree
        selection = (tree.xyz[:, 2] < ceiling) & (tree.radius >= 6.0)
        self.docks = np.flatnonzero(selection)
        cover = np.zeros((len(self.docks), len(tree.parent)), bool)
        for j, k in enumerate(self.docks):
            while k:
                cover[j, k] = True
                k = tree.parent[k]
        cover[:, 0] = True
        self.joints = np.flatnonzero(cover.any(0))
        self.paths = cover[:, self.joints].astype(float)
        self.at = tree.xyz[self.joints, :2]
        self.r = tree.radius[self.joints]
        self.own, self.arm = gravity(tree, tree.radius)
        self.own = self.own[self.joints]
        self.arm = self.arm[self.joints]

    def attach(self, mass, deck):
        q = self.tree.xyz[self.docks]
        rad = self.tree.radius[self.docks]
        length = norm(q[:, :2][None] - mass.seats[:, None, :])
        arm = np.maximum(0.0, length - rad * 0.89)
        # Panels can use the same load path through a single stout fork.
        cost = arm + 0.44 * np.abs(deck - q[:, 2] - 30) + 0.0019 * arm**2 + 131 / (rad + 0.55)
        cost += np.where(q[:, 2] >= deck - 10, 400.0, 0.0)
        chosen = np.argmin(cost, axis=1)
        return chosen, arm[np.arange(len(chosen)), chosen]

    def check(self, mass, chosen, gaps, radii=None, piers=()):
        alive = mass.loads.copy()
        alive[list(piers)] = 0.0
        through = self.paths[chosen] * alive[:, None]
        if radii is None:
            radius = self.r
            own, first = self.own, self.arm
        else:
            radius = radii[self.joints]
            weight, moment = gravity(self.tree, radii)
            own, first = weight[self.joints], moment[self.joints]
        weight = own + through.sum(axis=0)
        moment = first + through.T @ mass.centers
        bend = norm(moment - self.at * weight[:, None])
        return Evaluation(self.docks[chosen], gaps, weight, bend, ratio(weight, bend, radius), self.joints)

    def react(self, mass, deck, allow_piers=True):
        """React with limited thickening, followed by an independent load path."""
        slots, gaps = self.attach(mass, deck)
        before = self.check(mass, slots, gaps)
        prior = self.tree.radius
        piers = []

        def enlarge():
            r = prior.copy()
            for _ in range(3):
                e = self.check(mass, slots, gaps, r, piers)
                r[self.joints] *= np.maximum(1.0, e.demand / 0.85) ** 0.37
                # Taper towards the leaves, increasing the base where necessary.
                for j in self.joints[::-1]:
                    u = self.tree.parent[j]
                    r[u] = max(r[u], r[j])
                r = np.minimum(r, prior * 1.36)
            return r, self.check(mass, slots, gaps, r, piers)

        radii, e = enlarge()
        if allow_piers:
            # If there is still a large bending demand, route one load at a time
            # through a ground pier. Keep its actual location for geometry.
            while (e.peak > 1 or any(gaps[i] > 89 for i in range(len(gaps)) if i not in piers)) and len(
                piers
            ) < len(mass.loads) - 1:

                def penalty(i):
                    alt = self.check(mass, slots, gaps, None, piers + [i])
                    return alt.peak - 0.28 * (gaps[i] / 72) ** 2 - 3 * int(gaps[i] > 89)

                index = min((i for i in range(len(gaps)) if i not in piers), key=penalty)
                piers.append(index)
                radii, e = enlarge()
        return before, e, radii, piers
