"""A joint beam model for several living trees, buildings and streets.

Force and moment are conserved at every transfer. Units and material
weights are shared with the local perch experiment. This is an artistic
proxy with rigid joints and no soil or large-deformation model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from .elastic import indices, stiffness
from .lantern import pressures


def rotated(f, pose):
    """Torque is an axial vector. A reflected building reverses handedness."""
    m = pose.matrix
    return np.c_[f[:, :3] @ m, (f[:, 3:] @ m) * np.linalg.det(m)]


def sum_forces(xyz, f):
    a = f[:, :3]
    return np.r_[a.sum(0), (f[:, 3:] + np.cross(xyz, a)).sum(0)]


class Network:
    def __init__(self):
        self.pieces = []
        self.weights = []
        self.fixed = []
        self.members = []
        self.radii = []
        self.count = 0

    def nodes(self, xyz, forces=None, *, fixed=False):
        points = np.asarray(xyz, float).reshape(-1, 3)
        first = self.count
        self.count += len(points)
        ids = np.arange(first, self.count)
        self.pieces.append(points)
        if forces is None:
            forces = np.zeros((len(points), 6))
        self.weights.append(forces)
        if fixed:
            self.fixed.extend(ids)
        return ids

    def bars(self, a, b, r):
        i, j, r = np.broadcast_arrays(a, b, r)
        self.members.append(np.c_[i, j].astype(int))
        self.radii.append(r.ravel())

    def stakes(self, nodes, foot, radius):
        ids = self.nodes(foot, fixed=True)
        self.bars(nodes, ids, radius)
        return ids

    def mount(self, house, pose):
        grove = house.tree
        tree = grove.limbs
        seat = house.choice.place
        load = grove.own + pressures(grove, seat)
        nodes = self.nodes(pose.apply(tree.xyz), rotated(load, pose))
        self.fixed.append(nodes[0])
        self.bars(*nodes[tree.frame.links].T, tree.radius)
        for i in house.choice.roots:
            site = grove.sites[i]
            self.stakes(nodes[grove.nodes[i]], pose.apply(site.foot), site.radius)
        return nodes

    def build(self):
        return Fixed(
            np.vstack(self.pieces),
            np.vstack(self.members),
            np.concatenate(self.radii),
            np.array(self.fixed, int),
            np.vstack(self.weights),
        )


@dataclass
class Fixed:
    xyz: np.ndarray
    bars: np.ndarray
    radii: np.ndarray
    fixed: np.ndarray
    load: np.ndarray

    def __post_init__(self):
        k = stiffness(self.xyz, self.bars, self.radii)
        clamp = indices(self.fixed).ravel()
        active = np.ones(k.shape[0], bool)
        active[clamp] = False
        self.active = active
        self.k = k
        self.lu = splu(k[active, :][:, active])

    def apply(self, force):
        f = np.asarray(force, float)
        out = np.zeros_like(f)
        out[self.active] = self.lu.solve(f[self.active])
        return out

    def response(self, load=None):
        if load is None:
            load = self.load
        return self.apply(np.asarray(load).ravel()).reshape(-1, 6)

    def imbalance(self, u, load, ids=(), forces=()):
        """Sum external forces together with reactions of the fixed ends."""
        f = load.copy()
        if len(ids):
            np.add.at(f, np.asarray(ids), forces)
        residual = (self.k @ u.ravel()).reshape(-1, 6) - f
        f[self.fixed] += residual[self.fixed]
        return sum_forces(self.xyz, f)

    def candidates(self, nodes):
        return Response(self, np.asarray(nodes))


class Response:
    """Compliance sampled at possible sites for additional vertical roots."""

    def __init__(self, body, nodes):
        self.body = body
        self.nodes = nodes
        dofs = indices(nodes).ravel()
        unit = np.zeros((body.xyz.size * 2, len(dofs)))
        unit[dofs, np.arange(len(dofs))] = 1
        self.columns = body.apply(unit)
        self.samples = self.columns[dofs]
        self.samples = 0.5 * (self.samples + self.samples.T)

    def change(self, reference, sites, spring):
        """Solve the intersection of the free displacement and restoring force.

        The displacement array has one column per load case.
        """
        choose = indices(sites).ravel()
        system = self.samples[np.ix_(choose, choose)]
        for i, inverse in enumerate(np.linalg.inv(spring)):
            sl = slice(i * 6, i * 6 + 6)
            system[sl, sl] += inverse
        where = indices(self.nodes[list(sites)]).ravel()
        force = np.linalg.solve(system, -reference[where])
        moved = reference + self.columns[:, choose] @ force
        return moved, force.reshape(-1, 6, force.shape[1])
