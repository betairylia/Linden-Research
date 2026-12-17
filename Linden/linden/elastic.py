"""Small rotations of a branching frame in relative game units.

Rigid joints carry force and torque. A grounded prop gives the attachment
six extra springs, including couplings. The free frame is factored once.
Repeated choices of these props then cost one small dense solve each.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .volume import norm

YOUNG = 2500.0
SHEAR = YOUNG / 2.60


def member(spans, radii, young=YOUNG, shear=SHEAR):
    """Return 12 x 12 circular beam matrices, in a common world frame.

    End variables are ordered u0, theta0, u1, theta1. Compare mean section
    rotation with the rotation of the chord. Their difference measures the
    symmetric bending mode. The rotation difference contains the other
    bending mode and twist. A rigid rotation costs no strain energy.
    """
    spans = np.asarray(spans, float).reshape(-1, 3)
    length = norm(spans)
    if np.any(length < 1.0e-6) or np.any(np.asarray(radii) <= 0):
        raise ValueError("beam dimensions must be positive")
    d = spans / length[:, None]
    x, y, z = d.T
    a = np.zeros(len(d))
    spin = np.stack([a, -z, y, z, a, -x, -y, x, a], 1).reshape(-1, 3, 3)
    axis = d[:, :, None] * d[:, None, :]
    plane = np.eye(3) - axis
    u0, t0, u1, t1 = np.split(np.eye(12), 4)
    axial = axis @ (u1 - u0)
    twist = axis @ (t1 - t0)
    bend = plane @ (t1 - t0)
    flex = plane @ (0.5 * (t1 + t0)) - (spin @ (u1 - u0)) / length[:, None, None]
    area = np.pi * np.asarray(radii) ** 2
    inertia = area**2 / (4 * np.pi)

    def gram(b, scale):
        return (b.swapaxes(1, 2) @ b) * (scale / length)[:, None, None]

    return (
        gram(axial, young * area)
        + gram(twist, 2 * shear * inertia)
        + gram(bend, young * inertia)
        + gram(flex, 12 * young * inertia)
    )


def indices(nodes):
    return np.asarray(nodes, int)[..., None] * 6 + np.arange(6)


@dataclass
class State:
    u: np.ndarray
    energy: float
    # Ordered reactions at the main root followed by prop attachments.
    forces: np.ndarray

    def moment_error(self, xyz, contact, load):
        """Net force and moment including the offsets to the world origin."""

        def sum_about(points, loads):
            f = loads[:, :3]
            return np.r_[f.sum(0), (loads[:, 3:] + np.cross(points, f)).sum(0)]

        return sum_about(xyz, load) + sum_about(xyz[[0, *contact]], self.forces)


def stiffness(xyz, links, radius):
    """Assemble both a single branch network and a group of joined trees."""
    start, end = links.T
    matrices = member(xyz[end] - xyz[start], radius)
    ix = indices(links).reshape(-1, 12)
    i, j = np.broadcast_arrays(ix[:, :, None], ix[:, None, :])
    n = 6 * len(xyz)
    return coo_matrix((matrices.ravel(), (i.ravel(), j.ravel())), shape=(n, n)).tocsc()


class Frame:
    def __init__(self, xyz, links, radius):
        self.xyz = np.asarray(xyz, float)
        self.links = np.asarray(links, int).reshape(-1, 2)
        self.k = stiffness(self.xyz, self.links, radius)
        self.free = splu(self.k[6:, 6:])

    def response(self, f):
        """One or several load cases. The bole is clamped at node zero."""
        f = np.asarray(f, float)
        ans = np.zeros_like(f)
        ans[6:] = self.free.solve(f[6:])
        return ans

    def loaded(self, loads):
        f = np.asarray(loads, float).ravel()
        u = self.response(f)
        base = (self.k[:6] @ u) - f[:6]
        return State(u.reshape(-1, 6), float(u @ f) * 0.5, base[None, :])

    def props(self, nodes, bases, radii):
        return Props(self, nodes, member(self.xyz[nodes] - np.asarray(bases), radii)[:, 6:, 6:])


class Props:
    """A menu of additional ground contacts with independent feet."""

    def __init__(self, frame, nodes, stiffness):
        self.frame = frame
        self.nodes = np.asarray(nodes, int)
        if (self.nodes == 0).any() or len(np.unique(self.nodes)) != len(self.nodes):
            raise ValueError("need distinct, free prop heads")
        self.spring = np.asarray(stiffness)
        dofs = indices(self.nodes).ravel()
        n = len(dofs)
        unit = np.zeros((len(frame.xyz) * 6, n))
        unit[dofs, np.arange(n)] = 1.0
        self.columns = frame.response(unit)
        # Symmetrize away small differences from floating point pivoting.
        g = self.columns[dofs]
        self.block = (g + g.T) * 0.5
        for i, b in enumerate(np.linalg.inv(self.spring)):
            sl = slice(6 * i, 6 * i + 6)
            self.block[sl, sl] += b

    def support(self, free, which):
        """Compatibility at selected prop heads, via a low rank update."""
        if not len(which):
            return free
        dof = indices(which).ravel()
        disp = free.u[self.nodes[list(which)]].ravel()
        r = np.linalg.solve(self.block[np.ix_(dof, dof)], -disp)
        delta = self.columns[:, dof] @ r
        base = free.forces[0] + self.frame.k[:6] @ delta
        u = free.u + delta.reshape(-1, 6)
        return State(u, free.energy + 0.5 * float(disp @ r), np.vstack((base, r.reshape(-1, 6))))

    def screen(self, free, sets):
        """Energy savings and individual reactions for all choices in a batch."""
        sets = np.asarray(sets, int).reshape(len(sets), -1)
        ids = indices(sets).reshape(len(sets), -1)
        f = free.u[self.nodes[sets]].reshape(len(sets), -1)
        blocks = self.block[ids[:, :, None], ids[:, None, :]]
        r = np.linalg.solve(blocks, f[..., None])[..., 0]
        return 0.5 * np.sum(f * r, axis=-1), -r.reshape(len(sets), -1, 6)

    def release(self, free, sets):
        if not len(sets):
            return np.array([])
        return self.screen(free, sets)[0]


class Branches:
    """Retain thick limbs. Transfer minor shoots as eccentric point loads."""

    def __init__(self, tree, minimum=4.5):
        self.tree = tree
        use = tree.radius >= minimum
        use[0] = True
        # Be robust to a thicker section above a slender one.
        for i in np.flatnonzero(use)[::-1]:
            while i and not use[tree.parent[i]]:
                i = tree.parent[i]
                use[i] = True
        self.kept = np.flatnonzero(use)
        mapping = np.zeros(len(use), int)
        mapping[self.kept] = np.arange(len(self.kept))
        for i in np.flatnonzero(~use):
            mapping[i] = mapping[tree.parent[i]]
        self.at = mapping
        self.xyz = tree.xyz[self.kept]
        to = self.kept[1:]
        start = tree.parent[to]
        links = np.c_[mapping[start], mapping[to]]
        # Do not carry the parent's full girth into a new lateral.
        radius = 0.5 * (tree.radius[to] + np.minimum(tree.radius[to] * 1.22, tree.radius[start]))
        self.radius = radius
        self.frame = Frame(self.xyz, links, radius)

    def load(self, joints, centers, weight):
        """Transfer downward forces at their true centers, preserving torque."""
        f = np.zeros((len(self.xyz), 6))
        loc = self.at[joints]
        dx, dy = (np.asarray(centers) - self.xyz[loc, :2]).T
        np.add.at(f[:, 2], loc, -np.asarray(weight))
        np.add.at(f[:, 3], loc, -dy * weight)
        np.add.at(f[:, 4], loc, dx * weight)
        return f

    def weight(self):
        tree = self.tree
        par = tree.parent
        r = tree.radius
        m = np.pi * (r**2 + r * r[par] + r[par] ** 2) / 3 * tree.lengths() * 0.000030
        centers = (tree.xyz[:, :2] + tree.xyz[par, :2]) * 0.5
        loads = self.load(np.arange(len(r)), centers, m)
        return loads + self.load(tree.tips, tree.xyz[tree.tips, :2], 0.008)
