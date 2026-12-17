"""Articulate an existing tree around a new canopy obstruction.

Every old edge keeps its rest length and parent. Absolute changes in heading
are smooth along neighbouring edges. A distance volume communicates the solid
building and a second one the light paths in front of its facade.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .volume import N, unit, norm


@dataclass
class Barrier:
    volume: np.ndarray
    pitch: int

    @classmethod
    def from_mask(cls, mask, pitch):
        d = nd.distance_transform_edt(~mask) - nd.distance_transform_edt(mask)
        return cls((d - np.sign(d) * 0.5) * pitch, pitch)

    def sample(self, x):
        """Trilinear distance and its exact derivative inside the current cell."""
        q = (x + 0.5) / self.pitch - 0.5
        end = self.volume.shape[0] - 1
        i = np.clip(np.floor(q).astype(int), 0, end - 1)
        a, b, c = (q - i).T
        u, v, w = i.T
        cube = self.volume
        l00, l01 = cube[u, v, w], cube[u, v, w + 1]
        l10, l11 = cube[u, v + 1, w], cube[u, v + 1, w + 1]
        r00, r01 = cube[u + 1, v, w], cube[u + 1, v, w + 1]
        r10, r11 = cube[u + 1, v + 1, w], cube[u + 1, v + 1, w + 1]

        def blend(left, right, t):
            return left + t * (right - left)

        l0, l1, r0, r1 = (blend(x, y, c) for x, y in [(l00, l01), (l10, l11), (r00, r01), (r10, r11)])
        l, r = blend(l0, l1, b), blend(r0, r1, b)
        value = blend(l, r, a)
        slope = blend(l1 - l0, r1 - r0, a)
        height = blend(blend(l01 - l00, l11 - l10, b), blend(r01 - r00, r11 - r10, b), a)
        return value, np.column_stack((r - l, slope, height)) / self.pitch


def fields(b, pitch=4):
    """Occupied voxels and a wedge facing the entrance and upper gables."""
    n = N // pitch
    assert n * pitch == N
    # Use the actual union, not the individual drawing primitives.
    m = b.core.copy()
    m |= b.canvas.a != 0
    shape = (n, pitch, n, pitch, n, pitch)
    arch = m.reshape(shape).any(axis=(1, 3, 5))
    del m
    x, y, z = np.ogrid[:n, :n, :n]
    top = (arch * (z + 1)).max(axis=2)
    slope = 0.53
    # Backwards maximum of height + slope*y is the upper silhouette on
    # a ray whose horizontal component points toward decreasing y.
    h = np.where(top > 0, top + slope * y[:, :, 0], -100.0)
    limit = np.maximum.accumulate(h[:, ::-1], axis=1)[:, ::-1] - slope * y[:, :, 0]
    limit = nd.maximum_filter1d(limit, size=6, axis=0)
    light = (z < limit[:, :, None] + 0.8) & (z * pitch > b.plan.z + 4)
    return Barrier.from_mask(arch, pitch), Barrier.from_mask(light, pitch)


def ancestors(parent, indices):
    """A sparse table maps local changes in direction to joint positions."""
    where = np.full(len(parent), -1)
    where[indices] = np.arange(len(indices))
    branch = np.arange(len(parent))
    member = branch.copy()
    rows = []
    cols = []
    while len(member):
        keep = where[member] >= 0
        if keep.any():
            rows.extend(branch[keep])
            cols.extend(where[member[keep]])
        active = member > 0
        member = parent[member[active]]
        branch = branch[active]
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(parent), len(indices)))


class Reorient:
    def __init__(self, tree, avoid, z, *, light=1.0, flex=1.0, fixed=None):
        self.tree = tree
        self.contact, self.light = avoid
        self.tip = tree.tips
        self.r = tree.radius
        self.origin = tree.xyz
        parent = tree.parent
        # No deformation can move a marked load seat. In particular if a
        # branch dips down again, freeze its whole path to that point.
        if fixed is None:
            fixed = (tree.xyz[:, 2] <= z + 32) | (self.r > 28.0)
        else:
            fixed = np.asarray(fixed, bool).copy()
        fixed[0] = True
        for j in range(len(parent) - 1, 0, -1):
            if fixed[j]:
                fixed[parent[j]] = True
        self.free = i = np.flatnonzero(~fixed)
        self.A = ancestors(parent, i)
        self.B = self.A.T.tocsr()
        self.d = unit(tree.xyz[i] - tree.xyz[parent[i]])
        self.length = tree.lengths()[i, None]
        self.limit = 1.12  # tangent of 48.24 degrees
        self.prior = (1 + 0.012 * self.r[i] ** 2) / flex
        self.kin = parent[i]
        # Precondition by the number of downstream candidates each rotation
        # can displace. The variables stay in comparable units across depths.
        self.step = (1.0 / np.sqrt(np.asarray(self.A.sum(0)).ravel()))[:, None]
        self.buds = np.zeros_like(self.r)
        self.buds[self.tip] = 1.0
        self.clear = 3.4 + self.r[i] * 1.11 + self.buds[i] * 14.0
        self.weight = 0.65 + 0.15 * np.minimum(self.r[i], 8) + self.buds[i] * 0.67
        self.shade = (self.buds[i] * 0.41 + 0.016) * light
        self.sun = 2.3 + self.r[i] + self.buds[i] * 17.0
        self.edge = 6.0 + self.r[i] + self.buds[i] * 22.0

    def baseline(self):
        return np.zeros(3 * len(self.free), float)

    def transform(self, raw):
        initial = self.d
        magnitude = self.step * raw.reshape(-1, 3)
        tangent = magnitude - (initial * magnitude).sum(1, keepdims=True) * initial
        gain = (1 + np.sum(tangent**2, axis=1, keepdims=True) / self.limit**2) ** -0.5
        heading = initial + gain * tangent
        size = np.maximum(1e-8, norm(heading))[:, None]
        direction = heading / size
        delta = direction - initial
        return self.origin + self.A @ (delta * self.length), direction, delta, magnitude, size

    def energy(self, raw):
        x, d, change, v, den = self.transform(raw)
        idx = self.free
        q = x[idx]
        d0, g0 = self.contact.sample(q)
        d1, g1 = self.light.sample(q)
        overlap = np.maximum(0, self.clear - d0)
        shadow = np.maximum(0, self.sun - d1)
        energy = (self.weight @ (overlap * overlap)) + (self.shade @ (shadow * shadow))
        fx = -(self.weight * overlap)[:, None] * g0 - (self.shade * shadow)[:, None] * g1

        # A rigid translation can hide a design error. Charge for deviation,
        # keep tips within the shared workspace and discourage crown collapse.
        travel = q - self.origin[idx]
        beyond = np.maximum(0, q - (N - 1 - self.edge[:, None])) - np.maximum(0, self.edge[:, None] - q)
        energy += 0.023 * np.sum(travel**2) + 6.7 * np.sum(beyond**2)
        fx += 0.023 * travel + 6.7 * beyond

        forces = np.zeros_like(x)
        forces[idx] = fx
        near, far = cKDTree(x[self.tip]).query_pairs(17.0, output_type="ndarray").T
        if len(near):
            a, b = self.tip[near], self.tip[far]
            offset = x[a] - x[b]
            dist = norm(offset)
            reach = np.minimum(17.0, norm(self.origin[a] - self.origin[b]) * 0.98)
            crowded = np.minimum(0, dist - reach)
            energy += 0.37 * np.sum(crowded**2)
            f = (0.37 * crowded / np.maximum(1e-5, dist))[:, None] * offset
            np.add.at(forces, a, f)
            np.add.at(forces, b, -f)
        # Difference from the parent is a bending cost, absolute change a
        # preference for the old directions. All links retain their length.
        angle = np.zeros_like(x)
        angle[idx] = change
        turn = change - angle[self.kin]
        energy += np.sum(self.prior[:, None] * (20 * change**2 + 21 * turn**2))
        bend = np.zeros_like(x)
        bend[idx] = self.prior[:, None] * (20 * change + 21 * turn)
        np.add.at(bend, self.kin, -21 * self.prior[:, None] * turn)
        local = (self.B @ forces) * self.length + bend[idx]
        grad = (local - (local * d).sum(axis=1, keepdims=True) * d) / den
        # Pull the gradient back through the bounded tangent chart.
        tangent = v - (v * self.d).sum(1, keepdims=True) * self.d
        gain = (1 + np.sum(tangent**2, axis=1, keepdims=True) / self.limit**2) ** -0.5
        grad = gain * grad - tangent * (tangent * grad).sum(1, keepdims=True) * gain**3 / self.limit**2
        grad -= (grad * self.d).sum(1, keepdims=True) * self.d
        energy += np.sum(self.prior[:, None] * 3 * v * v)
        grad += 3 * self.prior[:, None] * v
        return float(energy * 0.5), (grad * self.step).ravel()

    def solve(self, steps=96):
        start = self.baseline()
        initial = self.energy(start)[0]
        fit = minimize(
            self.energy,
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": steps, "ftol": 1e-8, "maxcor": 8},
        )
        xyz, d, _, _, _ = self.transform(fit.x)
        new = replace(self.tree, xyz=xyz)
        moved = norm(xyz - self.origin)
        angle = np.arccos(np.clip((d * self.d).sum(1), -1.0, 1.0)) * 180 / np.pi
        metrics = dict(
            steps=int(fit.nit),
            calls=int(fit.nfev),
            start=round(initial, 3),
            final=round(float(fit.fun), 3),
            avg_move=round(float(moved[self.tip].mean()), 3),
            peak_move=round(float(moved.max()), 3),
            angle95=round(float(np.percentile(angle, 95)), 3),
            angle_max=round(float(angle.max()), 3),
            max_stretch=float(np.max(abs(new.lengths() - self.tree.lengths()))),
        )
        return new, metrics


def bend(b, tree, **kwargs):
    return Reorient(tree, fields(b), b.plan.z, **kwargs).solve()
