"""Share a fixed amount of wood between sap flow and mechanical stiffness.

The unknown is the cross section of each internode. Nodes can fuse,
branches can form closed loops, and roots can take unequal loads. All
units and weights are for comparing generated shapes, not engineering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..elastic import indices, member
from ..volume import norm


@dataclass
class Response:
    potential: np.ndarray
    flux: np.ndarray
    supply: np.ndarray
    u: np.ndarray
    reaction: np.ndarray
    hydro: float
    strain: float
    # Positive improvement per additional unit of wood at each edge.
    water_gain: np.ndarray
    brace_gain: np.ndarray


@dataclass
class Growth:
    radius: np.ndarray
    state: Response
    baseline: Response
    log: list


class Network:
    """A grounded transport graph and a frame with the same edges."""

    def __init__(self, xyz, links, roots):
        self.xyz = np.asarray(xyz, float)
        self.links = np.asarray(links, int).reshape(-1, 2)
        n = len(self.xyz)
        self.roots = np.unique(np.asarray(roots, int))
        self.free = np.setdiff1d(np.arange(n), self.roots)
        if self.xyz.shape != (n, 3) or not len(self.free) or not len(self.roots):
            raise ValueError("Need free and anchored points in 3D")
        if self.links.min() < 0 or self.links.max() >= n or self.roots.min() < 0 or self.roots.max() >= n:
            raise ValueError("Invalid node number")
        src, dst = self.links.T
        spans = self.xyz[dst] - self.xyz[src]
        self.length = norm(spans)
        self.dofs = indices(self.free).ravel()
        self.ends = indices(self.links).reshape(-1, 12)
        self.edges = np.arange(len(src))
        self.b = coo_matrix(
            (np.tile([-1.0, 1.0], len(src)), (np.repeat(self.edges, 2), self.links.ravel())),
            shape=(len(src), n),
        ).tocsr()
        self.interior = self.b[:, self.free]
        # The axial mode is proportional to area, all others to area².
        # Factor the two powers once, so iterations only rescale matrices.
        a = member(spans, 10.0)
        double = member(spans, 10.0 * np.sqrt(2.0))
        self.rotary = 0.5 * double - a
        self.axial = a - self.rotary
        self.i, self.j = (
            u.ravel() for u in np.broadcast_arrays(self.ends[:, :, None], self.ends[:, None, :])
        )
        self.n = n

    def wood(self, radius):
        return float(self.length @ (np.pi * np.asarray(radius) ** 2))

    def weight(self, radius, density=3.0e-5):
        """Gravity at the midpoint of each edge, divided equally between ends."""
        w = np.pi * radius**2 * self.length * density
        forces = np.zeros((self.n, 6))
        np.add.at(forces[:, 2], self.links.ravel(), -0.5 * np.repeat(w, 2))
        return forces

    def stress(self, radius, state):
        """Relative peak axial plus bending stress. Torsion is outside this metric."""
        a = (radius / 10.0) ** 2
        matrix = self.axial * a[:, None, None] + self.rotary * (a * a)[:, None, None]
        loads = np.einsum("ijk,ik->ij", matrix, state.u.ravel()[self.ends]).reshape(-1, 2, 6)
        axis = (self.xyz[self.links[:, 1]] - self.xyz[self.links[:, 0]]) / self.length[:, None]
        axial = abs(np.einsum("ijk,ik->ij", loads[:, :, :3], axis))
        moment = norm(np.cross(loads[:, :, 3:], axis[:, None, :]))
        r = radius[:, None]
        return ((axial + 4.0 * moment / r) / (np.pi * r**2)).max(axis=1)

    def flow(self, area, demand):
        c = area / self.length
        d = self.interior
        system = d.T @ d.multiply(c[:, None])
        h = np.zeros(self.n)
        h[self.free] = splu(system.tocsc()).solve(demand[self.free])
        flux = c * (self.b @ h)
        # Positive supply feeds the leaves. The sign of a flux depends on
        # the arbitrary direction in which the edge was added.
        supply = demand - self.b.T @ flux
        return h, flux, supply

    def relieve(self, radius, demand, external, limit, *, low, high, tries=8, slack=0.02):
        """Shift wood towards stress peaks. Check both original goals at each step.

        external excludes the scaffold's own weight, updated on every iteration.
        Return the last accepted distribution. A fitting with a fixed diameter
        may preclude reaching the requested target stress.
        """
        r = np.asarray(radius, float)

        def value(s):
            return self.evaluate(s, demand, external + self.weight(s))

        initial = state = value(r)
        stress = self.stress(r, state)
        budget = self.length @ (r * r)
        log = [float(stress.max())]
        for _ in range(tries):
            if stress.max() <= limit:
                break
            high_load = stress >= 0.956 * stress.max()
            area = r * r
            more = np.where(high_load, np.maximum(1.035, (stress / limit) ** (0.67)), 1.0)
            more = np.minimum(1.51, more)
            for step in (1.0, 0.56, 0.24, 0.125, 0.05):
                target = area * (1.0 + step * (more - 1.0))
                trial = np.sqrt(allocate(target, self.length, budget, low**2, high**2))
                alt = value(trial)
                if alt.hydro > (1.0 + slack) * initial.hydro or alt.strain > (1.0 + slack) * initial.strain:
                    continue
                peak = self.stress(trial, alt)
                if peak.max() < stress.max() - 1.0e-8:
                    r, state, stress = trial, alt, peak
                    log.append(float(peak.max()))
                    break
            else:
                break
        return Growth(r, state, initial, log)

    def displacement(self, k, f):
        """Fixed roots; subclasses may tie other displacements together."""
        free = self.dofs
        u = np.zeros(self.n * 6)
        u[free] = splu(k[free][:, free]).solve(f.ravel()[free])
        return u

    def evaluate(self, radius, demand, load):
        r = np.asarray(radius, float)
        req = np.asarray(demand, float)
        f = np.asarray(load, float)
        if req.shape != (self.n,) or f.shape != (self.n, 6) or r.shape != self.length.shape:
            raise ValueError("Expected one supply request and wrench per node, one radius per edge")
        if np.any(r <= 0) or np.any(req < 0):
            raise ValueError("Radius must be positive and leaf demand nonnegative")
        area = np.pi * r * r
        h, flux, supply = self.flow(area, req)
        gain = (flux / area) ** 2
        a = (r / 10.0) ** 2
        matrix = self.axial * a[:, None, None] + self.rotary * (a * a)[:, None, None]
        k = coo_matrix((matrix.ravel(), (self.i, self.j)), shape=(self.n * 6, self.n * 6)).tocsc()
        u = self.displacement(k, f)
        residual = (k @ u).reshape(-1, 6) - f
        # Differentiate compliance under the fixed external forces. A
        # larger cross section pays twice in bending and torsion.
        v = u[self.ends]
        axial = np.einsum("ij,ijk,ik->i", v, self.axial, v) * a
        energy = np.einsum("ij,ijk,ik->i", v, matrix, v)
        benefit = np.maximum(0.0, 2 * energy - axial) / (area * self.length)
        return Response(
            h, flux, supply, u.reshape(-1, 6), residual, float(req @ h), float(f.ravel() @ u), gain, benefit
        )

    def thicken(
        self,
        start,
        demand,
        load,
        *,
        share=0.58,
        low=2.0,
        high=120.0,
        iterations=28,
        tol=2.0e-6,
        reference=None,
    ):
        """Iterate the equal-marginal-gain condition with a volume projection.

        share=0 optimizes the hydraulic circuit, share=1 the elastic frame.
        All comparisons hold nodal forces, leaf demand and wood volume fixed.
        """
        initial = np.broadcast_to(np.asarray(start, float), self.length.shape)
        floor = np.broadcast_to(np.asarray(low, float), initial.shape)
        ceiling = np.broadcast_to(np.asarray(high, float), initial.shape)
        if not 0.0 <= share <= 1.0 or (floor <= 0).any() or (floor > ceiling).any():
            raise ValueError("Invalid objective or section bounds")
        if (initial < floor).any() or (initial > ceiling).any():
            raise ValueError("Starting design must respect the same bounds")
        area = initial**2
        lo = floor**2
        hi = ceiling**2
        budget = float(area @ self.length)
        base = self.evaluate(initial, demand, load)
        # Keep one scale when comparing alternative growth histories.
        ref = base if reference is None else reference
        hw = (1.0 - share) / max(ref.hydro, 1e-30)
        sw = share / max(ref.strain, 1e-30)

        def objective(s):
            return s.hydro * hw + s.strain * sw

        state = base
        value = objective(state)
        log = [value]
        for _ in range(iterations):
            gain = state.water_gain * hw + state.brace_gain * sw
            if gain.max() == 0.0:
                break
            # With a fixed family of paths the hydraulic objective has a
            # reciprocal area dependence. Damping also covers the elastic part.
            direction = area * np.maximum(1.0e-10, gain / gain.max()) ** 0.414
            target = allocate(direction, self.length, budget, lo, hi)
            for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
                trial = area + damping * (target - area)
                test = self.evaluate(np.sqrt(trial), demand, load)
                if objective(test) <= value:
                    break
            else:
                break
            improvement = value - objective(test)
            area = trial
            state = test
            value = objective(test)
            log.append(value)
            if improvement < tol:
                break
        return Growth(np.sqrt(area), state, base, log)


def allocate(shape, length, volume, lo, hi):
    """Find a common scale under individual bounds, preserving the volume."""
    a = 0.0
    b = volume / (length @ shape)
    while np.clip(b * shape, lo, hi) @ length < volume - 1.0e-11 * volume:
        b *= 2
        if not np.isfinite(b):
            raise ArithmeticError("Unreachable wood budget")
    for _ in range(52):
        mid = (a + b) * 0.5
        if np.clip(mid * shape, lo, hi) @ length < volume:
            a = mid
        else:
            b = mid
    return np.clip(0.5 * (a + b) * shape, lo, hi)
