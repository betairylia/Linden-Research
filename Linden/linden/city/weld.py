"""Compare independent boles and living braces at an equal wood allowance."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np

from ..crown.flow import allocate
from ..volume import norm, unit
from .copse import limits
from .diaphragm import Diaphragm


@dataclass
class Design:
    frame: object
    network: object
    growth: object
    actual: object
    force: np.ndarray
    water: np.ndarray
    initial: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray

    def measure(self, heads):
        net = self.network
        r = self.growth.radius
        s = self.actual
        base = net.evaluate(self.initial, self.water, self.force + net.weight(self.initial))
        head = np.concatenate(heads)
        res = net.stress(r, s)
        sink = -s.u[head, 2]
        load = s.reaction[net.roots, 2]
        return dict(
            wood=float(net.wood(r)),
            initial=float(net.wood(self.initial)),
            water=float(s.hydro),
            energy=float(s.strain),
            start_energy=float(base.strain),
            start_water=float(base.hydro),
            roots=load.round(5).tolist(),
            vertical_error=float(abs(load.sum() + (self.force + net.weight(r))[:, 2].sum())),
            minimum=float(r.min()),
            maximum=float(r.max()),
            peak=float(res.max()),
            stress95=float(np.percentile(res, 95)),
            worst=float(sink.max()),
            down=float(sink.mean()),
            nonvertical=float(norm(s.u[head, :2]).max()),
            joints=len(head),
            ties=sum(s.role == "web" for s in self.frame.strands),
        )


def solve(frame, water, force, style, *, wood=None, ref=None, iterations=22, platforms=None):
    net = frame.network() if platforms is None else Diaphragm(frame.xyz, frame.links, frame.roots, platforms)
    n = net.n - len(water)
    water = np.pad(water, [0, n])
    force = np.pad(force, [(0, n), (0, 0)])
    r, lo, hi = limits(frame, net, style, water)
    if wood is not None:
        if wood < net.wood(lo) or wood > net.wood(hi):
            raise ValueError("Cannot build this topology with the same volume")
        r = np.sqrt(allocate(r * r, net.length, wood / np.pi, lo * lo, hi * hi))
    tension = style.tension if water.any() else 1.0
    sol = net.thicken(
        r, water, force + net.weight(r), share=tension, low=lo, high=hi, iterations=iterations, reference=ref
    )
    true = net.evaluate(sol.radius, water, force + net.weight(sol.radius))
    return Design(frame, net, sol, true, force, water, r, lo, hi)


def suggestions(design, groups, arms, method):
    """Return at most one join per pair of trunks, outside the trading floors."""
    p = design.network.xyz
    motion = design.actual.u[:, :3]
    parts = []
    for group in groups:
        choices = []
        for i in group.indices:
            root, arm, _ = arms[i]
            choices.extend([arm.joint(f) for f in (0.27, 0.53, 0.76, 0.93)])
        choices.extend(root.joint(f) for f in (0.44, 0.76, 0.95))
        parts.append(np.unique(choices))
    pairs = []
    for i, u in enumerate(parts):
        for j, v in enumerate(parts[:i]):
            a, b = np.meshgrid(u, v)
            a, b = a.ravel(), b.ravel()
            direction = p[b] - p[a]
            distance = norm(direction)
            possible = (distance < 869.0) & (distance > 96.0)
            if not np.any(possible):
                continue
            pa, pb, direction, d = [x[possible] for x in (a, b, direction, distance)]
            t = np.linspace(0.0, 1.0, 22)[None, :, None]
            pos = p[pa, None] + t * direction[:, None]
            free = design.frame.block.sample(pos.reshape(-1, 3)).reshape(len(pa), -1)
            clear = free.min(1) > 43.0
            if not clear.any():
                continue
            if method == "distance":
                cost = d
            elif method == "bend":
                # A straight stay gains little if its endpoints bend together.
                relative = motion[pb] - motion[pa]
                axial = abs(np.sum(relative * unit(direction), axis=1))
                benefit = (axial + 0.135 * norm(relative)) / d
                cost = -benefit * (0.5 + 0.5 * np.clip(abs(direction[:, 2]) / d * 2, 0, 1))
            else:
                raise ValueError(method)
            k = np.argmin(np.where(clear, cost, np.inf))
            pairs.append((float(cost[k]), i, j, int(pa[k]), int(pb[k])))
    return sorted(pairs)


def close(design, groups, arms, style, method="bend", count=3, *, iterations=22):
    """Test a second topology, keeping the same plants and freight in place."""
    frame = copy(design.frame)
    frame.positions = frame.positions.copy()
    frame.links = frame.links.copy()
    frame.strands = frame.strands.copy()
    attached = set()
    for _, i, j, a, b in suggestions(design, groups, arms, method):
        if a in attached or b in attached:
            continue
        if len(attached) >= count * 2:
            break
        p, q = frame.positions[a], frame.positions[b]
        if q[2] < p[2]:
            a, b, p, q = b, a, q, p
        d = unit(q - p)
        frame.join(
            a,
            b,
            up=d + [0, 0, -0.36],
            arrive=d + [0, 0, 0.51],
            bend=[0, 0, -min(46.0, norm(q - p) * 0.09)],
            variance=0.061,
            gap=42.0,
            role="web",
            trials=7,
        )
        attached.update((a, b))
    return solve(
        frame,
        design.water,
        design.force,
        style,
        wood=design.network.wood(design.initial),
        ref=design.growth.baseline,
        iterations=iterations,
        platforms=getattr(design.network, "platforms", None),
    )
