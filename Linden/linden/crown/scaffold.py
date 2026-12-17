"""Curved leaders trained at a few fittings, with free branching between them."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..arbor import Arbor
from ..ink import Pens
from ..volume import norm, spline, unit
from .flow import Network
from .grain import bark, ridges, toes
from .light import Gaps
from .petiole import foliage
from .seasons import KINDS, Season


@dataclass
class Strand:
    nodes: np.ndarray
    edges: np.ndarray
    role: str

    def joint(self, fraction):
        return self.nodes[round((len(self.nodes) - 1) * fraction)]


def curve(rng, start, stop, up, arrive, variance, *, bend=None):
    """A cubic growth direction with roughness decreasing at shorter scales."""
    span = stop - start
    length = norm(span)
    t = np.linspace(0.0, 1.0, max(10, int(length / 8) + 1))[:, None]
    a = start + unit(up) * length * rng.uniform(0.266, 0.526)
    b = stop - unit(arrive) * length * rng.uniform(0.192, 0.414)
    y = 1.0 - t
    p = start * y**3 + 3 * a * t * y**2 + 3 * b * t**2 * y + stop * t**3
    v = unit(span)
    for f in (1.0, 2.0, 4.0, 8.0):
        d = unit(np.cross(v, rng.normal(size=3)))
        phase = tau * rng.random()
        wave = np.sin(phase + tau * t * f * 0.73) * np.sin(t * np.pi)
        p += d * wave * length * variance * rng.uniform(0.416, 1.237) / f**1.49
    if bend is not None:
        p += np.asarray(bend) * np.sin(t * np.pi) ** 1.6
    return p


class Scaffold:
    """A network of paths. Only endpoints at physical joints exchange force."""

    def __init__(self, seed, *, block=None, pitch=15.0):
        self.seed = seed
        self.pitch = pitch
        self.block = block
        self.positions = []
        self.links = []
        self.roots = []
        self.strands = []
        self.germs = []
        self.headings = []

    def node(self, p, *, foot=False):
        j = len(self.positions)
        self.positions.append(np.asarray(p, float))
        if foot:
            self.roots.append(j)
        return j

    @property
    def xyz(self):
        return np.array(self.positions, float)

    def bud(self, node, axis):
        self.germs.append(node)
        self.headings.append(unit(np.asarray(axis, float)))

    def join(
        self,
        src,
        dst,
        up=(0.0, 0.0, 1.0),
        arrive=(0.0, 0.0, 1.0),
        *,
        bend=None,
        variance=0.075,
        trials=8,
        gap=14.0,
        role="limb",
    ):
        a = self.positions[src]
        b = self.positions[dst]
        rng = np.random.default_rng([self.seed, 3076, len(self.strands)])
        best = None
        length = norm(b - a)
        if length < 2.0:
            raise ValueError("A trained leader needs distinct endpoints")
        for j in range(trials):
            p = curve(rng, a, b, up, arrive, variance, bend=bend)
            u = np.sin(np.linspace(0, np.pi, len(p)))
            d = unit(np.diff(p, axis=0))
            kink = norm(np.diff(d, axis=0))
            cost = 0.43 * np.sqrt(np.mean(kink**2)) + 0.51 * np.max(kink)
            # Favor curved paths within the envelope. Never assume the
            # result fits until the assembled voxel contacts have been tested.
            bow = norm(np.cross(p - a, unit(b - a))).max() / length
            cost += 2.4 * max(0.0, 0.123 - bow) + rng.random() * 0.13
            if self.block is not None:
                free = self.block.sample(p)
                short = np.maximum(gap * np.minimum(1.0, u * 2.65) - free, 0.0)
                cost += 0.7 * short.max() + 0.65 * short.mean()
            if best is None or cost < best[0]:
                best = cost, p
        path = spline(best[1], self.pitch)
        idx = np.array([src, *[self.node(q) for q in path[1:-1]], dst])
        first = len(self.links)
        self.links.extend(zip(idx[:-1], idx[1:]))
        bundle = Strand(idx, np.arange(first, len(self.links)), role)
        self.strands.append(bundle)
        return bundle

    def network(self):
        return Network(self.xyz, self.links, self.roots)

    def awaken(self, years=9, *, fine=3, kind="linden", style=None, sun=None, ground=None):
        """Grow all crowns at once, on the same light field and growth clock."""
        p = self.xyz
        base = p[self.roots].mean(0)
        z = float(p[self.roots, 2].min()) if ground is None else ground
        style = style or replace(KINDS[kind], leader=0, ratio=0.06)
        s = Season(self.seed, style, kind=kind, ground=z, sun=sun, gaps=Neighbourhood(p, self.block))
        n = len(self.germs)
        if not n:
            raise ValueError("Specify shoots on the scaffold")
        init = np.vstack([base, p[self.germs]])
        buds = np.arange(1, n + 1)
        s.initialize(
            init,
            np.zeros(n + 1, int),
            np.ones(n + 1, bool),
            np.zeros(n + 1, int),
            buds,
            self.headings,
            np.ones(n, bool),
        )
        s.run(years)
        return Shoots(self, s.ramify(fine), z)

    def ink(self, radius, *, roots=True, tint=None, bed=None,continuous=False):
        """Sample the solved sections along each path, then draw the bark grain."""
        points = self.xyz
        radius = np.broadcast_to(radius, len(self.links))
        rng = np.random.default_rng([self.seed, 3078])
        pen = Pens()
        anchors = {}
        for i, path in enumerate(self.strands):
            r = radius[path.edges]
            p = points[path.nodes]
            # Interpolate edge-centered sections without propagating a thick
            # neighbouring limb's radius into the small branch at a fork.
            core = np.r_[r[0], np.sqrt((r[1:] ** 2 + r[:-1] ** 2) * 0.5), r[-1]]
            core = 0.62 * core + 0.38 * gaussian_filter1d(core, 0.77, mode="nearest")
            base = None
            first = path.nodes[0]
            if first in self.roots:
                base = p[0, 2]
                core *= 1.0 + 0.26 * np.exp(-np.maximum(0.0, p[:, 2] - base) / 31)
                if first not in anchors or anchors[first][0] < core[0]:
                    anchors[first] = (core[0], unit(p[min(3, len(p) - 1)] - p[0]))
            # A thinning leader can end below the old two-voxel sampling
            # interval. Keep a continuous heart when it crosses a cell corner.
            step = .54 if continuous and core.min()<3.6 else 2.
            q = spline(np.c_[p, core], step)
            g = np.maximum(1.23 if continuous else .91, 0.911 * q[:, 3])
            depth = g if base is None else np.minimum(g, np.maximum(1.5, q[:, 2] - base + 1.8))
            if tint is None:
                pen.scatter(q[:, :3], np.c_[g, g, depth], 162)
                ridges(pen, p, core, tau * rng.random(), rng, base)
            else:
                pos = np.interp(
                    np.linspace(0, 1, len(g)), np.linspace(0, 1, len(r)), np.asarray(tint)[path.edges]
                )
                pen.scatter(q[:, :3], np.c_[g, g, depth] * 1.08, np.rint(pos))
        if roots:
            for k, (r, d) in anchors.items():
                toes(pen, points[k], d, r, self.seed + 71 * int(k), self.block, bed=bed)
        return pen


class Neighbourhood(Gaps):
    """Young shoots compete with old trained wood as well as one another."""

    def __init__(self, wood, block):
        super().__init__(block)
        self.wood = wood

    def season(self, wood):
        # Omit the virtual common root used to allocate vigour.
        self.index = cKDTree(np.vstack([self.wood, wood[1:]]))


class Shoots:
    def __init__(self, frame, report, ground):
        self.frame = frame
        self.report = report
        self.ground = ground
        n = len(frame.germs)
        t = report.tree
        self.axis = np.zeros(len(t.xyz), int)
        self.axis[1 : n + 1] = np.arange(1, n + 1)
        for i in range(n + 1, len(t.xyz)):
            self.axis[i] = self.axis[t.parent[i]]
        self.anchor = np.array([0, *frame.germs])[self.axis]

    def draw(self, scale=1.0, tassels=0.0):
        """Separate each axis at the virtual root before drawing any wood."""
        f = self.frame
        t = self.report.tree
        leaves = foliage(self.report, scale=scale, tassels=tassels, ground=self.ground, block=f.block)
        pen = Pens()
        remap = np.zeros(len(t.xyz), int)
        for k in range(1, len(f.germs) + 1):
            keep = np.flatnonzero(self.axis == k)
            if len(keep) < 2:
                continue
            remap[keep] = np.arange(len(keep))
            tr = Arbor(t.xyz[keep], remap[t.parent[keep]], t.radius[keep], None, t.seed + 29 * k, t.habit)
            pen.paths.extend(bark(tr, root=False, block=f.block).paths)
        return leaves, pen

    def transfer(self):
        """Accumulate leaf demand and the free crown's eccentric weight at each graft."""
        t = self.report.tree
        n = len(self.frame.positions)
        demand = np.bincount(self.anchor[t.tips], weights=self.report.signal, minlength=n)
        loads = np.zeros((n, 6))
        true = t.parent > 0
        p = t.parent
        r = t.radius
        length = t.lengths()
        weight = np.pi * (r * r + r * r[p] + r[p] ** 2) * length * 1.0e-5
        weight[~true] = 0.0
        weight[t.tips] += self.report.signal * 0.012
        center = (t.xyz + t.xyz[p]) * 0.5
        hanging(loads, self.frame.xyz, self.anchor, center, weight)
        return demand, loads


def hanging(f, xyz, nodes, centers, weight):
    """Gravity at the specified centers, preserving the moment at every socket."""
    at = np.asarray(nodes, int).ravel()
    w = np.asarray(weight, float).ravel()
    delta = np.atleast_2d(centers)[:, :2] - xyz[at, :2]
    np.add.at(f[:, 2], at, -w)
    np.add.at(f[:, 3], at, -delta[:, 1] * w)
    np.add.at(f[:, 4], at, delta[:, 0] * w)
    return f
