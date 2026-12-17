"""Train two fused trunks towards load-bearing sockets before waking free buds."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import tau

import numpy as np

from ..crown.petiole import swatches
from ..crown.scaffold import Scaffold, hanging
from ..crown.seasons import KINDS
from ..ink import Pens
from ..palette import palette
from ..volume import norm
from ..world import World


@dataclass(frozen=True)
class Variety:
    kind: str = "coast"
    leaves: str = "coast"
    scale: float = 0.93
    spring: int = 11
    autumn: int = 3
    flowers: float = 0.14
    ground: int = 69
    spread: float = 1.0
    twist: float = 1.0


class Nursery:
    def __init__(self, terminal, *, moving=False):
        self.scene = terminal
        self.limit, self.sun = terminal.constraints(moving=moving)

    def awaken(self, frame, habit):
        style = replace(
            KINDS[habit.kind],
            scale=habit.scale,
            leader=1,
            ratio=0.061,
            wind=(-0.076, 0.023),
            control=1.14,
            side=0.61,
        )
        return frame.awaken(
            habit.spring, fine=habit.autumn, kind=habit.kind, style=style, sun=self.sun, ground=habit.ground
        )

    def train(self, seed, habit=Variety()):
        scene = self.scene
        frame, heads = limbs(scene, seed, self.limit, habit)
        fresh = self.awaken(frame, habit)
        demand, forces = fresh.transfer()
        net = frame.network()
        hanging(forces, net.xyz, heads, scene.centers, scene.weight)
        radius, minimum, maximum = bounds(frame, net, self.limit)
        start = forces + net.weight(radius)
        solved = net.thicken(radius, demand, start, share=0.71, low=minimum, high=maximum, iterations=28)
        true = net.evaluate(solved.radius, demand, forces + net.weight(solved.radius))
        return Host(self, habit, frame, heads, net, fresh, demand, forces, radius, solved, true)


def limbs(scene, seed, block, habit):
    """The procedural scaffold is an art direction choice. All four target
    locations and the two foundation offsets depend on the realised hall."""
    f = Scaffold(seed, block=block, pitch=16.0)
    rng = np.random.default_rng([seed, 3171])
    targets = scene.points.copy() - [0, 0, 27]
    heads = np.array([f.node(c) for c in targets])
    z = scene.pivot[2]
    h = habit.ground
    center = np.average(targets[:, :2], axis=0, weights=scene.weight)
    a = targets[-2].copy()
    b = targets[1].copy()
    # Let the older trunk pass behind the building. The other root lies
    # under the heavier half of the station and splits just before the eaves.
    center_x = min(targets[:, 0])
    trunk = round(center_x - habit.spread * rng.uniform(115.0, 150.0))
    front = targets[0, 0]
    y = round(0.4 * center[1] + 0.6 * a[1])

    def point(x, y, z, tol=(13.0, 13.0, 9.0), foot=False):
        p = np.array([x, y, z]) + rng.normal(size=3) * np.array(tol)
        return f.node(p, foot=foot)

    base = point(trunk + 47.0, y - 15.0, h, (8.0, 16.0, 0.0), True)
    other = point(front - 36.0, b[1] - 45.0, h - 5.0, (12.0, 10.0, 0.0), True)
    tip = point(trunk - 48.0 * habit.spread, y + 52.0, z + 92.0)
    low = point(trunk + 7.0, y + 19.0, z - 31.0)
    east = point(min(a[0] - 65.0, trunk + 42), b[1] - 53.0, z + 61.0)
    crotch = point(b[0] - 73.0, b[1] - 38.0, h + 0.46 * (z - h))
    outer = point(trunk - 124 * habit.spread, y - 96.0, z + 28.0)
    arc = f.join(
        base,
        low,
        up=[-0.19, 0.37, 1.0],
        arrive=[-0.61, 0.11, 1.0],
        variance=0.096 * habit.twist,
        role="bole",
        gap=44.0,
    )
    head = f.join(
        low, tip, up=[-0.48, 0.02, 1.0], arrive=[0.32, 0.13, 1.0], variance=0.093, role="twig", gap=37.0
    )
    fan = f.join(
        arc.joint(0.62),
        outer,
        up=[-0.82, -0.23, 0.81],
        arrive=[-0.84, -0.38, 0.36],
        bend=[-9.0, -15.0, 9.0],
        variance=0.089,
        role="spray",
        gap=30.0,
    )
    knee = f.join(
        other, crotch, up=[-0.63, 0.03, 1.0], arrive=[-0.03, 0.49, 1.0], variance=0.077, role="bole", gap=43.0
    )
    elbow = f.join(
        crotch,
        east,
        up=[-0.65, -0.12, 0.47],
        arrive=[-0.07, -0.45, 1.0],
        bend=[-43.0, -6.0, -19.0],
        role="twig",
        gap=36.0,
    )
    # A side leader returns to the older tree, sharing sap and lateral loads.
    cross = f.join(
        knee.joint(0.61),
        arc.joint(0.83),
        up=[-1.0, 0.16, 0.83],
        arrive=[-0.81, 0.47, 0.16],
        bend=[-9.0, 6.0, 24.0],
        role="join",
        gap=29.0,
    )
    branch = f.join(
        fan.joint(0.43),
        elbow.joint(0.65),
        up=[-0.12, -0.76, 0.84],
        arrive=[0.47, -0.23, 0.56],
        bend=[5.0, -22.0, 10.0],
        role="join",
        gap=21.0,
    )
    roots = [knee.joint(0.47), crotch]
    if len(heads) == 5:
        roots.append(cross.joint(0.48))
    roots.extend([arc.joint(0.64), arc.joint(0.39)])
    arms = []
    for j, (origin, dest) in enumerate(zip(roots, heads, strict=True)):
        delta = f.positions[dest] - f.positions[origin]
        direction = delta / (norm(delta) + 1.0e-10)
        up = direction + [0.0, 0.0, 0.33]
        skew = 1.0 if j == len(heads) - 1 else -0.13
        bend = np.array(
            [rng.uniform(-8.5, 16.5), rng.uniform(-13.0, 10.0) + skew * 14.0, -rng.uniform(4.0, 15.0)]
        )
        arm = f.join(
            origin,
            dest,
            up=up,
            arrive=[0.24, 0.19 * skew, 1.0],
            bend=bend,
            variance=0.063,
            role="arm",
            gap=22.0,
        )
        arms.append(arm)
    f.join(
        knee.joint(0.23),
        arms[1].joint(0.64),
        up=[0.31, 0.48, 0.92],
        arrive=[0.71, 0.5, 0.41],
        bend=[16.0, 4.0, -8.0],
        role="stay",
        gap=23.0,
    )
    f.join(
        arms[-2].joint(0.64),
        arms[-1].joint(0.74),
        up=[0.13, 1.0, -0.24],
        arrive=[0.31, 0.81, 0.46],
        variance=0.061,
        bend=[-4.0, 6.0, -8.0],
        role="stay",
        gap=21.0,
    )
    if rng.random() < 0.67:
        f.join(
            knee.joint(0.31),
            cross.joint(0.69),
            up=[-0.34, 0.81, 0.71],
            arrive=[-0.86, 0.32, 0.56],
            variance=0.064,
            role="stay",
            gap=23.0,
        )
    for root, d in [
        (tip, [0.06, 0.32, 1.0]),
        (head.joint(0.62), [-0.31, 0.59, 0.87]),
        (head.joint(0.16), [0.11, 0.97, 0.36]),
        (outer, [-1.0, -0.13, 0.49]),
        (fan.joint(0.74), [-0.27, -0.64, 0.83]),
        (fan.joint(0.46), [-1.0, 0.135, 0.48]),
        (east, [-0.31, -0.13, 1.0]),
        (elbow.joint(0.76), [-0.19, -0.83, 0.58]),
        (branch.joint(0.61), [-0.13, -0.57, 0.94]),
        (arc.joint(0.38), [-0.85, 0.59, 0.23]),
        (arms[-1].joint(0.52), [-0.47, 0.78, 0.52]),
    ]:
        f.bud(root, d)
    return f, heads


def bounds(frame, net, block):
    # Keep the coarse guard off the bark. The true voxel intersections are
    # measured after rendering, including the thicker grain at a crotch.
    endpoints = net.xyz[net.links]
    p = np.concatenate([endpoints[:, 0, :], endpoints[:, 1, :], endpoints.mean(1)])
    free = block.sample(p).reshape(3, len(net.links)).min(0)
    base = np.zeros(len(free))
    lo = np.zeros(len(free))
    hi = np.zeros(len(free))
    sizes = {
        "bole": (38.0, 25.0, 72.0),
        "twig": (26.0, 12.0, 54.0),
        "arm": (24.0, 13.0, 44.0),
        "join": (19.0, 8.0, 37.0),
        "stay": (17.0, 9.0, 31.0),
        "spray": (24.0, 14.0, 49.0),
    }
    for s in frame.strands:
        k = s.edges
        base[k], lo[k], hi[k] = sizes[s.role]
        if s.role == "arm":
            hi[k[-1]] = 17.0
        if s.role == "twig" or s.role == "spray":
            lo[k[-1]] = 19.0
    hi = np.minimum(hi, np.maximum(4.6, free * 0.78))
    lo = np.minimum(lo, hi)
    return np.clip(base, lo, hi), lo, hi


def couplers(scene, axles):
    """Tapered sleeves between the green wood and each measured bearing."""
    w = Pens()
    for a, b in zip(axles, scene.points):
        for u, size, ink in [
            (0.02, 16.0, 43),
            (0.12, 17.0, 103),
            (0.21, 16.0, 45),
            (0.35, 14.0, 46),
            (0.52, 12.0, 44),
            (0.69, 13.0, 43),
            (0.83, 15.0, 45),
            (0.91, 15.75, 105),
            (0.97, 14.0, 43),
        ]:
            w.oval(a * (1 - u) + u * b, (size, size, 4.3), ink)
        for phase in np.linspace(0.0, tau, 9, endpoint=False):
            d = np.array([np.cos(phase), np.sin(phase), 0.0])
            w.tube([a + d * 16.0, a * 0.5 + b * 0.5 + d * 12.0, b + d * 15.0], [2.0, 1.62, 2.0], 105)
    return w


def overlap(a, b):
    return sum(np.count_nonzero((t != 0) & (b.tiles[k] != 0)) for k, t in a.tiles.items() if k in b.tiles)


@dataclass
class Host:
    garden: Nursery
    habit: Variety
    frame: object
    heads: np.ndarray
    net: object
    fresh: object
    demand: np.ndarray
    external: np.ndarray
    initial: np.ndarray
    design: object
    response: object

    def art(self, *, bed=None):
        scene = self.garden.scene
        w = World(scene.route.space)
        bank = w.add(swatches(self.habit.leaves))
        leaves, wood = self.fresh.draw(scale=self.habit.scale * 1.11, tassels=self.habit.flowers)
        leaves.draw(w, bank)
        wood.draw(w, bank)
        self.frame.ink(self.design.radius, bed=bed).draw(w, bank)
        return w

    def attach(self, w):
        scene = self.garden.scene
        # Withhold precisely the common part of each cuff from the rigid
        # bearing. Installation can then use the same strict, overlap-free
        # test for the dock as for a free-standing harbour.
        metal = couplers(scene, self.net.xyz[self.heads]).finish()
        occupied = metal.read(scene.static(pier=True))
        metal.a[occupied != 0] = 0
        metal.place(w, w.add(palette(scene.route.theme)))

    def report(self):
        state = self.response
        r = self.design.radius
        s = self.net.stress(r, state)
        seed = self.frame.seed
        return dict(
            seed=seed,
            **self.fresh.report.brief(),
            roots=np.rint(self.net.xyz[self.net.roots]).astype(int).tolist(),
            scaffold=len(r),
            volume=self.net.wood(r),
            roots_load=state.reaction[self.net.roots, 2].round(2).tolist(),
            before=(-self.design.baseline.u[self.heads, 2]).round(4).tolist(),
            sag=(-state.u[self.heads, 2]).round(4).tolist(),
            peak=float(s.max()),
            water=state.hydro / self.design.baseline.hydro,
            beam=state.strain / self.design.baseline.strain,
            min_section=float(r.min()),
        )
