"""Find common roots for several streets using their measured weights and reach."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from ..crown.light import Sun
from ..crown.relief import occupied
from ..crown.scaffold import Scaffold, hanging
from ..crown.seasons import KINDS
from ..volume import norm, polar, unit


class Obstacles:
    """A sparse clearance query. Keep a full half-diagonal around obstacles."""

    def __init__(self, w, pitch=8, *, sweeps=()):
        self.pitch = pitch
        self.p = (occupied(w, pitch) + 0.5) * pitch
        if sweeps:
            self.p = np.vstack([self.p, *(s.reserve(pitch * 0.75) for s in sweeps)])
        self.index = cKDTree(self.p, leafsize=22)
        self.limit = w.size - 1.0
        self.sun = Sun(self.p, pitch=pitch)

    def sample(self, p):
        p = np.atleast_2d(p)
        d = self.index.query(p, distance_upper_bound=220.0)[0]
        obstacle = np.minimum(d, 260.0) - 0.5 * self.pitch * np.sqrt(3.0)
        rim = np.minimum(p, self.limit - p).min(axis=1)
        return np.minimum(obstacle, rim - 6.0)


@dataclass(frozen=True)
class Habit:
    ground: float = 84.0
    spread: float = 1.0
    tension: float = 0.76
    kind: str = "coast"
    leaves: str = "coast"
    scale: float = 1.57
    years: int = 10
    fine: int = 2
    flower: float = 0.047
    budget: int = 5300
    volume: float = 1.0
    pipes: bool = False
    relief: float = 0.0
    crown: float = 1.0


@dataclass
class Parcel:
    indices: tuple
    mass: float
    center: np.ndarray
    radius: float
    depth: float
    distance: float


def groves(m, loads, ground, spread):
    """Merge the most economical neighbours while they can share a crotch.

    A low landing permits less horizontal reach. A heavy workshop shifts the
    root so that it cannot be pulled into a group by many distant light huts.
    """
    mass = np.array([v.load.sum() for v in loads])
    centers = np.array([np.average(v.gravity, axis=0, weights=v.load) for v in loads])
    level = m.sites[:, 2] - ground - 94

    def parcel(which):
        k = list(which)
        w = mass[k]
        c = np.average(centers[k], axis=0, weights=w)
        d = norm(centers[k] - c)
        reach = np.maximum(95.0, level[k] * 0.79 + 34.0) * spread
        return Parcel(tuple(sorted(k)), float(w.sum()), c, d.max(), level[k].min(), float((d / reach).max()))

    groups = [parcel([i]) for i in range(len(level))]
    while True:
        candidates = []
        for i, left in enumerate(groups):
            for j, right in enumerate(groups[:i]):
                use = left.indices + right.indices
                if len(use) > 5:
                    continue
                trial = parcel(use)
                if trial.distance > 1.0 or trial.radius > 748.0 * spread:
                    continue
                cost = trial.distance + 0.00053 * norm(left.center - right.center) + 0.058 * len(use)
                if not any(m.graph.steps[u, v] == 1 for u in left.indices for v in right.indices):
                    cost += 0.3
                candidates.append((cost, i, j, trial))
        if not candidates:
            break
        _, i, j, trial = min(candidates, key=lambda c: c[:3])
        groups.pop(i)
        groups[j] = trial
    return groups


def palm(frame, limb, targets, sockets, rng, approach):
    """Hand over whole pairs of saddles to individual forks."""
    origin = frame.positions[limb.nodes[-1]]
    paired = len(sockets) > 2
    allpts = np.array([frame.positions[n] for n in sockets])
    angle = np.arctan2(allpts[:, 1] - origin[1], allpts[:, 0] - origin[0])
    order = np.argsort(angle)
    if paired:
        order = np.roll(order, -np.argmax(np.diff(np.r_[angle[order], angle[order[0]] + 2 * np.pi])) - 1)
    paths = []
    for subset in np.array_split(order, max(2, (len(order) + 1) // 2)):
        if len(subset) > 1:
            center = np.average(allpts[subset], axis=0, weights=targets.load[subset])
            pivot = origin * 0.45 + center * 0.55 - [0, 0, rng.uniform(6, 18)]
            q = frame.node(pivot)
            k = limb.joint(rng.uniform(0.78, 0.99))
            d = pivot - frame.positions[k]
            co = frame.join(
                k,
                q,
                up=approach + 0.49 * unit(d),
                arrive=unit(d) + [0, 0, 0.57],
                variance=0.076,
                role="knuckle",
                gap=32,
            )
            paths.append(co)
            start = q
        else:
            start = limb.joint(rng.uniform(0.68, 0.95)) if paths else limb.nodes[-1]
        for j in subset:
            dst = sockets[j]
            target = allpts[j]
            d = unit(target - frame.positions[start])
            along = unit(0.42 * approach + 0.83 * d + np.array([0, 0, rng.uniform(-0.24, 0.39)]))
            end = unit(0.27 * d + [0, 0, 0.90])
            branch = frame.join(
                start,
                dst,
                up=along,
                arrive=end,
                bend=[0, 0, -rng.uniform(2, 10)],
                variance=0.071,
                role="hand",
                gap=23,
            )
            paths.append(branch)
    return paths


def train(town, block, style, seed):
    rng = np.random.default_rng([seed, 7593])
    frame = Scaffold(seed, block=block, pitch=23.0)
    m = town.map
    weight = town.bearings()
    groups = groves(m, weight, style.ground + 0.52 * style.relief, style.spread)
    rock = np.random.default_rng([seed, 7594])
    pins = [np.array([frame.node(p - [0, 0, 43]) for p in b.xyz]) for b in weight]
    carriers = {}
    for group in groups:
        yaw = rng.uniform(-np.pi, np.pi)
        lateral = polar(yaw)
        xy = group.center + lateral * rng.uniform(28.0, 102.0)
        # Higher streets may share a tall outcrop. Keep ample trunk between
        # its crown and the lowest landing of the group.
        fraction = 0.61 * np.clip((xy[1] - 633.0) / 2530.0, 0.0, 1.0) + 0.39 * rock.random()
        rise = min(style.relief * fraction, 0.42 * (group.depth + 0.52 * style.relief))
        ground = style.ground + rise
        root = frame.node(np.r_[xy, ground], foot=True)
        depth = group.depth + 0.52 * style.relief - rise
        height = depth * max(0.29, min(0.59, 0.55 - group.radius / max(1000, depth) * 0.30))
        # Bend back into the shared moment before branching.
        arc = frame.node(np.r_[group.center - 0.61 * (xy - group.center), ground + height])
        trunk = frame.join(
            root,
            arc,
            up=np.r_[-0.23 * lateral, 1.0],
            arrive=np.r_[0.39 * lateral, 1.0],
            variance=0.112,
            role="bole",
            gap=109,
            trials=10,
        )
        rank = sorted(group.indices, key=lambda i: m.sites[i, 2], reverse=True)
        for j, i in enumerate(rank):
            b = weight[i]
            center = np.average(b.xyz, axis=0, weights=b.load)
            to = center[:2] - group.center
            d = unit(to + rng.normal(0, 16, 2))
            joint = trunk.joint(1.0 if not j else rng.uniform(0.53, 0.96))
            height = center[2] - frame.positions[joint][2]
            offset = min(height * 0.67, rng.uniform(171, 229))
            wrist = frame.node(center - np.r_[d * rng.uniform(26, 70), offset])
            delta = unit(frame.positions[wrist] - frame.positions[joint])
            up = unit(0.44 * delta + np.r_[0.26 * d, rng.uniform(0.36, 0.71)])
            end = unit(delta * 0.42 + np.r_[0.43 * d, 1.0])
            arm = frame.join(
                joint,
                wrist,
                up=up,
                arrive=end,
                bend=np.r_[polar(yaw + 1.57) * rng.uniform(-31.0, 31.0), -min(norm(to) * 0.12, 66.0)],
                variance=rng.uniform(0.063, 0.114),
                role="shoulder",
                gap=64,
                trials=12,
            )
            arms = palm(frame, arm, b, pins[i], rng, end)
            carriers[i] = (trunk, arm, arms)
    return frame, groups, weight, pins, carriers


def canopy_limits(frame, net, demand, low, initial, high):
    """Taper old wood into the young shoots it now supplies.

    Only the acyclic free canopy participates. Paths that carry a building
    or brace another tree keep their full structural range.
    """
    flow = demand.copy()
    reach = np.zeros(len(flow))
    for branch in reversed(frame.strands):
        if branch.role not in ("leader", "limb"):
            continue
        for i in branch.edges[::-1]:
            a, b = net.links[i]
            length = net.length[i]
            # Retain short dry spurs as fine wood, even in deep shadow.
            sap = flow[b]
            arm = reach[b] + 0.5 * length
            size = np.sqrt(1.36**2 + 1.62 * sap + (0.029 * min(605.0, arm)) ** 2)
            low[i] = min(low[i], size * 0.67 + 0.48)
            high[i] = min(high[i], size * 1.24 + 1.08)
            initial[i] = min(initial[i], size * 1.12)
            flow[a] += sap
            reach[a] = max(reach[a], reach[b] + length)


def limits(frame, net, style, demand=None):
    # Seed the first cross sections with a tapered form. The subsequent
    # elastic solve redistributes this same volume under the assembled loads.
    ends = net.xyz[net.links]
    p = np.vstack([ends[:, 0], ends[:, 1], ends.mean(axis=1)])
    free = frame.block.sample(p).reshape(3, len(ends)).min(axis=0)
    low = np.zeros(len(free))
    high = np.zeros_like(low)
    initial = np.zeros_like(low)
    sizes = {
        "bole": (108.0, 75.0, 55.0, 164.0),
        "shoulder": (63.0, 43.0, 29.0, 108.0),
        "knuckle": (34.0, 23.0, 16.0, 56.0),
        "hand": (27.0, 15.0, 12.0, 44.0),
        "leader": (47.0, 23.0, 17.0, 69.0),
        "limb": (25.0, 11.0, 8.0, 39.0),
        "web": (30.0, 25.0, 14.0, 51.0),
    }
    for strand in frame.strands:
        k = strand.edges
        a, b, c, d = sizes[strand.role]
        initial[k] = np.linspace(a, b, len(k)) * style.volume
        low[k] = c
        high[k] = d
        if strand.role == "hand":
            high[k[-1]] = 17.4
            low[k[-1]] = 14.0
    # The ground is a support. Do not turn the trunk into a needle there.
    if style.pipes and demand is not None:
        canopy_limits(frame, net, demand, low, initial, high)
    clear = np.maximum(5.0, free * 0.808)
    foot = ends[:, :, 2].min(axis=1) < style.ground + 85.0
    clear[foot] = np.maximum(clear[foot], 165.0)
    high = np.minimum(high, clear)
    low = np.minimum(low, high)
    return np.clip(initial, low, high), low, high


def wake(frame, style):
    form = replace(
        KINDS[style.kind],
        scale=style.scale,
        leader=1,
        ratio=0.060,
        wind=(-0.063, 0.022),
        side=0.64,
        cap=style.budget,
    )
    return frame.awaken(
        style.years, fine=style.fine, kind=style.kind, style=form, sun=frame.block.sun, ground=style.ground
    )


def forces(net, heads, bearers, shoots=None):
    if shoots is None:
        demand = np.zeros(len(net.xyz))
        external = np.zeros((len(net.xyz), 6))
    else:
        demand, external = shoots.transfer()
    for nodes, b in zip(heads, bearers):
        hanging(external, net.xyz, nodes, b.gravity, b.load)
    return demand, external
