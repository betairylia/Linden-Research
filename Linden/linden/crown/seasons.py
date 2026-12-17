"""Grow complete branching histories from a seedling or an older scaffold."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import tau

import numpy as np
from scipy.spatial import cKDTree

from ..arbor import Arbor
from ..volume import norm, unit
from .light import Gaps, Sun, resources


def mix(x):
    """SplitMix64, used here as a counter hash for a permanent bud address."""
    x = np.asarray(x, np.uint64)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def draw(keys, column):
    # Losing a bud must not shuffle every other branch's random stream.
    other = np.uint64((int(column) * 0x9E3779B97F4A7C15) % (1 << 64))
    return (mix(keys ^ other) >> 11).astype(float) * (1.0 / (1 << 53))


@dataclass(frozen=True)
class Style:
    control: float = 1.18
    budget: float = 2.35
    angle: float = 0.93
    side: float = 0.54
    lift: float = 0.068
    droop: float = 0.065
    spread: float = 0.195
    twist: float = 2.39996
    leader: int = 3
    step: float = 9.5
    ratio: float = 0.068
    scale: float = 1.0
    wind: tuple = (0.0, 0.0)
    cap: int = 3500


KINDS = {
    "linden": Style(),
    "cypress": Style(
        control=1.48, angle=0.83, lift=0.22, spread=0.147, leader=2, side=0.85, budget=2.12, ratio=0.047
    ),
    "acacia": Style(
        control=1.08, angle=1.14, lift=0.011, droop=0.16, spread=0.244, leader=4, side=0.62, ratio=0.071
    ),
    "coast": Style(
        control=1.12,
        angle=1.03,
        lift=0.031,
        droop=0.139,
        spread=0.22,
        wind=(0.105, -0.061),
        leader=2,
        ratio=0.078,
    ),
    "cherry": Style(
        control=1.13, angle=1.185, lift=0.18, droop=0.106, side=0.46, spread=0.29, leader=2, step=9.22
    ),
}


@dataclass
class Buds:
    node: np.ndarray
    axis: np.ndarray
    main: np.ndarray
    key: np.ndarray
    spin: np.ndarray
    age: np.ndarray

    def select(self, idx):
        return Buds(*(q[idx] for q in vars(self).values()))

    @classmethod
    def join(cls, groups):
        return cls(*(np.concatenate(v) for v in zip(*(vars(s).values() for s in groups))))

    def __len__(self):
        return len(self.node)


@dataclass
class Report:
    tree: Arbor
    born: np.ndarray
    order: np.ndarray
    main: np.ndarray
    light: np.ndarray
    fresh: np.ndarray
    signal: np.ndarray
    log: list

    def brief(self):
        t = self.tree
        x = t.xyz[t.tips]
        return dict(
            shoots=len(t.tips),
            joints=len(t.xyz),
            radius=round(float(t.radius[0]), 2),
            spread=np.ptp(x[:, :2], axis=0).round(2).tolist(),
            height=round(float(x[:, 2].max() - t.xyz[0, 2]), 2),
            axis=int(self.order.max()),
            exposure=round(float(self.light.mean()), 4),
        )


def local_axes(d):
    # A nearly upright bud keeps a consistent reference for its helical laterals.
    x = np.zeros_like(d)
    x[:, 0] = 1.0
    x[abs(d[:, 0]) > 0.925] = [0.0, 1.0, 0.0]
    side = unit(np.cross(d, x))
    return side, np.cross(d, side)


def lean(d, phi, theta):
    a, b = local_axes(d)
    lateral = a * np.cos(phi)[:, None] + b * np.sin(phi)[:, None]
    return unit(d * np.cos(theta)[:, None] + lateral * np.sin(theta)[:, None])


class Season:
    def __init__(self, seed, style=None, *, kind="linden", ground=0.0, sun=None, gaps=None, compete=True):
        self.seed = seed
        self.kind = kind
        self.style = style or KINDS[kind]
        self.ground = ground
        self.sun = Sun() if sun is None else sun
        self.gaps = Gaps() if gaps is None else gaps
        self.compete = compete
        self.log = []
        self.year = 0
        self.external = None

    def start(self, root=(0.0, 0.0, 0.0)):
        rng = np.random.default_rng([self.seed, 2810])
        p = np.array(root, float)
        heading = unit(np.r_[rng.normal(0.0, 0.117, 2), 1.0])
        self.initialize([p], [0], [True], [0], [0], heading[None], [True])
        return self

    def initialize(self, xyz, parent, main, order, founders, direction, apical):
        self.xyz = np.asarray(xyz, float)
        self.parent = np.asarray(parent, int)
        self.leading = np.asarray(main, bool)
        self.order = np.asarray(order, int)
        self.born = np.zeros(len(xyz), int)
        self.base = len(xyz)
        label = mix(np.arange(1, len(founders) + 1, dtype=np.uint64) ^ np.uint64((self.seed + 1) * 178861))
        self.buds = Buds(
            np.asarray(founders, int),
            unit(np.asarray(direction, float)),
            np.asarray(apical, bool),
            label,
            draw(label, 1) * tau,
            np.zeros(len(label), int),
        )
        self.green = np.array(founders, int)
        self.year = 0
        self.log = []

    def light(self):
        group = self.xyz[self.green]
        if self.external is not None:
            group = np.vstack([group, self.external])
        self.sun.season(group if self.compete else [], self.style.scale)
        self.gaps.season(self.xyz)

    def proposals(self):
        s = self.style
        b = self.buds
        order = self.order[b.node] + (~b.main)
        # The older the axis, the less the tips insist on a vertical continuation.
        upward = s.lift - s.droop * np.minimum(1.0, order * 0.43)
        base = b.axis.copy()
        height = self.xyz[b.node, 2] - self.ground
        low = np.clip((s.step * 6.0 * s.scale - height) / (s.step * 6.0 * s.scale), 0, 1)
        base[:, 2] += upward + low * 0.26 + np.maximum(0.0, -0.35 - base[:, 2]) * 0.91
        base[:, :2] += np.asarray(s.wind)
        base = unit(base)
        m = 10
        phase = draw(b.key, self.year * 223) * tau
        angles = phase[:, None] + np.arange(m) * 2.39996
        turn = s.spread * np.array([0.16, 0.52, 0.69, 0.87, 1.13, 1.24, 1.78, 2.44, 3.21, 4.41])
        turn = np.minimum(1.25, turn)
        d = lean(np.repeat(base, m, 0), angles.ravel(), np.tile(turn, len(b)))
        # Probe ahead in each direction. Do not claim sockets, roots or rooms.
        first = np.repeat(self.xyz[b.node], m, 0)
        size = np.clip(1.19 - order * 0.07, 0.82, 1.19) * s.step * s.scale
        delta = d * np.repeat(size * 1.84, m)[:, None]
        p = first + delta
        Q = self.sun.sample(p)
        gap = np.minimum(self.gaps.space(p) / (s.step * s.scale * 1.71), 1.0)
        clear = np.minimum.reduce(
            [self.gaps.free(first + delta * 0.46), self.gaps.free(p), p[:, 2] - self.ground]
        )
        u = np.tile(turn, len(b))
        jitter = draw(np.repeat(b.key, m) ^ np.tile(np.arange(m, dtype=np.uint64), len(b)), 371 + self.year)
        score = (
            Q * 0.39
            + gap * 0.62
            - u * u * 0.39
            + (jitter - 0.5) * s.spread * 0.96
            + np.minimum(1.0, clear / (s.scale * 25.0)) * 0.31
        )
        score[clear < 3.8 * s.scale] = -1000.0
        chosen = np.arange(len(b)) * m + np.argmax(score.reshape(-1, m), axis=1)
        a = chosen
        amount = (0.17 + 0.83 * Q[a]) * (0.38 + 0.62 * gap[a]) * (0.9 + 0.25 * draw(b.key, 72))
        amount *= np.where(score[a] > -500, 1.0, 0.0)
        return d[a], amount, order

    def step(self):
        if not len(self.buds):
            return
        self.light()
        self.year += 1
        year = self.year
        s = self.style
        b = self.buds
        key = b.key
        axes, amount, order = self.proposals()
        share, uptake = resources(self.parent, b.main, self.leading, b.node, amount, s.budget, s.control)
        # Damped apical control. A very dominant terminal bud can't spend
        # an entire season's production in one unreasonably long shoot.
        available = 0.81 * share + 0.19 * s.budget * amount
        actual = np.minimum(available, 4.6)
        count = np.floor(actual + draw(key, year * 211)).astype(int)
        count[amount < 0.2] = 0
        use = np.flatnonzero(count > 0)
        priority = actual + 0.63 * amount + 0.14 * draw(key, 81)
        if len(use) > s.cap:
            use = use[np.argsort(-priority[use])[: s.cap]]
        accepted = np.zeros(len(b), bool)
        accepted[use] = True
        reach = (
            s.step
            * s.scale
            * np.maximum(0.66, 1.0 - 0.052 * order)
            * np.clip(0.74 + actual * 0.134, 0.74, 1.15)
        )
        if len(use) > 1:
            # Simultaneous proposals too close together compete for one opening.
            q = self.xyz[b.node[use]] + axes[use] * (reach[use] * count[use])[:, None]
            contact = cKDTree(q).query_pairs(1.39 * s.step * s.scale, output_type="ndarray")
            lo, hi = use[contact].T
            lost = np.where(priority[lo] < priority[hi], lo, hi)
            accepted[lost] = False
        count[~accepted] = 0
        quiet = (~accepted) & (b.age < 1) & (amount > 0.54) & (draw(key, 82) < 0.42)
        spare = b.select(quiet)
        spare.age += 1
        next_ = [spare]
        here = b.node.copy()
        head = axes.copy()
        forward = b.main.copy()
        top = np.zeros(len(b), bool)
        original = len(self.xyz)
        # Grow all first internodes together, then all second internodes, etc.
        for j in range(int(np.max(count, initial=0))):
            active = np.flatnonzero(count > j)
            if not len(active):
                break
            h = key[active]
            phi = tau * draw(h, 391 + j)
            theta = (draw(h, 421 + j) - 0.5) * s.spread * 1.52
            heading = lean(head[active], phi, theta)
            heading[:, 2] += 0.5 * s.lift - 0.039 * np.minimum(1.0, order[active] * 0.5)
            heading = unit(heading)
            origin = self.xyz[here[active]]
            pts = origin + heading * (reach[active] * (0.85 + 0.35 * draw(h, 451 + j)))[:, None]
            free = np.minimum(self.gaps.free(pts), self.gaps.free(0.5 * (origin + pts)))
            valid = (free > 3.5 * s.scale) & (pts[:, 2] > self.ground + 1.0)
            count[active[~valid]] = j
            idx = active[valid]
            if not len(idx):
                continue
            h = h[valid]
            d = heading[valid]
            nodes = len(self.xyz) + np.arange(len(idx))
            self.xyz = np.vstack([self.xyz, pts[valid]])
            self.parent = np.r_[self.parent, here[idx]]
            self.leading = np.r_[self.leading, forward[idx]]
            self.order = np.r_[self.order, order[idx]]
            self.born = np.r_[self.born, np.full(len(idx), year)]
            here[idx] = nodes
            head[idx] = d
            top[idx] = True
            forward[idx] = True
            # One axillary bud per successful node, at a species-specific
            # divergence angle. Its lineage address survives sibling deaths.
            if year <= s.leader:
                continue
            side = (
                (draw(h, 481 + j) < s.side)
                & (order[idx] < 13)
                & (self.xyz[nodes, 2] > self.ground + 28 * s.scale)
            )
            if side.any():
                v = idx[side]
                seed = mix(h[side] ^ np.uint64(82511891 + j * 378083))
                spin = b.spin[v] + s.twist * j + 0.51 * (draw(seed, 522) - 0.5)
                angle = s.angle * (0.78 + 0.43 * draw(seed, 118))
                new = lean(d[side], spin, angle)
                n = len(v)
                next_.append(Buds(here[v], new, np.zeros(n, bool), seed, spin, np.zeros(n, int)))
        # Continuing buds are older than their laterals in the next flush.
        take = np.flatnonzero(top)
        key = mix(b.key[take] ^ np.uint64(38787991723))
        next_.append(
            Buds(
                here[take],
                head[take],
                np.ones(len(take), bool),
                key,
                b.spin[take] + s.twist * count[take],
                np.zeros(len(take), int),
            )
        )
        self.buds = Buds.join(next_)
        self.green = np.r_[self.green[self.born[self.green] >= year - 1], here[take]]
        self.log.append(
            dict(
                year=year,
                buds=len(b),
                light=round(float(uptake[0]), 3),
                active=len(take),
                added=len(self.xyz) - original,
                branches=len(self.xyz) - 1,
            )
        )

    def run(self, years):
        for _ in range(years):
            self.step()
        return self.result()

    def ramify(self, years=4):
        """The last flush has shorter internodes and weaker apical control."""
        base = self.style
        try:
            for i in range(years):
                s = 0.62 + 0.19 * (1.0 - i / max(1, years - 1))
                self.style = replace(
                    base,
                    step=base.step * s,
                    scale=base.scale * s,
                    cap=base.cap * 3,
                    spread=0.055 + base.spread,
                    budget=2.63,
                    side=0.86,
                    control=1 + (base.control - 1) * 0.23,
                    angle=base.angle * 0.82,
                )
                self.step()
        finally:
            self.style = base
        return self.result()

    def result(self):
        p = self.parent
        end = np.flatnonzero(np.bincount(p[1:], minlength=len(p)) == 0)
        if not len(end) or len(p) < 2:
            raise ValueError("No living shoots")
        self.light()
        z = self.xyz[end, 2]
        light = self.sun.sample(self.xyz[end])
        age = self.year - self.born[end]
        fresh = (age <= 2) & (light > 0.16)
        signals = (0.12 + 0.88 * light) * np.exp(-0.51 * age)
        resource = np.zeros(len(p))
        resource[end] = signals
        distance = norm(self.xyz - self.xyz[p])
        remaining = np.zeros(len(p))
        for j in range(len(p) - 1, 0, -1):
            resource[p[j]] += resource[j] + 0.003
            remaining[p[j]] = max(remaining[p[j]], distance[j] + remaining[j])
        h = z.max() - self.xyz[0, 2]
        s = self.style
        radius = (resource / resource[0]) ** 0.498 * h * s.ratio
        # The pipe rule alone gives an exposed tip the same thickness as
        # the twig supporting it. Taper the youngest internodes continuously.
        long = remaining / s.scale
        radius = np.sqrt(radius**2 + (0.68 * s.scale) ** 2)
        radius = np.minimum(radius, (0.76 + long**1.18 * 0.026) * s.scale)
        radius *= 1 + 0.33 * np.exp(-np.maximum(0.0, (self.xyz[:, 2] - self.ground)) / (27 * s.scale))
        plant = Arbor(self.xyz, p, radius, end, self.seed, self.kind)
        return Report(plant, self.born, self.order, self.leading, light, fresh, signals, self.log.copy())
