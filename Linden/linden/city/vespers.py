"""The street touches the real thresholds before the city chooses its slopes."""

from __future__ import annotations

from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.sparse.csgraph import shortest_path

from ..avenue.ledger import Plan, market
from ..causeway import Street, make_street
from ..volume import norm
from .council import SERVICES, Charter, layout
from .flyover import profile


@dataclass
class City:
    graph: Charter
    sites: np.ndarray
    plots: list[Plan]
    road: list[Street]
    gates: dict[tuple[int, int], int]
    stats: dict
    theme: str

    @property
    def seed(self):
        return self.graph.seed

    def entrance(self, i, j):
        return self.sites[i] + self.plots[i].corners()[self.gates[i, j]]


def terrain(g, spans):
    # If every bridge is allowed at most h steps up or down, then two
    # destinations can differ at most by the shortest sum of such budgets.
    # Average the lower and upper Lipschitz extensions of the requested
    # heights, both feasible, and put the landing back at its initial level.
    distance = np.zeros((g.count, g.count))
    a, b = g.edges.T
    distance[a, b] = distance[b, a] = np.maximum(6.0, np.floor((spans - 17) * 0.439))
    max_change = shortest_path(distance, directed=False)
    high = (g.level[:, None] + max_change).min(axis=0)
    low = (g.level[:, None] - max_change).max(axis=0)
    h = np.rint((low + high) * 0.5).astype(int)
    h += int(g.level[0]) - h[0]
    return h


def bridge(a, b, rng, broad):
    u = b - a
    span = norm(u[:2])
    if span < 45:
        raise ValueError("Opposite thresholds too close together")
    x = u[:2] / span
    y = np.array([-x[1], x[0]])
    s = np.linspace(-5.0, span + 5.0, 73)
    t = np.clip((s - 6) / (span - 12.0), 0, 1)
    bow = rng.uniform(-0.134, 0.134) * span
    q = (np.sin(np.pi * t)) ** 2 * (bow + rng.uniform(-0.038, 0.038) * span * np.sin(t * tau))
    xy = a[:2] + s[:, None] * x + q[:, None] * y
    slack = max(0.0, 0.493 - abs(u[2]) / (span - 12.0))
    sag = rng.uniform(-0.9, 1.0) * min(slack * 0.113, 0.054) * span
    z = a[2] + u[2] * t + sag * (np.sin(np.pi * t)) ** 2
    width = (14.4 if broad else 11.2) + 2.25 * np.cos(np.pi * t) ** 4 + np.sin(t * 2 * tau) * 0.64
    return make_street(np.c_[xy, z], width)


def scheme(g, xy, *, turn=0):
    offers = []
    gates = {}
    for i, name in enumerate(g.uses):
        rng = np.random.default_rng([g.seed, 7344, i, turn])
        delta = xy[g.links[i]] - xy[i]
        direction = np.arctan2(delta[:, 1], delta[:, 0]) % tau
        for k, j in enumerate(g.links[i][np.argsort(direction)]):
            gates[i, int(j)] = k
        wide = name in ("Heart", "Stage", "Inn", "Mint")
        themes = [
            ("juniper", "lagoon", "oxblood"),
            ("iris", "lagoon", "juniper"),
            ("oxblood", "iris", "lagoon"),
            ("lagoon", "juniper", "iris"),
        ][g.seed % 4]
        blend = int(rng.choice([0, 0, 0, 0, 0, 1, 1, 2])) if not wide else 0
        style = {
            "Belfry": "steeple",
            "Hothouse": "garden",
            "Observatory": "lantern",
            "Stage": "wing",
            "Chapel": "steeple",
            "Orchard": "garden",
        }.get(name)
        cap = g.radius[i]
        demand = SERVICES[name][0]
        share = rng.uniform(0.62, 0.95) if wide else rng.uniform(0.30, 0.86)
        if name in ("House", "Quay", "Orchard"):
            share = rng.uniform(0.14, 0.41)
        if name == "Belfry":
            share = rng.uniform(0.36, 0.54)
        well = min(cap - 27, 60.0 if wide else 39.0)
        p = market(
            int(rng.integers(1, 2**31)),
            direction,
            cap,
            well=well,
            style=style,
            theme=themes[blend],
            commerce=demand,
            share=share,
            circuit=wide,
        )
        if demand not in [bar.orders[0].trade for bar in p.runs]:
            raise ValueError(f"Missing trade at {name}")
        offers.append(p)
    return offers, gates, themes[0]


def compose(g, xy, stats, *, turn=0, grade=True):
    lots, gates, theme = scheme(g, xy, turn=turn)
    landings = [p.corners()[:, :2] + x for x, p in zip(xy, lots)]
    spans = np.array([norm(landings[a][gates[a, b]] - landings[b][gates[b, a]]) for a, b in g.edges])
    z = terrain(g, spans)
    sites = np.c_[xy, z]
    c = City(g, sites, lots, [], gates, dict(stats), theme)
    rng = np.random.default_rng([g.seed, 7345, turn])
    for i, j in g.edges:
        wide = g.uses[i] in ("Inn", "Stage", "Heart") or g.uses[j] in ("Heart", "Stage", "Belfry")
        c.road.append(bridge(c.entrance(i, j), c.entrance(j, i), rng, wide))
    if grade:
        c.sites, c.road, c.stats["flyovers"] = profile(c.road, g.edges, c.sites)
        z = c.sites[:, 2]
    c.stats.update(
        span=float(spans.min()),
        max_slope=float(max(r.stats()["steep"] for r in c.road)),
        min_z=int(z.min()),
        max_z=int(z.max()),
        offsets=[int(round(v)) for v in z - g.level],
    )
    return c


def plan_city(seed, *, turn=0, grade=True):
    g = Charter.make(seed)
    xy, stats = layout(g)
    return compose(g, xy, stats, turn=turn, grade=grade)
