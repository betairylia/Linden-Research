"""Grow the city forest in the spaces left by the occupied streets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import tau

import numpy as np

from ..crown.petiole import swatches
from ..ink import Pens
from ..port.grove import overlap
from ..volume import polar
from ..world import TILE, World
from .aperture import Daylight, StreetLight
from .copse import Habit, Obstacles, forces, train, wake
from .overstory import reach
from .weld import close, solve

MAY = Habit(scale=1.39, years=9, fine=2, budget=4300, flower=0.15, leaves="spring", pipes=True)


def cuff(a, b):
    """Bind an actual hand to its seat with a fluted bronze sleeve."""
    p = Pens()
    p.tube([a, (a + b) * 0.5, b], [14.6, 11.3, 14.8], 43)
    for u, r, depth, tone in [
        (0.0, 17.0, 3.21, 45),
        (0.094, 18.3, 2.08, 104),
        (0.17, 17.1, 1.66, 105),
        (0.235, 15.66, 1.41, 44),
        (0.58, 13.61, 1.14, 103),
        (0.834, 16.0, 1.89, 105),
        (0.915, 16.9, 2.57, 104),
        (1.0, 16.2, 2.67, 45),
    ]:
        p.oval(a + (b - a) * u, [r, r, depth], tone)
    for theta in np.arange(10) * tau / 10:
        d = np.r_[polar(theta), 0.0]
        p.tube([a + 15.9 * d, 0.49 * a + 0.51 * b + 12.3 * d, b + 15.6 * d], [1.87, 1.48, 1.92], 105)
        p.oval(a + (b - a) * 0.39 + 13.12 * d, [2.18, 2.18, 3.05], 206)
    return p.finish()


def overlay(world, city):
    """Place a city above the cuffs, copying any tiles not yet allocated."""
    for key, src in city.tiles.items():
        dst = world.tiles.get(key)
        if dst is None:
            world.tiles[key] = src.copy()
        else:
            np.copyto(dst, src, where=src > 0)


def inspect_contact(city, forest):
    """Record conflicting pairs before sleeves and the final overlay."""
    total = int(overlap(city, forest))
    if not total:
        return dict(conflicts=0)
    pairs = []
    for k in city.tiles.keys() & forest.tiles.keys():
        a = city.tiles[k]
        b = forest.tiles[k]
        mask = (a != 0) & (b != 0)
        if mask.any():
            points = np.argwhere(mask) + np.asarray(k) * TILE
            pairs.append(np.c_[points, a[mask], b[mask]])
    hits = np.vstack(pairs)
    colors, counts = np.unique(hits[:, 3:] % 256, return_counts=True, axis=0)
    return dict(
        conflicts=total,
        pairs=np.c_[colors, counts].tolist(),
        low=hits[:, :3].min(0).tolist(),
        high=hits[:, :3].max(0).tolist(),
    )


def choose(designs):
    """Decline braces that worsen either the worst support or overall flex."""
    start = designs["bound"]

    def cost(name):
        candidate = designs[name]
        ratios = {k: candidate[k] / max(start[k], 1.0e-20) for k in ("energy", "worst", "water")}
        if ratios["energy"] > 1.00001 or ratios["worst"] > 1.00001:
            return np.inf
        return (
            0.48 * ratios["energy"]
            + 0.45 * ratios["worst"]
            + 0.07 * ratios["water"]
            + 0.001 * candidate["ties"]
        )

    return min(designs, key=cost)


def tips(design, fresh):
    """Count dry tips, including branches that never broke the terminal bud."""
    f = design.frame
    tree = fresh.report.tree
    alive = np.bincount(fresh.anchor[tree.tips[fresh.report.fresh]], minlength=len(f.positions))
    z = design.network.links
    n = np.bincount(z.ravel(), minlength=len(f.positions))
    r = design.growth.radius
    dry = []
    end = []
    for s in f.strands:
        k = s.nodes[-1]
        if n[k] != 1 or s.role not in ("leader", "limb"):
            continue
        end.append(k)
        if alive[k] == 0:
            dry.append(r[s.edges[-1]])
    return dict(
        ends=len(end),
        bare=len(dry),
        stubs=int(np.sum(np.array(dry) > 7)),
        thickest=float(max(dry, default=0)),
        leaves=int(fresh.report.fresh.sum()),
        branches=len(tree.xyz),
        founders=len(f.germs),
    )


@dataclass
class Forest:
    town: object
    style: Habit
    mode: str
    groups: list
    loads: list
    pins: list
    windows: list
    fresh: object
    test: dict
    choice: str
    design: object
    proposal: dict | None = None

    def record(self):
        return dict(
            seed=self.town.map.seed,
            kind=self.mode,
            style=vars(self.style),
            groves=[list(v.indices) for v in self.groups],
            openings=[vars(v) for v in self.windows],
            canopy=tips(self.design, self.fresh),
            solve=self.test,
            choice=self.choice,
            proposal=self.proposal,
        )

    def draw(self, bed=None):
        city = self.town.stage
        base = World(city.size)
        base.banks = city.banks.copy()
        style = self.style
        b = base.add(swatches(style.leaves))
        leaves, twigs = self.fresh.draw(scale=1.10 * style.scale, tassels=style.flower)
        leaves.draw(base, b)
        twigs.draw(base, b)
        del leaves, twigs
        tree = self.design
        tree.frame.ink(tree.growth.radius, bed=bed, continuous=True).draw(base, b)
        contacts = inspect_contact(city, base)
        # Verify contact with wood and metal independently before any new
        # sleeves can mask a disconnected bearing in the original assembly.
        rings = []
        for i, (pin, load) in enumerate(zip(self.pins, self.loads)):
            for a, b in zip(tree.network.xyz[pin], load.xyz):
                ring = cuff(a, b)
                mask = ring.a != 0
                wood = ring.read(base)[mask].astype("u1")
                seat = ring.read(city)[mask].astype("u1")
                rings.append(
                    (
                        ring,
                        self.town.streets[i].bank,
                        int(np.sum((wood >= 162) & (wood <= 166))),
                        int(np.sum(seat != 0)),
                    )
                )
        contacts.update(sleeves=len(rings), bark=min(r[2] for r in rings), seat=min(r[3] for r in rings))
        for ring, bank, _, _ in rings:
            ring.place(base, bank)
        overlay(base, city)
        return replace(self.town, stage=base), contacts


def cultivate(
    town, style=MAY, *, mode="round", braces=True, reserve=0.25, tries=6, divert=False, log=lambda *a: None
):
    seed = town.map.seed
    sweeps = [wind for item in town.works if (wind := item.wind()) is not None]
    block = Obstacles(town.stage, sweeps=sweeps)
    if mode == "vista":
        from .prospect import Landmarks, propose

        block.sun = Landmarks(block, town, reserve=reserve)
    elif mode == "round":
        block.sun = Daylight(block.p, pitch=block.pitch, reserve=reserve)
    elif mode in ("arch", "sight", "arcade"):
        block.sun = StreetLight(block.p, pitch=block.pitch, power=4.1, relocate=mode == "sight")
    elif mode != "open":
        raise ValueError(mode)
    f, groups, loads, pins, arms = train(town, block, style, seed)
    proposal = None
    if mode == "vista":
        f, windows, proposal = propose(f, town, groups, arms, style, tries)
        log("canopy trial", proposal["trial"], proposal["candidates"][proposal["trial"]])
    else:
        windows = reach(f, town.map, groups, arms, style, seed)
    log("roots", len(groups), "groves", len(windows), "buds", len(f.germs))
    if mode == "arcade":
        # Choose primary scaffolds from the main street, then grow the
        # fine canopy against obstructions seen from all seven approaches.
        block.sun = Daylight(block.p, pitch=block.pitch, power=3.52, reserve=reserve)
    if divert:
        from .divert import bend

        proposal = dict(proposal or {}, deflection=bend(f, pins))
        log("clearance", proposal["deflection"])
    fresh = wake(f, style)
    log("free", fresh.report.brief())
    demand, wrench = forces(f.network(), pins, loads, fresh)
    design = solve(f, demand, wrench, style, platforms=pins)
    results = dict(bound=design.measure(pins))
    tested = dict(bound=design)
    if braces:
        for method in ("bend", "distance"):
            for count in (1, 3):
                name = method + str(count)
                solution = close(design, groups, arms, style, method, count)
                tested[name] = solution
                results[name] = solution.measure(pins)
    decision = choose(results)
    log("supports", decision)
    return Forest(
        town, style, mode, groups, loads, pins, windows, fresh, results, decision, tested[decision], proposal
    )
