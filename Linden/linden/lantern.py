"""Fit the same small house, intact, onto two different sides of one tree."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from .balance import Mass, weigh
from .cambium import fibers
from .crest import embellish
from .design import THEMES, Plan
from .facade import dress
from .fig import Grove
from .foliage import drape
from .habits import grow
from .shell import raise_shell
from .terrace import veranda
from .volume import C, Canvas, N, norm, polar, unit


@dataclass
class Cabin:
    # A small, measured volume local to the first ridge in the plan.
    part: np.ndarray
    occupied: np.ndarray
    low: np.ndarray
    mass: Mass
    theme: str
    door: list

    @property
    def size(self):
        return np.array(self.part.shape)

    def extent(self, place):
        start = self.low + place
        return tuple(slice(i, j) for i, j in zip(start, start + self.size))


def lantern(seed, *, clean_foliage=False):
    p = Plan("lodge", seed, "elder")
    center = np.array([C, C])
    p.traces["theme"] = THEMES[seed % len(THEMES)]
    rng = p.rng(1350)
    r = rng.uniform(20, 27)
    if rng.random() < 0.47:
        crest = rng.choice(["sail", "bent", "gambrel"])
        d = polar(rng.uniform(-0.47, 0.47))
        p.trace(
            [center - d * 17, center + [0, 3], center + d * 16],
            r * 0.88,
            1,
            rng.uniform(25, 45),
            crest,
            power=rng.uniform(2.4, 8.6),
            eaves=6.9,
            hip=rng.uniform(0.08, 0.55),
            taper=0.16,
        )
        p.load(center + d * 14 + [0, 5], r * 0.68, 2, rng, rng.choice(["bell", "hood", "ogee"]))
    else:
        s = p.load(center, r, 1, rng, rng.choice(["bell", "ogee", "petal", "hood", "spire"]))
        s.power = rng.choice([2.0, 2.13, 3.7, 5.9])
        if rng.random() < 0.65:
            s.level = 2
            s.belly = 3.0
        tip = center + polar(rng.uniform(-2.9, -0.27)) * r * 0.95
        p.load(tip, r * 0.58, 1, rng, rng.choice(["hood", "spire", "bell"]))
    b = raise_shell(p)
    gate = dress(b)
    embellish(b)
    veranda(b, gate)
    # Keep only connected trim and keep empty interior reserved.
    w = b.canvas
    labels, sizes = w.components()
    if max(np.delete(sizes, sizes.argmax())) > 300:
        ink = w.a[(labels != 0) & (labels != sizes.argmax())]
        if not (clean_foliage and ((ink >= 170) & (ink < 190)).all()):
            raise ValueError("large detached fixture")
    w.a[labels != sizes.argmax()] = 0
    del labels
    mass = weigh(b, 5).pose(np.eye(2), -center)
    pts = np.column_stack(np.nonzero(w.a))
    lo = pts.min(0) - 2
    hi = pts.max(0) + 3
    sl = tuple(slice(i, j) for i, j in zip(lo, hi))
    part = w.a[sl].copy()
    keep = b.core[sl] | (part > 0)
    # Reserve the headroom above a railing and an approach to the door.
    floor = part[:, :, p.z - lo[2]] != 0
    keep[:, :, p.z - lo[2] : p.z - lo[2] + 18] |= floor[:, :, None]
    keep = nd.maximum_filter(keep, size=5)
    entry = b.details.get("entry", [])
    if entry:
        entry = [*(np.array(entry[:2]) - center).tolist(), *entry[2:]]
    return Cabin(part, keep, lo - np.r_[center, p.z], mass, p.theme, entry)


@dataclass
class Seat:
    loc: np.ndarray
    joints: np.ndarray
    arms: np.ndarray
    weights: Mass
    score: float


def all_sites(grove, house, side):
    """Seed positions around real forks. Test the entire frame and enclosed air later."""
    t = grove.tree
    rng = np.random.default_rng([t.seed, 1351, side + 1])
    root = t.xyz[0]
    keep = grove.limbs.kept
    disp = t.xyz[keep] - root
    # Use strong wood, including limbs too steep or too central for a root curtain.
    eligible = (
        (side * disp[:, 0] > 10) & (t.radius[keep] > 5.5) & (t.xyz[keep, 2] > 61) & (t.xyz[keep, 2] < 202)
    )
    keys = keep[eligible]
    if not len(keys):
        return
    n = 4900
    at = rng.choice(keys, n)
    reach = polar(rng.uniform(-np.pi, np.pi, n)) * rng.uniform(9, 78, (n, 1))
    q = t.xyz[at] + np.c_[reach, rng.uniform(22, 68, n)]
    p = np.rint(q).astype(int)
    low = p + house.low
    high = low + house.size
    valid = (low.min(1) >= 4) & (high.max(1) < N - 4) & (side * (p[:, 0] - root[0]) >= 48)
    p = np.unique(p[valid], axis=0)
    if not len(p):
        return
    # Measure air near both the floor and the roof. Only the exact voxel
    # tests below can veto a candidate for crossing bark.
    roof = house.low[2] + house.size[2]
    r = house.size[:2].mean() * 0.32
    coarse = t.xyz[keep]
    thick = t.radius[keep]
    rough = []
    for batch in np.array_split(p, 1 + len(p) // 247):
        d = batch[:, None] - coarse[None]
        x = norm(d[:, :, :2]) - thick[None, :]
        h = d[:, :, 2]
        gap = np.maximum(x - r, np.maximum(h - 9, -h - roof * 0.82))
        shade = np.maximum(0, -gap).max(1)
        # Prefer brackets short in plan and with a distinct rise.
        span = np.maximum(0, x) + abs(h - 33) * 0.49 + 131 / thick + np.where((h < 14) | (h > 74), 500.0, 0.0)
        reach = span.min(1)
        cost = 1.3 * reach + 3.5 * shade + 0.45 * (batch[:, 1] - C) + 0.15 * abs(batch[:, 2] - 166)
        rough.extend(cost)
    mass = house.mass
    active = keep[(t.radius[keep] > 5.5) & (t.xyz[keep, 2] > 50)]
    for j in np.argsort(rough):
        loc = p[j]
        loads = mass.pose(np.eye(2), loc[:2])
        support = t.xyz[active]
        gap = norm(support[None, :, :2] - loads.seats[:, None])
        height = loc[2] - support[:, 2]
        okay = (height >= 15) & (height < 79)
        if not okay.any():
            continue
        penalty = 0.4 * abs(height - 34) + 160 / t.radius[active]
        nearest = np.argmin(gap + np.where(okay, penalty, 500)[None], axis=1)
        arm = gap[np.arange(len(nearest)), nearest]
        if arm.max() > 96.0 or arm.mean() > 72.0:
            continue
        yield Seat(loc, active[nearest], arm, loads, float(rough[j]))


def vacant(grove, w, house, proposals):
    """Check the old tree against both occupied cells and reserved headroom."""
    sample = np.nonzero(house.occupied[::5, ::5, ::5])
    coarse = tuple(v * 5 for v in sample)
    for pose in proposals:
        sl = house.extent(pose.loc)
        if np.any(w.a[sl][coarse]):
            continue
        if not np.any((w.a[sl] != 0) & house.occupied):
            yield pose


def plan(grove, w, house, side):
    proposals = all_sites(grove, house, side)
    try:
        return next(vacant(grove, w, house, proposals))
    except StopIteration:
        raise ValueError(f"No intact site on side {side}") from None


def pressures(grove, seat, ratio=1.0):
    m = seat.weights
    return grove.limbs.load(seat.joints, m.centers, m.loads * ratio)


def braces(w, tree, seat):
    """Splay the braces out to the measured centers of the five weight patches."""
    floor = seat.loc[2]
    # Trim the blank ends of the timbers flush with the floor.
    face = w.a[:, :, floor : floor + 6].copy()
    for i, j in enumerate(seat.joints):
        start = tree.xyz[j]
        end = np.r_[seat.weights.seats[i], floor - 2]
        mid = (start + end) * 0.5
        mid[2] = floor - 7
        r = np.clip(1.16 + np.sqrt(seat.weights.loads[i]) * 0.92, 2.56, 6.59)
        w.line(start, end, r, 44)
        w.line(end, mid, r * 0.76, 45)
        w.line(mid, start, r * 0.63, 43)
        w.oval(end, (r + 2.0, r + 2.0, 4.0), 46)
        # The metal collars wrap the lower end of each brace.
        u = unit(end - start)
        for d in (tree.radius[j] + 3, tree.radius[j] + 7):
            if d > norm(end - start) - 7:
                continue
            w.line(start + u * (d - 0.8), start + u * (d + 0.8), r + 1.12, 105)
    w.a[:, :, floor : floor + 6] = face


def scene(grove, house, seat, which, wood=None, *, leaf=True, fringe=True, street=None):
    t = grove.tree
    w = Canvas(wood.a.copy()) if wood is not None else fibers(t, root_scale=0.79)
    sl = house.extent(seat.loc)
    blocked = np.zeros((N, N), bool)
    blocked[sl[:2]] = house.occupied.any(2)
    blocked = nd.maximum_filter(blocked, size=26)
    if street is not None:
        blocked |= nd.maximum_filter(street, size=10)
    grove.paint(w, which, fringe=fringe, blocked=blocked)
    if (w.a[sl][house.occupied] != 0).any():
        raise ValueError("New growth fouls the lodge")
    braces(w, t, seat)
    if leaf:
        drape(w, t, scale=0.91)
        w.a[sl][house.occupied & (w.a[sl] >= 170)] = 0
    np.copyto(w.a[sl], house.part, where=house.part != 0)
    w.a[:, :, :4] = 0
    labels, sizes = w.components()
    keep = sizes.argmax()
    loose = np.delete(sizes, keep)
    if np.max(loose) > 3000 or np.any(labels[sl][house.part > 0] != keep):
        raise ValueError("Loose structural element in lodge")
    w.a[labels != keep] = 0
    return w


def experiment(seed):
    g = Grove(grow(seed, "banyan"))
    b = lantern(seed)
    w = fibers(g.tree, root_scale=0.79)
    return g, b, w, [plan(g, w, b, side) for side in (-1, 1)]
