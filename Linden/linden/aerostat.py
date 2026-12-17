"""Balance real cargo and displacement by fitting and measuring the whole flyer.

All units here are arbitrary game units. The gas gives a chosen net lift per
enclosed voxel. The light model assumes vertical forces in still air.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .courier import Ship, weight
from .fabric import silk
from .gore import Cut
from .ink import Patch
from .keel import D
from .shrouds import clearance, rig, roof, stays
from .volume import C
from .world import World

LIFT = 0.000162
OFF = np.array([192, 192, 0])
RIGS = ("twin", "trio", "koi")


@dataclass
class Force:
    magnitude: float
    center: np.ndarray

    def __add__(self, other):
        s = self.magnitude + other.magnitude
        return Force(s, (self.center * self.magnitude + other.center * other.magnitude) / s)


@dataclass
class Cell:
    shell: Patch
    gas: Force
    place: np.ndarray
    radius: float
    extent: float
    lines: list
    volume: int

    def record(self):
        return dict(
            at=self.place.tolist(),
            volume=self.volume,
            center=self.gas.center.round(3).tolist(),
            radius=round(self.radius, 3),
            axis=round(self.extent, 3),
        )


@dataclass
class Airship:
    ship: Ship
    kind: str
    load: Force
    cells: list[Cell]
    crown: Patch
    rigging: Force
    ballast: Force
    lift: Force
    attempts: list
    clashes: int

    def material(self, dye=None):
        if dye is None:
            dye = wardrobe(self.ship.seed, self.kind)
        return silk(self.ship.theme, dye)

    @property
    def error(self):
        return float(self.lift.magnitude / self.ballast.magnitude - 1)

    @property
    def arm(self):
        return float(np.linalg.norm(self.lift.center[:2] - self.ballast.center[:2]))

    def stats(self):
        return dict(
            weight=round(self.ballast.magnitude, 4),
            lift=round(self.lift.magnitude, 4),
            rigging=round(self.rigging.magnitude, 4),
            load=round(self.load.magnitude, 4),
            centroid=self.ballast.center.round(3).tolist(),
            buoyancy=self.lift.center.round(3).tolist(),
            error=round(self.error, 7),
            arm=round(self.arm, 4),
            clashes=self.clashes,
            cells=[c.record() for c in self.cells],
            attempts=self.attempts,
        )

    def apply(self, w, offset=OFF, dye=None):
        bank = w.add(self.material(dye))
        w.stamp(self.ship.canvas.a, offset, bank)
        w.stamp(self.crown.a, self.crown.low + offset, bank)
        return bank

    def model(self, dye=None):
        w = World(768)
        self.apply(w, dye=dye)
        return w

    def travel(self, paths=False):
        return self.ship.travel(model=self.model(), offset=OFF, paths=paths)


def wardrobe(seed, kind):
    rng = np.random.default_rng([seed, 2540])
    return str(rng.choice(["honey", "honey", "peony", "violet", "cobalt"]))


def load(ship, hold):
    weights = np.array([0.0, 0.0]) if hold is None else np.asarray(hold, dtype=float)
    if weights.shape != (2,) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Expected nonnegative cargo weights at the two hold sockets")
    gravity = Force(ship.empty, ship.center)
    for item, m in zip((ship.kit[0], ship.kit[-1]), weights):
        p = np.array(item["socket"]) + [0, 0, item["size"][2] * 0.5]
        gravity += Force(m, p)
    return gravity


def arrange(seed, kind, mass: Force):
    """Horizontal positions and volume shares before integer placement."""
    rng = np.random.default_rng([seed, 2539])
    total = mass.magnitude / LIFT
    x, y = mass.center[:2]
    if kind == "koi":
        bag = Cut.tailor(seed, long=True).shape(total)
        return [(bag, np.array([x - bag.bias, y]))]
    n = 2 if kind == "twin" else 3
    patterns = [Cut.tailor(seed, number=j) for j in range(n)]
    # Pick a common interval wide enough to keep adjacent skins separated.
    radius = 94.0 if n == 2 else 126.0
    center = rng.uniform(0.355, 0.462) if n == 3 else 0.0
    bias = rng.uniform(-6.5, 6.5)
    lateral = rng.uniform(-0.098, 0.098)
    for _ in range(5):
        px = x - C - bias
        ends = (1 - center) * 0.5 + np.array([-px, px]) / (2 * radius)
        shares = ends if n == 2 else np.array([ends[0], center, ends[1]])
        if min(shares) < 0.069:
            radius += 21.0
            continue
        bags = [pat.shape(total * m) for pat, m in zip(patterns, shares)]
        pitch = max(a.breadth + b.breadth for a, b in zip(bags, bags[1:])) + 13.0
        need = pitch * 0.5 if n == 2 else pitch
        if need <= radius + 0.1:
            break
        radius = need
    else:
        raise ValueError("Load outside the envelope arrangement")
    x0 = C + bias + np.linspace(-radius, radius, n)
    y0 = y + (x0 - x) * lateral
    if n == 3:
        shift = rng.uniform(6.0, 18.0)
        y0[1] += shift
        y0[[0, 2]] -= shift * center / (1 - center)
    return list(zip(bags, np.stack([x0, y0], -1)))


def stack(parts, *, check=False):
    lo = np.min([a.low for a in parts], axis=0)
    end = np.max([a.stop for a in parts], axis=0)
    together = Patch.blank(lo, end)
    for p in parts:
        sl = tuple(slice(a, b) for a, b in zip(p.low - lo, p.stop - lo))
        out = together.a[sl]
        if check and np.any((p.a != 0) & (out != 0)):
            raise ValueError("Two gas envelopes overlap")
        np.copyto(out, p.a, where=p.a > 0)
    return together


def mount(ship, kind, target, height, tied):
    seed = ship.seed
    cells = []
    for i, (bag, center) in enumerate(arrange(seed, kind, target)):
        at = np.rint(center).astype(int)
        shell, volume, b = bag.inflate()
        patch = stack([shell, bag.trim(seed + i)])
        patch.low[:2] += at
        clear = clearance(patch, height)
        floor = D + (68 if kind == "trio" and i != 1 else 85)
        dz = max(floor - patch.low[2], clear + 18)
        if kind == "trio" and i == 1:
            dz += 38.0
        if tied:
            from .tether import bridle

            trial = Patch(patch.low + [0, 0, dz], patch.a)
            load = Force(volume * LIFT, b + np.r_[at, dz])
            lines, dz = bridle(ship.form, bag, i, kind, height, dz, trial, load, at)
        else:
            lines = list(stays(ship.form, bag, at, i, kind, height, dz))
            dz = int(np.ceil(max(dz, max(p.limit(height) for p in lines))))
        if dz > 560:
            raise ValueError("No passage for shrouds")
        patch.low[2] += dz
        where = np.r_[at, dz]
        gas = Force(volume * LIFT, b + where)
        cell = Cell(patch, gas, where, bag.r, bag.length, lines, volume)
        if tied:
            from .tether import size_lines

            size_lines(cell)
        cells.append(cell)
    crown = stack([c.shell for c in cells], check=True)
    lines = rig(ship.form, [(c.lines, c.place[2]) for c in cells])
    cloth = stack([lines, crown] if tied else [crown, lines])
    # Remove contact voxels already present in the hull before weighing.
    x, y, z = np.nonzero(cloth.a)
    pos = np.stack((x, y, z), axis=1) + cloth.low
    good = ((pos >= 0) & (pos < np.array(ship.canvas.a.shape))).all(axis=1)
    hit = good.copy()
    hit[good] = ship.canvas.a[tuple(pos[good].T)] != 0
    clashes = np.count_nonzero(hit & (pos[:, 2] > D + 21))
    cloth.a[x[hit], y[hit], z[hit]] = 0
    g, c = weight(cloth.a)
    return cloth, cells, Force(g, c + cloth.low), int(clashes)


def fly(ship: Ship, kind="twin", hold=None, *, tied=True, tries=5, tolerance=0.006, drift=0.9):
    if kind not in RIGS or tries <= 0:
        raise ValueError("Invalid rig or number of trials")
    cargo = load(ship, hold)
    height = roof(ship.canvas.a)
    trial = Force(cargo.magnitude * 1.23, cargo.center)
    trace = []
    best = None
    score = float("inf")
    for _ in range(tries):
        cloth, cells, hardware, clashes = mount(ship, kind, trial, height, tied)
        ballast = cargo + hardware
        buoyant = cells[0].gas
        for c in cells[1:]:
            buoyant += c.gas
        q = Airship(ship, kind, cargo, cells, cloth, hardware, ballast, buoyant, trace, clashes)
        trace.append([round(q.error, 6), round(q.arm, 3)])
        criterion = max(abs(q.error) / tolerance, q.arm / drift)
        if criterion < score:
            score, best = criterion, q
        if criterion <= 1:
            break
        # Correct the first moment and total lift. Skin area grows roughly as
        # volume to the 2/3, which gives a modest acceleration of the update.
        ratio = hardware.magnitude / ballast.magnitude
        dv = (ballast.magnitude - buoyant.magnitude) / (1 - 0.62 * ratio)
        dc = (ballast.center[:2] - buoyant.center[:2]) / (1 - 0.71 * ratio)
        trial = Force(float(trial.magnitude + dv), trial.center + np.r_[dc, 0.0])
    return best
