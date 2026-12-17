"""A passenger cabin over a keel. The rigging and gas cells are installed later."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .balance import DENSITY
from .bower import Door, open_arch
from .crest import embellish
from .design import THEMES, Plan
from .facade import dress
from .fixtures import asset, available, stamp
from .keel import D, Keel, design, rails, strakes
from .operate import FLOOR, inspect
from .passage import walk
from .runs import Frame
from .shell import raise_shell
from .volume import C, Canvas


@dataclass
class Ship:
    seed: int
    form: Keel
    canvas: Canvas
    board: np.ndarray
    door: Door
    kit: list
    theme: str
    empty: float
    center: np.ndarray
    details: dict
    bearing: tuple | None = None

    @property
    def dock(self):
        return Door(self.board.astype(float), np.array([0.0, -1.0]), lip=1.0, inner=6)

    def travel(self, *, paths=False, model=None, offset=(0, 0, 0)):
        """Audit all three fixtures from just inside the boarding ramp."""
        w = self.canvas if model is None else model
        start = self.dock.stand + offset
        goals = [np.rint(self.door.at(-6)).astype(int), *[np.array(r["stand"]) for r in self.kit]]
        go = walk(w, start, materials=FLOOR)
        rows = []
        for pt in goals:
            j, d = go.nearest(pt + offset)
            track = go.path(j)
            row = dict(
                goal=pt.tolist(),
                reached=bool(d == 0),
                steps=len(track) - 1 if d == 0 else None,
                miss=round(d, 2) if len(track) else None,
            )
            if paths:
                row["route"] = track.tolist()
            rows.append(row)
        return rows


@dataclass(frozen=True)
class Manifest:
    holds: tuple
    covers: tuple
    symbol: int

    @classmethod
    def route(cls, seed, variant=None):
        r = np.random.default_rng([seed, 2520])
        if variant is None:
            variant = int(r.integers(0, 10))
        # One continuous deck. Only the consignments that require shelter
        # need to be under the roof sweep.
        covers = [
            (True, True),
            (True, True),
            (True, True),
            (True, True),
            (True, False),
            (False, True),
            (False, False),
            (False, False),
            (False, True),
            (True, False),
        ][variant]
        x = [int(r.integers(52, 65) if lock else r.integers(68, 86)) for lock in covers]
        holds = [
            ("Crates", sign * m, 13 if lock else int(r.integers(-4, 12)))
            for m, sign, lock in zip(x, [-1, 1], covers)
        ]
        return cls((holds[0], ("Desk", 0, 16), holds[1]), covers, variant)


def cabin(seed, form, request):
    rng = np.random.default_rng([seed, 2504])
    p = Plan("airship", seed, "tide", datum=D)
    p.traces["theme"] = THEMES[int(np.random.default_rng([seed, 2521]).integers(len(THEMES)))]
    variant = request.symbol
    a, _, b = request.holds
    # Start from the protected loads, allowing a little space behind each.
    x0 = a[1] - rng.uniform(7.0, 16.0) if request.covers[0] else -rng.uniform(12.0, 23.0)
    x1 = b[1] + rng.uniform(7.0, 16.0) if request.covers[1] else rng.uniform(12.0, 23.0)
    taper = rng.uniform(-0.1, 0.1)
    r = rng.uniform(19.0, 22.0) if variant < 4 else rng.uniform(20.0, 24.0)
    spin = rng.uniform(-1.6, 1.6)
    stations = [(x0, 6 + spin), (x0 * 0.41, 6), (0.0, 6.0), (x1 * 0.54, 6.0), (x1, 6 - spin)]
    length = np.array(stations) + C
    p.trace(
        length,
        r,
        1,
        rng.uniform(19, 31),
        rng.choice(["bent", "sail", "gambrel"]),
        power=rng.uniform(2.0, 7.0),
        hip=rng.uniform(0.146, 0.76),
        taper=taper,
        eaves=5.8,
    )
    if variant == 0:
        # Merchant with a broad, low aft shelter and round belvedere.
        p.trace(
            C + np.array([[-71, 6], [-46, 7], [-22, 10]]),
            r - 0.2,
            2,
            24,
            "bent",
            hip=0.25,
            power=5.8,
            eaves=6.8,
        )
        p.load(C + np.array([60.0, 8.0]), 17.0, 2, rng, "dome")
    elif variant == 1:
        # Bell tower over the loading door.
        tip = p.load(C + np.array([0.0, 7.0]), r + 0.34, 2, rng, rng.choice(["bell", "ogee", "hood"]))
        tip.power = 2.03
        p.load(C + np.array([-61.0, 9.0]), 13, 2, rng, "spire")
        p.load(C + np.array([69.0, 9.0]), 14, 1, rng, "bell")
    elif variant == 2:
        # Twin cabins with different widths and roof profiles.
        p.load(C + np.array([-54.0, 6.0]), r + 0.45, 2, rng, rng.choice(["hood", "dome", "ogee"]))
        end = p.load(C + np.array([43.0, 7.0]), r - 2.0, 2, rng, rng.choice(["bell", "spire"]))
        end.power = 2.0
        p.trace(C + np.array([[3.0, 15.0], [5.0, -7.0]]), 13.0, 1, 41, "sail", power=3.4, hip=0.03)
    elif variant == 3:
        # Offset reading gallery, domed pilot's cabin and a transverse tip.
        p.trace(
            C + np.array([[-34, 8], [-2, 10], [27, 10]]),
            17.4,
            2,
            27,
            "gambrel",
            hip=0.045,
            taper=0.09,
            eaves=5.38,
        )
        p.load(C + np.array([61.0, 5.0]), r, 2, rng, rng.choice(["dome", "bell"]))
        p.load(C + np.array([-71.0, 5.0]), r, 1, rng, "hood")
    elif variant in (4, 5, 8, 9):
        direction = 1 if request.covers[1] else -1
        tip = direction * rng.uniform(37.0, 59.0)
        silhouette = rng.choice(["spire", "bell", "hood", "lantern", "ogee"])
        turret = p.load(C + np.array([tip, 7.0]), rng.uniform(18.0, 24.5), 2, rng, silhouette)
        turret.power = float(rng.choice([2.0, 2.0, 2.5, 6.5]))
        if variant >= 8:
            turret.level = 3
            p.trace(
                C + np.array([[direction * 12.0, 3], [tip, 9], [direction * 63.0, 10.0]]),
                15.0,
                2,
                23.0,
                "bent",
                eaves=5.37,
                hip=0.12,
                power=4.1,
            )
        else:
            p.trace(
                C + np.array([[0.0, 12.0], [-direction * 8.0, 4.0], [-direction * 9.0, -3.0]]),
                14.0,
                1,
                36.0,
                "sail",
                eaves=6.0,
                hip=0.01,
                power=4.15,
            )
    elif variant == 6:
        # A round pavilion, with loading platforms on both sides.
        tent = p.load(C + np.array([rng.uniform(-8.0, 8.0), 6.0]), 26.0, 2, rng, "ogee")
        tent.power = 2.08
        tent.belly = 2.8
    elif variant == 7:
        peak = p.load(C + np.array([-13.0, 8.0]), 20.0, 3, rng, "bell")
        peak.power = 2.0
        s = p.load(C + np.array([16.0, 10.0]), 17.0, 2, rng, rng.choice(["dome", "hood"]))
        s.power = 3.2
    b = raise_shell(p)
    # Fit the entrance frame to the street-facing part of the actual union.
    footprint = b.core[:, :, D + 11]
    gate = np.flatnonzero(footprint[C])[0]
    center = np.array([float(C), float(gate)])
    facing = np.array([0.0, -1.0])
    entry = Frame(center, facing)
    dress(b, entry=entry)
    embellish(b)
    door = Door(np.r_[center, D], facing)
    open_arch(b.canvas.a, door)
    return b, door


def fit(w, request):
    """Both holds and a clerk's desk are identical assets to those on land."""
    mounts = []
    for role, x, priority in request.holds:
        size = list(asset(role).shape)
        candidates = [(dx, dy) for dx in range(-10, 11, 2) for dy in range(-8, 5, 2)]
        for dx, dy in sorted(candidates, key=lambda t: abs(t[0]) + 1.2 * abs(t[1])):
            a, b = C + x + dx, C + priority + dy
            item = dict(
                socket=[a, b, D + 1], size=size, role=role, look=[0, 1], stand=[a, b - size[1] // 2 - 6, D]
            )
            if any(available(w, item)):
                continue
            sl, mask, values = stamp(item)
            w.a[sl][mask] = values
            mounts.append(item)
            break
        else:
            raise ValueError(f"Unplaced {role} at {x}")
    return mounts


def weight(a):
    density = DENSITY.copy()
    density[140:170] = 0.24
    density[170:190] = 0.042
    density[120:128] = density[133:140] = 0.12
    density[200:210] = 0.27
    density[210:220] = 0.15
    density[220:235] = 0.76
    density[235:] = 0.066
    pos = np.column_stack(np.nonzero(a))
    g = density[a[tuple(pos.T)]] * 0.001
    return float(g.sum()), np.average(pos, axis=0, weights=g)


def courier(seed, *, sails=True, variant=None):
    k = design(seed)
    w = k.paint()
    strakes(w, k)
    board = rails(w, k)
    request = Manifest.route(seed, variant)
    b, door = cabin(seed, k, request)
    top = b.canvas.a[:, :, D + 1 :]
    np.copyto(w.a[:, :, D + 1 :], top, where=top > 0)
    base = None
    if sails:
        from .pinion import decorate

        base = decorate(w, k)
    original = w.a
    labels, sizes = w.components()
    loose = np.delete(sizes, sizes.argmax())
    if np.max(loose) > 288:
        raise ValueError(f"Detached assembly ({max(loose)})")
    original[labels != sizes.argmax()] = 0
    del labels
    kit = fit(w, request)
    mass, gravity = weight(w.a)
    results = [inspect(w, r) for r in kit]
    shelter = [bool(b.core[r["socket"][0], r["socket"][1], D + 12]) for r in kit]
    detail = dict(
        detached=int(loose.sum()),
        furniture=results,
        variant=request.symbol,
        requested=request.covers,
        inside=(shelter[0], shelter[2]),
    )
    return Ship(seed, k, w, board, door, kit, b.plan.theme, mass, gravity, detail, base)
