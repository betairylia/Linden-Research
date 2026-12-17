"""Read shelves out of an existing sea cliff, then span the gaps between them."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd

from .design import H, Plan, bowed, turn
from .volume import C, N, X, Y, norm, unit
from .runs import index
from .littoral import coast
from .vault import bridges
from .landmarks import raised_paths, dial
from .shell import raise_shell
from .facade import dress, survey, threshold
from .hoist import landing, install, access
from .crest import embellish
from .garden import ground, garlands
from .boat import berth


@dataclass
class Pad:
    xy: np.ndarray
    top: int
    reach: float
    first: int = 0
    radius: float = 0.0
    level: int = 0
    stake: int = 0

    def record(self):
        return dict(
            xy=self.xy.tolist(),
            top=int(self.top),
            reach=float(self.reach),
            first=int(self.first),
            radius=round(self.radius, 3),
            level=int(self.level),
            stroke=int(self.stake),
        )


def shelves(shore, rng):
    """Fit an inscribed circle at different elevations on the rock which survived.

    Use the upper surface to admit small overhangs, but also charge for holes
    in the stone *below*. Neither the hidden block axes nor a house footprint
    are provided to this function.
    """
    height = shore.height
    score = np.full((N, N), -np.inf)
    radii = np.zeros_like(height, float)
    flank = np.minimum(np.minimum(X, Y), np.minimum(N - X, N - Y))
    slab = shore.canvas.a
    axis = shore.axis
    for h in range(54, int(height.max()), 9):
        pillars = slab[:, :, h - 38 : h : 6] > 0
        stable = (height >= h) & (pillars.sum(axis=2) >= 5)
        support = nd.distance_transform_edt(stable)
        # The effort to fill a narrow peak can outweigh a few extra metres.
        s = h * 0.395 + np.minimum(43, support) * 1.57 + np.minimum(18, support) * 1.6
        s -= np.maximum(0, 53.0 - flank) * 3
        valid = (support > 9) & (flank > 40) & (s > score)
        score[valid] = s[valid]
        radii[valid] = support[valid]
    scores = score + rng.uniform(0, 0.18, score.shape)

    def select(r):
        if not np.isfinite(r).any():
            return
        x, y = np.unravel_index(int(r.argmax()), height.shape)
        rad = radii[x, y]
        cap = height[x - 12 : x + 13, y - 12 : y + 13]
        level = int(np.percentile(cap, 85))
        return Pad(np.array([x, y], float), level, float(rad))

    first = select(scores)
    pts = [first]
    along = (X - C) * axis[0] + (Y - C) * axis[1]
    target = int(rng.choice([2, 3, 3, 4]))
    for j in range(1, target):
        gap = np.minimum.reduce([np.hypot(X - a.xy[0], Y - a.xy[1]) for a in pts])
        # Pick a distinct base, then a third shelf near the largest gap.
        reward = gap * 0.47 if j == 1 else np.minimum(97, gap) * 0.36
        if j == 1:
            reward += abs(along - along[index(first.xy)]) * 0.17
        choice = select(np.where(gap > 65, scores + reward, -np.inf))
        if not choice or choice.reach < 13.0:
            break
        pts.append(choice)
    high = [a for a in pts if a.top > 72 or a.xy[1] < 226]
    return sorted(high if len(high) > 1 else pts, key=lambda a: a.xy @ axis)


def plan_on(shore, layout_seed=None):
    p = Plan("crag", shore.seed, "tide")
    r = np.random.default_rng([shore.seed if layout_seed is None else layout_seed, 123])
    pads = shelves(shore, r)
    p.datum = max(60, min(152, min(a.top for a in pads) + 7))
    p.origin = np.mean([a.xy for a in pads], axis=0)
    main = max(pads, key=lambda a: a.top + 0.52 * a.reach)
    available = max(3, min(6, int((351 - p.z - 27) // H)))
    # A wide plate carries a fatter shaft, a small tooth a slender one.
    for a in pads:
        a.first = int(np.clip(round((a.top + 7 - p.z) / H), 0, available - 2))
        a.radius = float(np.clip(a.reach * 0.71 + 4.0, 19.4, 36.4))
        n = int(r.integers(2, 4))
        a.level = int(min(available - 1, a.first + n))
        if a is main:
            a.level = min(available, a.first + int(r.integers(3, 6)))
        a.stake = len(p.strokes)
        kind = r.choice(["lantern", "needle", "bell", "dome", "spire", "parapet"])
        if a is main:
            kind = r.choice(
                ["needle", "bell", "lantern", "spire", "parapet"], p=[0.2, 0.15, 0.17, 0.19, 0.29]
            )
        tip = p.load(
            a.xy,
            a.radius,
            a.level,
            r,
            str(kind),
            first=a.first,
            tags=("foundation", "high") if a is main else ("foundation",),
        )
        if r.random() < 0.77:
            tip.power = 2.0
        tip.rise = min(tip.rise, 344 - p.z - H * a.level)
    strategy = str(p.rng(124).choice(["cable", "masonry", "masonry", "cable", "covered"]))
    p.traces["crossing"] = strategy
    # A raised gallery needs a high enough clear span over the local skyline.
    for a, b in zip(pads, pads[1:]):
        length = norm(a.xy - b.xy)
        d = unit(b.xy - a.xy)
        side = turn(d)
        first = max(a.first, b.first)
        ground_z = p.z + first * H
        span = r.uniform(15.8, 22.0)
        q = 0.5 * (a.xy + b.xy)
        drift = r.uniform(-0.15, 0.15) * length
        path = bowed(a.xy, b.xy, drift)
        clearance = max(0, length - a.radius - b.radius + 6)
        measured = shore.height[index(np.linspace(a.xy, b.xy, 24))]
        link = r.choice(["sail", "bent", "gambrel"])
        above = first + int(clearance > 29 and first + 1 < available)
        height = min(available, above + int(r.choice([1, 1, 1, 2])))
        if min(a.level, b.level) <= above:
            for pad in (a, b):
                if pad.level <= above:
                    pad.level = above + 1
                    p.strokes[pad.stake].level = pad.level
        if strategy == "cable" and clearance > 41 and above > 0 and max(measured[5:-5]) < p.z + H * above - 8:
            p.traces.setdefault("rope", []).append(dict(a=a.xy.tolist(), b=b.xy.tolist(), z=p.z + above * H))
            continue
        if clearance > 18 and above > 0:
            p.traces.setdefault("bridges", []).append(
                dict(
                    stroke=len(p.strokes),
                    a=a.radius,
                    b=b.radius,
                    depth=34 + max(0, ground_z - int(measured.min())) * 0.31,
                )
            )
        p.trace(
            path,
            span,
            height,
            r.uniform(23, 41),
            link,
            first=above,
            power=8,
            twist=r.uniform(-0.7, 0.9),
            tags=("gallery",),
        )
        if clearance > 62 and measured.min() < ground_z - 22:
            # A corbel over the water can host a projecting lookout.
            wing = q + side * (drift - span * 0.81)
            p.load(
                wing,
                span * 0.79,
                min(height + 1, available),
                r,
                str(r.choice(["dome", "needle", "bell"])),
                first=height - 1,
                tags=("bartizan",),
            )
    # Follow the most generous unused direction of each plateau.
    for i, a in enumerate(pads):
        angles = r.uniform(-2.75, 1.95, 55)
        directions = np.c_[np.sin(angles), -np.cos(angles)]
        length = r.uniform(32, 68, (len(angles), 1))
        q = a.xy + directions * length
        height = shore.height[index(q)]
        free = np.minimum(q, N - q).min(1)
        support = np.minimum(1, height / (a.top + 0.01))
        crowd = np.min(norm(q[:, None] - np.array([b.xy for b in pads])), axis=1)
        merit = np.minimum(crowd, 46) + support * 53 - directions[:, 1] * 10
        merit -= np.maximum(0, 43 - free) * 7
        j = int(merit.argmax())
        if support[j] < 0.54 or free[j] < 33 or (r.random() < 0.25 and len(pads) > 2):
            continue
        end = q[j]
        rad = min(a.radius * 0.84, float(r.uniform(16, 24)))
        level = max(a.first + 1, a.level - int(r.integers(1, 3)))
        p.trace(
            [a.xy - directions[j] * a.radius * 0.48, end],
            rad,
            level,
            r.uniform(1.2, 1.92) * rad,
            str(r.choice(["bent", "sail", "gambrel"])),
            first=a.first,
            taper=r.uniform(-0.14, 0.14),
            twist=r.uniform(-0.93, 0.93),
            tags=("foundation", "wing"),
        )
        if r.random() < 0.61:
            center = end + turn(directions[j]) * rad * r.choice([-1, 1])
            p.load(
                center,
                rad * r.uniform(0.58, 0.87),
                min(available, level + 1),
                r,
                first=max(level - 1, a.first + int(level > a.first + 1)),
                tags=("bartizan",),
            )
    p.fit()
    p.traces["rock"] = shore.record()
    p.traces["pads"] = [a.record() for a in pads]
    return p


def plinths(b, shore):
    """Fit stone to the sampled height of the reef under each lower sill."""
    p = b.plan
    w = b.canvas
    notes = []
    for i, c in enumerate(b.surfaces):
        s = c.source
        if "foundation" not in s.tags:
            continue
        patch = shore.height[c.loc]
        a = w.a[c.loc]
        # Some overhang is allowed. Only a real shelf can take the plinth.
        extent = c.depth
        deck = p.z + s.first * H
        terrain = patch.astype(int)
        vertical = nd.minimum_filter(terrain, 5)
        valid = (extent > -4) & (vertical >= deck - 51)
        valid = nd.binary_closing(valid, iterations=2) & (terrain > deck - 54)
        x, y = np.nonzero(valid)
        base = terrain[x, y]
        np.full_like(x, deck - 4)
        for h in range(deck - 55, deck - 3):
            select = base <= h + 1
            i0, j0 = x[select], y[select]
            # Mortar courses and alternating stretchers, also along a curve.
            brick = ((i0 + 5 * (h // 4 % 2)) // 9 + (j0 + 4 * (h // 4 % 2)) // 8 + h // 4) % 3
            a[i0, j0, h] = 33 + brick
        # A heavier base course transitions to the thinner plaster wall.
        for h, g, ink in [
            (-10, 4.3, 34),
            (-9, 5.1, 36),
            (-8, 5.1, 37),
            (-7, 4.5, 35),
            (-6, 4.3, 35),
            (-5, 3.1, 36),
        ]:
            mask = (extent > -g) & (patch <= deck + h) & nd.binary_dilation(valid, iterations=3)
            a[:, :, deck + h][mask] = ink
        supported = np.sum((extent > 0) & valid)
        notes.append(dict(stroke=i, over_rock=int(supported), area=int(np.sum(extent > 0)), deck=deck))
    b.details["plinths"] = notes


def settlement(seed, *, family=None, layout_seed=None, options=None):
    from .assemble import Study

    o = options or Study()
    shore = coast(seed, family)
    p = plan_on(shore, layout_seed)
    rock = shore.canvas.a
    b = raise_shell(p, order=o.order)
    shaft = gate = None
    if o.surroundings:
        # Count the haunches of the arches as obstacles when seeking a gate.
        plinths(b, shore)
        bridges(b)
    if o.finish:
        if o.surroundings:
            gate = threshold(b, list(survey(b)))
            shaft, gate = landing(b, shore, gate)
        dress(b, entry=gate)
        embellish(b)
        dial(b)
        raised_paths(b)
    if not o.surroundings:
        return b
    reserved = access(shaft) if shaft else None
    if reserved:
        # Quarry a real path at head height before the meadow takes root.
        face = rock[:, :, p.z + 1 : p.z + 27]
        aisle = reserved.offset <= 11
        b.details["dock_cut"] = int(np.count_nonzero(face[aisle]))
        face[aisle] = 0
    if o.crops:
        garlands(b)
        shaft_space = None
        if shaft:
            # Meadow plants spread on every side of their root point. Reserve
            # the complete lower approach, car and return, with a growth margin.
            shaft_space = (abs(X - shaft.x) <= 35) & (abs(Y - shaft.y + 13) <= 29)
        ground(shore.canvas, b, shore.height, reserved, shaft_space)
    b.details["hewn"] = int(np.sum(b.core & (rock > 0)))
    rock[b.core] = 0
    np.copyto(rock, b.canvas.a, where=b.canvas.a > 0)
    b.canvas = shore.canvas
    if shaft:
        install(b, shaft)
    if o.crops:
        b.details["boat"] = berth(b.canvas, p, shaft)
    return b
