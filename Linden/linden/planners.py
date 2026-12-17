"""Four different causal orders for the same construction passes.

Coordinates are continuous. A stroke describes where to support a roof. Shared
area is encouraged because the envelope decides which surfaces survive.
"""

from __future__ import annotations
from math import pi, tau
import numpy as np
from .design import Plan, H, bowed, turn
from .volume import polar, unit, norm, spline


class Habit:
    """A continuous correlation between pitch, breadth and ramification.

    This is sampled once for a whole drawing. The same hand shapes the major
    roof, the eave turns, the subordinate crests and the angle of the turrets.
    """

    def __init__(self, p):
        self.plan = p
        r = p.rng(539)
        self.reach = r.beta(0.91, 0.91)
        self.uplift = np.clip(0.58 * (1 - self.reach) + 0.67 * r.random() - 0.12, 0, 1)
        self.density = r.beta(1, 1.14)
        self.pitch = 0.8 + 1.37 * r.random() + 0.34 * self.uplift
        self.lean = r.uniform(0.0, 1.0)
        self.sweep = r.uniform(-0.12, 0.41)
        self.wind = polar(r.uniform(0, tau))
        self.order = r.choice(["sail", "bent", "gambrel", "hood", "ogee"], p=[0.3, 0.24, 0.2, 0.13, 0.13])
        self.cap = r.choice(["bell", "ogee", "dome", "spire", "needle", "petal", "lantern", "parapet"])
        p.traces["habit"] = {
            k: round(float(getattr(self, k)), 4)
            for k in ("reach", "uplift", "density", "pitch", "lean", "sweep")
        }
        p.traces["buds_budget"] = max(1, round(1 + 5 * self.density + self.reach))
        self.r = p.rng(591)

    def cant(self, s):
        r = self.r
        tilt = (0.76 * self.wind + 0.46 * polar(r.uniform(0, tau))) * self.lean
        factor = min(s.radius * 0.57, 4.7 * (s.level - 1 - s.first))
        s.drift = tuple(tilt * factor)
        s.belly = r.uniform(-0.18, 0.32) * s.radius * self.lean
        return s

    def ridge(self, path, radius, level, *, scale=1.0, hip=None, **kwargs):
        r = self.r
        pitch = self.pitch * r.uniform(0.81, 1.15) * scale
        if hip is None:
            hip = r.choice([0.0, 0.0, 0.0, 0.54, 1.0])
        order = self.order if r.random() < 0.72 else r.choice(["sail", "bent", "gambrel", "hood"])
        radius = float(radius)
        s = self.plan.trace(
            path,
            radius,
            level,
            radius * pitch,
            order,
            taper=r.uniform(-0.20, 0.21),
            hip=float(hip),
            eaves=min(11.5, radius * 0.25 + 1.26),
            crown=radius * r.uniform(0.72, 1.31) * self.sweep,
            twist=r.uniform(-0.93, 0.93),
            **kwargs,
        )
        return self.cant(s)

    def peak(self, xy, radius, level, *, kind=None, high=False, first=0, tags=()):
        r = self.r
        if kind is None and r.random() < (0.75 if high else 0.39):
            kind = self.cap
        s = self.plan.load(
            xy,
            radius,
            min(level, 6),
            r,
            kind,
            first=int(first),
            scale=r.uniform(0.8, 1.19),
            tags=("high", *tags) if high else tags,
        )
        s.angle = r.uniform(-0.77, 0.77)
        if s.section == "petal":
            s.power = 2
        return self.cant(s)


def fork(p: Plan):
    """A branching hall, grown toward demands in one or several sectors."""
    r = p.rng(100)
    habit = Habit(p)
    center = p.origin + r.uniform([-14, -12], [14, 16])
    bearing = r.uniform(-0.55, 0.55) + r.choice([0, 0, pi / 2])
    axis = polar(bearing)
    length = 54 + habit.reach * 174 + r.uniform(-11, 12)
    width = min(49.0, length * 0.46 + 6, r.uniform(22.0, 45.0))
    level = int(np.clip(round(0.9 + habit.uplift * 3 + r.uniform(-0.55, 0.55)), 1, 4))
    trunk = bowed(
        center - axis * length * 0.5, center + axis * length * 0.5, r.uniform(-0.177, 0.19) * length
    )
    trunk[2] = trunk[2] + turn(axis) * length * r.uniform(-0.122, 0.125)
    habit.ridge(trunk, width, level, hip=r.choice([0.0, 0.0, 0.0, 0.6, 1.0]), tags=("grain",))
    # Cluster a subset near the prevailing wind. Unclaimed attractors persist
    # after the material budget runs out.
    count = round(3 + 9 * habit.density)
    spread = r.uniform(1.26, tau)
    angles = (
        np.linspace(-0.5 * spread, 0.5 * spread, count) + r.uniform(0, tau) + r.uniform(-0.24, 0.24, count)
    )
    radius = 54 + habit.reach * 56
    goals = polar(angles) * r.uniform(radius * 0.83, radius * 1.50, (count, 1)) + p.origin
    goals = np.clip(goals, [51, 51], [334, 319])
    weight = r.uniform(0.45, 1.6, count)
    weight[np.argmin(goals[:, 1])] *= 1.32
    clouds = [spline(trunk, 6)]
    widths = [width]
    tangents = [axis]
    levels = [level]
    joins = []
    picked = []
    for j in range(round(1 + 7 * habit.density)):
        pts = np.concatenate(clouds)
        host = np.repeat(np.arange(len(clouds)), [len(c) for c in clouds])
        distance = norm(goals[:, None, :] - pts) - np.asarray(widths)[host]
        nearest = distance.argmin(1)
        gap = distance[np.arange(count), nearest]
        scores = weight * np.clip(gap - 11, 0, 93)
        if scores.max() < 1:
            break
        goal = int(scores.argmax())
        i = nearest[goal]
        root, owner = pts[i], host[i]
        dest = goals[goal]
        d = unit(dest - root)
        normal = turn(tangents[owner])
        normal = normal * np.sign(normal @ d)
        if abs(normal @ d) > 0.47:
            d = unit(0.46 * d + 0.54 * normal)
        target = root + d * norm(dest - root)
        child_w = max(14.5, min(widths[owner] * r.uniform(0.56, 1.08), r.uniform(21, 34)))
        reach = norm(target - root)
        lvl = int(np.clip(levels[owner] + r.choice([-2, -1, -1, 0, 1]), 1, 4))
        path = bowed(root - d * 7, target, r.uniform(-0.15, 0.16) * reach)
        habit.ridge(path, child_w, lvl, scale=0.91, tags=("bough",))
        joins.append((root, d, owner, target))
        clouds.append(spline(path, 6))
        widths.append(child_w)
        tangents.append(d)
        levels.append(lvl)
        weight[goal] = 0
        picked.append(goal)
    used = []
    # A point can thicken at a branching event. A low shed may have none.
    if r.random() < 0.36 + 0.65 * habit.uplift:
        candidates = []
        for root, d, owner, _ in joins or [(center, turn(axis), 0, center)]:
            for v in (turn(d), -turn(d)):
                pt = root + (v * 0.47 - d * 0.63) * widths[owner]
                candidates.append((pt[1] * 0.7 + abs(pt[0] - 192) * 0.57 + r.uniform(-24, 24), pt))
        anchor = max(candidates, key=lambda t: t[0])[1]
        rad = r.uniform(0.61, 1.04) * width
        habit.peak(anchor, rad, level + int(r.integers(1, 4)), high=True)
        used.append(anchor)
    for j in r.permutation(len(joins))[: round(0.8 + habit.density * 3)]:
        _, d, _, target = joins[j]
        pos = target + turn(d) * widths[j + 1] * r.choice([-0.68, 0.69]) - d * r.uniform(0.0, 10.0)
        if any(norm(pt - pos) < 53 for pt in used) or norm(pos - p.origin) > 154:
            continue
        rad = r.uniform(11, 23)
        lvl = max(1, levels[j + 1] + int(r.integers(0, 3)))
        first = int(r.choice([0, levels[j + 1] - 1]))
        habit.peak(pos, rad, lvl, first=first, tags=("oriel",))
        used.append(pos)
    p.traces.update(attractors=goals.tolist(), consumed=picked)


def court(p: Plan):
    """Offset a clearing and elevate arcs of high frontage. Open arcades from below."""
    habit = Habit(p)
    r = p.rng(101)
    width = r.uniform(17.5, 31.5)
    origin = p.origin + r.uniform([-7, -8], [7, 6])
    a = 63 + habit.reach * 58
    b = r.uniform(40.0, min(112, a * 1.23))
    rot = r.uniform(-0.79, 0.70)
    power = float(r.choice([1.83, 2.0, 2.2, 3.0, 4.4, 6.8, 12.0]))
    t0 = float(r.uniform(-2.67, -0.39))
    gap = 0.0 if r.random() < 0.245 else r.uniform(0.63, 4.07)
    wave = r.uniform(0, tau)
    amp = r.uniform(0.014, 0.094)
    level = int(np.clip(round(1 + habit.uplift * 2.1 + r.uniform(-0.63, 0.72)), 1, 4))
    axis = polar(rot)

    # Satisfy a common boundary budget once, before determining the gaps.
    def point(t):
        d = polar(t)
        v = d * (abs(d) ** power).sum() ** (-1 / power) * [a, b]
        return origin + (axis * v[0] + turn(axis) * v[1]) * (1 + amp * np.cos(3 * t + wave))

    footprint = np.array([point(t) for t in np.linspace(0, tau, 80)])
    radial = np.max(abs(footprint - origin))
    scale = min(1.0, (174 - 1.18 * width) / radial)
    a *= scale
    b *= scale
    params = dict(a=a, b=b, rot=rot, wave=wave, mouth=t0, gap=gap, amplitude=amp)
    p.trace([origin], width, level, width * habit.pitch * 0.91, "inset", power=power, field=params)
    angle0 = t0 + gap / 2
    angle1 = t0 + tau - gap / 2
    arc = np.linspace(angle0, angle1, 180)
    pts = np.asarray([point(t) for t in arc])
    distance = np.r_[0, norm(np.diff(pts, axis=0)).cumsum()]
    n = max(3, round(distance[-1] / r.uniform(74, 110)) + 1)
    fractions = np.linspace(0.0, 1.0, n)
    fractions[1:-1] += r.uniform(-0.28, 0.28, n - 2) / (n - 1)
    angles = np.interp(fractions * distance[-1], distance, arc)
    demand = np.sin(angles + rot + r.uniform(-0.9, 0.9)) * 0.41 + r.uniform(-0.48, 0.48, n) + habit.density
    high = int(demand.argmax())
    consent = r.random() < 0.68 + 0.24 * habit.uplift
    spikes = []

    def post(i):
        q = point(angles[i])
        major = i == high
        radius = r.uniform(0.91, 1.46) * width if major else r.uniform(0.57, 1.02) * width
        if any(norm(q - other) < radius + 29 for other in spikes):
            return
        lv = level + (int(r.integers(1, 4)) if major else int(r.integers(0, 3)))
        habit.peak(q, min(39, radius), lv, high=major)
        spikes.append(q)

    if consent:
        post(high)
    for i, angle in enumerate(angles):
        q = point(angle)
        if i != high and (r.random() < demand[i] * 0.75 or (gap > 0 and i == 0 and r.random() < 0.58)):
            post(i)
        if i == len(angles) - 1:
            break
        span = np.linspace(angle, angles[i + 1], 9)
        force = 0.5 * (demand[i] + demand[i + 1])
        if force > 0.51 and r.random() < 0.81:
            path = [point(t) for t in span]
            habit.ridge(
                path,
                width * r.uniform(0.71, 1.04),
                level + int(r.integers(1, 3)),
                hip=r.choice([0.0, 0.64, 1.0]),
            )
        elif r.random() < 0.29:
            v = unit(q - origin)
            habit.ridge(
                [q - v * 13, q + v * r.uniform(22, 51)], width * r.uniform(0.55, 0.94), level + 1, hip=0
            )
    p.traces["clearing"] = params

    # A continuous run of small arches, or a single high city gate through
    # a closed front. Keep the vault below the lowest possible eaves.
    def aperture(t, half, height):
        q = point(t)
        tangent = unit(point(t + 0.013) - point(t - 0.013))
        p.voids.append(
            dict(
                kind="arch",
                center=q.tolist(),
                dir=turn(tangent).tolist(),
                width=half,
                height=height,
                length=width * 1.62 + 8,
            )
        )

    if gap < 0.3:
        aperture(t0, r.uniform(12.0, 22.0), min(level * H - 6, r.uniform(29, 69)))
    if r.random() < 0.59:
        start = r.uniform(24, max(25, distance[-1] * 0.45))
        stop = min(start + r.uniform(71, distance[-1] * 0.52 + 43), distance[-1] - 24)
        spacing = r.uniform(27, 45)
        height = r.uniform(24, min(59, level * H - 6))
        for d in np.arange(start, stop, spacing):
            theta = np.interp(d, distance, arc)
            q = point(theta)
            if any(norm(q - u) < 35 for u in spikes):
                continue
            if norm(unit(q - point(theta - 0.32)) - unit(point(theta + 0.32) - q)) > 0.67:
                continue
            aperture(theta, spacing * r.uniform(0.29, 0.35), height)


def delta(p: Plan):
    """Trace iso-contours of an anisotropic height field. Saddle height controls merger."""
    habit = Habit(p)
    r = p.rng(102)
    num = 2 + round(8 * habit.density)
    angle = r.uniform(-1.37, 1.38)
    v = polar(angle)
    u = turn(v)
    # A broad drawing favours a chain of peaks over a central massif.
    ra = 43 + habit.reach * 93
    rb = r.uniform(0.27, 1.11) * ra
    sites = [p.origin + u * rb * r.uniform(-0.43, 0.56) + v * ra * r.uniform(-0.62, 0.62)]
    edges = []
    for _ in range(num - 1):
        a = r.uniform(0, tau, 57)
        radius = r.uniform(0.52, 1.14, (len(a), 1))
        opts = p.origin + radius * (v * np.cos(a[:, None]) * ra + u * np.sin(a[:, None]) * rb)
        opts = np.clip(opts, 73, 311)
        gap = norm(opts[:, None] - sites)
        dist = gap.min(1)
        merit = -abs(dist - r.uniform(48, 94)) + r.uniform(-13, 17, len(opts))
        j = merit.argmax()
        edges.append(int(gap[j].argmin()))
        sites.append(opts[j])
    height = float(r.uniform(-0.46, 0.46) + 1.94 + 3.33 * habit.uplift)
    springs = []
    basin = r.uniform(0.0, 1.0)
    for j, q in enumerate(sites):
        force = height if not j else max(1.02, r.uniform(0.31, 1.0) * height)
        border = min(*q, *(384 - q)) - 17
        width = r.uniform(24.0, 41.0) if j else r.uniform(32, 54)
        major = min(width * r.uniform(0.77, 1.64), border * 0.54)
        width = min(width, border * 0.54)
        axis = angle + r.uniform(-0.65, 0.65)
        power = r.choice([2.0, 2.0, 2.8, 6.0, 10.0])
        drift = habit.wind * habit.lean * width * 0.39 + r.uniform(-0.15, 0.15, 2) * width
        springs.append(
            dict(
                xy=q.tolist(),
                width=width,
                length=major,
                angle=axis,
                height=force,
                power=power,
                drift=drift.tolist(),
                exponent=r.uniform(1.37, 3.33),
            )
        )
    # Only the bottom contour receives a watershed join. The upper storeys
    # can fall apart into islands, with elongated valleys in between.
    last = max(1, round(height))
    strata = p.rng(709)
    terrace_bias = strata.uniform(0.15, 0.84)
    first = 0
    for k in range(1, 1 + last):
        radius = r.uniform(24, 39)
        pitch = r.uniform(23, 37) * (0.43 + 0.39 * habit.pitch)
        eaves = r.uniform(6.0, 9.0)
        # Not every level has a setback. A two-storey face rises between
        # adjacent contours. Some roofs are genuine flat outside walks.
        if k < last and k - first == 1 and strata.random() < 0.58 and last > 2:
            continue
        walk = k < last and strata.random() < terrace_bias
        p.trace(
            [p.origin],
            radius,
            k,
            pitch * (0.83 if k < last else 1.14),
            "terrace" if walk else "shelf",
            field=dict(
                springs=springs,
                cut=0.48 if not first else k - 0.52 - 0.57 * (k - 1 - first),
                sharpness=2.0 + 3.4 * basin,
                links=edges if first == 0 else [],
                t=first / max(1, height - 1.4),
            ),
            first=first,
            eaves=4.6 if walk else eaves,
        )
        first = k
    # Integrate just a few peaks into the envelope. Some elevated contours
    # remain as sculpted roof surfaces with no axis, gable or turret.
    selected = []
    for j, ev in enumerate(springs):
        xy = sites[j] + np.asarray(ev["drift"]) * min(1, (ev["height"] - 1) / height)
        major = not j
        skip = 0.09 if major else 0.53
        if r.random() < skip or any(norm(xy - other) < 53 for other in selected):
            continue
        w = ev["width"]
        level = max(1, round(ev["height"]))
        if r.random() < (0.76 if major else 0.55):
            habit.peak(
                xy,
                w * r.uniform(0.54, 0.87),
                level + int(r.choice([0, 1, 1, 2])),
                first=max(0, level - (3 if major else 2)),
                high=major,
            )
        else:
            d = polar(ev["angle"] + r.choice([-pi / 2, 0]))
            reach = w * r.uniform(0.68, 1.23)
            habit.ridge(
                bowed(xy - d * reach, xy + d * reach, r.uniform(-0.23, 0.23) * w),
                w * r.uniform(0.51, 0.83),
                level + int(r.random() < 0.27),
                first=max(0, level - 2),
            )
        selected.append(xy)
    p.traces["springs"] = springs
    p.traces["tributaries"] = edges


def span(p: Plan):
    """Insert piers where the bank distance exceeds the span of the vaults.

    Loads on both sides are accumulated at each pier. The strongest seat
    carries the heaviest silhouette. A long unbroken vault is also possible.
    """
    habit = Habit(p)
    r = p.rng(103)
    azimuth = r.uniform(-0.69, 0.61)
    v = polar(azimuth)
    n = turn(v)
    length = 122 + habit.reach * 142 + r.uniform(-9, 14)
    amplitude = r.uniform(-0.36, 0.42) * length
    shape = r.choice([1, 1, 1, 2])
    target = r.uniform(65, 149)

    # Adaptive subdivision of a curved load line.
    def pt(t):
        return p.origin + v * (t - 0.5) * length + n * amplitude * np.sin(shape * pi * t)

    points = [0.0, 1.0]
    while len(points) < 6:
        lengths = np.array(
            [
                norm(pt(a) - pt((a + b) / 2)) + norm(pt(b) - pt((a + b) / 2))
                for a, b in zip(points, points[1:])
            ]
        )
        i = int(lengths.argmax())
        if lengths[i] < target or (points[i + 1] - points[i]) * length < 40:
            break
        t = r.uniform(0.39, 0.61)
        points.insert(i + 1, points[i] * (1 - t) + points[i + 1] * t)
    nodes = np.array([pt(t) for t in points])
    nodes[:, 1] = np.clip(nodes[:, 1], 78, 302)
    spans = norm(np.diff(nodes, axis=0))
    max_h = int(np.clip(round(1.9 + habit.uplift * 2.12 + r.uniform(-0.45, 0.51)), 2, 4))
    widths = r.uniform(15, 27, len(spans))
    heights = np.clip(np.rint((max_h + r.uniform(-1.38, 0.44, len(spans)))), 2, 4).astype(int)
    # Approximate a vault as its deck, walls and perimeter. A neighboring
    # short bay can demand more load than a longer, lighter arch.
    load = spans * (widths + heights * 9)
    pressure = np.convolve(load, [0.5, 0.5])
    pressure *= r.uniform(0.79, 1.3, len(nodes))
    chief = int(pressure.argmax())
    profile = r.choice(["round", "round", "ogive", "sail"])
    for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
        w = widths[i]
        route = unit(b - a)
        side = turn(route)
        h = int(heights[i])
        s = habit.ridge(
            [a - route * 7, b + route * 7], w, h, tags=("bridge",), hip=r.choice([0.0, 0.0, 0.86])
        )
        s.drift = (0.0, 0.0)
        s.belly = r.uniform(-1.0, 2.0)
        abut = min(r.uniform(14.0, 27.0), spans[i] * 0.23)
        clear = spans[i] - 2 * abut
        if clear > 21.0:
            p.voids.append(
                dict(
                    kind="arch",
                    center=((a + b) * 0.5).tolist(),
                    dir=side.tolist(),
                    width=clear * 0.5,
                    height=H * (h - 1) - r.uniform(2.0, 8.0),
                    length=w * 1.83 + 3,
                    profile=profile,
                )
            )
    want_peak = r.random() < 0.78
    for i, q in enumerate(nodes):
        weight = pressure[i] / pressure.max()
        joint = max(heights[max(0, i - 1) : i + 1])
        major = i == chief
        level = min(6, max(1, round(weight * 2.37 + joint + r.uniform(-1.37, 0.66))))
        foot = i == 0 or i == len(nodes) - 1
        w = 12 + weight * r.uniform(12, 23)
        if (
            (major and want_peak)
            or r.random() < 0.34 + 0.48 * habit.density
            or (not foot and abs(amplitude) > 0.24 * length)
        ):
            habit.peak(q, w, level, high=major)
        if r.random() > 0.17 + habit.density * 0.76 + 0.13 * foot:
            continue
        axis = unit(turn(nodes[min(len(nodes) - 1, i + 1)] - nodes[max(i - 1, 0)]))
        axis = unit(axis + r.uniform(-0.37, 0.38) * turn(axis))
        reach = r.uniform(54.0, 127.0)
        fraction = r.uniform(0.08, 0.92)
        a = q - axis * reach * fraction
        b = q + axis * reach * (1 - fraction)
        w = r.uniform(18.0, 36.0)
        high = max(1, min(4, level - int(r.integers(1, 4))))
        habit.ridge(bowed(a, b, r.uniform(-14, 14)), w, high, scale=0.89)
        if r.random() < 0.37 + habit.density * 0.37:
            end = a if fraction > 0.5 else b
            habit.peak(
                end + turn(axis) * w * r.uniform(-0.61, 0.7),
                w * r.uniform(0.44, 0.89),
                high + int(r.integers(0, 3)),
                first=max(0, high - int(r.integers(1, 4))),
                tags=("oriel",),
            )
    p.traces.update(supports=nodes.tolist(), loads=pressure.tolist())


def perch(p: Plan):
    """A compact roof with one dominant end. The host decides its pose."""
    r = p.rng(104)
    c = p.origin
    axis = polar(r.choice([0, np.pi / 2]) + r.uniform(-0.28, 0.28))
    transverse = turn(axis)
    size = r.uniform(0.73, 1.22)
    length = r.uniform(53, 85) * size
    width = r.uniform(24, 34) * size
    h = int(r.choice([1, 1, 2]))
    start = c - length * 0.5 * axis
    end = c + length * 0.5 * axis
    p.trace(
        bowed(start, end, r.uniform(-5.0, 6.0)),
        width,
        h,
        width * r.uniform(1.39, 2.09),
        r.choice(["sail", "sail", "bent", "gambrel"]),
        power=9.0,
        eaves=7.5,
        taper=r.uniform(-0.12, 0.12),
        twist=r.uniform(-0.87, 0.87),
    )
    other = transverse * r.choice([-1.0, 1.0])
    bias = axis * r.uniform(-0.21, 0.25) * length
    if r.random() < 0.89:
        p.trace(
            [c + bias - other * width * 0.45, c + bias + other * width * r.uniform(1.42, 2.14)],
            width * r.uniform(0.55, 0.82),
            1,
            width * r.uniform(0.85, 1.34),
            "sail",
            eaves=r.uniform(4.5, 7.5),
            twist=r.uniform(-1.0, 1.0),
        )
    if r.random() < 0.84:
        q = c + axis * r.choice([-1.0, 1.0]) * length * 0.41 - other * width * 0.76
        tip = p.load(q, width * r.uniform(0.57, 0.91), h + 1, r, tags=("high",))
        if r.random() < 0.58:
            tip.power = 2.0
    if r.random() < 0.43:
        p.load(start + other * width * 0.62, width * 0.45, h, r, kind=r.choice(["bell", "dome"]))
    p.traces["envelope_scale"] = size
