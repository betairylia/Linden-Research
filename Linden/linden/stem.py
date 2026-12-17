"""A leaning stalk that forks, arches and turns down to carry bells.

Arches are proposed against the other flowers in space. Load is passed
through every joint of the selected paths to a common root before drawing.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .arbor import Arbor
from .balance import gravity, ratio
from .volume import N, C, norm, polar, spline, unit
from .wood import moving_frame


@dataclass
class Stalks:
    tree: Arbor
    paths: list
    base: np.ndarray
    demand: np.ndarray
    original: np.ndarray
    cost: list

    def stats(self):
        t = self.tree
        return dict(
            root=t.xyz[0].round(3).tolist(),
            diameter=round(2 * t.radius[0], 1),
            root_prior=round(2 * self.base[0], 1),
            starts=[int(path[0]) for path in self.paths],
            initial=round(float(self.original.max()), 3),
            after=round(float(self.demand.max()), 3),
            worst=int(self.demand.argmax()),
            cost=np.round(self.cost, 3).tolist(),
            axis=[np.c_[t.xyz[path], t.radius[path]].round(2).tolist() for path in self.paths],
        )


def seedling(heads, rng):
    # Reserve a free bank. It has to hold a head or two cantilevered over water.
    pick = rng.uniform([105, 263], [284, 329], (1600, 2))
    center = np.average([h.center for h in heads], axis=0, weights=[h.weight for h in heads])
    target = center + rng.uniform([-95, 113], [95, 168])
    target[1] = np.clip(target[1], 292, 321)
    cost = norm(pick - target) * 0.42 + norm(pick - center) * 0.2
    cost += np.maximum(0, norm(pick - C) - 141.0) ** 2
    for h in heads:
        d = norm(h.center - pick) - max(h.skirt, h.deck)
        cost += np.maximum(0, 41.0 - d) ** 2
    cost -= np.minimum(abs((pick - heads[0].center) @ polar(0.28)), 83.0) * 0.47
    return np.r_[pick[cost.argmin()], 11.0]


def cubic(a, b, c, d, n=17):
    t = np.linspace(0.0, 1.0, n)[None, :, None]
    u = 1.0 - t
    return u**3 * a[:, None] + 3 * u**2 * t * b[:, None] + 3 * u * t**2 * c[:, None] + t**3 * d[:, None]


def proposals(h, starts, signed, rng):
    """Joined cubics with a horizontal tangent near the crest and vertical hold."""
    count = len(starts)
    unit2 = lambda v: np.c_[-v[:, 1], v[:, 0]]
    u = unit(starts[:, :2] - h.center)
    v = unit2(u)
    angle = rng.uniform(-1.17, 1.36, count) + 0.22 * signed
    radial = u * np.cos(angle[:, None]) + v * np.sin(angle[:, None])
    side = unit2(radial)
    r = rng.uniform(67.0, 136.0, (count, 1)) + 0.24 * h.r
    peak = np.minimum(349.0, h.peak + rng.uniform(49.0, 99.0, count))
    # This point is a control *line*, not a fixed outward radial segment.
    crown = np.c_[h.center + radial * (r * rng.uniform(0.31, 0.67, (count, 1))), peak]
    end = np.broadcast_to(h.grip, (count, 3))
    slope = crown[:, 2] - starts[:, 2]
    # A lateral opens outward from its parent. The main culm rolls at its waist.
    waist = h.center + radial * r
    sideways = side * rng.uniform(-1.0, 1.0, (count, 1))
    f = rng.uniform(0.16, 0.48, (count, 1))
    shoulder = starts[:, :2] + (waist - starts[:, :2]) * f + sideways * slope[:, None] * 0.55
    a = np.c_[shoulder, starts[:, 2] + slope * rng.uniform(0.15, 0.67, count)]
    b = np.c_[waist + sideways * 18.0, peak]
    # Some stems roll away from the quickest diagonal into open sky.
    if h.name > 0:
        free = np.arange(count) % 2 == 0
        tangent = unit(end[:, :2] - starts[:, :2])
        chord = norm(end[:, :2] - starts[:, :2])
        bow = np.maximum(51.0, chord * rng.uniform(0.39, 0.78, count))
        bend = unit2(tangent) * bow[:, None] * rng.choice([-1.0, 1.0], (count, 1))
        b[free, :2] = h.center + bend[free] - 0.22 * tangent[free] * bow[free, None]
        crown[free, :2] = h.center + 0.56 * bend[free]
        a[free, :2] += bend[free] * 0.52
    c = crown - (b - crown) * rng.uniform(0.48, 1.07, (count, 1))
    c[:, :2] = c[:, :2] * 0.73 + end[:, :2] * 0.27
    d = end.copy()
    d[:, 2] += rng.uniform(0.40, 0.92, count) * (peak - end[:, 2])
    d[:, :2] += sideways * 4.3
    u = cubic(starts, a, b, crown, n=43)
    if h.name > 0:
        # A longer lateral may first spread low along the bank. Give the shoot
        # a second interval to rise after it has cleared the heavy trunk.
        rng2 = np.random.default_rng(rng.integers(0, 2**32))
        k = np.arange(count) % 5 == 1
        lateral = rng2.uniform(-1.4, 1.4, count)
        spread = polar(lateral) * rng2.choice([-1.0, 1.0], (count, 1))
        attitude = rng2.uniform(64.0, 126.0, (count, 1))
        base = h.center + spread * attitude
        foot = 0.13 * starts[:, :2] + 0.87 * base
        split = np.c_[foot, starts[:, 2] + rng2.uniform(0.08, 0.49, count) * slope]
        velocity = unit(split - starts)
        velocity[:, 2] += 0.84
        tangent = unit(velocity) * rng2.uniform(31.0, 76.0, (count, 1))
        extend = (starts + split) * 0.5
        extend[:, :2] += rng2.uniform(-124.0, 124.0, (count, 2))
        extend[:, 2] = np.maximum(9.0, extend[:, 2] - rng2.uniform(2.0, 45.0, count))
        b[k, :2] = (h.center + spread * attitude * 1.41)[k]
        crown[k, :2] = (h.center + spread * attitude * 0.71)[k]
        c[k, :2] = (h.center + spread * attitude * 0.13)[k]
        u[k, :19] = cubic(starts[k], extend[k], (split - tangent)[k], split[k], n=19)
        u[k, 18:] = cubic(split[k], (split + tangent)[k], b[k], crown[k], n=25)
    v = cubic(crown, c, d, end, n=19)
    return np.concatenate([u, v[:, 1:]], axis=1)


def pick_path(h, heads, main, base, rng, occupied):
    count = 1270
    if main is None:
        ix = np.zeros(count, int)
        starts = np.broadcast_to(base, (count, 3))
    else:
        valid = np.flatnonzero((main[:, 2] > 24.0) & (main[:, 2] < min(h.peak - 36, 137)))
        if not len(valid):
            valid = [0]
        ix = rng.choice(valid, count)
        starts = main[ix]
    signed = 2 * (rng.uniform() > 0.5) - 1
    path = proposals(h, starts, signed, rng)
    tube = np.interp(
        np.linspace(0, 1, path.shape[1]),
        [0, 0.62, 0.78, 0.92, 1],
        [26 if main is None else 21, 19.0, 16.0, 8.0, 6.0],
    )
    clearance = np.minimum(path[:, :, :2], N - 1 - path[:, :, :2]).min(axis=2)
    loss = np.max(np.maximum(tube + 8.0 - clearance, 0), axis=1) ** 2
    loss += np.maximum(0.0, 21.0 - path[:, 10:, 2].min(axis=1)) ** 2 * 0.87
    for other in heads:
        d = norm(path[:, :, :2] - other.center)
        z = path[:, :, 2]
        # Approximate the broad outer-whorl envelope more closely near the grip.
        percent = np.clip((z - other.eave - 14.0) / max(10.0, other.rise), 0.0, 1.0)
        rim = other.skirt * 1.16 * (1.0 - 0.47 * percent**1.2)
        width = np.where(z < other.eave - 20, other.deck + 3.0, rim)
        top = np.where(d < other.deck + 3.0, other.peak + 10.0, other.peak + 0.5)
        gap = np.maximum.reduce([d - width, z - top, other.z - 26.0 - z])
        below = np.maximum(tube + 7.0 - gap, 0.0)
        if h is other:
            below[:, -9:] = 0.0
        loss += np.max(below, axis=1) ** 2
        # A crossing in front of a facade matters even with ample 3-D clearance.
        for yaw, penalty in ((0.29, 1.0), (-0.07, 0.25), (0.67, 0.25)):
            horizontal = (path[:, :, :2] - other.center) @ polar(yaw)
            rear = (path[:, :, :2] - other.center) @ polar(yaw + pi * 0.5)
            height = z + 0.303 * rear
            front = np.maximum.reduce(
                [
                    np.abs(horizontal) - other.r * 1.16,
                    height - other.eave - other.rise * 0.34,
                    other.z - 8.0 - height,
                    rear,
                ]
            )
            if h is other:
                front[:, -10:] = 100.0
            loss += penalty * 0.23 * np.maximum(0.0, tube + 8.0 - front).max(axis=1) ** 2
    # Avoid nearly coincident side shoots, stiff lines and tight hairpin turns.
    diff = np.diff(path, axis=1)
    lengths = norm(diff)
    arc = lengths.sum(axis=1)
    curves = norm(np.diff(unit(diff), axis=1))
    bend = np.max(curves / (0.2 + 0.5 * (lengths[:, 1:] + lengths[:, :-1])), axis=1)
    loss += np.maximum(0, bend - 0.042) ** 1.6 * 1620 + np.maximum(0, curves.max(axis=1) - 0.35) * 19
    loss += 0.045 * arc
    # A bend can look like a clipped elbow if the viewer sees the arc edge-on.
    side = path[:, :, :2] @ polar(0.29)
    line = np.stack([side, path[:, :, 2] + 0.305 * (path[:, :, :2] @ polar(0.29 + pi * 0.5))], axis=2)
    sweep = np.diff(line, axis=1)
    turn = norm(np.diff(unit(sweep), axis=1))
    loss += np.maximum(0.0, turn[:, 4:].max(axis=1) - 0.43) * 53.0
    loss += 0.026 * np.maximum(0.0, 43.0 - np.abs(side[:, -1] - side[:, -18])) ** 2
    speed = norm(sweep)
    bend2 = (turn / (0.5 * (speed[:, 1:] + speed[:, :-1]) + 0.25))[:, 4:]
    loss += np.maximum(0.0, bend2.max(axis=1) - 0.036) ** 1.26 * 306.0
    view_span = side[:, 0] - side[:, -1]
    turnaway = (side[:, 42] - side[:, -1]) * np.sign(view_span)
    deviation = norm(line[:, 23] - 0.47 * line[:, 0] - 0.53 * line[:, 42])
    loss += np.maximum(0.0, 18.0 - deviation) ** 2 * 0.091
    loss += np.maximum(0.0, 43.0 - np.abs(turnaway)) * 0.17
    # Prefer a long, rounded rise to a triangular cusp in projection.
    neck = side[:, 42] - side[:, -1]
    roundness = (side[:, 31] - side[:, 42]) * np.sign(neck)
    loss += np.maximum(0.0, 12.0 - roundness) ** 1.4 * 0.71
    if occupied:
        old = cKDTree(np.vstack(occupied))
        sep = old.query(path[:, 10::2])[0]
        loss += np.maximum(0.0, 37.0 - sep[:, -10:]).max(axis=1) ** 2 * 0.13
        loss += np.maximum(0.0, 26.0 - sep).mean(axis=1) * 2.0
    # Reward open negative space around the bell as seen from the front.
    lateral = (path[:, :30, :2] - h.center) @ polar(0.29)
    clear = np.minimum(h.skirt + 41, np.abs(lateral))
    loss += np.mean(h.skirt + 41 - clear, axis=1) * 0.21
    loss += np.maximum(0.0, np.abs(lateral[:, 11] - lateral[:, 24]) - 124.0) * 0.37
    v = loss.argmin()
    return int(ix[v]), spline(path[v], 5.0), float(loss[v])


def forces(t, heads, radius, scale=1.0):
    """Pass all suspended weights and signed first moments through actual forks."""
    loads = np.zeros_like(radius)
    first = np.zeros((len(radius), 2))
    for i, h in zip(t.tips, heads):
        loads[i] = scale * h.weight
        first[i] = loads[i] * h.mass_center[:2]
    for i in range(len(loads) - 1, 0, -1):
        j = t.parent[i]
        loads[j] += loads[i]
        first[j] += first[i]
    own, self_arm = gravity(t, radius)
    weight = loads + own
    bend = norm(first + self_arm - t.xyz[:, :2] * weight[:, None])
    return ratio(weight, bend, radius)


def react(t, heads, paths, scale=1.0):
    """Thicken *upstream* of high moments. Keep a minimum living stalk at each tip."""
    base = t.radius.copy()
    original = forces(t, heads, base, scale)
    for _ in range(5):
        demand = forces(t, heads, t.radius, scale)
        t.radius *= np.maximum(1.0, demand / 0.84) ** 0.365
        for path in paths[::-1]:
            # Avoid a change of diameter faster than 1/5 at a socket.
            r = t.radius[path].copy()
            for j in range(len(r) - 2, -1, -1):
                r[j] = max(r[j], r[j + 1] * 0.996)
            # Each daughter can depart narrower than the common base.
            for j in range(2, len(r)):
                r[j] = max(r[j], r[j - 1] - 0.86)
            t.radius[path] = r
    return base, original, forces(t, heads, t.radius, scale)


def branch(heads, seed, scale=1.0):
    rng = np.random.default_rng([seed, 1214])
    base = seedling(heads, rng)
    paths = []
    costs = []
    centers = [base]
    parent = [0]
    prior = [12.0]
    occupied = []
    main = None
    for h in heads:
        saddle, path, cost = pick_path(h, heads, main, base, rng, occupied)
        if main is None:
            main = path
        occupied.append(path)
        costs.append(cost)
        start = len(centers)
        span = np.arange(start, start + len(path) - 1)
        indices = np.r_[saddle, span]
        paths.append(indices)
        centers.extend(path[1:])
        parent.extend(indices[:-1])
        prior.extend(np.linspace(11.4 if h.name == 0 else 8.4, 4.7, len(span)))
    t = Arbor(
        np.array(centers),
        np.array(parent),
        np.array(prior),
        np.array([p[-1] for p in paths]),
        seed,
        "pendant",
    )
    base, original, after = react(t, heads, paths, scale)
    return Stalks(t, paths, base, after, original, costs)


def flutes(w, path, radius, rng, rich=True):
    """Run the fibers continuously through bends using a transported frame."""
    coords = spline(np.c_[path, radius], 1.35)
    p = coords[:, :3]
    r = coords[:, 3].clip(1)
    w.scatter(p, r * 0.927, 162)
    u, v = moving_frame(p)
    turn = rng.uniform(-0.012, 0.021) * np.arange(len(p)) + rng.uniform(-pi, pi)
    n = 9 if rich else 6
    for i in range(n):
        a = tau * i / n + turn
        direction = np.sin(a)[:, None] * u + np.cos(a)[:, None] * v
        fiber = p + (r * 0.749)[:, None] * direction
        w.scatter(fiber, np.maximum(1.08, r * 0.242), [163, 164, 163, 162, 163, 163, 164, 162, 163][i])
        if i % 3 == 0 and rich:
            w.scatter(p + (r * 0.979)[:, None] * direction, np.maximum(1.07, 0.066 * r), 165)


def relax(tree, heads, canvas, scale=1.0):
    """Give the loaded stem clearance around the realized roof and rail lips.

    Apply smooth local offsets, fixed at the root and at the grasp. Each
    change in lever arms requires another pass of the load model.
    """
    t = tree.tree
    before = t.xyz.copy()
    coarse = np.nonzero(canvas.a)
    # Bin occupancy in small cubes. Search against their centers with an
    # extra two voxels of margin for the farthest corner.
    bins = N // 3
    index = np.unique((coarse[0] // 3 * bins + coarse[1] // 3) * bins + coarse[2] // 3)
    points = 3.0 * np.array(np.unravel_index(index, (bins,) * 3)).T + 1.0
    body = cKDTree(points)
    positions = t.xyz
    for _ in range(14):
        d, i = body.query(positions)
        extra = np.maximum(0.0, t.radius * 1.04 + 6.0 - d)
        for h in heads:
            extra[norm(positions - h.grip) < 19.0] = 0.0
        if extra.max() < 0.24:
            break
        gradient = unit(positions - points[i]) * extra[:, None]
        for path in tree.paths:
            # Smooth at the scale of an internode group. A moved saddle is
            # already shared by its daughters so each path updates only once.
            grad = gaussian_filter1d(gradient[path], 3.0, axis=0)
            taper = np.clip(np.minimum(np.arange(len(path)), np.arange(len(path))[::-1]) / 5.0, 0.0, 1.0)
            positions[path] += taper[:, None] * 1.44 * grad
        t.radius[:] = tree.base
        _, tree.original, tree.demand = react(t, heads, tree.paths, scale)
    return round(float(norm(t.xyz - before).max()), 3)


def bear(b, heads, scale=1.0):
    """Join the stalk to each sepal. Record every contact outside the sockets."""
    tree = branch(heads, b.plan.seed, scale)
    shift = relax(tree, heads, b.canvas, scale)
    t = tree.tree
    rng = b.plan.rng(1215)
    w = type(b.canvas)()
    for indices in tree.paths:
        flutes(w, t.xyz[indices], t.radius[indices], rng)
    w.a[:, :, :5] = 0  # The root ends inside the silt.
    h = b.canvas.a
    occupied = w.a > 0
    x, y, z = np.nonzero(occupied & (h > 0))
    contact = np.c_[x, y, z]
    sockets = np.zeros(len(x), bool)
    joints = []
    for head in heads:
        inside = norm(contact - head.grip) < max(18.0, head.r * 0.48)
        sockets |= inside
        joints.append(int(inside.sum()))
    b.details["stems"] = {**tree.stats(), "intrusion": int(sum(~sockets)), "gripped": joints, "shift": shift}
    np.copyto(h, w.a, where=occupied)
    return tree
