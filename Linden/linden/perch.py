"""Place a house in an independently generated tree.

The proposal kernel moves a whole drawing in continuous XY, yaw and altitude.
It reads a cheap signed-distance proxy. The chosen pose is then rebuilt at the
voxel resolution and the weight is recomputed from its actual material IDs.
"""

from __future__ import annotations

import copy
from .wood import tassels
import numpy as np
from scipy import ndimage as nd

from .volume import N, C, polar, unit, norm
from .balance import LoadPath, weigh
from .shell import raise_shell
from .terrace import veranda
from .facade import dress
from .crest import embellish
from .runs import index
from .arbor import Arbor, natural, leaves
from .cambium import fibers, flush


def light_profiles(b):
    """Skyline profiles as a function of azimuth, before a tree is selected."""
    x, y = np.nonzero(b.top)
    result = []
    for a in np.linspace(-1.66, 1.66, 43):
        u, v = polar(a)
        k = np.clip(np.rint((x - C) * u + (y - C) * v + C).astype(int), 0, N - 1)
        left = np.zeros(N)
        np.maximum.at(left, k, b.top[x, y] - b.plan.z)
        result.append(nd.maximum_filter1d(left, size=33))
    return result


def light_cut(profiles, points, pose, margin, azimuth=0.31):
    x, y, z, yaw = pose
    k = round(float(np.clip((azimuth - yaw + 1.66) * 42 / 3.32, 0.0, 42.0)))
    u, v = polar(azimuth)
    a, b = (points[:, :2] - [x, y]).T
    ahead = a * v - b * u
    col = np.clip(np.rint(a * u + b * v + C).astype(int), 0, N - 1)
    height = profiles[k][col]
    top = z + height + margin + 0.33 * ahead
    return (height > 0) & (ahead > -6) & (points[:, 2] < top) & (points[:, 2] > z - 6)


def daylight(tree, profiles, pose):
    """Thin only terminal growth inside a cone above the approach to the door."""
    shade = light_cut(profiles, tree.xyz, pose, 34.0)
    shade |= light_cut(profiles, tree.xyz, pose, 23.0, -0.11)
    keep = tree.radius >= 6.0
    keep[tree.tips] |= ~shade[tree.tips]
    for j in range(len(keep) - 1, 0, -1):
        if keep[j]:
            keep[tree.parent[j]] = True
    ids = keep.cumsum() - 1
    parents = ids[tree.parent[keep]]
    tips = ids[tree.tips[keep[tree.tips]]]
    if len(tips) < 12:
        return tree, np.ones(len(keep), bool)
    return Arbor(tree.xyz[keep], parents, tree.radius[keep], tips, tree.seed, tree.habit), keep


def pendants(w, tree, profiles, pose):
    r = np.random.default_rng([tree.seed, 797])
    pts = tree.xyz[tree.tips]
    free = ~light_cut(profiles, pts, pose, 49.0)
    free &= pts[:, 2] < 285
    tips = pts[free]
    chosen = []
    for j in r.permutation(len(tips)):
        pt = tips[j]
        if chosen and norm(np.asarray(chosen) - pt).min() < 26:
            continue
        if len(chosen) >= 23:
            break
        chosen.append(pt)
        tassels(w, pt, r, r.uniform(21, 47), count=int(r.integers(3, 7)))


def transform(pose):
    x, y, z, yaw = pose
    u, v = polar(yaw)
    R = np.array([[u, v], [-v, u]])
    shift = np.array([x, y]) - np.array([C, C]) @ R
    return R, shift


def placed(plan, pose):
    p = copy.deepcopy(plan)
    m, t = transform(pose)
    for s in p.strokes:
        s.path = (np.asarray(s.path) @ m + t).tolist()
    p.datum = round(float(pose[2]))
    return p


class Seat:
    def __init__(self, p, tree, scale=1.0):
        b = raise_shell(p)
        gate = dress(b)
        embellish(b)
        veranda(b, gate)
        self.mass = weigh(b).scale(scale)
        self.model = LoadPath(tree)
        self.tree = tree
        self.xy = tree.xyz[:, :2]
        self.z = tree.xyz[:, 2]
        self.thickness = tree.radius
        self.pressure = np.maximum(1.0, self.thickness) ** 1.6
        self.origin = tree.xyz[0, :2]
        self.local = p
        zmax = int(b.top.max() - p.z)
        self.maxheight = zmax
        # Coarse collision fields at successive sections, in local coordinates.
        self.tests = []
        for h in range(3, zmax, 10):
            shape = b.core[:, :, p.z + h]
            a = nd.distance_transform_edt(shape) - nd.distance_transform_edt(~shape)
            self.tests.append(a.astype(np.float32))
        self.field = np.stack(self.tests)
        self.aperture = light_profiles(b)
        footprint = np.any(b.core, axis=2)
        x, y = np.nonzero(footprint)
        self.hull = np.array([[x.min(), y.min()], [x.min(), y.max()], [x.max(), y.max()], [x.max(), y.min()]])
        self.duty = p.rng(671).uniform(103.0, 143.0)
        self.minimum = p.rng(669).uniform(75.0, min(103.0, self.duty))
        self.front = p.rng(672).uniform(-0.58, 0.59)
        self.reach = float(self.mass.weight**0.35 + 56)
        self.aim = self.origin + [self.front * 76, -self.reach]
        self.initial = np.r_[self.aim, self.duty, -self.front * 0.32]

    def score(self, pose, *, gravity=True, detail=False):
        m, t = transform(pose)
        z = pose[2]
        corners = self.hull @ m + t
        clearance = np.minimum(corners, N - corners)
        border = np.maximum(0.0, 35.0 - clearance)
        bounds = float(np.sum(border**2) * 0.31)
        bounds += max(0.0, z + self.maxheight - 346) ** 2 * 0.31
        local = (self.xy - t) @ m.T
        layer = ((self.z - z + 2) // 10).astype(int)
        selected = (layer >= 0) & (layer < len(self.field))
        i, j = index(local[selected])
        d = self.field[layer[selected], i, j]
        # Thick dark limbs are costly to excavate. Light twigs may pass behind
        # eaves. Occlusion is sampled in 3-D, independently from the load test.
        intrusion = np.clip(d + 0.74 * self.thickness[selected], 0.0, 24.0)
        collision = float(np.sum(self.pressure[selected] * (intrusion / 18) ** 1.4) * 0.033)
        crown = self.tree.tips
        x = local[crown, 0]
        y = local[crown, 1]
        shadow = (
            (x > self.hull[0, 0] - 8)
            & (x < self.hull[-1, 0] + 8)
            & (y < C - 12)
            & (self.z[crown] < z + self.maxheight + 10)
        )
        sun = light_cut(self.aperture, self.tree.xyz, pose, 22.0)
        strong = np.minimum(16, self.thickness[sun]) ** 1.66
        light = (
            float(np.sum(shadow)) * 0.117
            + float(np.sum(strong)) * 0.021
            + float(np.count_nonzero(sun[crown])) * 0.126
        )
        mass = self.mass.pose(m, t)
        anchors, gaps = self.model.attach(mass, z)
        evaluation = self.model.check(mass, anchors, gaps)
        footing = float(np.average(gaps**1.7, weights=mass.loads)) * 0.0044
        stress = (
            6.3 * evaluation.peak + 0.036 * gaps.max() + 14 * min(8, max(0.0, evaluation.peak - 0.88)) ** 1.34
        )
        variety = 0.5 * float(np.sum(((pose - self.initial) / [51.0, 43.0, 18.0, 0.59]) ** 2))
        prior = variety + 0.0045 * max(0.0, pose[1] - self.origin[1] + 8) ** 2
        cost = prior + collision + light + bounds + footing + (stress if gravity else 0.0)
        if not detail:
            return cost
        return dict(
            energy=round(float(cost), 4),
            prior=round(float(prior), 4),
            collision=round(collision, 4),
            light=round(light, 4),
            boundary=round(bounds, 4),
            beam=round(footing, 4),
            stress=round(float(stress), 4),
            peak=round(evaluation.peak, 4),
            pose=np.round(pose, 3).tolist(),
        )

    def search(self, seed, *, steps=370, gravity=True):
        """Metropolis random walk under a Gaussian pose prior. Save the best visit."""
        r = np.random.default_rng([seed, 674])
        first = self.initial.copy()
        pose = first.copy()
        e = self.score(pose, gravity=gravity)
        best, lowest = pose.copy(), e
        steps_taken = 0
        trace = []
        for step in range(steps):
            width = r.choice([0.36, 1.0, 2.8], p=[0.37, 0.51, 0.12])
            trial = pose + r.normal(size=4) * [12, 10, 9, 0.14] * width
            log_u = np.log(max(1.0e-12, r.random()))
            if not (self.minimum <= trial[2] <= 157 and abs(trial[3]) <= 1.3):
                continue
            cost = self.score(trial, gravity=gravity)
            if log_u < e - cost:
                pose = trial
                e = cost
                steps_taken += 1
                if cost < lowest:
                    best, lowest = trial.copy(), cost
            if step % 10 == 0:
                trace.append([step, round(float(e), 3), round(float(lowest), 3)])
        notes = dict(
            steps=steps,
            accepted=steps_taken,
            start=self.score(first, gravity=gravity, detail=True),
            best=self.score(best, gravity=gravity, detail=True),
            curve=trace,
        )
        return best, notes


def saddle(b, tree, arrival, load, radii, piers):
    """Draw the actual load connections. Flat planks can land on a curved surface."""
    w = b.canvas
    p = b.plan
    z = p.z - 5
    # A dark laminated sill follows the outline, including the undercut.
    plate = b.core[:, :, p.z + 1]
    for h, margin, ink in [(0, 5, 53), (-1, 6, 46), (-2, 6, 105), (-3, 5, 44), (-4, 3, 43)]:
        area = nd.binary_dilation(plate, iterations=margin)
        w.a[:, :, z + h][area] = ink
    links = []
    # Short joists couple neighboring supports. Only within the footprint.
    for i, seat in enumerate(load.seats):
        k = int(arrival.nodes[i])
        q = np.r_[seat, z - 2]
        joint = tree.xyz[k]
        span = norm(seat - joint[:2])
        heavy = load.loads[i]
        depth = np.clip(2.6 + (heavy * max(span, 8)) ** (1 / 3) * 0.17, 2.9, 7.2)
        if i in piers:
            # Real piers extend into a stone plinth, not a painted brace.
            q0 = np.r_[seat, 10.0]
            w.line(q, q0, depth + 1.8, 44)
            w.line(q0, q0 + [0, 0, 12], depth + 4.0, 35)
            for t in (22, z - 11):
                w.oval([*seat, t], [depth + 2.6, depth + 2.6, 2.1], 104)
            for sign in (-1, 1):
                w.line(q - [0, 0, 24], q + [sign * 16, 0, 0], depth * 0.78, 45)
            links.append([q.tolist(), q0.tolist(), "pier"])
            continue
        # Join the selected trunk section to the sill with a forked timber.
        begin = joint.copy()
        d = unit(seat - joint[:2])
        v = np.array([d[1], -d[0]])
        foot = begin.copy()
        while k > 0 and foot[2] > min(z - 24, joint[2] - min(span * 0.42, 28)):
            k = tree.parent[k]
            foot = tree.xyz[k]
        neck = np.r_[seat - d * min(9.0, span * 0.36), z - 6.0]
        # The inclined beam reaches exactly the joint to which the load
        # was assigned. A lower knee and two braces spread the visible seat.
        w.line(q, begin, depth, 44)
        w.line(q, np.r_[begin[:2], z - 3], depth * 0.87, 44)
        if span > radii[arrival.nodes[i]] + 18:
            pad = begin + (q - begin) * np.clip(
                (radii[arrival.nodes[i]] + 3) / max(1, norm(q - begin)), 0.1, 0.87
            )
            w.oval(pad, depth * 1.14, 46)
        w.tube([foot, 0.63 * foot + 0.37 * neck - [0, 0, 4], neck, q], depth, 45)
        for off in (-1.0, 1.0):
            w.line(foot * 0.46 + neck * 0.54, q + [*v * off * 7.0, 0], depth * 0.55, 46)
        w.line(q - [0, 0, 4], q + [0, 0, 1], depth * 1.12, 43)
        links.append([q.tolist(), begin.tolist(), "saddle"])
    b.details["links"] = links


def host(p):
    habit = str(p.rng(116).choice(["crown", "old", "oak"], p=[0.46, 0.26, 0.28]))
    return flush(natural(p.seed, habit))


def dock(p, *, weight=1.0, gravity=True, foliage=True, adapt=True, forced=None, order=False):
    tree = host(p)
    model = Seat(p, tree, weight)
    if forced is None:
        pose, notes = model.search(p.seed, gravity=gravity)
    else:
        pose = forced
        notes = {"forced": model.score(forced, detail=True)}
    p = placed(p, pose)
    bare = raise_shell(p, order=order)
    opening = dress(bare)
    embellish(bare)
    veranda(bare, opening)
    load = weigh(bare).scale(weight)
    before, after, radii, piers = model.model.react(load, p.z)
    del bare
    if not adapt:
        after = before
        radii = tree.radius
        piers = []
    # Keep the full crown's estimated load in the support test. Pruning below
    # only removes terminal twigs, and never removes a load-bearing joint.
    new, kept = daylight(tree, model.aperture, pose)
    trunk = fibers(new, radii[kept], root_scale=0.87)
    wood = trunk.a > 0
    exclusion = nd.maximum_filter(wood, 3)
    b = raise_shell(p, order=order, cut=exclusion)
    gate = dress(b, wood[:, :, p.z : p.z + 31].any(2))
    embellish(b)
    veranda(b, gate, wood)
    saddle(b, tree, after, load, radii, piers)
    if foliage:
        leaves(trunk, new, scale=0.94)
        pendants(trunk, new, model.aperture, pose)
    b.details["gravity"] = dict(
        weight=round(load.weight, 3),
        multiplier=weight,
        center=load.center.round(2).tolist(),
        height=round(load.height, 2),
        seats=load.seats.tolist(),
        fractions=(load.loads / load.weight).round(5).tolist(),
        before=before.summary(),
        after=after.summary(),
        added_piers=piers,
        max_growth=round(float((radii / tree.radius).max()), 4),
        search=notes,
    )
    p.traces["natural"] = tree.records()
    p.traces["natural"]["grown"] = radii.round(3).tolist()
    p.traces["natural"]["removed"] = np.flatnonzero(~kept).tolist()
    return b, gate, trunk, wood
