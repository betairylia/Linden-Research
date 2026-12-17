"""A tree prior independent of architecture.

A cloud of potential shoots competes for the current population of buds.
Node IDs are in birth order. This also gives a topological order for transporting
a point load from a small fork to its parent. No shelf or platform coordinates
are present in the prior.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.spatial import cKDTree

from .volume import C, N, norm, unit, polar, Canvas, spline
from .wood import moving_frame


@dataclass(frozen=True)
class Habit:
    spread: float
    depth: float
    first: float
    reach: float
    step: float
    leader: float
    upward: float
    terminal: float
    girth: float
    wind: float


HABITS = {
    "oak": Habit(143, 123, 76, 123, 8.8, 0.31, 0.17, 1.59, 31, 10),
    "crown": Habit(146, 116, 94, 99, 8.4, 0.41, 0.22, 1.63, 35, 15),
    "lean": Habit(139, 106, 47, 99, 8.3, 0.38, 0.08, 1.41, 23, 111),
    "elm": Habit(95, 84, 58, 153, 7.6, 0.54, 0.36, 1.55, 19, 8),
    "old": Habit(159, 143, 50, 136, 8.4, 0.26, 0.16, 1.59, 38, 36),
}


@dataclass
class Arbor:
    xyz: np.ndarray
    parent: np.ndarray
    radius: np.ndarray
    tips: np.ndarray
    seed: int
    habit: str

    def lengths(self):
        d = norm(self.xyz - self.xyz[self.parent])
        d[0] = 0.0
        return d

    def main_child(self):
        branch = np.full(len(self.parent), -1, int)
        for j in range(1, len(self.parent)):
            p = self.parent[j]
            if branch[p] == -1 or self.radius[j] > self.radius[branch[p]]:
                branch[p] = j
        return branch

    def axes(self):
        leader = self.main_child()
        starts = [0] + [j for j in range(1, len(self.xyz)) if leader[self.parent[j]] != j]
        for j in starts:
            part = [self.parent[j]] if j else []
            while j != -1:
                part.append(j)
                j = leader[j]
            yield np.asarray(part, int)

    def records(self):
        return dict(
            seed=self.seed,
            habit=self.habit,
            parent=self.parent.tolist(),
            xyz=np.round(self.xyz, 2).tolist(),
            radius=self.radius.round(3).tolist(),
        )


def space(habit, seed, count=3900):
    """A broad species envelope with sparse margins, gaps and competing lobes."""
    h = HABITS[habit]
    rng = np.random.default_rng([seed, 790])
    center = np.array([C, C, rng.uniform(219, 241.0)])
    center[:2] += rng.uniform(-10, 10, 2)
    theta = rng.uniform(-0.86, 0.86)
    d = polar(theta)
    side = np.array([-d[1], d[0]])
    wind = d * h.wind * rng.choice([-1.0, 1.0])
    root = np.array([*(center[:2] - wind * 0.69), 14.0])
    bare = h.first * rng.uniform(0.78, 1.23)
    # Scatter uneven peripheral light pockets as well as the inner dome.
    k = int(rng.integers(9, 15))
    angles = np.arange(k) * tau / k + rng.uniform(-0.31, 0.31, k)
    r = rng.uniform(0.64, 1.02, k)
    heights = rng.uniform(-0.62, 0.43, k)
    lumps = np.c_[np.cos(angles) * r, np.sin(angles) * r, heights]
    lumps = np.vstack([lumps, [[0, 0, 0.59], [0.26, 0.11, 0.69], [-0.31, 0.23, 0.58]]])
    radius = rng.uniform(0.26, 0.46, (len(lumps), 3))
    radius[:, 2] *= 0.85
    quant = rng.random(len(lumps)) + 0.25
    ix = rng.choice(len(lumps), count * 2, p=quant / quant.sum())
    bias = np.array([0, 0, 0.043])
    samples = lumps[ix] + unit(rng.normal(size=(len(ix), 3))) * radius[ix] * rng.random((len(ix), 1)) ** 0.39
    x, y, z = samples.T
    xy = (
        center[:2]
        + h.spread * x[:, None] * d
        + h.depth * y[:, None] * side
        + (z[:, None] + 0.18) * wind * 0.48
    )
    positions = np.c_[xy, center[2] + h.reach * z]
    dome = norm((samples - bias) * [0.856, 0.886, 0.94])
    ok = (dome < 1.02) & (positions[:, 2] > bare + 31) & (positions.min(1) > 24) & (positions.max(1) < N - 31)
    return root, bare, positions[ok][:count], wind


def colonize(root, bare, cloud, wind, seed, habit="oak", limit=2200, staged=True):
    """One eligible bud per parent per turn. The next turn reallocates light."""
    h = HABITS[habit]
    rng = np.random.default_rng([seed, 791])
    xyz = np.empty((limit, 3))
    par = np.zeros(limit, np.int32)
    direction = np.zeros((limit, 3))
    degree = np.zeros(limit, np.int32)
    xyz[0] = root
    direction[0] = [0, 0, 1]
    n = 1
    # Formative shoot, with persistent bend and a gradual return to vertical.
    drift = polar(rng.uniform(0, tau)) * 0.38
    while xyz[n - 1, 2] < bare:
        drift = 0.84 * drift + rng.normal(0, 0.102, 2)
        d = unit(np.r_[drift + wind * 0.004, 1.0])
        xyz[n] = xyz[n - 1] + h.step * d
        par[n] = n - 1
        degree[n - 1] += 1
        direction[n] = d
        n += 1
    anchor = n - 1
    targets = cloud.copy()
    active_start = anchor
    if staged:
        coarse = [targets[np.argmax(targets[:, 2])]]
        distance = norm(targets - coarse[0])
        for _ in range(16):
            k = int(distance.argmax())
            coarse.append(targets[k])
            distance = np.minimum(distance, norm(targets - targets[k]))
        targets = np.array(coarse)
    failed = np.zeros(limit, np.int8)
    for step in range(87):
        if staged and (step >= 26 or len(targets) < 2):
            staged = False
            active_start = anchor
            failed[:] = 0
            targets = cloud.copy()
        if len(targets) == 0 or n >= limit:
            break
        real = cKDTree(xyz[:n])
        dist, closest = real.query(targets)
        alive = dist > h.step * h.terminal
        targets = targets[alive]
        dist, closest = dist[alive], closest[alive]
        if len(targets) == 0:
            if staged:
                continue
            break
        # The same node can sprout in a second direction once the first shoot
        # has removed the points ahead. Limit the number of coincident forks.
        eligible = np.flatnonzero((np.arange(n) >= active_start) & (degree[:n] < 3) & (failed[:n] < 2))
        if not len(eligible):
            if staged:
                continue
            break
        dist, bud = cKDTree(xyz[eligible]).query(targets)
        local = dist < h.step * (19.5 if staged else 11.4)
        if not local.any():
            local = dist < dist.min() + 80
        buds = eligible[bud[local]]
        vectors = unit(targets[local] - xyz[buds])
        pulling = np.zeros((n, 3))
        np.add.at(pulling, buds, vectors)
        parents = np.flatnonzero(norm(pulling) > 0.35)
        if not len(parents):
            failed[buds] += 1
            continue
        pull = unit(pulling[parents])
        count = np.bincount(buds, minlength=n)[parents]
        # A broad cone of light demand has more than one useful direction.
        # Follow one lobe first to leave the other for a competing lateral bud.
        if staged:
            for j in np.flatnonzero((count > 2) & (norm(pulling[parents]) < count * 0.88)):
                vectors_j = vectors[buds == parents[j]]
                axis = vectors_j[np.argmin(vectors_j @ pull[j])]
                members = vectors_j @ axis > 0.60
                pull[j] = unit(0.85 * vectors_j[members].mean(0) + 0.15 * pull[j])
        # Inertial extension and upward tropism are weaker on a lateral bud.
        keep = np.where(degree[parents] == 0, h.leader, h.leader * 0.43)[:, None]
        jitter = rng.normal(size=pull.shape) * 0.106
        upward = np.array([wind[0] * 0.0016, wind[1] * 0.0016, h.upward])
        d = unit(pull + direction[parents] * keep + upward + jitter)
        delta = h.step * rng.uniform(0.86, 1.19, len(d))[:, None] * d
        trial = xyz[parents] + delta
        clear = real.query(trial)[0] > h.step * 0.74
        clear &= (d * direction[parents]).sum(1) > -0.57
        clear &= (trial.min(1) > 24) & (trial.max(1) < N - 28)
        failed[parents[~clear]] += 1
        if not clear.any():
            continue
        ii = np.flatnonzero(clear)
        ii = ii[np.argsort(-count[ii], kind="stable")]
        if len(ii) > 1:
            pairs = cKDTree(trial[ii]).query_pairs(h.step * 0.73, output_type="ndarray")
            if len(pairs):
                ii = np.delete(ii, np.unique(pairs.max(axis=1)))
        ii = ii[: limit - n]
        stop = n + len(ii)
        xyz[n:stop] = trial[ii]
        par[n:stop] = parents[ii]
        direction[n:stop] = d[ii]
        degree[parents[ii]] += 1
        n = stop
    xyz = xyz[:n].copy()
    par = par[:n].copy()
    tips = np.flatnonzero(degree[:n] == 0)
    # The two neighbor averages below are weighted by distal conductive area.
    weight = np.zeros(n)
    weight[tips] = rng.uniform(0.68, 1.32, len(tips))
    for i in range(n - 1, 0, -1):
        weight[par[i]] += weight[i] + 0.018
    diameter = (weight / weight[0]) ** 0.569 * h.girth
    diameter *= 1.0 + 0.22 * np.exp(-np.maximum(xyz[:, 2] - root[2], 0) / 25.0)
    for _ in range(2):
        acc = np.zeros_like(xyz)
        w = np.zeros(n)
        np.add.at(acc, par[1:], xyz[1:] * weight[1:, None])
        np.add.at(w, par[1:], weight[1:])
        mid = (xyz[par] + acc / np.maximum(w, 0.001)[:, None]) * 0.5
        smooth = degree[:n] > 0
        smooth[0] = False
        xyz[smooth] = xyz[smooth] * 0.42 + mid[smooth] * 0.58
    return Arbor(xyz, par, diameter, tips, seed, habit)


def natural(seed, habit="oak"):
    root, bare, cloud, wind = space(habit, seed)
    return colonize(root, bare, cloud, wind, seed, habit)


def rootlets(w, tree, radii, rng, scale=1.0):
    axis = next(tree.axes())
    origin = tree.xyz[0]
    for j in range(9):
        d = polar(j * tau / 9 + rng.uniform(-0.23, 0.23))
        n = np.array([-d[1], d[0]])
        run = rng.uniform(1.94, 3.42) * radii[0] * scale
        p = origin[:2]
        off = rng.uniform(-0.18, 0.18) * run
        node = tree.xyz[axis[min(len(axis) - 1, int(rng.integers(2, 7)))]]
        target = np.clip(p + d * run + n * off, 12, N - 12)
        q = [
            node,
            [*(p + d * run * 0.24), 26.0],
            [*(p + d * run * 0.49 + n * off), 16],
            [*(target - d * run * 0.22 - n * off), 10],
            [*target, 6.0],
        ]
        r = radii[0] * rng.uniform(0.23, 0.38)
        w.tube(q, [r, r * 0.95, r * 0.57, r * 0.34, 1.2], 162 + j % 4)
        pts = spline(q, 3.0)
        for k in range(2):
            tip = np.clip(target + n * rng.choice([-1.0, 1.0]) * rng.uniform(19, 39) + d * 7, 11, N - 11)
            w.tube(
                [
                    pts[len(pts) * (2 + k) // 5],
                    [*(0.51 * tip + 0.49 * pts[len(pts) * (2 + k) // 5, :2]), 9],
                    [*tip, 6],
                ],
                (r * 0.33, 2.3, 1.04),
                163,
            )


def lignify(tree, radii=None, roots=True, root_scale=1.0):
    """Sweep tapering heartwood and corrugated ribbons along each dominant axis."""
    w = Canvas()
    rng = np.random.default_rng([tree.seed, 792])
    r = tree.radius if radii is None else np.asarray(radii)
    if roots:
        rootlets(w, tree, r, rng, root_scale)
    axes = list(tree.axes())
    thin = []
    for branch in axes:
        pts = tree.xyz[branch]
        rad = r[branch].copy()
        if branch[0] != 0:
            rad[0] = min(rad[0], rad[1] * 1.27 + 0.28)
        if rad.max() < 3.45:
            for a, b, x, y in zip(pts, pts[1:], rad, rad[1:]):
                thin.append([*a, *b, x, y])
            continue
        tube = spline(np.c_[pts, rad], 1.17)
        path = tube[:, :3]
        radius = np.maximum(tube[:, 3], 1.03)
        dist = np.r_[0, norm(np.diff(path, axis=0)).cumsum()]
        r0 = radius[0]
        radius *= 1.0 + 0.025 * np.sin(0.18 * dist + branch[0]) + 0.038 * np.sin(0.067 * dist)
        w.scatter(path, radius, int(rng.choice([162, 163, 163, 164])))
        if r0 < 4:
            continue
        n, s = moving_frame(path)
        # Long, shallow irregular ridges follow the grain. No prescribed helix.
        ribs = int(np.clip(1.3 * np.sqrt(r0) * 1.82, 5, 14))
        yaw = rng.uniform(-0.013, 0.013)
        for j in range(ribs):
            phase = rng.uniform(0, tau)
            theta = (j * tau / ribs + dist * yaw + 0.091 * np.sin(phase + dist * 0.088))[:, None]
            d = n * np.cos(theta) + s * np.sin(theta)
            q = path + d * radius[:, None] * (0.891 + 0.041 * np.sin(phase + dist * 0.051))[:, None]
            girth = radius * (0.192 + 0.036 * np.cos(phase + dist * 0.15))
            ok = girth > 0.85
            w.scatter(q[ok], girth[ok], rng.choice([162, 163, 164, 164, 165]))
            green = (girth > 1.75) & (d[:, 2] > 0.56) & (np.sin(0.12 * dist + phase) > 0.1)
            w.scatter((q + 0.65 * d * girth[:, None])[green], girth[green] * 0.65, 167 + j % 3)
    if thin:
        rows = np.array(thin)
        t = np.linspace(0, 1, 24)[None, :, None]
        kr = rows[:, None, 6:7] * (1 - t) + rows[:, None, 7:8] * t
        points = rows[:, None, :3] * (1 - t) + rows[:, None, 3:6] * t
        w.scatter(points.reshape(-1, 3), np.maximum(1.02, kr.ravel()), 164)
    return w


def leaves(w, tree, scale=1.0, *, guard=False):
    """Build ragged, directional fans of leaves around terminal buds."""
    r = np.random.default_rng([tree.seed, 793])
    ids = tree.tips
    p = tree.xyz[ids]
    direction = unit(p - tree.xyz[tree.parent[ids]])
    size = r.uniform(10.0, 18.0, len(ids)) * scale
    if guard:
        # Size both the parent spray and its outer lobes before stamping.
        room = np.minimum(p, N - 1 - p) - 2.5
        size = np.minimum(size, (room / [2.27, 2.27, 1.19]).min(1).clip(min=1.0))
    order = np.argsort(p[:, 2])
    rel = (p[:, 2] - p[:, 2].min()) / max(1, np.ptp(p[:, 2]))
    shade = 170 + np.clip(np.rint(3.85 * rel) + r.integers(0, 2, len(p)), 0, 5)
    # The lower bole should remain readable through the gaps between shoots.
    a = r.uniform(0, tau, (len(p), 15))
    d = np.sqrt(r.random(a.shape))
    offset = np.stack([d * np.cos(a), d * np.sin(a), 0.4 - r.random(a.shape) * 0.66], axis=2)
    origins = p + 0.08 * size[:, None] * direction
    clusters = origins[:, None, :] + offset * size[:, None, None] * [1.02, 0.93, 0.83]
    radii = size[:, None] * r.uniform(0.31, 0.68, a.shape)
    inks = np.clip(shade[:, None] + np.rint(offset[:, :, 2] * 1.9) + r.integers(0, 2, a.shape), 170, 178)
    # Smaller tufts give a broken outline instead of a shell of smooth spheres.
    fans = clusters[:, :, None, :] + unit(r.normal(size=(*a.shape, 10, 3))) * radii[:, :, None, None] * [
        1.06,
        1.06,
        0.66,
    ]
    fr = radii[:, :, None] * r.uniform(0.26, 0.62, (*a.shape, 10))
    counts = r.integers(-1, 2, fr.shape)
    wood = w.a.copy()
    for rows, rad, col in [(clusters, radii, inks), (fans, fr, np.clip(inks[:, :, None] + counts, 170, 178))]:
        pos = rows[order].reshape(-1, 3)
        s = rad[order].ravel()
        w.scatter(pos, np.c_[s, s * 0.91, s * 0.6], col[order].ravel())
    np.copyto(w.a, wood, where=wood != 0)
    return w
