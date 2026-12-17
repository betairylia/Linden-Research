"""Later flushes and a cross section shaped by the limbs it serves."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from .volume import spline

from .arbor import Arbor
from .volume import N, Canvas, norm, unit, polar
from .arbor import rootlets


def flush(tree):
    """Wake lateral buds where long bare sides face a gap in the crown.

    The old tips are still present and have priority. This second generation of
    shorter shoots draws light from the gaps which the large scaffolds missed.
    It may leave dead space in the interior. Very dark places stay bare.
    """
    rng = np.random.default_rng([tree.seed, 850])
    twigs = cKDTree(tree.xyz[tree.tips])
    far = twigs.query(tree.xyz)[0]
    candidate = (tree.radius > 3.6) & (tree.radius < 23.0) & (tree.xyz[:, 2] > 103) & (far > 30)
    nodes = np.flatnonzero(candidate)
    rank = far[nodes] + rng.normal(0, 9, len(nodes))
    ids = nodes[np.argsort(-rank)]
    stems = cKDTree(tree.xyz)
    xyz = tree.xyz.tolist()
    parent = tree.parent.tolist()
    radius = tree.radius.tolist()
    used = []
    new = []
    leaf = tree.xyz[tree.tips]

    def bud(j, q, r):
        xyz.append(q.tolist())
        parent.append(j)
        radius.append(r)
        return len(parent) - 1

    for j in ids:
        if len(used) >= 29:
            break
        pos = tree.xyz[j]
        if len(used) and np.min(norm(np.array(used) - pos)) < 21.0:
            continue
        axis = unit(pos - tree.xyz[tree.parent[j]])
        ang = rng.uniform(-np.pi, np.pi) + np.arange(13) * 2.39996
        d = unit(np.c_[polar(ang), rng.uniform(-0.47, 0.82, len(ang))] + axis * 0.37)
        size = rng.uniform(28, 47) + 0.35 * tree.radius[j]
        tips = pos + d * size + [0, 0, 7.0]
        okay = (tips.min(axis=1) > 29) & (tips.max(axis=1) < N - 32) & (tips[:, 2] > 122)
        gap = twigs.query(tips)[0]
        gap = np.minimum(gap, stems.query(tips)[0] * 1.9)
        # Count a small upward cone of potential shadows at each tip.
        rays = leaf[:, None, :] - tips
        shadow = ((norm(rays[:, :, :2]) < 21 + 0.137 * rays[:, :, 2]) & (rays[:, :, 2] > 0)).sum(0)
        if new:
            okay &= np.min(norm(np.array(new)[:, None, :] - tips), axis=0) > 36.0
        okay &= (gap > 26) & (shadow < 22) & (abs(d @ axis) < 0.87)
        if not okay.any():
            continue
        quality = np.minimum(gap, 49) - 1.76 * shadow + 8 * d[:, 2] + rng.normal(0, 3, len(d))
        k = np.argmax(np.where(okay, quality, -np.inf))
        v = d[k]
        side = np.r_[v[1], -v[0], 0.0]
        knee = pos + size * (0.31 * v + rng.uniform(-0.12, 0.12) * side)
        a = bud(j, knee, 3.66)
        crotch = pos + 0.65 * v * size + [0, 0, 2.0]
        b = bud(a, crotch, 3.02)
        bud(b, tips[k], 1.85)
        for sign in (-1, 1):
            end = (
                tips[k]
                + sign * side * rng.uniform(11.0, 19.0)
                + rng.uniform(-7, 6) * v
                + [0, 0, rng.uniform(-7.0, 10.0)]
            )
            if np.min(end) < 25 or np.max(end) > N - 25:
                continue
            base = b if sign == 1 else a
            h = bud(base, np.asarray(xyz[base]) * 0.44 + end * 0.56 - [0, 0, 4.0], 2.14)
            bud(h, end, 1.36)
        used.append(pos)
        new.append(tips[k])
    parent = np.asarray(parent, int)
    radius = np.array(radius)
    next_tips = np.flatnonzero(np.bincount(parent, minlength=len(parent)) == 0)
    # Small laterals add a fraction of their sapwood to the older parent.
    add = np.zeros(len(radius))
    for i in range(len(radius) - 1, 0, -1):
        j = parent[i]
        if i >= len(tree.radius) and j < len(tree.radius):
            add[j] += radius[i] ** 2 * 0.56
        elif i < len(tree.radius):
            add[j] += add[i]
    radius = np.sqrt(radius**2 + add)
    return Arbor(np.array(xyz), parent, radius, next_tips, tree.seed, tree.habit)


def spin(v, a, b):
    """Minimal rotation mapping a child frame onto its parent's tangent."""
    n = np.cross(a, b)
    turn = np.cross(n, v)
    return v + turn + np.cross(n, turn) / max(0.01, 1 + a @ b)


def pack(points, r, steps):
    """Relax a packet in the local section. Its rim is allowed to be irregular."""
    points = points.copy()
    n = len(points)
    pitch = 1.86 * r / np.sqrt(n)
    for _ in range(steps):
        ij = cKDTree(points).query_pairs(pitch, output_type="ndarray")
        if not len(ij):
            break
        x, y = ij.T
        d = points[x] - points[y]
        move = np.zeros_like(points)
        step = d * (pitch / np.maximum(0.0001, norm(d)) - 1)[:, None] * 0.31
        np.add.at(move, x, step)
        np.add.at(move, y, -step)
        points += move
        points -= 0.18 * points.mean(0)
        rho = norm(points)
        points *= np.minimum(1.0, (0.99 * r - 0.15 * pitch) / np.maximum(0.001, rho))[:, None]
    return points


def bundles(tree, r):
    """One colored path per terminal, traced basipetally.

    Sibling packets enter the section from opposite sides. They retain a
    memory of their angular neighborhood as the section bends and narrows.
    A strand expands with the local area available to it. Only the coarse
    forks require repeated contact relaxation. The interior gets a wood core.
    """
    xyz = tree.xyz
    parent = tree.parent
    children = [[] for _ in parent]
    for j in range(1, len(parent)):
        children[parent[j]].append(j)
    tangents = unit(xyz - xyz[parent])
    tangents[0] = [0, 0, 1]
    bias = np.zeros_like(xyz)
    np.add.at(bias, parent[1:], tangents[1:] * r[1:, None] ** 2)
    tangents = unit(0.59 * tangents + 0.41 * unit(bias))
    packets = [None] * len(xyz)
    for j in range(len(parent) - 1, -1, -1):
        ks = children[j]
        if not ks:
            packets[j] = (np.array([j]), np.zeros((1, 3)))
            continue
        if len(ks) == 1 and len(packets[ks[0]][0]) == 1:
            packets[j] = packets[ks[0]]
            continue
        ids, pts = [], []
        for k in ks:
            tips, offset = packets[k]
            # Rotate into the plane and pull the center of each packet toward
            # the lateral direction of its incoming limb.
            q = spin(offset, tangents[k], tangents[j])
            toward = xyz[k] - xyz[j] + tangents[k] * 8
            d = unit(toward - (toward @ tangents[j]) * tangents[j])
            center = d * (max(0.0, r[j] - r[k]) * 0.88) if len(ks) > 1 else 0.0
            ids.append(tips)
            pts.append(q * min(1.26, max(0.82, r[j] / r[k])) + center)
        points = np.vstack(pts)
        points -= points.mean(0)
        offset = pack(points, r[j], 10 if len(ks) > 1 else 2)
        packets[j] = (np.concatenate(ids), offset)
    return packets


def fins(w, tree, r, rng, scale):
    """Buttress folds descend from separate faces of the bole."""
    axis = next(tree.axes())
    base = tree.xyz[0, :2]
    n = int(rng.integers(5, 10))
    radius = r[0]
    for j in range(n):
        d = polar(j * 6.283 / n + rng.uniform(-0.18, 0.18))
        side = np.array([d[1], -d[0]])
        lean = side * rng.uniform(-0.21, 0.21)
        a = axis[min(len(axis) - 1, int(rng.integers(4, 9)))]
        apex = tree.xyz[a]
        h = max(22.0, apex[2] * 0.6)
        heel = np.clip(base + d * radius * scale * rng.uniform(1.51, 2.3), 10, N - 11)
        spine = [
            [*(apex[:2] + (d + lean) * r[a] * 0.69), apex[2]],
            [*(base + (d + lean) * radius * 0.76), h],
            [*(base + d * radius * 1.14), 19.0],
            [*heel, 9.0],
        ]
        width = radius * rng.uniform(0.135, 0.243)
        w.tube(spine, [width, width * 1.1, width * 1.36, 2.0], int(rng.choice([162, 163, 164])))
        w.tube(
            np.array(spine) + np.r_[side * width * 0.45, 2.0],
            [width * 0.52, width * 0.79, width * 1.09, 1.8],
            164,
        )


def fibers(tree, radii=None, roots=True, root_scale=1.0):
    r = tree.radius if radii is None else radii
    rng = np.random.default_rng([tree.seed, 861])
    w = Canvas()

    xyz = tree.xyz
    par = tree.parent
    packets = bundles(tree, r)
    pigment = rng.choice([162, 163, 164, 165, 166], len(par), p=[0.045, 0.45, 0.375, 0.12, 0.01])
    heart = []

    # Rather than rotating all filaments independently at every junction,
    # follow a filament from root to tip and soften its course through forks.
    # The lower strands spread into a fluted buttress above the roots.
    phase = rng.uniform(0, 6.283)
    ends = np.flatnonzero(np.bincount(par, minlength=len(par)) == 0)
    tracts = {tip: [] for tip in ends.tolist()}
    for k, (tips, q) in enumerate(packets):
        if r[k] < 2.7 and r[par[k]] < 2.7:
            continue
        gauge = r[k] / np.sqrt(len(tips))
        h = xyz[k, 2] - xyz[0, 2]
        turn = 0.21 * np.sin(0.038 * h + phase) + 0.0021 * h
        near = q.copy()
        theta = np.arctan2(q[:, 1], q[:, 0])
        near[:, 0] = q[:, 0] * np.cos(turn) - q[:, 1] * np.sin(turn)
        near[:, 1] = q[:, 1] * np.cos(turn) + q[:, 0] * np.sin(turn)
        spread = (h < 87) * np.exp(-max(h, 0) / 30)
        flutes = np.cos(8 * theta + 0.61 * phase - 0.17 * np.sin(5 * theta))
        grow = 1 + spread * (0.067 + 0.26 * np.maximum(0, flutes)) + 0.055 * np.cos(3 * theta + 0.022 * h)
        q = q + (near * grow[:, None] - q) * np.clip((138 - h) / 65, 0, 1)
        p = xyz[k] + q
        for tip, pt in zip(tips, p):
            tracts[tip].append((*pt, gauge * 1.39))
    for j in range(1, len(par)):
        k = par[j]
        root_r = min(r[k], r[j] * 1.22 + 0.36)
        heart.append([*xyz[k], *xyz[j], root_r, r[j]])
    h = np.array(heart)
    thin = h[:, 6] < 4.1
    t = np.linspace(0, 1, 19)[None, :, None]
    for i in (thin, ~thin):
        q = h[i]
        if not len(q):
            continue
        path = q[:, None, :3] * (1.0 - t) + q[:, None, 3:6] * t
        radius = q[:, None, 6:7] * (1.0 - t) + q[:, None, 7:8] * t
        w.scatter(
            path.reshape(-1, 3),
            np.maximum(1.08, radius.ravel() * (1.0 if i is thin else 0.87)),
            164 if i is thin else 162,
        )
    strips = []
    for tip, samples in tracts.items():
        if len(samples) < 2:
            continue
        q = np.array(samples)
        a = gaussian_filter1d(q, 0.98, axis=0, mode="nearest")
        smoothed = 0.18 * q + 0.82 * a
        smoothed[0] = q[0]
        # The curve is allowed to crest and subside below the heartwood,
        # breaking the long mechanical stripes of constant-radius fibers.
        path = spline(smoothed, 1.4)
        arc = np.linspace(0, len(samples), len(path))
        phase = rng.uniform(0, 6.283)
        rad = path[:, 3] * (0.965 + 0.18 * np.sin(arc * 0.89 + phase) + 0.091 * np.sin(arc * 1.8))
        strips.append(np.c_[path[:, :3], np.maximum(0.92, rad), np.full(len(path), pigment[tip])])
    if strips:
        q = np.vstack(strips)
        w.scatter(q[:, :3], q[:, 3], q[:, 4])
        # Small, rooted patches of moss on the upper surfaces of crooks.
        v = q[:, :3]
        tangent = np.gradient(v, axis=0)
        moss = (q[:, 2] > 47) & (q[:, 3] > 1.8) & (abs(tangent[:, 2]) < 0.64)
        moss &= np.sin(0.1 * q[:, 0] + 0.03 * q[:, 1]) > 0.27
        if moss.any():
            widths = q[moss, 3]
            w.scatter(v[moss] + np.c_[widths * 0, widths * 0, widths * 0.68], 0.69 * widths, 168)
    if roots:
        # Bring surface roots into the bole without a horizontal cut.
        rng = np.random.default_rng([tree.seed, 861])
        rootlets(w, tree, r, rng, root_scale)
        fins(w, tree, r, rng, root_scale)
    return w
