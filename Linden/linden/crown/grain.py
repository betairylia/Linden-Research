"""Pattern the trunk along connected axes and spread the base into ground roots."""

from __future__ import annotations

from math import tau

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..ink import Pens
from ..volume import norm, polar, spline, unit
from ..wood import moving_frame


def axes(parent, radius, threshold):
    """Pair each incoming bundle with the largest of its continuations."""
    n = len(radius)
    following = np.full(n, -1, int)
    for k in np.flatnonzero(radius > threshold):
        if not k:
            continue
        j = parent[k]
        if following[j] < 0 or radius[following[j]] < radius[k]:
            following[j] = k
    roots = np.flatnonzero((radius > threshold) & (np.arange(n) != following[parent]))
    for i in roots:
        ids = [i] if i == 0 else [parent[i], i]
        while following[ids[-1]] >= 0:
            ids.append(following[ids[-1]])
        if len(ids) > 1:
            yield np.array(ids, int)


def heart(w, tree, r, base=None):
    """Uniform sampling for twigs. The coarser green wood is sampled by radius."""
    src, dst = tree.parent[1:], np.arange(1, len(r))
    a, b = tree.xyz[src], tree.xyz[dst]
    rb = np.maximum(r[dst], 0.90)
    ra = np.clip(r[src], 0.96, rb * 1.58 + 0.13)
    length = norm(b - a)
    count = 1 + np.ceil(length / np.clip(rb * 0.47, 0.42, 6.0)).astype(int)
    ip = np.repeat(np.arange(len(src)), count)
    u = (np.arange(len(ip)) - np.repeat(np.r_[0, count.cumsum()[:-1]], count)) / (count[ip] - 1)
    p = a[ip] * (1.0 - u[:, None]) + b[ip] * u[:, None]
    radius = ra[ip] * (1.0 - u) + rb[ip] * u
    gauge = np.maximum(0.90, radius * np.interp(radius, [2.8, 7.7, 21.0], [1.0, 0.94, 0.88]))
    dims = np.repeat(gauge[:, None], 3, 1)
    if base is not None:
        dims[:, 2] = np.minimum(gauge, np.maximum(1.75, p[:, 2] - base + 1.75))
    ink = np.where(radius < 4.0, 164, 162)
    w.scatter(p, dims, ink)


def ridges(w, path, r, angle, rng, base=None, *, lichen=True):
    """Lay tapered fibers in a parallel frame to keep a continuous bark grain."""
    sample = spline(np.c_[path, r], step=1.52)
    p = sample[:, :3]
    if len(p) < 2:
        return
    size = np.maximum(1.0, sample[:, 3])
    a, b = moving_frame(p)
    distance = np.r_[0.0, norm(np.diff(p, axis=0)).cumsum()]
    count = min(32, max(7, round(np.sqrt(max(r)) * 3.75)))
    u = distance[:, None]
    phase = np.arange(count) * tau / count + angle
    spin = (
        rng.uniform(-0.007, 0.006) * u + 0.18 * np.sin(u * 0.014 + angle) + 0.105 * np.sin(u * 0.019 + phase)
    )
    theta = phase + spin + 0.24 * tau / count * np.sin(0.061 * u + 6.81 * phase)
    d = a[:, None, :] * np.cos(theta)[:, :, None] + b[:, None, :] * np.sin(theta)[:, :, None]
    h = p[:, 2] - base if base is not None else np.full(len(size), 400.0)
    broad = 0.145 * np.exp(-np.maximum(0, h) / 65.0)
    shape = 0.061 * np.sin(phase * 4 + 0.011 * u) + 0.065 * np.cos(theta * 3 + 0.023 * u)
    gauge = (size[:, None] * 3.98 / count) * (1.0 + 0.16 * np.sin(phase * 5 + 0.071 * u))
    center = size[:, None] * (0.994 + shape + broad[:, None] * np.cos(phase * 6) ** 2)
    pos = p[:, None, :] + d * (center - 0.72 * gauge)[:, :, None]
    ink = rng.choice([162, 163, 164, 165, 166], size=(1, count), p=[0.104, 0.41, 0.33, 0.136, 0.02])
    ink = ink + (0.5 * np.sin(0.015 * u + theta * 2.0 + 1.6) + 0.5 * np.cos(0.081 * u + 5 * theta) > 0.69)
    ink = np.minimum(166, ink)
    rr = np.maximum(1.09, gauge)
    dim = np.repeat(rr[:, :, None], 3, axis=2)
    if base is not None:
        dim[:, :, 2] = np.minimum(rr, np.maximum(1.45, pos[:, :, 2] - base + 1.45))
    valid = (h[:, None] > -1.0) & (gauge > 0.78)
    if base is not None:
        valid &= pos[:, :, 2] >= base
    w.scatter(pos[valid], dim[valid], ink[valid])
    if lichen:
        # Moss follows the upper ridges of forks and crooks.
        use = (
            (d[:, :, 2] > 0.54)
            & (gauge > 1.46)
            & valid
            & (np.sin(2 * theta + u * 0.077) + np.cos(0.147 * u - 3 * phase) > 0.68)
        )
        paint = np.where(np.sin(u * 0.3 + phase) > 0.57, 169, 168)
        w.scatter(pos[use] + d[use] * rr[use, None] * 0.57, rr[use] * 0.67, paint[use])


def toes(w, origin, heading, radius, seed, block=None, *, bed=None):
    """Branch roots at a lower angle than the visible buttress."""
    rng = np.random.default_rng([seed, 2817])
    h = origin[2]
    n = int(rng.integers(9, 15))
    phase = rng.random() * tau
    for i in range(n):
        begin = len(w.paths)
        angle = tau * (i + rng.uniform(-0.22, 0.22)) / n + phase
        d = polar(angle)
        side = polar(angle + tau * 0.25)
        length = radius * rng.uniform(1.21, 2.54)
        widths = radius * rng.uniform(0.165, 0.296)
        distance = np.array([0.08, 0.22, 0.44, 0.72, 1.0, 1.19]) * length
        bend = rng.uniform(-0.17, 0.17) * np.sin(np.linspace(0, 4.1, len(distance)))
        level = np.array([1.12, 0.58, 0.21, 0.12, 0.06, 0.018]) * radius
        xy = origin[:2] + distance[:, None] * d + (length * bend)[:, None] * side
        xy += level[:, None] * heading[:2] * 0.61
        scale = widths * np.array([1.05, 1.7, 1.33, 0.79, 0.32, 0.10])
        pt = np.c_[xy, h + level]
        q = spline(np.c_[pt, scale], 1.38)
        s = np.maximum(1.7, q[:, 3])
        depth = np.minimum(s * 1.43, q[:, 2] - h + 2.9)
        w.scatter(q[:, :3], np.c_[s, s, depth], int(rng.choice([163, 164, 165])))
        # Two secondary rootlets, sometimes curling back toward a neighbour.
        for j in [-1, 1]:
            k = int(rng.integers(len(q) * 0.46, len(q) * 0.79))
            span = rng.uniform(0.37, 0.77) * length
            t = np.linspace(0, 1, max(35, int(span * 1.76)))
            p = q[k, :2] + t[:, None] * span * (0.53 * d + j * 0.73 * side)
            p += (np.sin(t * 6.19) * 0.146 * span)[:, None] * d
            z = h + 0.41 + (q[k, 2] - h) * (1 - t) ** 1.84
            g = np.maximum(1.18, s[k] * 0.45 * (1.0 - t))
            w.scatter(np.c_[p, z], np.c_[g, g, np.minimum(g, z - h + 1.2)], int(rng.choice([162, 163, 164])))

        if bed is not None:
            w.paths[begin:] = bed.embed(w.paths[begin:], origin, radius, block)
        elif block is not None:
            # Keep each flare and both of its lateral roots together.
            # Sweep the entire young root through neighbouring azimuths.
            root = np.vstack(w.paths[begin:])
            xy = root[:, :2] - origin[:2]
            margin = root[:, 3:6].max(axis=1)
            for a in np.arange(17):
                turn = (-1) ** int(a) * ((a + 1) // 2) * 0.117
                co, si = np.cos(turn), np.sin(turn)
                root[:, :2] = origin[:2] + xy @ np.array([[co, si], [-si, co]])
                if np.min(block.sample(root[:, :3]) - margin) > 0.0:
                    w.paths[begin:] = [root]
                    break
            else:
                # A root may stay underground when a nearby footing is too close.
                del w.paths[begin:]


def bark(tree, *, radii=None, root=True, lichen=True, block=None):
    r = tree.radius if radii is None else np.asarray(radii)
    if block is not None:
        # Large branches need more clearance than the centreline used
        # by the bud model. Constrain later secondary growth locally.
        r = np.minimum(r, np.maximum(0.9, block.sample(tree.xyz) * 0.65))
    base = tree.xyz[0, 2] if root else None
    pen = Pens()
    heart(pen, tree, r, base)
    rng = np.random.default_rng([tree.seed, 2815])
    for line in axes(tree.parent, r, 4.73):
        p = tree.xyz[line]
        size = r[line].copy()
        size[0] = min(size[0], size[1] * 1.18)
        size = 0.49 * size + 0.51 * gaussian_filter1d(size, 0.82, mode="nearest")
        ridges(pen, p, size, tau * rng.uniform(), rng, base, lichen=lichen)
    if root:
        top = min(len(tree.xyz) - 1, 4)
        toes(pen, tree.xyz[0], unit(tree.xyz[top] - tree.xyz[0]), r[0], tree.seed, block)
    return pen
