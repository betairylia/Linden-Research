"""Leafing modules for the rhythmic and reiterating tree priors."""

from __future__ import annotations

from math import pi, tau
import numpy as np

from .arbor import leaves
from .palette import palette
from .volume import N, unit, norm, polar, Canvas


LEAVES = {
    "cedar": "0d2228 103238 143e42 184d50 226363 398281 66a499 8bbda7 c1d6b6 dce6b2",
    "pine": "0b262c 103734 124844 175647 196953 39875c 63a659 8ebe60 bbd466 d8ef87",
    "willow": "112e31 153e33 225835 386e37 548d3f 79ac47 99c957 b6dc69 d8e973 eced92",
    "banyan": "0c2428 10392f 194931 1d602f 2c7839 3b9645 61ab4e 84c953 b4df70 d8e775",
    "blossom": "54213b 8a2947 ab3855 d74a63 f16275 ff8590 ffa6ad ffc8bc ffe1cf fff0d6",
}


def swatches(kind, theme="lagoon"):
    p = palette(theme)
    for i, c in enumerate(LEAVES[kind].split()):
        p[170 + i] = [*bytes.fromhex(c), 255]
    if kind == "cedar":
        p[160:167, :3] = (p[160:167, :3] * [0.9, 0.94, 1.05]).astype(np.uint8)
    return p


def sprays(tree):
    ids = tree.tips
    pts = tree.xyz[ids]
    direct = unit((pts - tree.xyz[tree.parent[ids]])[:, :2])
    across = np.c_[-direct[:, 1], direct[:, 0]]
    room = np.minimum(pts, N - 1 - pts).min(1) - 3.0
    z = (pts[:, 2] - pts[:, 2].min()) / max(1.0, np.ptp(pts[:, 2]))
    return pts, direct, across, room, z


def comb(w, tree, rng, scale=1.0):
    """Tapering branchlets below a cedar limb, in left and right ranks."""
    p, dir, side, room, h = sprays(tree)
    parent = tree.parent
    k = tree.tips.copy()
    for _ in range(4):
        # Don't smother the primary axis or cross a major fork.
        follow = (tree.radius[parent[k]] < 5.0) & (norm(p - tree.xyz[parent[k]]) < 31.0)
        k = np.where(follow, parent[k], k)
    base = tree.xyz[k]
    n = len(p)
    span = rng.uniform(9, 17, n) * scale
    span = np.minimum(span, 0.43 * room)
    t = np.linspace(0.09, 1, 11)
    # A lifted axis and a drooping comb produce the ragged silhouette in profile.
    axis = base[:, None, :] * (1 - t[None, :, None]) + p[:, None, :] * t[None, :, None]
    order = p[:, 2].argsort()
    color = 171 + np.rint(3 * h) + rng.integers(-1, 2, n)
    for sign in (-1, 1):
        fraction = t[None, :]
        angle = 0.58 + fraction * 0.12 + rng.uniform(-0.15, 0.25, (n, len(t)))
        extent = span[:, None] * (1.23 - 0.67 * fraction) * rng.uniform(0.61, 1.28, (n, len(t)))
        slant = rng.uniform(0.14, 0.98, (n, 1))
        reach = dir[:, None, :] * (1 - angle[:, :, None] * 0.44) + sign * side[:, None, :] * angle[:, :, None]
        height = extent * (0.26 - fraction * 0.54 - slant)
        vec = np.concatenate((reach * extent[:, :, None], height[:, :, None]), axis=2)
        s = np.linspace(0, 1, 9)
        q = axis[:, :, None, :] + vec[:, :, None, :] * s[None, None, :, None]
        q[:, :, :, 2] += np.sin(pi * s) * 0.27 * extent[:, :, None]
        rad = scale * (rng.uniform(2.9, 5.3, (n, len(t), 1)) * (1 - 0.78 * s) + 0.46)
        ink = color[:, None, None] + rng.integers(0, 2, (n, len(t), 1)) + np.floor(0.65 - 1.5 * s)
        size = rad[order].ravel()
        w.scatter(
            q[order].reshape(-1, 3), np.c_[size, size, size * 0.85], np.clip(ink[order].ravel(), 170, 178)
        )
        # Needle clumps emerge upwards from the finer subdivisions.
        a = q + unit(rng.normal(size=q.shape)) * rad[:, :, :, None] * 0.84
        a[:, :, :, 2] += rad * 0.47
        small = rad * rng.uniform(0.46, 0.97, rad.shape)
        c = ink + rng.integers(0, 3, rad.shape)
        b = small[order].ravel()
        w.scatter(a[order].reshape(-1, 3), np.c_[b * 0.73, b * 0.68, b], np.clip(c[order].ravel(), 170, 178))
    # Keep some spray right over the apical buds and along the terminal axes.
    leader = axis + np.r_[0, 0, 1.0]
    rr = rng.uniform(2.8, 6.7, axis.shape[:2]) * scale
    cols = color[:, None] + rng.integers(0, 3, rr.shape)
    w.scatter(leader.reshape(-1, 3), rr.ravel(), np.clip(cols.ravel(), 170, 178))


def needles(w, tree, rng, scale=1.0):
    """Side-by-side pads form a flat spray with a tapered outer end."""
    p, d, n, room, h = sprays(tree)
    pine = tree.habit == "pine"
    count = len(p)
    season = rng.uniform(0, tau)
    strength = np.cos(p[:, 0] * 0.028 + p[:, 1] * 0.029 + season)
    shade = (172 + np.rint(h * 2.14 + strength * 0.62) + rng.integers(-1, 2, count)).astype(int)
    width = (rng.uniform(15, 25, count) if pine else rng.uniform(10, 19, count)) * scale
    width = np.minimum(width, room * 0.5)
    j = 21
    radius = rng.uniform(0.21, 0.46, (count, j)) * width[:, None]
    a = rng.uniform(0, tau, (count, j))
    f = np.sqrt(rng.random((count, j)))
    along = f * np.cos(a)
    side = f * np.sin(a)
    offset = d[:, None] * along[:, :, None] + n[:, None] * side[:, :, None] * (1.03 if pine else 0.71)
    dz = 0.32 - 0.21 * f * f + 0.15 * along + rng.uniform(-0.11, 0.07, f.shape)
    if not pine:
        dz += 0.16 * along - 0.29 * side**2
    c = p[:, None] + np.concatenate([offset, dz[:, :, None]], axis=2) * width[:, None, None]
    c[:, 0] = p
    radius[:, 0] = width * 0.71
    ink = np.clip(shade[:, None] + np.floor(dz * 3.0) + rng.integers(0, 2, dz.shape), 170, 178)
    # Stepped boughs receive foliage on their inner axis, too.
    node = np.flatnonzero((tree.radius < 4.35) & (tree.xyz[:, 2] > 85))
    if pine:
        node = node[tree.radius[node] < 2.5]
    if len(node):
        row = tree.xyz[node]
        q = rng.uniform(3.6, 8.9, len(node)) * scale
        col = np.clip(171 + np.rint(row[:, 2] / 116) + rng.integers(-1, 2, len(node)), 170, 177)
        w.scatter(row, np.c_[q, q, q * 0.51], col)
    order = p[:, 2].argsort()
    base = radius[order].ravel()
    w.scatter(c[order].reshape(-1, 3), np.c_[base, base, 0.64 * base], ink[order].ravel())
    # Several sloping open sprays and the tips of their needle scales. The
    # central lobe is wider so there is always contact with the bearing twig.
    t = rng.uniform(-pi, pi, (*a.shape, 9))
    s = rng.uniform(0.27, 0.98, t.shape)
    size = rng.uniform(0.28, 0.69, t.shape) * radius[:, :, None]
    side = polar(t.ravel()).reshape(*t.shape, 2)
    cap = radius[:, :, None] * (0.49 - 0.47 * s * s + rng.uniform(-0.37, 0.28, t.shape))
    xyz = c[:, :, None, :] + np.concatenate(
        (side * (radius[:, :, None] * s)[:, :, :, None], cap[:, :, :, None]), axis=3
    )
    cols = ink[:, :, None] + rng.integers(-1, 2, t.shape)
    for dob in (0, 1):
        loc = xyz[order].reshape(-1, 3)
        r = size[order].ravel()
        colors = np.clip(cols[order].ravel(), 170, 178)
        if dob:
            # A narrower lighter, lifted end to each spray.
            if pine:
                loc = loc + np.c_[side[order].reshape(-1, 2) * r[:, None] * 0.65, r * 0.39]
                rad = np.c_[r * 0.52, r * 0.52, r * 0.53]
            else:
                loc = loc + np.c_[side[order].reshape(-1, 2) * r[:, None] * 0.62, -r * 0.47]
                rad = np.c_[r * 0.52, r * 0.52, r * 0.70]
            w.scatter(loc, rad, np.maximum(170, colors - (not pine)))
        else:
            w.scatter(loc, np.c_[r, r * 0.96, r * 0.68], colors)


def streamers(w, tree, rng, guard=None, scale=1.0):
    """A second generation arches out then hangs, carrying fine side leaves."""
    p, d, n, room, h = sprays(tree)
    outward = p[:, :2] - tree.xyz[0, :2]
    trend = 0.52 * d + unit(outward)
    phi = rng.uniform(0, tau)
    wind = polar(phi)
    edge = np.minimum(1, norm(outward) / 124.0)
    wave = 1 + 0.36 * np.sin(0.061 * p[:, 0] + 0.049 * p[:, 1] + phi)
    phi2 = rng.uniform(-pi, pi)
    patch = (
        0.65
        + 0.43 * np.sin(3 * np.arctan2(outward[:, 1], outward[:, 0]) + phi2)
        + 0.23 * np.cos(0.024 * p[:, 1] + phi2)
    )
    length = (38 + edge**1.82 * 95) * (1 - 0.25 * h) * wave * scale * np.clip(0.72 + 0.42 * patch, 0.52, 1.21)
    angle = np.arctan2(trend[:, 1], trend[:, 0])
    # Low interior shoots bear short strands, exposed edges longer curtains.
    order = np.argsort(-p[:, 1])
    for j in order:
        amount = max(1, round(rng.uniform(1.7, 5.6) * np.clip(patch[j], 0.22, 1.35)))
        direct = polar(angle[j] + rng.uniform(-1.83, 1.83, amount))
        slant = length[j] * rng.uniform(0.48, 1.13, amount)
        reach = np.minimum(room[j] - 8, rng.uniform(8, 20, amount))
        for a in range(amount):
            vec = direct[a]
            side = np.array([-vec[1], vec[0]])
            dz = min(slant[a], p[j, 2] - 29)
            if dz < 14:
                continue
            spread = reach[a]
            seg = max(17, int(dz / 0.99))
            t = np.linspace(0, 1, seg)
            bend = rng.uniform(0, tau)
            swing = side * rng.uniform(-10, 13)
            track = spread * (1.14 - np.exp(-7 * t) - 0.14 * np.exp(-14 * t))
            xy = p[j, :2] + track[:, None] * vec + t[:, None] ** 1.45 * rng.uniform(7, 24) * wind
            xy += (
                swing * np.sin(pi * t[:, None])
                + 0.017 * dz * t[:, None] * np.sin(bend + 11 * t[:, None]) * side
            )
            z = p[j, 2] + 7.7 * np.sin(t * pi) * np.exp(-2.7 * t) - dz * t**1.17
            path = np.c_[xy, z]
            inside = (path[:, :2].min(1) > 6) & (path[:, :2].max(1) < N - 7)
            if guard is not None:
                x, y = np.clip(np.rint(xy).astype(int).T, 0, N - 1)
                inside &= z > guard[x, y] + 8
            if not inside.all():
                path = path[: np.argmax(~inside)]
            if len(path) < 8:
                continue
            vals = t[: len(path)]
            c = 172 + int(1.6 * h[j] + 0.8 * edge[j] + rng.uniform(-0.9, 1.1))
            width = rng.uniform(1.14, 1.61)
            # Connect the top of the tendril to its supporting axis.
            w.tube(path, np.maximum(1.0, width * (1 - 0.39 * vals)), c, False, step=0.77)
            phase = np.arange(len(path)) * 2.403 + bend
            tips = polar(phase) * rng.uniform(0.64, 1.74, (len(path), 1))
            density = (0.89 + 0.22 * np.sin(12.81 * vals + 0.2 * bend)) * rng.uniform(0.76, 1.18)
            radius = density * (1 - 0.42 * vals) + 0.68
            hue = (
                c
                + np.floor(0.77 + 1.56 * vals + np.sin(13 * vals + bend) * 0.62)
                + rng.integers(0, 2, len(path))
            )
            w.scatter(
                path + np.c_[tips, -0.87 * radius],
                np.c_[radius, radius * 0.92, 1.75 * radius],
                np.clip(hue, 170, 179),
            )


def blooms(w, tree, rng):
    """Small, open clusters that leave the supporting wood visible between buds."""
    p, _, _, room, h = sprays(tree)
    wood = tree.xyz[tree.radius < 3.0]
    p = np.vstack((wood[rng.random(len(wood)) < 0.13], p))
    r = rng.uniform(7, 17, len(p))
    phase = rng.uniform(0, tau)
    value = np.cos(0.031 * p[:, 1] + phase) * 0.64 + 0.49 * np.sin(0.051 * p[:, 0])
    base = 171 + np.rint(np.clip((p[:, 2] - 110) / 55.0, 0, 3) + value)
    a = (len(p), 28)
    f = unit(rng.normal(size=(*a, 3)))
    distance = np.sqrt(rng.random(a)) * r[:, None] * 0.81
    q = p[:, None, :] + f * distance[:, :, None] * [1.0, 1.0, 0.86]
    q[:, 0] = p
    radius = r[:, None] * rng.uniform(0.19, 0.53, a)
    radius[:, 0] = r * 0.63
    color = base[:, None] + (np.rint(f[:, :, 2] + rng.random(a) * 1.71))
    order = np.argsort(p[:, 2])
    for i in order:
        s = radius[i]
        w.scatter(q[i], np.c_[s, s, s * 0.84], np.clip(color[i], 170, 178))
    # Rosettes sit on the exposed tops of a subset of the flower clusters.
    t = np.arange(5) * tau / 5
    flowers = q + f * radius[:, :, None] * 0.71
    use = (f[:, :, 2] > -0.41) & (rng.random(a) < 0.46)
    at = flowers[use]
    phi = t + rng.uniform(0, tau, (len(at), 1))
    d = polar(phi.ravel()).reshape(len(at), 5, 2)
    off = np.zeros((*d.shape[:2], 3))
    off[:, :, :2] = 2.22 * d
    off[:, :, 2] = rng.uniform(-1, 1, phi.shape)
    buds = at[:, None, :] + off
    size = rng.uniform(1.12, 2.41, len(buds) * 5)
    ink = np.clip(color[use] + rng.integers(0, 4, len(at)), 171, 179)
    w.scatter(buds.reshape(-1, 3), np.c_[size, size, size * 0.9], np.repeat(ink, 5))
    w.scatter(
        at + np.array([0, 0, 0.68]), np.full(len(at), 1.22), np.where(rng.random(len(at)) < 0.52, 116, 189)
    )


def drape(w, tree, guard=None, scale=1.0):
    """Paint the leafing habit in wood's coordinate system, after adaptation."""
    rng = np.random.default_rng([tree.seed, 1311])
    kind = tree.habit
    overlay = Canvas()
    if kind == "pine":
        needles(overlay, tree, rng, 0.85 * scale)
    elif kind == "cedar":
        comb(overlay, tree, rng, scale)
    elif kind == "willow":
        leaves(overlay, tree, 0.88 * scale, guard=True)
        streamers(overlay, tree, rng, guard, scale)
    elif kind == "blossom":
        blooms(overlay, tree, rng)
    elif kind == "banyan":
        leaves(overlay, tree, 1.14 * scale, guard=True)
    else:
        raise ValueError(kind)
    np.copyto(w.a, overlay.a, where=(w.a == 0) & (overlay.a != 0))
    return w
