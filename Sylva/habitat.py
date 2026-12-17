"""Living supports. The same tapered Bezier, ribs and leaf sweeps serve four biomes."""

from math import sin, cos, pi, tau
import numpy as np
from environment import X, Y


def curve(controls, n=24):
    a = np.asarray(controls, float)[None]
    t = np.linspace(0, 1, n + 1)[:, None, None]
    while a.shape[1] > 1:
        a = a[:, :-1] * (1 - t) + a[:, 1:] * t
    return a[:, 0]


def stem(w, points, r0, r1, color, rib=False):
    radii = np.linspace(r0, r1, len(points))
    for a, b, r in zip(points, points[1:], radii):
        w.line(a, b, r, color)
    if rib:
        normal = np.gradient(points, axis=0)
        # Use a transported local frame even for upright shoots.
        normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=1)[:, None])
        v = np.array([1.0, 0.0, 0.0])
        frame = []
        for d in normal:
            v -= d * (v @ d)
            if np.linalg.norm(v) < 1e-5:
                v = np.cross(d, [0, 0, 1])
            v /= max(0.0001, np.linalg.norm(v))
            frame.append(v.copy())
        axes = np.array(frame)
        for angle, delta in [(0, 1), (2, -1), (4, 1)]:
            t = np.linspace(angle, angle + 0.9, len(points))[:, None]
            pos = points + (axes * np.cos(t) + np.cross(normal, axes) * np.sin(t)) * radii[:, None] * 0.88
            stem(w, pos, max(1, r0 * 0.2), max(0.86, r1 * 0.18), color + delta)


def blade(w, start, angle, length, width, lift, color):
    """Loft around a vein. A leaf, a petal and a projecting balcony share this brush."""
    f = np.array([cos(angle), sin(angle), 0.0])
    n = np.array([-f[1], f[0], 0.0])
    for t in np.linspace(0, 1, int(length * 1.25) + 1):
        row = start + f * t * length + [0, 0, t * lift + sin(pi * t) * length * 0.23]
        half = width * sin(pi * t) ** 0.74 * (1.25 - 0.5 * t)
        for side in [-1, 1]:
            q = row + n * side * half + [0, 0, 0.32 * half]
            w.line(row, q, 1.28, color + int(t * 2))
            w.ball(q, 1.35, color + 2)
        w.ball(row + [0, 0, 1], 1.05, color + 3)


def crown(w, p, size, rng, flowers=True):
    for j in range(9):
        a = j * tau / 9
        r = rng.uniform(0.35, 0.78) * size
        dz = rng.uniform(-0.2, 0.3) * size
        u, v, z = p + np.array([r * cos(a), r * sin(a), dz])
        w.line(p, (u, v, z), 2, 4)
        w.ball((u, v, z), (r * 0.84, r * 0.93, r * 0.62), 8 + j % 2)
        w.ball((u, v, z + r * 0.23), (r * 0.86, r * 0.79, r * 0.59), 9 + j % 2)
        for m in range(5):
            w.ball((u + r * 0.45 * cos(m), v + r * 0.49 * sin(m), z + r * 0.65), r * 0.29, 10 + m % 2)
        if flowers and j % 2 == 0:
            for k in range(3):
                x, y = u + cos(a + k) * r * 0.59, v + sin(a + k) * r * 0.45
                for t in range(int(rng.uniform(7, 22))):
                    w.ball((x + 0.8 * sin(t * 0.4), y, z - t), max(1, 2.55 - 0.08 * t), 13 + min(4, t // 4))


def pedestal(w, site, rng):
    # Broken strata and a scalloped shoreline, identical for a given site and seed.
    a = np.arctan2(Y - 128, X - 128)
    d = np.hypot(X - 128, Y - 128)
    reach = 115 + 6 * np.sin(a * 7) + 3 * np.cos(a * 13 + site.seed)
    water = site.kind in ("flower", "cliff")
    top = 8 if water else 13
    for z in range(top + 1):
        mask = d < reach - ((top - z) * 0.74 if water else (top - z) * 1.8)
        m = w.a[:, :, z]
        if water:
            m[mask] = 28 + min(3, z // 3)
            if z == top:
                m[mask & (np.sin(X * 0.13 + np.sin(Y / 9)) + np.cos(Y * 0.59) > 1.76)] = 32
        elif z > 10:
            m[mask] = np.where(np.cos(X / 8) + np.sin(Y / 9) > 0.15, 26, 25)[mask]
        else:
            m[mask] = 19 + (z // 2) % 3
    for _ in range(105):
        theta = rng.uniform(0, tau)
        r = rng.uniform(58, 108)
        p = np.round([128 + r * cos(theta), 128 + r * sin(theta), top])
        if water:
            if site.kind == "flower" and rng.random() < 0.36:
                w.ball(p, (6, 5, 1.1), 65)
                if rng.random() < 0.4:
                    w.ball(p + [0, 0, 2], 2.6, 16)
                    w.ball(p + [0, 0, 4], 1.25, 130)
            elif rng.random() < 0.5:
                w.line(p, p + [rng.integers(2, 9), 1, 0], 0.64, 32)
        else:
            w.ball(p, (4, 3, 2.6), 10)
            for k in range(3):
                w.ball(p + [k - 1, 1 - k, 3], 1.12, 14 + k)
    return top


def column(w, s, site, index, rng, top):
    x, y, r, mask = s
    rock = site.kind in ("cliff", "cave")
    flower = site.kind == "flower"
    base = 18 if rock else 63 if flower else 1
    upper = site.z + 60 + int(rng.integers(0, 28)) if rock else site.z + 57
    xs, ys = np.nonzero(mask)
    angle = np.arctan2(ys - y, xs - x)
    dist = np.hypot(xs - x, ys - y)
    zz = np.arange(upper + 1)
    if rock:
        lid = upper - 1 - (dist * 0.15 + np.sin(xs * 0.17) * 2 + np.cos(ys * 0.16) * 2).astype(int)
        h = zz[None, :] - lid[:, None]
        tone = (
            base
            + 2
            + np.round(np.sin(zz / 6 + xs[:, None] * 0.023) + 0.64 * np.sin(angle[:, None] * 14)).astype(int)
        )
        # Shallow beds erode at different rates inside the same surveyed envelope.
        notch = 0.073 * np.sin(zz / 7 + xs[:, None] * 0.082) + 0.11 * np.cos(zz / 21 + angle[:, None] * 4)
        inner = dist[:, None] < r * (0.91 + notch + 0.055 * np.cos(angle[:, None] * 9))
        inner |= (np.abs(zz[None, :] - site.z) <= 3) | (h >= -7)
        tone = np.where(h >= -2, 25 + ((xs + ys) % 5 == 0)[:, None], tone)
        w.a[xs, ys, : upper + 1] = np.where((h > 0) | ~inner, 0, tone)
        for a in np.linspace(-2.85, -0.21, 9):
            b = x + int(r * 0.95 * cos(a))
            edge = np.flatnonzero(mask[b, :])
            if not len(edge):
                continue
            front = int(edge[0])
            tip = (b, front, upper - 6)
            reach = int(rng.integers(13, 51))
            points = curve([tip, (b + 1, front - 6, upper - 8), (b - 3, front - 1, upper - reach)])
            stem(w, points, 1.9, 0.75, 64)
            for k, q in enumerate(points[::2]):
                w.ball(q, 2.2 if k % 2 else 1.45, 8 + k % 4)
                if k % 4 == 0:
                    w.ball(q + [1, -2, 0], 1.5, 16)
        for _ in range(12):
            a = rng.uniform(0, tau)
            w.ball(
                (x + cos(a) * r * 0.72, y + sin(a) * r * 0.72, upper - r * 0.15),
                (5, 6, 4),
                int(rng.integers(8, 12)),
            )
        return [x, y, upper - 6]
    # Preserve actual irregular sections around deck height. Taper and bend at the ends.
    bend = np.cos(angle[:, None] * 9 + zz * 0.049) + np.sin(angle[:, None] * 18 - zz * 0.016) * 0.55
    fork = site.z - 5
    w.a[xs, ys, fork : upper + 1] = (base + 2 + np.rint(bend[:, fork:])).astype(np.uint8)
    root = np.array([x, y, top])
    if index:
        # The side stems grow out of a common trunk, with a crook below the playable deck.
        a, b, _, _ = site.stems[0]
        start = [a, b, top + 24]
        shoot = curve(
            [start, (a, b, top + 59), (x + (x - a) * 0.35, y - 15, top + 12), (x, y, fork - 18), (x, y, fork)]
        )
        stem(w, shoot, r * 1.06, r * 0.79, base + 2, True)
        if flower:
            blade(w, shoot[12], index * 1.86, 37, 12, 8, 63)
        else:
            crown(w, shoot[15], 12, rng)
    else:
        stem(
            w,
            curve([root, (x - 18, y + 5, 32), (x + 21, y, 66), (x, y, fork)]),
            r * 1.42,
            r * 0.97,
            base + 2,
            True,
        )
    for a in [] if index else np.linspace(0, tau, 8, endpoint=False):
        tip = root + [r * 2.55 * cos(a), r * 2.55 * sin(a), -3]
        pts = curve([root + [0, 0, r * 2.5], root + [r * 0.85 * cos(a), r * 0.85 * sin(a), 6], tip])
        stem(w, pts, r * 0.53, 1.3, base + 2)
    start = np.array([x, y, upper - 6])
    for j in range((1 if index else 3) if flower else (2 if index else 5)):
        a = j * 2.4 + rng.uniform(-0.38, 0.38)
        end = np.clip(
            start + [cos(a) * rng.uniform(22, 53), sin(a) * 32, rng.uniform(28, 59)],
            [28, 32, 170],
            [227, 222, 224],
        )
        shoot = curve([start, [x, y, upper + 22], end - [0, 0, 27], end])
        stem(w, shoot, r * 0.74, 3, base + 2, True)
        if flower:
            blade(w, shoot[10], a + 1.4, 33, 8, -14, 64)
            for k in range(7):
                blade(w, end, k * tau / 7, 18 if index else 26, 7 if index else 10, 10, 13)
            w.ball(end + [0, 0, 6], (8, 8, 7), 106)
        else:
            crown(w, end, 19 if index else 30, rng)
    return start


def attach(w, site, x, y, h):
    """Find actual wood, even when the fork below the surveyed section bends far away."""
    section = w.a[:, :, h]
    lo = 63 if site.kind == "flower" else 1
    u, v = np.where((section >= lo) & (section <= lo + 4))
    if not len(u):
        raise ValueError("no branch at anchor height")
    k = np.argmin((u - x) ** 2 + (v - y) ** 2)
    return int(u[k]), int(v[k])


def landscape(w, site):
    rng = np.random.default_rng([site.seed, 111])
    top = pedestal(w, site, rng)
    tips = [column(w, s, site, i, rng, top) for i, s in enumerate(site.stems)]
    if site.kind == "cave":
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 4)]:
            a, b = np.array(tips[i]), np.array(tips[j])
            arch = curve([a, a + [0, 0, 48], b + [0, 0, 48], b])
            stem(w, arch, 17, 13, 20, True)
            for p in arch[2::4]:
                stem(w, curve([p, p - [0, 0, rng.uniform(18, 42)]], 8), 7, 1, 21)
                w.ball(p + [0, 0, 13], (10, 9, 5), 9)
        for _ in range(40):
            x, y = rng.integers(18, 235, 2)
            if np.hypot(x - 128, y - 128) > 106:
                continue
            for j in range(3):
                h = rng.uniform(6, 29)
                stem(
                    w,
                    curve([[x, y, top], [x + 6 * cos(j * 2), y + 6 * sin(j * 2), top + h]], 6),
                    4,
                    0.8,
                    13 + j,
                    True,
                )
    if site.kind in ("flower", "tree"):
        for j, (x, y) in enumerate(site.anchors):
            a, b = attach(w, site, x, y, 23)
            end = np.array([x, y, rng.integers(46, 71)])
            stem(
                w,
                curve([[a, b, 23], [a, b, 46], [x, y, 24], end]),
                7,
                3,
                65 if site.kind == "flower" else 3,
                True,
            )
            if site.kind == "flower":
                blade(w, end, j * 2.45, 31, 11, -7, 64)
            else:
                crown(w, end, 13, rng, False)
    return top


def supports(w, site, plan):
    """Back-reaction: a co-grown tree directs its own shoots into the floor sockets."""
    branches = []
    for i, p in enumerate(plan.pods):
        x, y = p.x, p.y
        z = site.z - p.rise * 24 - 5
        if site.co or site.kind == "flower":
            h = max(16, z - 51)
            tx, ty = attach(w, site, x, y, h)
            start = (tx, ty, h)
            end = (x, y, z)
            pts = curve([start, (tx, ty, z - 17), (x, y, max(17, z - 43)), end])
            stem(w, pts, 10, 5, 65 if site.kind == "flower" else 3, True)
            for k in range(3):
                a = tau * k / 3 + i
                tip = [x + 0.72 * p.r * cos(a), y + 0.72 * p.r * sin(a), z + 3]
                stem(w, curve([pts[-9], (x, y, z - 4), tip]), 4, 2, 65 if site.kind == "flower" else 3)
                if site.kind == "flower":
                    blade(w, pts[-7], a, 1.27 * p.r, 10, 9, 63)
            branches.append([start, end])
        elif site.kind in ("cliff", "cave"):
            tx, ty, *_ = min(site.stems, key=lambda s: np.hypot(x - s[0], y - s[1]))
            stem(
                w, curve([[tx, ty, z - 31], [tx, ty, z - 6], [x, y, z - 21], [x, y, z + 3]]), 10, 6, 21, True
            )
            for k in (-1, 1):
                w.line((x + 8 * k, y, 5), (x + 8 * k, y, z + 3), 4, 20)
                for h in range(11, int(z), 17):
                    w.ball((x + 8 * k, y, h), (5, 5, 2), 22)
        else:
            # A fixed tree receives a timber truss to the nearest existing branch or trunk.
            tx, ty = attach(w, site, x, y, 43)
            for k in (-1, 1):
                end = (x + k * 9, y, z + 2)
                w.line((tx, ty, 43), end, 3, 35)
                w.line((tx, ty, 43), (tx, ty, z + 2), 2.6, 34)
                w.line((tx, ty, z + 2), end, 2.6, 36)
    return branches


def weave(w, site, layout, dist):
    """A shoot seeks a free side, embraces it and fans out over the roof.

    Sample the finished facade rather than a nominal radius. The last occupied
    voxel of each radial ray controls the rib. Do not fill any planned doorway.
    """
    traces = []
    if not site.co:
        return traces
    for p in layout.pods:
        z = site.z
        # Avoid covering another room when the tree responds to this one.
        free = site.field.copy()
        for q in layout.pods:
            if q is not p:
                free = np.minimum(free, np.hypot(X - q.x, Y - q.y) - q.r)
        angles = np.linspace(0, tau, 96, endpoint=False)
        u = np.rint(p.x + np.cos(angles) * (p.r + 7)).astype(int).clip(0, 255)
        v = np.rint(p.y + np.sin(angles) * (p.r + 7)).astype(int).clip(0, 255)
        room = np.minimum(free[u, v], dist[u, v] - 8)
        clearance = np.minimum.reduce([np.roll(room, n) for n in range(-9, 10)])
        axis = angles[np.argmax(clearance - 3 * np.sin(angles))]
        pts = []
        ray = np.arange(p.r - 6, p.r + 12, 0.45)
        for h in range(-12, 26):
            theta = axis + 0.65 * np.sin(h * 0.081 - 0.6)
            xy = (
                np.round(np.array([p.x, p.y]) + ray[:, None] * [cos(theta), sin(theta)])
                .astype(int)
                .clip(0, 255)
            )
            hit = np.flatnonzero(w.a[*xy.T, z + h])
            far = ray[hit[-1]] if len(hit) else p.r
            d = max(p.r - 0.75, min(p.r + 7, far + 1.4))
            pts.append([p.x + d * cos(theta), p.y + d * sin(theta), z + h])
        path = np.asarray(pts)
        start = [p.x, p.y, z - 12 - 24 * p.rise]
        stem(w, curve([start, (p.x, p.y, z - 19), path[0] - [0, 0, 10], path[0]]), 5, 3, 3, True)
        stem(w, path, 3.2, 2.1, 3, True)
        q = path[-1]
        for side in (-1, 1):
            a = axis + side * 0.95
            end = np.clip(
                [p.x + cos(a) * (p.r + 4), p.y + sin(a) * (p.r + 4), z + 36], [8, 8, 0], [247, 247, 244]
            )
            twig = curve([q, q + [0, 0, 13], end])
            stem(w, twig, 2.3, 0.85, 4)
            for j, t in enumerate(twig[4::4]):
                w.ball(t, (4, 4, 3), 9 + j % 3)
                if j % 2:
                    w.ball(t + [1, -2, 2], 2.15, 16)
            blade(w, twig[10], a, 17, 5, -6, 64)
        traces.append(path.tolist())
    return traces
