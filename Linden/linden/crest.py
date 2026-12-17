"""Silhouette details that depend on the final roof, including chimneys and arch rings."""

from __future__ import annotations

from math import pi, tau
import numpy as np
from scipy import ndimage as nd

from .fields import arches
from .volume import norm, unit, polar


def vane(w, point, style, scale, rng):
    """Three different endings: foliate knot, streaming banner or armillary."""
    x, y, z = point
    k = scale
    h = (14 if style == "bud" else 21) * k

    def pos(u=0, v=0, t=0):
        return np.array([x + u * k, y + v * k, z + t * k])

    w.line([x, y, z - 3], [x, y, z + h], max(0.86, 1.22 * k), 104)
    for t, r, ink in ((1, 3.3, 103), (2, 3.2, 106), (5, 2.1, 104)):
        w.oval(pos(t=t), (r * k, r * k, max(1, k)), ink)
    if style == "flag":
        sign = 1 if rng.random() < 0.68 else -1
        for s in np.arange(0, 1, 0.033):
            top = 19 - 2.1 * np.sin(s * 5.5) - s * 2
            q = pos(s * 22 * sign, 1.8 * np.sin(2 * pi * s), top)
            length = k * (7.8 - 4.2 * s)
            w.line(q, q - [0, 0, length], 1, 214 if s < 0.21 else 212)
            w.oval(q, 0.87, 106)
        w.oval(pos(t=21), 1.8 * k, 106)
    if style == "bud":
        w.oval(pos(t=8), (2.48 * k, 2.48 * k, 3.4 * k), 106)
        w.oval(pos(t=8), (2.94 * k, 2.94 * k, 1.22 * k), 104)
        w.oval(pos(t=13), 1.06, 107)
    if style == "ring":
        for i in range(2):
            azimuth = 0.36 + 1.04 * i
            pts = [
                pos(np.cos(t) * np.cos(azimuth) * 7, np.cos(t) * np.sin(azimuth) * 7, 14 + np.sin(t) * 7)
                for t in np.linspace(0, tau, 42)
            ]
            w.tube(pts, 1.03, 105 + i, False)
        w.oval(pos(t=14), 3.86 * k, 131)
        w.line(pos(t=20), pos(t=27), 0.94, 106)
        w.oval(pos(t=23), 1.72 * k, 104)


def turret(w, c, top, seed):
    s = c.source
    xy = np.array(s.path[0])
    r = s.radius
    level = int(np.median(c.top[c.depth > r * 0.64])) if (c.depth > r * 0.64).any() else top
    if s.section == "parapet":
        base = level
        # Build a pierced balustrade around the real section.
        x, y = np.nonzero((c.edge <= 4.3) & (c.edge >= 0.85))
        x = x + c.loc[0].start
        y = y + c.loc[1].start
        theta = np.arctan2(y - xy[1], x - xy[0])
        for h in range(-1, 15):
            test = (np.sin(theta * 8) ** 2 > 0.34) | (h < 8)
            w.a[x[test], y[test], base + h] = 37 if h in (6, 7, 13, 14) else 34 + h % 2
        return
    hull = c.ridge & (c.depth > 0)
    # Leaning crown: use the computed apex, not the axis origin.
    where = np.unravel_index(np.argmax(np.where(hull, c.top, -1)), c.top.shape)
    x, y = where[0] + c.loc[0].start, where[1] + c.loc[1].start
    z = int(c.top[where])
    main = "high" in s.tags
    style = seed.choice(["ring", "flag", "bud"]) if main else "bud"
    if s.section == "lantern" and r >= 19:
        # A narrow open lantern, carried by a compression ring.
        for h in range(0, 11):
            width = 6.7 if h <= 2 else 4.92
            w.oval((x, y, z - 2 + h), (width, width, 1.3), 43 if h <= 2 else 129)
        for t in np.arange(6) * tau / 6:
            pt = polar(t) * 5
            w.line((x + pt[0], y + pt[1], z), (x + pt[0], y + pt[1], z + 10), 1.11, 45)
        for h in range(0, 15):
            width = 8.8 * (1 - h / 15) ** 1.71 + 1.1
            w.oval((x, y, z + 9 + h), (width, width, 1.42), 17 if h == 0 else 73 + h % 3)
        z += 23
    vane(w, [x, y, z], style, 1.0 if main else 0.76, seed)


def gable(b, i, c, seed):
    s = c.source
    w = b.canvas
    # Exposed crest stitching. Do not continue a ridge into a higher wall.
    visible = (b.owner[c.loc] == i) & c.ridge & (c.edge >= 0)
    x, y = np.nonzero(visible)
    x += c.loc[0].start
    y += c.loc[1].start
    z = b.top[x, y].astype(int)
    w.a[x, y, z] = 2
    if "dormer" not in s.tags:
        w.a[x, y, z + 1] = 15
    else:
        return
    for j, near in ((0, 1), (-1, -2)):
        if j == 0 and set(s.tags).intersection(("bough", "cross")):
            continue
        d = unit(np.asarray(s.path[j]) - s.path[near])
        pt = np.asarray(s.path[j]) + d * (s.eaves - 1)
        end = norm(np.column_stack([x, y]) - pt)
        if not len(end) or end.min() > s.radius * 0.38:
            continue
        k = end.argmin()
        q = np.array([x[k], y[k], z[k]])
        w.line(q - [0, 0, 1], q + [0, 0, 10], 1.07, 104)
        w.oval(q + [0, 0, 4], 2.35, 106)
        if seed.random() < 0.62:
            w.tube([q, q + [*d * 2.3, 1], q + [*d * 5.4, 4], q + [*d * 5.0, 7.7]], 0.98, 105)
            w.oval(q + [*d * 5.0, 7.7], 1.37, 107)


def flue(w, x, y, z0, z1, rng):
    """Taper a masonry breast, then split it into one or two pots."""
    angle = rng.uniform(-0.45, 0.45)
    a, u, v, z = w.patch([x - 11, y - 11, z0 - 2], [x + 11, y + 11, z1 + 12])
    d = polar(angle)
    s = (u - x) * d[0] + (v - y) * d[1]
    t = (v - y) * d[0] - (u - x) * d[1]
    pairs = rng.random() < 0.55
    half = 5.9 if pairs else 4.3
    width = half + np.clip((z0 + 12 - z) * 0.23, 0, 4.0)
    course = np.floor(z / 3)
    face = (np.floor((s + 2 * course) / 6) + np.floor((t + 2 * course) / 6) + 3 * course) % 4
    core = (abs(s) < width) & (abs(t) < 4.37) & (z <= z1)
    a[core] = (33 + face[core]).astype(np.uint8)
    for delta, wid, ink in [
        (-8, 1.0, 37),
        (-7, 0.65, 34),
        (-3, 1.3, 34),
        (-2, 1.52, 36),
        (-1, 1.52, 37),
        (0, 1.0, 42),
    ]:
        a[(abs(s) < half + wid) & (abs(t) < 4.45 + wid) & (z == z1 + delta)] = ink
    for q in (-3.0, 3.0) if pairs else (0,):
        h = int(rng.integers(5, 11))
        rho = np.hypot(s - q, t)
        a[(rho < 2.6) & (z >= z1) & (z < z1 + h)] = 66
        a[(rho < 3.3) & (z >= z1 + h - 1) & (z < z1 + h + 1)] = 68
        a[(rho < 1.8) & (z == z1 + h)] = 41


def chimneys(b, rng):
    w = b.canvas
    candidates = []
    for i, c in enumerate(b.surfaces):
        s = c.source
        if s.tip or "dormer" in s.tags or s.radius < 18:
            continue
        visible = (b.owner[c.loc] == i) & (c.depth > 6) & ~c.ridge
        if visible.sum() < 330:
            continue
        safe = nd.distance_transform_edt(visible)
        u, v = np.nonzero(safe > 6.0)
        if not len(u):
            continue
        x = u + (c.loc[0].start or 0)
        y = v + (c.loc[1].start or 0)
        # Prefer an uphill flank, often behind the main roof.
        z = c.top[u, v].astype(float)
        score = z * 0.44 + y * 0.19 + np.abs(x - 192) * 0.154 + 7.0 * rng.random(len(x))
        k = score.argmax()
        candidates.append((score[k], x[k], y[k], int(z[k])))
    chosen = []
    for _, x, y, z in sorted(candidates, reverse=True):
        if len(chosen) >= 2 or z > 309:
            break
        if any(norm(np.array([x, y]) - q) < 87 for q in chosen):
            continue
        heights = b.top[x - 6 : x + 7, y - 6 : y + 7]
        start = int(heights.min()) - 3
        end = min(348, int(heights.max()) + int(rng.integers(17, 38)))
        if start < 5 or end - start > 69:
            continue
        flue(w, x, y, start, end, rng)
        chosen.append(np.array([x, y]))
        if rng.random() < 0.58:
            break
    b.details["chimneys"] = [v.tolist() for v in chosen]


def archivolts(b):
    # Offset from the carved boundary in 3-D and limit the relief to the
    # *outer* faces of the piers and spandrels.
    p = b.plan
    w = b.canvas
    for (along, t, top), v in zip(arches(p), p.voids):
        offset = (t - 1) * v["width"]
        x, y = np.nonzero(along & (offset < 7.4))
        lip = top[x, y]
        over = offset[x, y]
        width = v["width"]
        for z in range(p.z - 2, p.z + round(v["height"]) + 9):
            # Distance proxy in the plane of the vault.
            angle = np.arctan2(z - (p.z + v["height"] * 0.33), t[x, y] * width)
            in_arc = (z >= lip) & (z <= lip + 6.5) & (over <= 0.0)
            jamb = (over >= -0.9) & (over < 6.5) & (z <= lip + 5)
            rim = in_arc | jamb
            if not rim.any():
                continue
            edge = b.core[:, :, z] & ~nd.binary_erosion(b.core[:, :, z], iterations=2)
            face = nd.binary_dilation(edge, iterations=2)
            select = face[x, y] & rim
            if not select.any():
                continue
            a, bx = x[select], y[select]
            ink = 35 + np.floor(angle[select] * 6).astype(int) % 3
            w.a[a, bx, z] = ink


def embellish(b):
    seed = b.plan.rng(320)
    archivolts(b)
    if b.plan.method == "delta":
        from .promenade import walks

        walks(b)
    for i, c in enumerate(b.surfaces):
        s = c.source
        if s.field:
            continue
        if s.tip:
            inside = (b.owner[c.loc] == i) & (c.depth > s.radius * 0.76)
            if inside.any():
                turret(b.canvas, c, int(c.top[inside].max()), seed)
        elif s.hip < 0.25:
            gable(b, i, c, seed)
    if b.plan.method not in ("workshop", "airship"):
        chimneys(b, seed)
