"""Map the plan to carved rooms, doors, trellises, traffic, and furniture."""

import math
import numpy as np
from scipy.ndimage import minimum_filter
from environment import X, Y
from habitat import curve, stem, blade, weave
from routes import disk_line


def tower(w, site, p, sign):
    x, y, r, z = round(p.x), round(p.y), int(p.r), site.z
    foot = z - 24 * p.rise
    w.spin("keel", (x, y, foot), r, inverted=True, p=p.p)
    for level in range(foot, z + 1, 24):
        w.spin("arcade", (x, y, level), r, p=p.p, shell=3)
    hood = dict(hood=(9, 0.03, 1), bell=(8, 0.04, 1), petal=(7, 0.095, 3), spire=(6, 0.025, 1))
    n, wave, lift = hood[p.roof]
    # One shared set of cut profiles bends into flowers, turrets and windblown crowns.
    family = "petal" if site.kind == "flower" else p.roof
    if site.kind == "flower":
        n, wave, lift = 6 + int(r % 3), 0.13, 4
    w.spin(family, (x, y, z + 23), r, p=p.p, petals=n, wave=wave, lift=lift, twist=0.68, bend=p.lean, shell=3)
    top = z + 23 + round(w.k.profiles[family].bounds(r, 1)[2])
    a, b = (round(x + p.lean[0]), round(y + p.lean[1]))
    w.line((a, b, top - 7), (a, b, top + 1), 1.25, 105)
    if site.kind == "flower":
        # Connect the roof's neck back to a living stem. Keep a clear silhouette for signs.
        tx, ty, *_ = min(site.stems, key=lambda s: np.hypot(x - s[0], y - s[1]))
        dx, dy = np.array([tx - a, ty - b]) / max(1, np.hypot(tx - a, ty - b))
        tip = np.array([a, b, top - 2])
        elbow = tip + [dx * 10, dy * 10, 23]
        path = curve([[tx, ty, 143], [tx, ty, 226], [a + dx * 14, b + dy * 14, 238], elbow, tip], 36)
        stem(w, path, 6, 3.8, 65, True)
        for j in (12, 21):
            blade(w, path[j], math.atan2(dy, dx) + (-1 if j == 12 else 1) * 1.55, 26, 7, -20, 63)
        for j in range(n):
            angle = math.tau * j / n
            blade(w, tip, angle, 0.75 * r, 0.18 * r, -0.54 * r, 64)
            u, v = math.cos(angle), math.sin(angle)
            q = [x + u * r * 1.13, y + v * r * 1.13, z + 19]
            w.line(q, (x + u * r, y + v * r, z + 25), 0.78, 105)
            w.ball(q, 1.85, 131)
        if sign:
            w.put(sign, (x, y - r - 2, z + 26))
            w.line((x, y - r + 3, z + 27), (x, y - r - 3, z + 27), 1.4, 105)
    elif sign:
        w.put(sign, (a, b, top + 1))
    else:
        w.ball((a, b, top + 2), 2.2, 107)
    # Flatten the room floor, undercutting the inside of the lower moulding.
    rho = (np.abs(X - x) ** p.p + np.abs(Y - y) ** p.p) ** (1 / p.p)
    inside = rho <= r - 3
    w.a[inside, z + 1 : z + 21] = 0
    w.a[rho <= r, z - 1 : z + 1] = 36
    w.a[inside, z] = (36 + ((X // 4 + Y // 14) % 2))[inside]
    return inside


def tendrils(w, site, p, dist, seed):
    """Walk around the actual wall, looking for safe trellises between openings."""
    x, y, z = round(p.x), round(p.y), site.z
    phases = np.arange(0, math.tau, 0.05)
    rng = np.random.default_rng([seed, x, y])
    for turn in (0, 1):
        pts = []
        for t in phases[:40]:
            a = turn * math.pi + seed * 0.89 + 0.45 * t
            u, v = math.cos(a), math.sin(a)
            radius = (p.r + 1) / (abs(u) ** p.p + abs(v) ** p.p) ** (1 / p.p)
            i, j = round(x + u * radius), round(y + v * radius)
            if not (2 < i < 253 and 2 < j < 253 and dist[i, j] > 11):
                if len(pts) > 10:
                    break
                pts = []
                continue
            pts.append([i, j, z + 21 - t * (13 + 6 * p.rise)])
        if len(pts) < 6:
            continue
        pts = np.asarray(pts)
        inner = (x + (pts[0, 0] - x) * 0.91, y + (pts[0, 1] - y) * 0.91, pts[0, 2])
        w.line(pts[0], inner, 1.0, 65)
        stem(w, pts, 1.2, 0.8, 64)
        for j, q in enumerate(pts[::2]):
            w.ball(q + [rng.integers(-1, 2), 0, 1], 1.82, 65 + j % 3)
            if j % 4 == 1:
                w.ball(q + [1, -1, 0], 1.35, 16)


def boardwalk(w, site, layout, routes):
    z = site.z
    dist = np.minimum.reduce([disk_line(s["points"]) for s in routes])
    outside = np.ones(dist.shape, bool)
    # Stamped solid planks share a rail only at the boundary of the union of routes.
    for p in layout.pods:
        outside &= (np.abs(X - p.x) ** p.p + np.abs(Y - p.y) ** p.p) ** (1 / p.p) > p.r + 2
    outside &= np.hypot(X - 128, Y - 31) > 13
    lane = dist <= 8
    deck = lane & outside
    w.a[deck, z - 3 : z] = 64 if site.co else 34
    w.a[lane, z] = (36 + ((X // 4 + Y // 5) % 2))[lane]
    for r in routes:
        for a, b in zip(r["points"], r["points"][1:]):
            v = np.subtract(b, a)
            length = np.linalg.norm(v)
            if not length:
                continue
            n = np.array([-v[1], v[0]]) / length
            for d in np.arange(3, length, 5):
                center = a + d * v / length
                if not outside[tuple(np.rint(center).astype(int))]:
                    continue
                for side in (-1, 1):
                    i, j = np.rint(center + side * 7.5 * n).astype(int)
                    if not (1 <= i < 255 and 1 <= j < 255 and outside[i, j] and dist[i, j] > 6.7):
                        continue
                    w.line((i, j, z - 2), (i, j, z + 5), 1.14, 35)
                    w.ball((i, j, z + 6), 1.1, 105)
                    if int(d) % 30 == 3:
                        w.put("lantern", (i, j, z + 6))
    rails = outside & (dist > 6.6) & (dist <= 8.2)
    w.a[rails, z + 4 : z + 6] = 65 if site.co else 36
    w.a[rails, z + 5] = 105
    # Sweep a clear tube through wall intersections. Architraves stay on the outside.
    w.a[dist <= 6.55, z + 1 : z + 17] = 0
    w.a[dist <= 5.0, z + 17 : z + 19] = 0
    return dist


def lift(w, site):
    x, y = site.lift
    z = site.z
    w.box((x - 13, y - 13, 9), (x + 13, y + 13, 13), 20)
    w.box((x - 11, y - 11, 14), (x + 11, y + 11, 16), 36)
    # Ground landing and five wide treads facing the water or garden.
    for j in range(5):
        w.box((x - 8, y - 15 - 3 * j, 8), (x + 8, y - 12 - 3 * j, 16 - j), 36 + j % 2)
        for side in (-1, 1):
            w.ball((x + 8 * side, y - 14 - 3 * j, 17 - j), 1.25, 104)
    for h in (z - 3, z - 2, z - 1, z):
        w.a[np.hypot(X - x, Y - y) <= 14, h] = 35 if h < z else 37
    for side in [-1, 1]:
        i = x + side * 10
        for j in (y - 10, y + 10):
            w.box((i - 1, j - 1, 14), (i + 1, j + 1, z + 24), 34)
            for h in range(16, z + 25, 13):
                w.box((i - 1, j - 1, h), (i + 1, j + 1, h + 1), 105)
            w.ball((i, j, z + 26), 2.4, 106)
        for h in range(16, z - 7, 16):
            w.line((i, y - 10, h), (i, y + 10, h + 15), 1.25, 36)
            w.line((i, y + 10, h), (i, y - 10, h + 15), 1.25, 36)
        w.line((i, y, z + 20), (i, y, 14), 1, 104)
    w.spin("hood", (x, y, z + 22), 14, petals=8, wave=0.07)
    w.line((x, y, z + 35), (x, y, z + 45), 0.8, 105)
    w.ball((x, y, z + 45), 2.2, 131)
    # The moving pallet and the complete air column it traverses.
    w.a[121:136, 24:39, 14 : z + 17] = 0
    w.a[121:136, 24:39, z - 2 : z] = 104
    w.a[121:136, 24:39, z] = 37


def sockets(w, site, p, inside, dist, rooms, index):
    """Find a non-overlapping pack of oriented footprints with inward facing access."""
    z = site.z
    xy = np.array([round(p.x), round(p.y)])
    x0, y0 = xy
    tasks = sorted(p.tasks, key=lambda name: -np.prod(w.k.pieces[name].shape[:2]))
    # Keep station faces and approaches away from the door trajectory.
    base = (w.a[:, :, z] != 0) & ~w.a[:, :, z + 1 : z + 15].any(axis=2)
    empty = base & inside
    reach = minimum_filter(base, size=9)
    available = {}
    for task in tasks:
        width, depth, height = w.k.pieces[task].shape
        candidates = []
        for turn, (dx, dy) in enumerate(((0, 1), (-1, 0), (0, -1), (1, 0))):
            size = (width, depth) if dx == 0 else (depth, width)
            fits = minimum_filter(empty, size=size)
            i, j = np.where(fits)
            gap = depth // 2 + 5
            u, v = i - dx * gap, j - dy * gap
            ok = ((i - x0) * dx + (j - y0) * dy >= gap + 1) & (
                np.abs((i - x0) * dy - (j - y0) * dx) <= p.r * 0.63
            )
            i, j, u, v = i[ok], j[ok], u[ok], v[ok]
            ok = reach[u, v]
            i, j, u, v = i[ok], j[ok], u[ok], v[ok]
            score = (
                np.minimum(22, dist[i, j]) * 0.9
                + np.hypot(i - x0, j - y0) * 2
                - np.hypot(u - x0, v - y0) * 0.5
            )
            for k in np.argsort(-score)[::3][:16]:
                x, y = int(i[k]), int(j[k])
                box = (x - size[0] // 2, y - size[1] // 2, x + size[0] // 2, y + size[1] // 2)
                candidates.append((float(score[k]), turn, (x, y, z + 1), (int(u[k]), int(v[k])), box))
        available[task] = sorted(candidates, reverse=True)

    def overlaps(a, b):
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])

    def pack(selected, boxes, air):
        if len(selected) == len(tasks):
            return selected
        for item in available[tasks[len(selected)]]:
            _, _, _, (x, y), box = item
            access = (x - 4, y - 4, x + 4, y + 4)
            if any(overlaps(b, box) for b in boxes + air) or any(overlaps(b, access) for b in boxes):
                continue
            result = pack(selected + [item], boxes + [box], air + [access])
            if result:
                return result
        return None

    chosen = pack([], [], [])
    if chosen is None:
        raise ValueError("No access sockets: " + repr(p))
    for task, (_, turn, pos, access, _) in zip(tasks, chosen):
        w.put(task, pos, turn)
        rooms[task] = dict(pos=pos, access=access, turn=turn, pod=index)
    if "forge" in tasks:
        i, j, k = rooms["forge"]["pos"]
        # The riser starts at the back of the forge. It is kept separate from the entry.
        a, b, _ = rooms["bellows"]["pos"]
        w.line((i, j, z - 2), (a, b, z - 2), 1, 104)
        for h in range(z + 14, z + 53):
            w.box((i - 2, j - 2, h), (i + 2, j + 2, h), 34 if h % 6 < 2 else 41)
        w.box((i - 3, j - 3, z + 52), (i + 3, j + 3, z + 54), 104)
        w.box((i - 1, j - 1, z + 14), (i + 1, j + 1, z + 54), 0)


def assemble(w, site, program, layout, routes):
    interiors = []
    for i, p in enumerate(layout.pods):
        sign = program.kind if program.tasks[0] in p.tasks else None
        interiors.append(tower(w, site, p, sign))
    for i, u, v in layout.notes.get("buds", []):
        p = layout.pods[i]
        root = np.array([p.x + (p.r - 4) * u, p.y + (p.r - 4) * v, site.z - 6])
        blade(w, root, math.atan2(v, u), 15, 7, -2, 63)
    lift(w, site)
    dist = boardwalk(w, site, layout, routes)
    shoots = weave(w, site, layout, dist)
    for i, p in enumerate(layout.pods):
        tendrils(w, site, p, dist, site.seed + i)
    rooms = {}
    for i, (p, inside) in enumerate(zip(layout.pods, interiors)):
        sockets(w, site, p, inside, dist, rooms, i)
    return rooms, shoots
