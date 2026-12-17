"""A working vertical ferry with a fixed frame, car, counterweight and two ropes.

The prefab publishes landing locations, a swept envelope and an integer stroke.
Placement reads the finished solid, including cliffs, eaves and arches. A final
test checks every occupied voxel of the moving parts against the fixed world.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
import numpy as np
from scipy import ndimage as nd

from .approach import approach
from .runs import Frame, index
from .volume import N, C, X, Y, Canvas, norm, spline, unit

LOW = 18
CAR = range(220, 230)
WEIGHT = range(230, 233)
TETHERS = (233, 234)


@dataclass
class Shaft:
    x: int
    y: int
    side: int
    top: int
    walk: np.ndarray
    cost: float

    @property
    def return_x(self):
        return self.x + self.side * 30

    @property
    def home(self):
        return LOW + round((self.top - LOW) * 0.43)

    def record(self):
        return dict(
            x=self.x,
            y=self.y,
            side=self.side,
            low=LOW,
            high=self.top,
            home=self.home,
            return_x=self.return_x,
            apex=self.top + 39,
            walk=self.walk.round(2).tolist(),
            sitting_cost=round(self.cost, 4),
        )


def sockets(b):
    """Alternate access points on true low walls, including the original gate."""
    from .facade import survey

    for face in survey(b):
        if face.level > 0:
            continue
        run = face.run
        uniform = nd.uniform_filter1d(face.valid.astype(float), 25, mode="wrap")
        for j in np.flatnonzero((uniform > 0.64) & face.valid & (run.normal[:, 1] < -0.57))[::6]:
            n, q = run.normal[j], run.xy[j]
            if q[1] < 98 or q[1] > 265:
                continue
            if b.core[*index(q - n * 8), b.plan.z + 12]:
                yield run.frame(j)


def landing(b, shore, entry):
    """Find a clear shaft and a path from the actual door to its raised dock."""
    # The entire travel corridor, roof, side rails and return are reserved in
    # advance. The clearance test below checks the final, more detailed shapes.
    z = b.plan.z
    room = (shore.height < LOW - 4) & ~b.core[:, :, LOW - 4 : z + 68].any(axis=2)
    room &= ~b.canvas.a[:, :, LOW - 4 : z + 68].any(axis=2)
    room = nd.minimum_filter(room, size=(75, 41), mode="constant", cval=0)
    valid = room & (Y >= 54) & (Y <= 178) & (X > 42) & (X < N - 43)
    valid &= (X % 3 == 0) & (Y % 3 == 0)
    cells = np.column_stack(np.nonzero(valid))
    if not len(cells):
        return None, None
    edge = np.hypot(cells[:, 0] - C, cells[:, 1] - C)
    clearance = np.minimum(cells, N - 1 - cells).min(1)
    static = np.maximum(0, edge - 151) ** 1.33 * 0.55 + np.maximum(0, 49 - clearance) ** 2 * 0.35
    static += np.maximum(0, abs(cells[:, 0] - C) - 119) * 0.53
    fixed = b.core[:, :, z + 1 : z + 25].any(axis=2)
    solid = b.canvas.a[:, :, z + 1 : z + 23].any(axis=2)
    clearance = nd.distance_transform_edt(~solid)
    high = shore.height > z - 1
    all_doors = ([entry] if entry else []) + list(sockets(b))
    best = None
    # Connect a small number of low-cost placements, leaving room to curve at both ends.
    for g in all_doors:
        origin = g.center
        penalty = max(0, 4.5 - clearance[index(origin + g.out * 9)]) * 18
        end = cells + [0, 24]
        d = end - (origin + g.out * 14)
        travel = norm(d)
        angle = unit(d) @ g.out
        predictor = static + penalty + abs(travel - 49) * 0.25 + np.maximum(0.0, 0.53 - angle) * 42
        predictor += np.maximum(0, end[:, 1] - origin[1] + 18) * 5
        predictor += np.maximum(0, 52 - travel) * 0.042
        predictor += np.maximum(0, 44 - norm(origin - end)) * 1.5
        predictor += np.maximum(0, 155 - origin[1]) * 0.068 + max(0, origin[1] - 187) * 0.11
        predictor += np.abs(cells[:, 0] - C) * -0.074 + abs(g.out[0]) * 0.85
        predictor += np.maximum(0, 41 - np.abs(cells[:, 0] - C)) * 1.4
        predictor += max(0.0, g.out[1] + 0.98) * 6.0
        if g is entry:
            predictor -= 5.2
        # A doorway whose entire shortlist is worse cannot win on clearance.
        if best and predictor.min() > best[0]:
            continue
        for j in np.argsort(predictor)[:6]:
            score = predictor[j]
            if best and score > best[0]:
                break
            x, y = map(int, cells[j])
            stop = np.array([x, y + 14.0])
            a = spline(
                [origin, origin + g.out * 14, (origin + g.out * 18 + end[j]) * 0.5, [x, y + 28.0], stop], 1.48
            )
            a[:, 1] = np.maximum(a[:, 1], y + 14)
            tangent = unit(np.gradient(a, axis=0))
            coord = (
                a[8:, None, :]
                + np.array([-9.0, -5.0, 0.0, 5.0, 9.0])[None, :, None]
                * np.c_[tangent[8:, 1], -tangent[8:, 0]][:, None, :]
            )
            index2 = index(coord)
            score += 9.0 * np.sum(fixed[index2]) + 1.7 * np.sum(high[index2])
            score += np.maximum(0, 5 - clearance[index(a[5:])]).sum() * 12
            turn = norm(np.diff(tangent, axis=0))
            score += 15 * turn.max() + 0.74 * np.sum(turn)
            score += max(0, 16 - float(np.minimum(a, N - a).min())) * 46
            if not best or score < best[0]:
                side = 1 if x > C else -1
                best = (float(score), Shaft(x, y, side, z, a, float(score)), g)
    if best is None:
        return None, None
    return best[1:]


def access(s):
    return approach(0.0, np.c_[s.walk, np.full(len(s.walk), s.top)], 9.4, s.top)


def walkways(w, s):
    """A curved upper gangway and low landing in the open water."""
    x, y, z = s.x, s.y, s.top
    path = np.c_[s.walk, np.full(len(s.walk), z)]
    a = access(s)
    mask = (a.offset < 10.5) & (Y >= y + 13)
    q, r = np.nonzero(mask)
    floor = 53 + (a.station[q, r] // 2) % 4
    for k, ink in enumerate((floor, 46, 44, 105, 43, 42)):
        w.a[q, r, z - k] = ink
    for sign in (-1, 1):
        posts = np.array([a.side(i, sign, 1.0) for i in range(7, len(path))])
        posts[:, 1] = np.maximum(posts[:, 1], y + 15)
        for h, radius, col in [(10.5, 1.23, 45), (11.75, 0.8, 105), (4, 0.89, 46)]:
            w.tube(posts + [0, 0, h], radius, col, False)
        for v in posts[::6]:
            w.line(v - [0, 0, 3], v + [0, 0, 11], 1.23, 44)
            w.oval(v + [0, 0, 11], 1.72, 105)
        w.tube(
            [
                [x + sign * 20, y + 3, z - 23],
                [x + sign * 20, y + 17, z - 15],
                posts[-min(20, len(posts))] - [0, 0, 3],
            ],
            2.3,
            44,
            False,
        )

    # The two threshold edges are always outside the swept box.
    def stage(y0, y1, h, width=13):
        w.box((x - width, y0, h - 4), (x + width, y1, h - 1), 44)
        for py in range(y0, y1 + 1):
            w.box((x - width, py, h), (x + width, py, h), 53 + (py // 3) % 4)

    stage(y + 13, y + 25, z)
    stage(y - 41, y - 13, LOW, 18)
    for side in (-1, 1):
        for yy in (y - 15, y - 36):
            pos = [x + side * 16, yy, LOW]
            w.line([*pos[:2], 5], [*pos[:2], LOW + 5], 2.68, 43)
            w.oval([*pos[:2], LOW + 3], (3, 3, 1.23), 104)
    # Extend a finger pier toward the center of the inlet.
    sign = -s.side
    length = min(76, abs(x - C) + 32)
    for i in range(18, length + 1):
        xx = x + i * sign
        w.box([xx, y - 38, LOW - 4], [xx, y - 19, LOW - 1], 44)
        w.box([xx, y - 38, LOW], [xx, y - 19, LOW], 54 + (i // 3) % 3)
        if (i - 18) % 23 == 0 or i == length:
            for dy in (-37, -20):
                w.line([xx, y + dy, 5], [xx, y + dy, LOW + 5], 2.0, 43)
                w.oval([xx, y + dy, LOW + 2], (2.36, 2.36, 1.15), 105)
    for k, yy in enumerate((y - 30, y - 22)):
        q = [x + sign * (length - 7), yy, LOW + 3]
        w.box([q[0] - 3, q[1] - 3, q[2] - 3], [q[0] + 3, q[1] + 3, q[2] + 3], 51 + k * 2)
        w.line([q[0] - 3, q[1] - 3, q[2] + 3], [q[0] + 3, q[1] + 3, q[2] + 3], 1, 104)
    return a


def drive(w, s):
    """Guides are outside the car. Two sheaves span the free rope lines."""
    x, y, z = s.x, s.y, s.top
    cap = z + 47
    for sign in (-1, 1):
        a = x + 20 * sign
        w.box([a - 2, y - 3, 7], [a + 2, y + 3, cap + 2], 43)
        w.box([a - 1, y - 4, 7], [a + 1, y - 3, cap], 47)
        w.box([a - 4, y - 5, 6], [a + 4, y + 5, LOW + 1], 34)
        for h in range(LOW, cap, 24):
            w.box([a - 3, y - 4, h], [a + 3, y + 4, h + 1], 104)
        w.line([a, y, LOW + 16], [a, y - 16, LOW - 2], 2.13, 45)
        w.line([a, y, LOW + 16], [a, y + 14, 6], 2.33, 43)
        # The anchors rest on the seabed even when the map is viewed without water.
        w.box([a - 4, y - 4, 3], [a + 4, y + 4, 11], 33)
        w.box([a - 1, y - 5, LOW + 3], [a + 1, y - 4, LOW + 12], 130)
        w.box([a - 2, y - 6, LOW + 13], [a + 2, y - 4, LOW + 14], 105)
    # Counterweight rides between parallel bronze rails.
    b = s.return_x
    for dy in (-8, 8):
        w.line([b, y + dy, 10], [b, y + dy, cap + 3], 1.16, 43)
    w.box([b - 5, y - 9, 5], [b + 5, y + 9, LOW - 3], 34)
    w.line([b, y, 9], [x + 20 * s.side, y, 9], 3.28, 33)
    begin = min(x - 23, b - 5)
    end = max(x + 23, b + 5)
    for dy in (-8, 8):
        w.box([begin, y + dy - 1, cap - 5], [end, y + dy + 1, cap + 1], 44)
        w.line([begin, y + dy, cap - 5], [end, y + dy, cap - 5], 1.17, 105)
        w.line([x + 20 * s.side, y + dy, cap - 4], [b, y + dy, cap + 6], 1.63, 45)
    for side in (-1, 1):
        a = x + 20 * side
        w.box([a - 2, y - 8, cap - 1], [a + 2, y + 8, cap + 5], 44)
        w.line([a, y, cap - 16], [a, y - 9, cap], 2.27, 45)
        w.line([a, y, cap - 16], [a, y + 9, cap], 2.27, 45)
    for cx, r0 in [(x, 7.0), (b, 6.0)]:
        t = np.linspace(0, 2 * pi, 61)
        loop = np.c_[cx + r0 * np.cos(t), np.full(len(t), y), cap + r0 * np.sin(t)]
        for yy in (-1.0, 1.0):
            w.tube(loop + [0, yy, 0], 1.27, 105, False)
        for a in t[::10]:
            w.line([cx, y, cap], [cx + r0 * np.cos(a), y, cap + r0 * np.sin(a)], 1.12, 104)
        w.line([cx, y - 11, cap], [cx, y + 9, cap], 1.96, 43)
        w.oval([cx, y - 11, cap], 2.71, 106)
    w.line([x, y, cap + 7], [b, y, cap + 6], 1.15, 44)
    for cx in (x, b):
        w.box([cx, y, cap - 8], [cx, y, cap], 44)
    # Shelter with a swept copper peak.
    for dx in (-19, 19):
        for dy in (-10, 10):
            w.line([x + dx, y + dy, cap], [x + dx, y + dy, cap + 12], 1.48, 45)
    for dx in range(-26, 27):
        h = round(cap + 11 + 12 * (1 - abs(dx) / 26) ** 1.69)
        w.box([x + dx, y - 13, h - 3], [x + dx, y + 13, h], 3 + dx % 4)
        w.box([x + dx, y - 14, h - 2], [x + dx, y - 13, h], 14)
        w.box([x + dx, y - 14, h], [x + dx, y - 13, h], 18)
    w.line([x, y - 14, cap + 23], [x, y + 13, cap + 23], 1.14, 105)
    w.oval([x, y - 14, cap + 25], 2.52, 106)


def car(w, s):
    """Modular cage. Open at front and back, 23 voxels of usable headroom."""
    x, y, z = s.x, s.y, s.home
    for h, r, c in [(-3, 13, 221), (-2, 14, 222), (-1, 14, 225), (0, 13, 224)]:
        w.box([x - r, y - 12, z + h], [x + r, y + 12, z + h], c)
    for i in (-1, 1):
        for j in (-1, 1):
            a = x + 12 * i
            b = y + 10 * j
            w.line([a, b, z], [a, b, z + 23], 1.8, 222)
            w.oval([a, b, z + 3], 2.11, 225)
            w.oval([a, b, z + 20], 1.98, 225)
        for k in (3, 20):
            w.box([x + i * 12, y - 2, z + k - 1], [x + i * 16, y + 2, z + k + 1], 226)
        w.box([x + i * 12, y - 10, z + 2], [x + i * 12, y + 10, z + 21], 228)
        for k in (9, 13):
            w.line([x + i * 12, y - 10, z + k], [x + i * 12, y + 10, z + k], 0.98, 223)
        w.line([x + i * 12, y, z + 2], [x + i * 12, y, z + 22], 1.18, 223)
    for dx in range(-14, 15):
        h = round(23 + 7 * (1 - abs(dx) / 14) ** 1.38)
        w.box([x + dx, y - 12, z + h - 3], [x + dx, y + 12, z + h], 220 if abs(dx) < 14 else 225)
        for dy in (-12, 12):
            w.box([x + dx, y + dy, z + h - 2], [x + dx, y + dy, z + h], 225)
    w.line([x, y, z + 28], [x, y, z + 34], 1.59, 222)
    w.oval([x, y, z + 32], 2.18, 225)
    # Use a tagged return, always opposite the carriage.
    xc = s.return_x
    bottom = s.top + LOW - z + 3
    w.box([xc - 3, y - 4, bottom], [xc + 3, y + 4, bottom + 19], 230)
    for h in (0, 2, 8, 16, 19):
        w.box([xc - 4, y - 4, bottom + h], [xc + 4, y + 4, bottom + h + 1], 231 if h in (0, 8, 19) else 232)
    for j in (-1, 1):
        w.line([xc - 3, y + j * 5, bottom + 1], [xc + 3, y + j * 5, bottom + 18], 1.02, 231)


def rope(w, s):
    w.a[s.x, s.y, s.home + 36 : s.top + 39] = 233
    w.a[s.return_x, s.y, s.top + LOW - s.home + 24 : s.top + 39] = 234


def audit(w, s):
    """Count all static contacts over the complete stroke, including the endpoints."""
    a = w.a
    fixed = (a < 220) | (a > 234)
    fixed &= a != 0
    count = 0
    first = None
    volume = {}
    for part, ids, sign in [("car", CAR, 1), ("return", WEIGHT, -1)]:
        x, y, z = np.nonzero((a >= ids.start) & (a < ids.stop))
        volume[part] = len(x)
        for h in range(LOW, s.top + 1):
            at = z + (h - s.home) * sign
            hits = fixed[x, y, at]
            count += int(hits.sum())
            if first is None and hits.any():
                k = int(hits.argmax())
                first = [part, h, int(x[k]), int(y[k]), int(at[k]), int(a[x[k], y[k], at[k]])]
    # The cables are retracted and extended, not translated rigidly.
    for x, low in [(s.x, LOW + 36), (s.return_x, LOW + 24)]:
        count += int(fixed[x, s.y, low : s.top + 39].sum())
    return dict(positions=s.top - LOW + 1, collisions=count, first_hit=first, parts=volume)


def berth(w, s):
    """Ocean outside the shore can expand below a pier; no stone is altered."""
    x, y = s.x, s.y
    reach = min(76, abs(x - C) + 32)
    left = min(x - 27, x - s.side * reach)
    right = max(x + 27, x - s.side * reach)
    dx = np.maximum(0, np.maximum(X - right, left - X))
    dy = np.maximum(0, abs(Y - y + 18) - 22.0)
    water = (w.a[:, :, 8] >= 190) & (w.a[:, :, 8] <= 199)
    for k in range(3, 10):
        rim = 18.0 + 1.88 * np.sin(0.116 * X) + 1.51 * np.sin(0.18 * Y + 0.11 * X)
        wet = (
            (np.hypot(dx, dy) < rim - 1.7 * abs(6 - k))
            & (w.a[:, :, k] == 0)
            & ~water
            & (X > 5)
            & (Y > 5)
            & (X < N - 6)
        )
        phase = np.sin(0.42 * Y + 0.32 * np.cos(0.19 * X) + np.sin(0.055 * X))
        ink = np.rint(193.5 + phase * 1.34 + np.sin(0.16 * X + 0.21 * Y) * 0.76)
        w.a[:, :, k][wet] = ink[wet]


def install(b, s):
    w = b.canvas
    berth(w, s)
    walkways(w, s)
    drive(w, s)
    mobile = Canvas()
    car(mobile, s)
    rope(mobile, s)
    moving = mobile.a != 0
    before = int(np.sum(moving & (w.a != 0)))
    np.copyto(w.a, mobile.a, where=moving)
    spec = s.record()
    spec.update(audit(w, s), overwritten=before)
    b.details["lift"] = spec
    return spec


def position(source, info, height):
    """Replay an integer position from the immutable home model."""
    h = int(height)
    if not info["low"] <= h <= info["high"]:
        raise ValueError("outside lift travel")
    w = Canvas(source.a.copy())
    a = w.a
    a[(a >= CAR.start) & (a <= TETHERS[-1])] = 0
    for ids, sign in ((CAR, 1), (WEIGHT, -1)):
        x, y, z = np.nonzero((source.a >= ids.start) & (source.a < ids.stop))
        at = z + sign * (h - info["home"])
        if np.any(a[x, y, at]):
            raise ValueError("solid in travel corridor")
        a[x, y, at] = source.a[x, y, z]
    a[info["x"], info["y"], h + 36 : info["apex"]] = 233
    a[info["return_x"], info["y"], info["high"] + LOW - h + 24 : info["apex"]] = 234
    return w


def passengers(b, radius=3, height=18):
    """Check the doorsill approach, not the locked door or climbable interiors."""
    info = b.details["lift"]
    x, y = info["x"], info["y"]
    gate = Frame(np.array(b.details["entry"][:2]), np.array(b.details["entry"][2:]))
    probes = []
    for floor, aim in ((LOW, np.array([x, y - 29])), (info["high"], gate.center + gate.out * 9)):
        w = position(b.canvas, info, floor)
        a = w.a
        available = (a[:, :, floor] != 0) & ~a[:, :, floor + 1 : floor + height + 1].any(2)
        # Require support under all points, not just the center.
        ok = nd.distance_transform_edt(available) > radius
        labels, _ = nd.label(ok)
        i, j = index(aim)
        nearby = labels[max(0, i - 3) : i + 4, max(0, j - 3) : j + 4]
        reached = (labels[x, y] > 0) and (nearby == labels[x, y]).any()
        probes.append(
            dict(
                level=int(floor),
                connected=bool(reached),
                goal=[int(i), int(j)],
                at_center=bool(ok[x, y]),
                at_goal=bool(ok[i, j]),
            )
        )
    return probes
