"""Small rigid assets drawn once in socket coordinates, then stamped as-is.

+Y points away from the customer, Z=0 is the first block above the floor.
The generator only needs the socket dimensions, standing position and a target
on the front face. The contents may equally well be replaced with VOX art.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy import ndimage as nd
from .brief import KIT
from .volume import box3


class Block:
    def __init__(self, f):
        self.w, self.d, self.h = f.half, f.back, f.height
        self.a = np.zeros((2 * self.w + 1, 2 * self.d + 1, self.h), np.uint8)
        self.u, self.v, self.z = np.ogrid[-self.w : self.w + 1, -self.d : self.d + 1, : self.h]

    def box(self, x, y, z, X, Y, Z, c):
        assert -self.w <= x <= X <= self.w and -self.d <= y <= Y <= self.d and 0 <= z <= Z < self.h
        self.a[self.w + x : self.w + X + 1, self.d + y : self.d + Y + 1, z : Z + 1] = c

    def oval(self, x, y, z, a, b, h, c):
        self.a[((self.u - x) / a) ** 2 + ((self.v - y) / b) ** 2 + ((self.z - z) / h) ** 2 <= 1] = c

    def book(self, x, y, z, ink=117):
        self.box(x - 3, y - 2, z, x + 3, y + 2, z, 64)
        self.box(x - 2, y - 2, z + 1, x + 2, y + 1, z + 1, ink)
        self.box(x, y - 2, z + 1, x, y + 1, z + 1, 205)


def counter(p):
    for i in [-12, 0, 12]:
        p.box(i - 1, -4, 0, i + 1, 4, 9, 43)
        p.box(i - 1, -5, 2, i + 1, -4, 7, 47)
        p.box(i - 1, -5, 8, i + 1, -4, 8, 105)
    p.box(-11, -3, 0, 11, 4, 8, 52)
    for i in [-6, 6]:
        p.box(i - 4, -4, 2, i + 4, -4, 7, 55)
        p.box(i - 2, -4, 4, i + 2, -4, 5, 105)
    p.box(-14, -5, 9, 14, 5, 10, 45)
    p.box(-14, -5, 11, 14, 5, 11, 58)
    p.box(-13, -4, 11, 13, 4, 11, 55)
    p.box(-9, 0, 12, -8, 1, 15, 103)
    p.oval(-8.5, 0.5, 14, 2.2, 2.2, 1.1, 106)
    p.oval(9.5, -1, 12.5, 2.3, 2.1, 1.5, 74)
    p.book(0, 0, 12)


def anvil(p):
    u, v, z = p.u, p.v, p.z
    r = np.hypot(u, v)
    foot = r < 5.2 - z * 0.22
    p.a[foot & (z <= 5)] = 46
    p.a[foot & ((z == 1) | (z == 4))] = 42
    p.box(-4, -3, 5, 4, 3, 6, 92)
    p.box(-2, -2, 6, 2, 2, 9, 93)
    p.box(-6, -2, 9, 4, 2, 11, 94)
    p.a[(u > 4) & (np.abs(v) < (9 - u) * 0.69) & (z > 8 + (u - 4) * 0.42) & (z <= 11)] = 94
    p.a[:, :, 11][p.a[:, :, 11] > 0] = 96
    p.box(-5, -1, 11, -5, -1, 11, 91)


def furnace(p):
    u, v, z = p.u, p.v, p.z
    flank = 13 - np.clip((z - 16) * 0.54, 0, 8)
    chute = 8 - np.clip((z - 16) * 0.28, 0, 4)
    block = (abs(u) <= flank) & (abs(v) <= chute)
    # Offset joints across courses. A raised narrow stack can meet any roof.
    stone = 32 + (((u + ((z // 3) % 2) * 3) // 6 + v // 5 + z // 3) % 4)
    p.a[block] = stone[block]
    p.box(-13, -9, 0, 13, 9, 1, 34)
    p.box(-12, -9, 2, 12, 8, 2, 37)
    for a in [3, 17, 18]:
        p.box(-13, -9, a, 13, 8, a, 44 if a != 18 else 104)
    mouth = np.hypot(u, np.maximum(0, z - 9))
    opening = (v <= -3) & (z > 3) & (mouth < 7)
    p.a[(mouth >= 7) & (mouth < 9.2) & (v <= -7) & (z > 3)] = 36
    p.a[opening] = 91
    p.a[opening & (v < -3)] = 0
    for x, h in [(-4, 4), (-1, 6), (1, 8), (4, 4)]:
        p.oval(x, -5, 5, 1.9, 1.95, h, 128)
        p.oval(x, -6, 5, 1.3, 1.6, h * 0.61, 130)
    p.box(-6, -8, 4, 6, -7, 4, 129)
    for x in range(-6, 7, 3):
        p.box(x, -8, 4, x, -8, 6, 93)
    for h in [23, 27]:
        p.box(-8, -6, h, 8, 6, h, 104 if h == 23 else 32)
    p.oval(0, -8, 18, 2.1, 1, 2.1, 106)


def bellows(p):
    for x in [-8, 7]:
        p.box(x, -5, 0, x + 1, 5, 4, 45)
    p.box(-10, -5, 3, 9, 5, 4, 46)
    u, v, z = p.u, p.v, p.z
    k = np.clip((8 - u) * 0.057, 0, 1)
    d = (z - 5) / (0.12 + 0.88 * k)
    p.a[(np.abs(v) <= 4.85 + np.cos(d * 2.5)) & (d >= 0) & (d < 7)] = 83
    for color, base in [(85, 0), (65, 2.5), (85, 5), (47, 7.5)]:
        p.a[(abs(v) <= 5.1) & (abs(d - base) < 0.85)] = color
    p.a[(abs(v) <= 5.4) & (z > 4) & (abs(z - (5 + 8 * k)) < 1.28)] = 56
    p.box(7, -6, 4, 9, 6, 6, 103)
    p.box(9, -2, 4, 10, 2, 6, 105)
    p.box(-8, -2, 13, -7, 2, 14, 46)
    p.box(-10, -2, 14, -6, 2, 15, 44)
    p.box(-1, -5, 2, 0, 5, 3, 105)


def water(p):
    u, v, z = p.u, p.v, p.z
    r = np.hypot(u, v * 1.31)
    p.a[r < 9.06 + z * 0.12] = 45
    p.a[((z == 2) | (z == 7)) & (r < 9.5 + z * 0.12)] = 104
    p.a[(r < 8.3) & (z > 7)] = 0
    p.a[(r < 8.3) & (z == 8)] = 194
    p.oval(-3, 2, 8, 2.9, 0.71, 0.71, 197)
    p.oval(3, -1, 8, 2.8, 0.71, 0.71, 196)


def table(p, low):
    for x in [-11, 10]:
        for y in [-4, 3]:
            p.box(x, y, 0, x + 1, y + 1, low, 44)
    p.box(-12, -4, low - 1, 12, 4, low, 45)
    p.box(-13, -5, low + 1, 13, 5, low + 1, 56)


def bench(p):
    table(p, 4)
    p.box(-11, -4, 6, 11, 3, 6, 84)
    p.box(-12, 4, 5, 12, 5, 10, 45)
    p.box(-11, 3, 8, 11, 4, 9, 55)
    for x in [-13, 12]:
        p.box(x, -4, 4, x + 1, 5, 7, 46)
        p.box(x, -4, 8, x + 1, 5, 8, 104)


def desk(p):
    table(p, 8)
    p.book(-2, -1, 10, 119)
    p.box(-10, 2, 10, -7, 4, 12, 73)
    p.box(-9, 2, 13, -8, 3, 14, 91)
    p.oval(9, 1, 10, 2.7, 2.7, 0.8, 105)
    p.box(9, 1, 11, 9, 1, 15, 104)
    p.oval(9, 1, 15, 1.2, 1.2, 1.8, 131)


def crate(p, cx, cy, z, w, d, h):
    p.box(cx - w, cy - d, z, cx + w, cy + d, z + h, 52)
    for j in (z, z + h):
        p.box(cx - w, cy - d, j, cx + w, cy + d, j, 56)
    for x in (-w, w):
        p.box(cx + x, cy - d, z, cx + x, cy + d, z + h, 46)
    for i in range(-w, w + 1):
        p.box(
            cx + i,
            cy - d,
            z + round((w + i) * h / (2 * w)),
            cx + i,
            cy - d,
            z + round((w + i) * h / (2 * w)),
            58,
        )
    p.box(cx - w + 2, cy - d, z, cx - w + 2, cy + d, z + h, 44)
    p.box(cx + w - 2, cy - d, z, cx + w - 2, cy + d, z + h, 44)


def crates(p):
    crate(p, -6, 0, 0, 4, 7, 6)
    crate(p, 5, 0, 0, 5, 6, 9)
    crate(p, -5, 1, 7, 4, 5, 7)


def showcase(p):
    p.box(-11, -4, 0, 11, 4, 8, 45)
    p.box(-12, -5, 7, 12, 5, 8, 105)
    p.box(-11, -4, 8, 11, 4, 8, 71)
    p.box(-11, 4, 8, 11, 5, 18, 54)
    for i in [-8, 0, 8]:
        p.box(i - 2, -2, 9, i + 2, 2, 9, 55)
        p.oval(i, 0, 12.5, 2.4, 2.4, 3.4, 182 if i else 74)
        p.box(i - 1, 0, 15, i + 1, 1, 15, 106)
        p.box(i, 0, 16, i, 0, 17, 131)


def shelf(p):
    p.box(-12, 4, 0, 12, 5, 23, 43)
    for x in [-12, 11]:
        p.box(x, -4, 0, x + 1, 5, 23, 45)
    for z in [0, 7, 14, 22]:
        p.box(-13, -5, z, 13, 5, z + 1, 55)
    for j, ink in enumerate([74, 83, 65, 95, 84, 75, 63]):
        x = -10 + 3 * j
        p.box(x, -2, 2, x + 1, 3, 5 + j % 2, ink)
        p.box(x, -2, 3, x + 1, -2, 3, 105)
        p.oval(x, 1, 11, 1.5, 2.6, 2.4, 90 - ink % 7)
        if j % 2 == 0:
            p.oval(x, 1, 18, 2.2, 2.2, 2.8, 72 + j)
            p.box(x, 1, 20, x, 1, 21, 106)


def garden(p):
    p.box(-14, -8, 0, 14, 8, 7, 54)
    p.box(-14, -8, 5, 14, 8, 6, 46)
    p.box(-13, -7, 7, 13, 7, 7, 163)
    for x, y, h in [(-10, -3, 20), (0, -4, 16), (9, 0, 18), (-5, 3, 22), (4, 4, 19)]:
        p.box(x, y, 8, x, y, h - 1, 173)
        for k in range(4):
            a = k * 1.82
            p.oval(x + 2 * np.cos(a), y + 2 * np.sin(a), h - 3 - 2 * k, 3.3, 2.75, 1.71, 174 + k % 3)
        p.oval(x, y, h - 1, 2, 2, 2, 185 if x % 2 else 216)


def visitor():
    """A scale figure inside the radius-three, height-eighteen test cylinder."""
    from .brief import Fixture

    p = Block(Fixture("访客", 3, 3, 18))
    for x in (-2, 1):
        p.box(x, -1, 0, x + 1, 1, 4, 43)
        p.box(x, -2, 0, x + 1, 1, 1, 44)
    p.box(-2, -1, 4, 2, 1, 10, 75)
    p.box(-2, -2, 5, 2, -2, 9, 74)
    p.box(-2, -2, 6, 2, -2, 6, 103)
    p.box(0, -2, 6, 0, -2, 6, 106)
    p.box(-2, -2, 9, 2, 1, 10, 84)
    p.box(-2, -2, 11, 2, 1, 15, 116)
    p.box(-2, 0, 10, 2, 2, 15, 53)
    for side in (-1, 1):
        p.box(side * 3, 0, 6, side * 3, 0, 9, 76)
        p.box(side * 3, 0, 5, side * 3, 0, 6, 116)
        p.box(side, -2, 12, side, -2, 13, 91)
        p.box(side * 2, -2, 13, side * 2, 0, 15, 54)
    p.box(-2, -2, 15, 2, 2, 16, 74)
    p.oval(0, 0, 15, 3.1, 3.1, 1.1, 75)
    p.oval(0, 0, 16, 2.1, 2.1, 1.5, 77)
    p.oval(2, -1, 16, 1.1, 1.1, 1.5, 106)
    p.a[np.hypot(p.u, p.v)[:, :, 0] > 3] = 0
    return p.a


ART = dict(
    Counter=counter,
    Anvil=anvil,
    Furnace=furnace,
    Bellows=bellows,
    Water=water,
    Bench=bench,
    Desk=desk,
    Crates=crates,
    Showcase=showcase,
    Shelf=shelf,
    Garden=garden,
)


@lru_cache(maxsize=None)
def asset(role):
    p = Block(KIT[role])
    ART[role](p)
    p.a.setflags(write=False)
    return p.a


def instance(at, v, dims):
    """Return exact volume addressed by the unscaled prefab in this pose."""
    w, d, h = dims
    x, y, z = at
    r = np.hypot(w, d) / 2 + 1
    sl = box3([x - r, y - r, z], [x + r, y + r, z + h - 1])
    i, j = np.ogrid[sl[:2]]
    a = np.floor((i - x) * v[1] - (j - y) * v[0] + w / 2).astype(int)
    b = np.floor((i - x) * v[0] + (j - y) * v[1] + d / 2).astype(int)
    mask = (a >= 0) & (a < w) & (b >= 0) & (b < d)
    return sl, mask, a[mask], b[mask]


def stamp(record, *, data=None):
    """Rotate rigid art. Resolve diagonal cracks using the actual covered cells.

    Centre sampling can leave a lamp or a leaf touching only by a corner. If
    so, use the separating axes of the two squares to find the other touched
    voxels. Fill only short missing links inside the original reservation.
    """
    at = record["socket"]
    u, v = record["look"]
    if data is None:
        data = asset(record["role"])
    sl, mask, a, b = instance(at, (u, v), data.shape)
    result = np.zeros((*mask.shape, data.shape[2]), np.uint8)
    result[mask] = data[a, b]
    labels, n = nd.label(result)
    if n == 1:
        return sl, mask, result[mask]
    main = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    i, j = np.nonzero(mask)
    x, y = i + sl[0].start - at[0], j + sl[1].start - at[1]
    dx = v * x - u * y + (data.shape[0] - 1) / 2
    dy = u * x + v * y + (data.shape[1] - 1) / 2
    half = (1 + abs(u) + abs(v)) / 2
    fringe = np.zeros_like(result)
    best = np.full_like(result, 4.0, dtype=np.float32)
    for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        c, d = a + di, b + dj
        r, s = dx - c, dy - d
        cross = np.maximum.reduce([abs(r), abs(s), abs(v * r + u * s), abs(v * s - u * r)]) < half
        hit = cross & (c >= 0) & (d >= 0) & (c < data.shape[0]) & (d < data.shape[1])
        loc = i[hit], j[hit]
        ink = data[c[hit], d[hit]]
        cost = (r[hit] ** 2 + s[hit] ** 2)[:, None]
        update = (ink != 0) & (cost < best[loc])
        best[loc] = np.where(update, cost, best[loc])
        fringe[loc] = np.where(update, ink, fringe[loc])
    allowed = (fringe != 0) | (result != 0)
    attached = labels == main
    other = (result != 0) & ~attached
    # Only backtrack as far as a detached sample. Do not expand the outline.
    while other.any():
        layers = [attached]
        while not (layers[-1] & other).any():
            layer = nd.binary_dilation(layers[-1], mask=allowed)
            if np.array_equal(layer, layers[-1]):
                raise ValueError("No covered face path inside a rigid fixture")
            layers.append(layer)
        pt = tuple(np.argwhere(layers[-1] & other)[0])
        for layer in reversed(layers[1:-1]):
            neighbors = np.asarray(pt) + np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
            valid = neighbors[((neighbors >= 0) & (neighbors < result.shape)).all(axis=1)]
            options = valid[layer[tuple(valid.T)]]
            pt = tuple(options[best[tuple(options.T)].argmin()])
            result[pt] = fringe[pt]
        attached = nd.binary_propagation(attached, mask=result != 0)
        other = (result != 0) & ~attached
    return sl, mask, result[mask]


def available(canvas, record):
    sl, mask, a, b = instance(record["socket"], record["look"], record["size"])
    view = canvas.a[sl]
    floor = canvas.a[sl[:2] + (sl[2].start - 1,)]
    return int(np.count_nonzero(view[mask])), int(np.count_nonzero(floor[mask] == 0))


def furnish(canvas, anchors):
    """An occupied or floating reservation is a failure. Never erase a wall to fit."""
    failures = []
    for k, r in enumerate(anchors[1:], 1):
        data = asset(r["role"])
        assert list(data.shape) == r["size"]
        hit, hole = available(canvas, r)
        if hit or hole:
            failures.append(dict(index=k, occupied=hit, unsupported=hole))
            continue
        sl, mask, contents = stamp(r)
        canvas.a[sl][mask] = contents
    return failures
