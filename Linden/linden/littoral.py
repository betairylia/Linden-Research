"""A family of jointed coastal outcrops, with no input from the house.

A tilted bed and two oblique sets of cracks cut across an entire outcrop.
The same planes have to be visible through different rock faces. Erosion is
evaluated close to the boundary so a fine crack need not split a whole island.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import ndimage as nd

from .land import noise
from .volume import N, C, X, Y, Canvas, polar, norm
from .runs import runs, index


@dataclass
class Shore:
    seed: int
    family: str
    canvas: Canvas
    height: np.ndarray
    portals: list
    ridge: list
    beds: list
    axis: np.ndarray
    sea: np.ndarray
    dressing: int

    def record(self):
        return dict(
            family=self.family,
            ridge=self.ridge,
            portals=self.portals,
            beds=self.beds,
            axis=self.axis.tolist(),
            seed=self.seed,
            loose_stone=self.dressing,
        )


def plane(rng, low, high):
    """Tables of distance to the closest joint and recess of the current bed."""
    t = -600.0
    cuts = []
    while t < 620:
        cuts.append(t)
        t += rng.uniform(low, high)
    places = np.arange(-500, 501)
    j = np.searchsorted(cuts, places)
    gap = np.minimum(places - np.take(cuts, j - 1), np.take(cuts, j) - places)
    bias = rng.uniform(-1.0, 1.0, len(cuts))
    return np.stack([gap, bias[j]]).astype("f"), np.round(cuts, 2).tolist()


def disk(u, v, width, depth, power, rotation):
    c, s = polar(rotation).astype("f")
    a = abs((c * u + s * v) / width)
    b = abs((c * v - s * u) / depth)
    return (1 - (a**power + b**power) ** (1 / power)) * min(width, depth)


def raised_beds(rng, kind):
    """Spines run across the shore. A lateral fault may offset either half."""
    low, high = rng.uniform(91, 129), rng.uniform(126, 165)
    k = rng.choice([-1.0, 1.0])
    sag = rng.uniform(-32, 38)
    angle = rng.uniform(-0.25, 0.25)
    broad = rng.uniform(49, 65)
    ridge = []
    portals = []

    def add(x, y, w, d, z):
        ridge.append(
            dict(
                u=x,
                v=y,
                w=w,
                d=d,
                z=z,
                tilt=rng.uniform(-0.61, 0.61),
                shape=rng.uniform(2.3, 5.0),
                loss=rng.uniform(-0.12, 0.15),
            )
        )

    def bore(x, w, h):
        portals.append(
            dict(
                u=x,
                width=w,
                height=h,
                lean=rng.uniform(-0.14, 0.14),
                skew=rng.uniform(-0.19, 0.19),
                shape=rng.uniform(1.65, 2.53),
            )
        )

    if kind == "arc":
        for x in [-96, -52, 0, 51, 96]:
            y = sag * (x / 89) ** 2 + angle * x
            z = low + (high - low) * (0.5 + 0.45 * k * x / 96) + rng.uniform(-15, 10)
            add(x, y, rng.uniform(38, 55), broad * rng.uniform(0.76, 1.17), z)
        bore(rng.uniform(-18, 18), rng.uniform(34, 60), low * rng.uniform(0.59, 0.86))
    elif kind == "pillars":
        for x, y in [(-94, 7), (-69, 39), (58, 0), (97, -7)]:
            add(
                x * k,
                y + angle * x,
                rng.uniform(35, 56),
                broad * rng.uniform(0.63, 1.01),
                high + rng.uniform(-22, 0) if x > 0 else low + rng.uniform(-21, 12),
            )
        add(k * rng.uniform(-103, 101), rng.uniform(37, 69), 30, 32, low * rng.uniform(0.43, 0.77))
        if rng.random() < 0.62:
            add(8, 8, 62, 43, rng.uniform(44, 63))
        bore(rng.uniform(-18, 18), rng.uniform(24, 39), rng.uniform(42, 69))
    elif kind == "headland":
        a = rng.uniform(38.0, 69.0)
        for x, y in [(-94, 18), (-59, -17), (-15, -1), (32, 28), (65, 24), (95, -25)]:
            z = high - min(72, abs(x + a) * rng.uniform(0.35, 0.65))
            add(x * k, y + angle * x, rng.uniform(34, 63), broad * rng.uniform(0.73, 1.19), z)
        bore(-k * 23, rng.uniform(23, 41), high * rng.uniform(0.4, 0.59))
    elif kind == "double":
        for j in range(7):
            x = (j - 3) * 36
            add(
                x,
                angle * x + 12 * np.cos(0.052 * x),
                rng.uniform(31, 47),
                broad * rng.uniform(0.72, 1.04),
                high - 0.27 * abs(x - 29 * k) + rng.uniform(-8, 18),
            )
        for sign in [-1, 1]:
            bore(sign * rng.uniform(43.0, 61.0), rng.uniform(23, 37), rng.uniform(52.0, 91.0))
    else:
        raise ValueError(kind)
    # The detached skerries, toes and shelves are visible even without buildings.
    for j in range(int(rng.integers(6, 11))):
        a = rng.uniform(0, 2 * pi)
        x, y = polar(a) * rng.uniform(100.0, 149.0) * [1.0, 0.75]
        if y < -20 and abs(x) < 65:
            continue
        add(
            x,
            y,
            rng.uniform(13, 31),
            rng.uniform(14, 36),
            rng.uniform(17.0, 42.0) if y < 0 else rng.uniform(15.0, 78.0),
        )
    return ridge, portals


def talus(w, seed):
    """Terraces shed clusters of rotated, chipped blocks toward the surf."""
    rng = np.random.default_rng([seed, 998])
    waterline = w.a[:, :, 12] > 0
    keep = nd.distance_transform_edt(~waterline)
    for loop in runs(nd.gaussian_filter(waterline.astype("f"), 3) > 0.47):
        if len(loop) < 84:
            continue
        spacing = rng.uniform(53.0, 89.0)
        for j in rng.integers(0, len(loop), max(1, int(len(loop) / spacing))):
            out = loop.normal[j]
            q = loop.xy[j] + out * rng.uniform(1.0, 13.0)
            length = norm(q - C)
            if length > 163:
                continue
            size = rng.uniform(5.5, 17.1)
            high = rng.uniform(0.58, 2.27)
            for k in range(rng.integers(3, 9)):
                r = size if not k else size * rng.uniform(0.18, 0.81)
                p = q if not k else q + polar(rng.uniform(-pi, pi)) * size * rng.uniform(0.75, 2.1)
                if norm(p - C) > 169 or keep[index(p)] > 39 or np.minimum(p, N - p).min() < r + 4:
                    continue
                a, b = r * rng.uniform(0.75, 1.19, 2)
                h = 8 + r * (high if not k else rng.uniform(0.44, 1.02))
                extent = max(a, b) * 1.55
                wall, x, y, z = w.patch([*(p - extent), 4], [*(p + extent), h + r * 0.53])
                tilt = rng.uniform(-0.258, 0.251)
                dx = x - p[0] + (z - 8) * tilt
                dy = y - p[1] - (z - 8) * 0.28
                horizontal = disk(dx, dy, a, b, rng.uniform(2.1, 5.85), rng.uniform(-pi, pi))
                lid = h + 0.22 * dx - 0.16 * dy
                depth = np.minimum(horizontal, lid - z)
                depth = np.minimum(depth, (lid - z) * 0.7 + horizontal - r * 0.26)
                mask = (depth > 0) & (wall == 0)
                ink = int(rng.integers(142, 147))
                wall[mask] = (ink + ((z > 13) & (depth > 1)).astype(int) - 1 * (z < 10))[mask]
                if h > 23:
                    wall[mask & (z > lid - 2.1)] = 153


def sea(w, rng, land, rough, grit, broad):
    """Place a shallow tilted swell, running lines of foam around low rock."""
    waterline = (w.a[:, :, 9] > 0) | (w.a[:, :, 10] > 0)
    shore = nd.distance_transform_edt(~waterline)
    c, s = polar(rng.uniform(-0.37, 0.46))
    u, v = (X - C) * c + (Y - C) * s, (Y - C) * c - (X - C) * s
    r = np.hypot(u * 0.98, v * 1.058)
    edge = np.minimum(np.minimum(X, Y), np.minimum(N - X, N - Y))
    d = np.minimum(np.maximum(176 - r + 5.8 * broad + 1.6 * rough, 19.0 - shore), edge - 4)
    d = nd.gaussian_filter(d, 1.7)
    wave = np.cos(0.46 * v + 1.14 * rough + 0.28 * grit + 1.5 * np.cos(0.046 * u))
    white = (wave > 0.88) & (grit > 0.17)
    rim = (shore < 12.0 + 2.3 * rough) & (np.cos(shore * 0.72 + grit) > 0.27)
    high = np.rint(8.7 + 0.3 * broad + 0.4 * wave + 0.24 * rough + 0.53 * rim).astype(int)
    high = np.clip(high, 8, 11)
    band = np.rint(
        192 + 0.42 * rough + 1.29 * broad + 0.38 * grit + wave * 0.57 + np.maximum(0, 1 - shore / 34.0) * 3
    )
    band = np.clip(band, 191, 196)
    top = np.where(white, band + 2, band)
    top = np.where(rim | ((shore < 2.35) & (rough > -0.82)), 198 + np.rint(grit * 0.36), top)
    for k in range(3, 12):
        wet = (d > (abs(k - 7) * 1.18)) & (w.a[:, :, k] == 0) & (high >= k)
        ink = np.where(high <= k, top, band - (k < 6))
        w.a[:, :, k][wet] = np.clip(ink[wet], 190, 199)
    return np.where(d > 2, high, 0)


def coast(seed, family=None, *, jointed=True, weather=True):
    """Rasterize from a continuous prior. Only this function writes bedrock."""
    rng = np.random.default_rng([seed, 990])
    kind = family or str(rng.choice(["pillars", "headland", "arc", "double"]))
    slope = rng.uniform(-0.29, 0.29)
    axis = polar(slope).astype("f")
    dx = X - C
    dy = Y - (C + rng.uniform(10, 33))
    u = dx * axis[0] + dy * axis[1]
    v = dy * axis[0] - dx * axis[1]
    ridge, portals = raised_beds(rng, kind)
    w = Canvas()
    broad = noise(rng, 8)
    rough = noise(rng, 24)
    grit = noise(rng, 84)
    up = rng.uniform(-0.141, 0.162, size=2).astype("f")
    bedding, levels = plane(rng, 10.0, 28.0)
    strata = (u * up[0] + v * up[1] + 500 + 1.1 * broad + 0.56 * rough).astype(int)
    cuts = []
    for i in range(2):
        a = i * 1.44 + rng.uniform(-0.51, 0.51)
        table, _ = plane(rng, 13.0, 38.0 if i == 0 else 56.0)
        side = np.rint(500 + np.cos(a) * u + np.sin(a) * v + 2.9 * broad + 1.47 * rough).astype(int)
        cuts.append((table, side, rng.uniform(-0.27, 0.22)))
    fields = []
    for b in ridge:
        d = disk(u - b["u"], v - b["v"], b["w"], b["d"], b["shape"], b["tilt"])
        cap = b["z"] + 1.2 * rough + 0.61 * grit + broad * 2.37 - (u - b["u"]) * up[0] - (v - b["v"]) * up[1]
        cap += 0.19 * np.minimum(0, d - 8)
        fields.append((d, cap.astype("f"), b["loss"], b["z"]))
    stop = int(max(b["z"] for b in ridge) + 26)
    edge = np.minimum(np.minimum(X, Y), np.minimum(N - X, N - Y))
    shift = rng.uniform(-0.142, 0.142, 2)
    sample = np.zeros((N, N), np.float32)
    halo = (2.87 * broad + 2.56 * rough + 1.11 * grit) if weather else 0
    shoulder = noise(rng, 15)
    grain = noise(rng, 44)
    recession = rng.uniform(1.0, 6.0)
    for z in range(4, stop):
        sample.fill(-200)
        for d, cap, incline, maxh in fields:
            if z > maxh + 23:
                continue
            wall = d + (maxh - z) * incline
            np.maximum(sample, np.minimum(wall, 2.5 * (cap - z)), out=sample)
        foot = 21 * np.exp(-z * 0.031) - 12 * np.exp(-(((z - 24) / 12.0) ** 2)) + 2 * np.sin(z * 0.061)
        d = sample + halo + foot
        d = np.minimum(d, sample * 2.12 + 11)
        for a in portals:
            if z > a["height"] + 29:
                continue
            x = (u - a["u"] + v * a["lean"] + z * a["skew"] + 1.45 * rough) / a["width"]
            bend = (z - 9 + 0.083 * v + 2.7 * broad) / a["height"]
            p = a["shape"]
            hole = (abs(x) ** p + abs(bend) ** p) ** (1 / p)
            d = np.minimum(d, (hole - 1) * a["width"] + 0.51 * halo)
        band = strata + z
        bed = bedding[0, band]
        hardness = bedding[1, band]
        seam = np.maximum(0.0, 3.13 - bed) * 1.52
        variation = 0
        for table, side, dip in cuts:
            joint = side + round(dip * z)
            depth = table[0, joint]
            seam += np.maximum(0, 3.77 - depth) ** 1.53 * 1.25
            variation = variation + table[1, joint]
        if jointed:
            d -= seam - 4.2 * hardness - 2.42 * variation
        if weather:
            d += 0.66 * grain * np.sin(0.135 * z) + recession * shoulder * np.sin(0.051 * z + 0.11)
        dx, dy = np.rint((z - 76) * shift).astype(int)
        mask = np.roll(d > 0, (dx, dy), axis=(0, 1)) & (edge > 6)
        pigment = np.rint(144 + hardness * 1.6 + variation * 0.85 + 0.51 * grit - 0.32 * seam + 0.41 * broad)
        if z < 16:
            pigment -= 1.7
        w.a[:, :, z][mask] = np.clip(np.roll(pigment, (dx, dy), axis=(0, 1))[mask], 140, 148)
    if weather:
        talus(w, seed)
    # A chip that lost its last connection to the submerged bed cannot carry
    # a building. Record the volume before any meadow, pier or salt is added.
    rock = w.a[:, :, :stop]
    label, count = nd.label(rock != 0)
    supported = np.zeros(count + 1, bool)
    supported[np.unique(label[:, :, :8])] = True
    supported[0] = False
    fallen = (label > 0) & ~supported[label]
    lost = int(fallen.sum())
    rock[fallen] = 0
    land = (stop - 1 - (rock[:, :, ::-1] != 0).argmax(2)).astype(np.int16)
    land[~rock.any(axis=2)] = 0
    turf = (land > 23) & (nd.maximum_filter(land, 7) - land < 7)
    turf &= (rough + 0.49 * grit > -0.85) | (land > 81)
    x, y = np.nonzero(turf)
    for t in range(3):
        z = land[x, y] - t
        ok = w.a[x, y, z] > 0
        w.a[x[ok], y[ok], z[ok]] = np.clip(
            154 - t + broad[x[ok], y[ok]] + rough[x[ok], y[ok]] + 0.41 * grit[x[ok], y[ok]], 151, 157
        )
    wet = sea(w, rng, land, rough, grit, broad)
    return Shore(seed, kind, w, land, portals, ridge, [h for h in levels if -100 < h < 213], axis, wet, lost)
