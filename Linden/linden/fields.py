"""Resolve axis sweeps and boundary propagation into compatible upper surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy import ndimage as nd

from .design import H, Plan, Stroke
from .volume import X, Y, N, norm, polar


@dataclass
class Chart:
    source: Stroke
    loc: tuple
    depth: np.ndarray  # positive within the support contour
    top: np.ndarray  # highest roof voxel in a column
    course: np.ndarray  # transverse distance along the pitch
    along: np.ndarray  # longitudinal shingle coordinate
    rib: np.ndarray
    base: np.ndarray  # underside of the support
    ridge: np.ndarray

    @property
    def footprint(self):
        return self.depth >= 0

    @property
    def edge(self):
        return self.depth + self.source.eaves

    def storey(self, level):
        """Take a section below the cornice; jetties can lean or flare."""
        s = self.source
        if s.field or level == s.level - 1:
            return self.depth
        k = s.level - 1 - level
        t = k / max(1, s.level - 1 - s.first)
        inset = min(k * 1.55, 4.0, s.radius * 0.23)
        depth = self.depth
        if any(s.drift):
            depth = nd.shift(depth, np.asarray(s.drift) * t, order=1, cval=-100)
        return depth - inset + s.belly * (0.4 * t + 0.6 * np.sin(np.pi * t))


def metric(u, v, n):
    if n == 2:
        return np.hypot(u, v)
    return (np.abs(u) ** n + np.abs(v) ** n) ** (1.0 / n)


def section(kind, t):
    """t = distance from ridge / half-span. Values at both ends matter."""
    t = np.clip(t, 0, 1)
    if kind == "ogee":
        return np.interp(
            t, [0, 0.11, 0.23, 0.43, 0.6, 0.76, 0.87, 1], [1, 0.73, 0.65, 0.615, 0.52, 0.32, 0.076, 0.017]
        )
    if kind == "hood":
        return 0.74 * np.sqrt(1.0 - t**2) + 0.26 * (1.0 - t) ** 2.37
    if kind == "petal":
        return 0.51 * (1.0 - t) ** 2.22 + 0.42 * np.cos(t * 1.97) ** 2 + 0.07 - 0.14 * t * (1 - t)
    if kind == "dome":
        return np.sqrt(1 - t * t) * 0.93 + 0.07 * (1 - t)
    if kind == "parapet":
        return 0.44 + 0.56 * np.clip((t - 0.68) * 8, 0, 1)
    if kind == "lantern":
        return np.interp(
            t,
            [0, 0.08, 0.25, 0.33, 0.36, 0.52, 0.75, 0.95, 1],
            [1, 0.82, 0.69, 0.68, 0.46, 0.42, 0.18, 0.0, 0.02],
        )
    if kind == "gambrel":
        return np.interp(t, [0, 0.09, 0.47, 0.55, 0.61, 0.87, 1], [1, 0.94, 0.76, 0.7, 0.59, 0.054, 0.01])
    if kind == "bell":
        return np.interp(
            t, [0, 0.13, 0.24, 0.37, 0.5, 0.7, 0.92, 1], [1, 0.63, 0.47, 0.4, 0.34, 0.103, 0.005, 0.028]
        )
    if kind in ("needle", "spire"):
        return 0.83 * (1 - t) ** (3.04 if kind == "needle" else 2.18) + 0.17 * (1 - t) + 0.046 * t**12
    if kind == "bent":
        return 0.64 * (1 - t) ** 1.94 + 0.36 * (1 - t) + 0.07 * t**10
    return 0.62 * (1 - t) ** 1.56 + 0.38 * (1 - t) + 0.052 * t**12


def axes(path, x, y):
    """Closest point with signed arc extension beyond both ends of an open line."""
    path = np.asarray(path, np.float32)
    delta = np.diff(path, axis=0)
    lengths = norm(delta)
    best = np.full(np.broadcast_shapes(x.shape, y.shape), np.inf, "f")
    s = np.zeros_like(best)
    cross = np.zeros_like(s)
    total = 0.0
    for j, (d, length) in enumerate(zip(delta, lengths)):
        if length < 1e-4:
            continue
        a, b = d / length
        u, v = x - path[j, 0], y - path[j, 1]
        raw = a * u + b * v
        t = np.clip(raw, 0, length)
        dist = (u - a * t) ** 2 + (v - b * t) ** 2
        sel = dist < best
        best[sel] = dist[sel]
        out = np.where(((raw < 0) & (j == 0)) | ((raw > length) & (j == len(delta) - 1)), raw, t)
        s[sel] = (total + out)[sel]
        lateral = a * v - b * u
        outside = out != t
        h = np.where(outside, lateral, np.sign(lateral) * np.sqrt(dist))
        cross[sel] = h[sel]
        total += float(length)
    return s, cross, total


def ridge(x, y, s: Stroke):
    u, v, length = axes(s.path, x, y)
    r = s.radius
    along = (u - length * 0.5) / (length * 0.5 + s.eaves)
    radius = r * (1 + s.taper * np.clip(along, -1, 1) + 0.044 * np.cos(pi * along))
    ends = np.maximum(-u, u - length)
    depth = np.minimum(radius - abs(v), -ends)
    bend = s.twist * (0.48 + 0.52 * np.clip(along, -1, 1)) * radius * 0.27
    # Shift the ridge but preserve the boundary of each skirt.
    t = abs(v - bend) / (radius + s.eaves - bend * np.sign(v - bend))
    if s.hip > 0:
        head = 1 - np.maximum(0, s.eaves - ends) / (radius + s.eaves) / s.hip
        t = np.maximum(t, head)
    if "bough" in s.tags or "cross" in s.tags or "dormer" in s.tags:
        # The root of a branch runs *into* the older ridge. A gable or a
        # pointed finial here can break through the opposite roof slope.
        span = np.maximum(6.0, np.minimum(radius * 1.36, length * 0.68))
        t = np.maximum(t, 1 - np.maximum(0, u) / span)
    a = np.clip(abs(along), 0, 1)
    curl = a**4 * (3.0 + s.rise * 0.068) + np.sin(3.4 * along) * 1.25
    if s.crown:
        curl += (
            s.crown
            * (0.69 * a**2 + 0.31 * along + 0.23 * np.sin(along * 4.2))
            * np.clip(1.18 - t * 0.59, 0.0, 1.0)
        )
    h = s.rise * section(s.section, t) + curl + (np.sign(v) * s.twist * 3.1) * np.minimum(t, 1) ** 2
    course = (np.clip(t, 0, 1) * (radius + s.eaves) + s.rise - h) * 0.195
    seam = t * (radius + s.eaves) < 1.35
    rib = (np.abs((u + 4) % 27 - 13.5) < 0.72) & (s.rise > 24)
    return depth, h, course, u / 4.6, rib, seam


def load(x, y, s: Stroke):
    a, b = s.path[0]
    x, y = x - a, y - b
    r = s.radius
    if s.angle:
        c, d = polar(s.angle).astype("f")
        x, y = x * c + y * d, y * c - x * d
    angle = np.arctan2(y, x)
    # The plan can pass continuously from circular to strongly squared.
    depth = r - metric(x, y, s.power) + 0.61 * np.cos(3 * angle + 1.22) * s.twist
    t = 1.0 - (depth + s.eaves) / (r + s.eaves)
    for _ in range(3):
        curl = np.clip(1 - t, 0, 1) ** 2.45
        xx = x - s.twist * r * 0.28 * curl
        yy = y + r * 0.075 * curl
        t = metric(xx, yy, s.power) / (r + s.eaves)
    ang = np.arctan2(yy, xx)
    lobes = 8 if s.radius > 15 else 6
    fold = np.cos(lobes * ang) * (2.8 if s.section == "bell" else 1.48) * np.clip(t, 0, 1) ** 3
    h = section(s.section, t) * s.rise + fold
    if s.section == "petal":
        h += np.cos(lobes * ang) * s.rise * 0.082 * np.minimum(t, 1) ** 2
    course = (np.clip(t, 0, 1) * (r + s.eaves) + s.rise - h) * 0.21
    along = ang * np.maximum(6, 6 * np.rint(np.maximum(0, t) * (r + s.eaves) * 0.20)) / (2 * pi)
    rib = np.abs(np.sin(lobes * 0.5 * ang)) * (r + s.eaves) * t < 2.8
    return depth, h, course, along, rib, (t * (r + s.eaves) < 1.5)


def front(x, y, s: Stroke):
    """Propagate an inward front on the *final* continuous footprint."""
    f = s.field
    if s.section == "apron":
        from .eaves import walking_field
        mask = walking_field(f)
        guide = 0.19 * x + 0.043 * y
    elif s.section == "inset":
        v = polar(f["rot"]).astype("f")
        a, b = s.path[0]
        u = (x - a) * v[0] + (y - b) * v[1]
        w = (y - b) * v[0] - (x - a) * v[1]
        angle = np.arctan2(w / f["b"], u / f["a"])
        radius = metric(u / f["a"], w / f["b"], s.power)
        center = 1 + f["amplitude"] * np.cos(3 * angle + f["wave"])
        width = (1 + 0.15 * np.sin(2 * angle - f["wave"]) + 0.095 * np.sin(5 * angle + f["wave"])) * s.radius
        # Radius has units of inverse scale. Its gradient restores the
        # distance to the edge even when the clearing is long and narrow.
        g, h = np.gradient(radius)
        local = np.maximum(0.006, np.hypot(g, h))
        mask = abs(radius - center) < np.minimum(0.73, width * local)
        if f["gap"] > 0:
            mask &= abs((angle - f["mouth"] + pi) % (2 * pi) - pi) > f["gap"] * 0.5
        guide = angle * 14
    else:
        combined = np.zeros((N, N), np.float32)
        for kernel in f["springs"]:
            v = polar(kernel["angle"]).astype("f")
            xy = np.asarray(kernel["xy"]) + np.asarray(kernel["drift"]) * f["t"]
            u, w = x - xy[0], y - xy[1]
            d = metric(
                (v[0] * u + v[1] * w) / kernel["width"],
                (v[0] * w - v[1] * u) / kernel["length"],
                kernel["power"],
            )
            force = kernel["height"] * np.exp(-0.91 * d ** kernel["exponent"])
            combined += force ** f["sharpness"]
        mask = combined > f["cut"] ** f["sharpness"]
        for i, j in enumerate(f["links"], 1):
            start, end = f["springs"][i], f["springs"][j]
            a, b = np.array(start["xy"]), np.array(end["xy"])
            length = norm(b - a)
            if length < 1:
                continue
            u, v = (b - a) / length
            along = (x - a[0]) * u + (y - a[1]) * v
            across = (y - a[1]) * u - (x - a[0]) * v
            mask |= (
                (along >= 0) & (along <= length) & (abs(across) < 0.44 * min(start["width"], end["width"]))
            )
        guide = 0.18 * (x + y)
        # Isolated sub-voxel maxima must not seed a complete roof. Discard
        # contours too narrow to hold a wall before extending any eaves.
        ids, _ = nd.label(mask)
        thick = nd.binary_erosion(mask, iterations=5)
        mask = np.isin(ids, np.unique(ids[thick]))
    d = nd.distance_transform_edt(mask) - nd.distance_transform_edt(~mask)
    depth = nd.gaussian_filter(d, 1.7).astype("f")
    if not mask.any():
        depth.fill(-N)
    # Erosion is the same operation as propagating from every unprotected edge.
    travel = depth + s.eaves
    t = np.clip(travel / (s.radius + s.eaves), 0, 1.6)
    h = s.rise * (0.39 * t + 0.61 * t**1.73)
    if s.section == "inset":
        h = h * (1.0 + 0.23 * np.sin(angle - f["wave"]) - 0.08 * np.cos(3 * angle + f["wave"]))
        h = np.minimum(h, s.rise * 1.54)
    if s.section in ("shelf", "apron"):
        # A rounded cap over deep pockets, preserving peaks and saddles.
        h = s.rise * (0.44 * t + 0.63 * np.tanh(t**1.84 * 1.37)) * (1 + 0.09 * np.sin(guide * 0.29))
    cap = nd.maximum_filter(depth, 5)
    seam = (depth > 9) & (cap - depth < 0.8)
    if s.section == "terrace":
        h.fill(0.0)
        seam.fill(False)
    return depth, h, (h + travel) * 0.213, guide, np.zeros_like(mask), seam


def chart(p: Plan, s: Stroke):
    path = np.asarray(s.path)
    if s.field:
        loc = np.s_[:, :]
    else:
        pad = s.radius * ((1.42 if s.angle else 1.22) + abs(s.taper)) + s.eaves + 8 + np.linalg.norm(s.drift)
        lo = np.maximum(0, np.floor(path.min(0) - pad)).astype(int)
        hi = np.minimum(N, np.ceil(path.max(0) + pad)).astype(int)
        loc = np.s_[lo[0] : hi[0], lo[1] : hi[1]]
    x, y = X[loc[0]], Y[:, loc[1]]
    fn = front if s.field else load if s.tip else ridge
    depth, h, course, along, rib, seam = fn(x, y, s)
    depth = depth.astype("f")
    eave = p.z + s.level * H + s.lift
    top = np.minimum(352, np.rint(eave + h + np.where(seam, 1.3, 0))).astype(np.int16)
    base = np.full(depth.shape, p.z + s.first * H - 4, np.int16)
    if s.first and not s.field and not set(s.tags).intersection(("gallery", "foundation")):
        # A corbelled foot narrows into its host below an elevated projection.
        foot = np.clip(depth / s.radius, 0, 1)
        base -= np.rint(s.radius * 0.98 * foot**1.7).astype(np.int16)
    return Chart(s, loc, depth, top, course.astype("f"), along.astype("f"), rib, base, seam)


def arches(p: Plan):
    """A through-cut with a vertical reveal and an elliptical crown."""
    result = []
    for hole in p.voids:
        q = hole["center"]
        a, b = hole["dir"]
        u, v = X - q[0], Y - q[1]
        along = u * a + v * b
        offset = u * b - v * a
        t = abs(offset) / hole["width"]
        h = hole["height"]
        arc = np.sqrt(np.clip(1 - t**2, 0, 1))
        if hole.get("profile") == "ogive":
            arc = np.sqrt(np.clip(1 - (0.65 * t + 0.35) ** 2, 0, 1)) / np.sqrt(1 - 0.35**2)
        if hole.get("profile") == "sail":
            arc = np.clip(1 - t**1.38, 0, 1) ** 0.79
        top = h - (1 - arc) * min(0.78 * h, 1.15 * hole["width"])
        result.append((abs(along) < hole["length"], t, top + p.z))
    return result
