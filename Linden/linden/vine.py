"""Climbing leaders, adhesive rootlets and pendulous flowers on measured hosts."""

from __future__ import annotations

from math import pi, tau
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .trellis import Surface, coords, local_contact
from .volume import Canvas, N, norm, unit, spline


@dataclass
class Shoot:
    path: np.ndarray
    out: np.ndarray
    girth: np.ndarray
    distance: np.ndarray
    material: np.ndarray
    support: np.ndarray
    primary: bool


def fit(s, ids, rng, stem_start=None, first=False):
    """Smooth a search trail and pull it toward the real host, twice."""
    path = s.points[ids].copy()
    out = s.normal[ids]
    t = np.arange(len(ids))
    tangent = unit(np.gradient(path, axis=0))
    wind = unit(np.cross(tangent, out))
    # Small waves follow the tangent plane, not a global vertical cylinder.
    wave = rng.uniform(1.34, 3.48) * np.sin(t * 0.53 + rng.uniform(0, tau)) + 0.92 * np.sin(t * 1.45)
    path += wind * wave[:, None]
    path -= out * 0.85
    path = gaussian_filter1d(path, 1.08, axis=0, mode="nearest")
    if stem_start is not None:
        path[0] = stem_start
    track = spline(np.c_[path, out], 1.86)
    path = track[:, :3]
    out = unit(track[:, 3:])
    u = np.linspace(0, 1, len(path))
    girth = (1 - u) ** 0.61 * (2.19 if first else 0.82) + 1.0
    for step in range(2):
        q, d = local_contact(path, s.solid, 6)
        normal = unit(path - q)
        normal[d < 1.42] = out[d < 1.42]
        outward = unit(0.46 * out + 0.54 * normal)
        move = (girth + 0.43 - 0.28 * np.cos(u * 46) - d).clip(-3.7, 1.87)
        move[d > 6.5] = -0.88
        path += move[:, None] * outward
        path = gaussian_filter1d(path, 0.94, axis=0, mode="nearest")
        if stem_start is not None:
            path[0] = stem_start
    q, d = local_contact(path, s.solid)
    if first:
        path[0] = q[0] + out[0] * 0.43
        d[0] = norm(q[0] - path[0])
    ink = s.solid[tuple(np.clip(q.astype(int), 0, N - 1).T)]
    return Shoot(path, out, girth, d, ink, q, first)


def stems(w, st, rng):
    path = st.path
    normal = st.out
    tangent = unit(np.gradient(path, axis=0))
    left = unit(np.cross(normal, tangent))
    w.tube(path, st.girth, 235 if st.primary else 236, False)
    if st.primary:
        a = np.arange(len(path)) * 0.28
        for turn in (0, 2.62):
            off = (
                st.girth[:, None]
                * 0.86
                * (np.cos(a + turn)[:, None] * left + np.sin(a + turn)[:, None] * normal)
            )
            w.tube(path + off, st.girth * 0.43 + 0.3, 236 if turn else 237, False)
    for k in range(1, len(path), 5 if st.primary else 8):
        if st.distance[k] > 6.4 or st.material[k] == 4:
            continue
        foot = st.support[k]
        w.line(foot, path[k], 1.22 if st.primary else 0.89, 236)
        if rng.random() < 0.45 and st.primary:
            w.line(path[k], foot + left[k] * 2.5, 1.0, 237)


def sprig(w, p, normal, tangent, rng, size=1.0):
    """A spreading compound leaf with a visible midrib."""
    left = unit(np.cross(normal, tangent))
    n = int(rng.integers(4, 10))
    side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    f = rng.uniform(-0.76, 0.71, n)
    up = normal[None, :] * rng.uniform(0.25, 0.83, (n, 1))
    width = left[None, :] * side[:, None]
    v = unit(up + width + tangent * f[:, None] + rng.uniform(-0.41, 0.41, (n, 3)))
    v[:, 2] += rng.uniform(-0.38, 0.09, n)
    length = rng.uniform(4.7, 10.6, n) * size
    pts = p + v * length[:, None]
    shades = np.clip(
        (np.rint(241.2 + v[:, 2] * 1.51 + normal[2] * 0.64) + rng.integers(-1, 3, n)).astype(int), 239, 244
    )
    w.oval(p, (2.74 * size, 2.74 * size, 2.19 * size), 240)
    for t, rad in [(0.22, 0.221), (0.42, 0.321), (0.61, 0.29), (0.81, 0.211), (1.0, 0.124)]:
        blade = p + (pts - p) * t
        blade[:, 2] += np.sin(t * pi) * length * 0.169
        r = length * rad
        color = np.minimum(244, np.maximum(239, shades + int(t > 0.69) - int(t < 0.35)))
        w.scatter(blade, np.c_[r, r * 0.93, r * 0.76], color)


def rose(w, p, outward, rng, k):
    e1 = unit(np.cross(outward, [0, 0, 1]))
    e2 = unit(np.cross(outward, e1))
    w.oval(p, 3.57 * k, 245)
    for layer in (0, 1):
        a = np.arange(5) * tau / 5 + layer * 0.71
        radius = (2.78 - 1.44 * layer) * k
        ring = (
            p
            + (e1 * np.cos(a)[:, None] + e2 * np.sin(a)[:, None]) * radius
            + outward * (0.5 + layer * 1.94) * k
        )
        sizes = rng.uniform(2.06 - layer * 0.71, 2.87 - layer * 0.76, 5) * k
        w.scatter(ring, sizes, 246 + layer + np.arange(5) % 2)
    w.oval(p + outward * 3.64 * k, 1.29 * k, 255)


def drop(w, p, normal, rng, k):
    """A hanging raceme drifts toward gravity as it leaves the eave."""
    count = int(rng.integers(11, 25) * k)
    q = p.copy()
    for j in range(count):
        t = j / count
        prev = q.copy()
        q += np.array([0.19 * np.sin(j * 0.56), 0.2 * np.sin(j * 0.45), -1.23]) + normal * 1.36 * (1 - t) ** 6
        w.line(prev, q, 0.84, 240)
        angle = j * 2.42
        rot = np.array([np.cos(angle), np.sin(angle), 0.12])
        radius = (1 - t) ** 0.84 * k * 2.69 + 0.91
        bud = q + rot * radius * 0.78
        w.oval(bud, (radius, radius * 0.87, radius * 1.04), int(250 + 2.19 * t + rng.integers(0, 2)))
        if j % 3 == 0:
            w.oval(bud + rot * radius * 0.64, 1.14, 254)


def bloom(w, st, rng, kind, abundance):
    path = st.path
    tangent = unit(np.gradient(path, axis=0))
    exposure = np.clip(0.6 + 0.32 * st.out[:, 2] - 0.26 * st.out[:, 1], 0.1, 1)
    u = np.arange(len(path))
    pulse = (
        0.46
        + 0.34 * np.sin(u * rng.uniform(0.078, 0.17) + rng.uniform(0, tau))
        + 0.27 * np.cos(u * 0.255 + rng.uniform(0, tau))
    )
    k = 0
    while k < len(path):
        p = path[k]
        v = st.out[k]
        vigor = 1.0 if not st.primary else min(1.0, 0.35 + 1.1 * k / len(path))
        density = min(1.0, (pulse[k] * 1.02 + 0.04 + exposure[k] * 0.15) * abundance * vigor)
        if rng.random() < density:
            scale = rng.uniform(0.61, 1.06) * (0.79 + 0.39 * density)
            sprig(w, p + v, v, tangent[k], rng, scale)
            if rng.random() < 0.28 * density:
                # A short lateral flush turns away from the leader. The
                # tip drops freely in the last few voxels, especially in shade.
                side = unit(np.cross(tangent[k], v)) * rng.choice([-1.0, 1.0])
                reach = rng.uniform(8, 21) * scale
                arm = side * reach + v * rng.uniform(3.0, 6.0)
                apex = p + arm * 0.51 + [0, 0, 2.55]
                end = p + arm - [0, 0, 0.57 * reach]
                w.tube([p, apex, end], [1.33, 1.17, 0.94], 239)
                sprig(w, apex, v, side, rng, scale * 0.88)
                sprig(w, end, v, side, rng, scale * 0.63)
                if kind == "rose" and rng.random() < 0.49:
                    rose(w, apex + v * 3.0, v, rng, scale * 0.8)
                if kind == "rain" and v[2] < 0.34:
                    drop(w, end, v, rng, 0.82 * scale)
            if kind == "rose" and rng.random() < 0.53 * density:
                q = p + v * rng.uniform(3.0, 6.0)
                rose(w, q, v, rng, scale)
                if rng.random() < 0.31:
                    rose(w, q + tangent[k] * 5 + v, v, rng, scale * 0.67)
            if kind == "rain" and rng.random() < 0.32 * density and v[2] < 0.44:
                q = p + v * 3.61
                for j in range(int(rng.integers(1, 4))):
                    drop(w, q + tangent[k] * (j * 3.8), v, rng, scale * (1.0 - j * 0.14))
            if kind == "gold" and rng.random() < 0.29 * density:
                q = p + v * 5.3
                w.line(p, q, 1.21, 239)
                height = rng.uniform(4, 12)
                w.line(q, q - [0, 0, height], 0.88, 240)
                w.oval(q - [0, 0, height], (3.14, 3.14, 4.79), 255)
                w.oval(q - [0, 0, height - 4], (3.28, 3.28, 1.59), 238)
                w.oval(q - [0, 0, height + 4], 1.71, 238)
        k += int(rng.integers(2, 5))


def overlay(b, s, w):
    """Clip only the new growth. Reject detached florets after reservation."""
    dst = b.canvas.a
    ix = np.nonzero(w.a)
    points = np.column_stack(ix)
    keep = s.keep[coords(points)]
    panel = s.windows[coords(points)]
    portal = s.portal[coords(points)]
    overlap = dst[ix] != 0
    w.a[tuple(points[keep | overlap].T)] = 0
    label, count = w.components()
    xyz = np.column_stack(np.nonzero(w.a))
    ids = label[tuple(xyz.T)]
    touched = np.zeros(len(count), bool)
    contact = np.zeros(len(xyz), bool)
    for n in range(3):
        for turn in (-1, 1):
            neighbor = xyz.copy()
            neighbor[:, n] = np.clip(neighbor[:, n] + turn, 0, N - 1)
            contact |= s.solid[tuple(neighbor.T)] > 0
    touched[ids[contact]] = True
    selected = touched[ids]
    written = xyz[selected]
    dst[tuple(written.T)] = w.a[tuple(written.T)]
    return dict(
        proposed=len(points),
        contact_voxels=int(contact.sum()),
        spread=int(selected.sum()),
        detached_rejected=int((~selected).sum()),
        overlap=int(overlap.sum()),
        protected=int(keep.sum()),
        portals_before=int(portal.sum()),
        windows_before=int(panel.sum()),
        windows_after=int(s.windows[coords(written)].sum()),
        portal_after=int(s.portal[coords(written)].sum()),
    )


def train(
    b, kind="rose", roots=3, branches=5, protect=True, abundance=1.0, bare=False, seed=None, targets=None
):
    """Train several vines on a common air graph. Returns inspectable leaders."""
    if kind not in ("rose", "rain", "ivy", "gold"):
        raise ValueError(kind)
    seed = b.plan.seed if seed is None else seed
    rng = np.random.default_rng([seed, 962])
    surface = Surface.read(b, rng, protect)
    sources = surface.roots(b, roots, rng)
    others = []
    shoots = []
    w = Canvas()
    history = []
    goals = []
    for index, root in enumerate(sources):
        paths = surface.fan(
            root, [index, seed, 931], others, branches, None if targets is None else targets[index]
        )
        goals.append([int(p[-1]) for p in paths])
        previous = None
        rng = np.random.default_rng([index, seed, 937])
        for i, ids in enumerate(paths):
            q = surface.points[ids[0]]
            joint = None if previous is None else previous[norm(previous - q).argmin()]
            shoot = fit(surface, ids, rng, joint, i == 0)
            stems(w, shoot, rng)
            shoots.append(shoot)
            previous = shoot.path if previous is None else np.vstack((previous, shoot.path))
            history.append(
                dict(
                    root=index,
                    points=len(shoot.path),
                    base=shoot.path[0].round(1).tolist(),
                    end=shoot.path[-1].round(1).tolist(),
                    length=round(float(norm(np.diff(shoot.path, axis=0)).sum()), 2),
                    bark=int((shoot.material == 3).sum()),
                    rock=int((shoot.material == 2).sum()),
                    building=int((shoot.material == 1).sum()),
                )
            )
    if not bare:
        rng = np.random.default_rng([seed, 955])
        for shoot in shoots:
            bloom(w, shoot, rng, kind, abundance)
    counts = overlay(b, surface, w)
    d = np.concatenate([s.distance for s in shoots]) if shoots else np.array([0.0])
    b.details["vines"] = dict(
        cultivar=kind,
        starts=len(sources),
        sources=sources,
        targets=goals,
        arcs=history,
        adhesion95=round(float(np.quantile(d, 0.95)), 3),
        samples=len(d),
        **counts,
    )
    return shoots
