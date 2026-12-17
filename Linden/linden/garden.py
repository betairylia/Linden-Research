"""Irregular planting, hanging clusters and stems following traced wall arcs."""

from __future__ import annotations

from math import tau
import numpy as np
from scipy.ndimage import distance_transform_edt

from .design import H
from .volume import N, norm, polar
from .runs import runs, index
from .wood import tassels


def tuft(w, q, r, rng, bloom=False, shade=152):
    w.oval(q, (r, r * 0.86, r * 0.66), shade)
    n = int(max(4, r * 1.2))
    a = rng.uniform(0, tau, n)
    d = rng.uniform(0.26, 0.95, n)
    p = q + r * np.c_[d * np.cos(a), d * np.sin(a) * 0.81, 0.49 * (1 - d) + rng.uniform(0.02, 0.36, n)]
    v = r * rng.uniform(0.26, 0.55, n)
    w.scatter(p, np.c_[v, v * 0.91, v * 0.84], shade + rng.integers(0, 3, n))
    if not bloom:
        return
    hue = int(rng.choice([180, 210]))
    for j in range(max(2, n // 3)):
        tip = p[j] + [0, 0, v[j] * 0.69]
        w.oval(tip, (2.42, 2.23, 1.81), hue + int(rng.integers(3, 7)))
        w.oval(tip + [0.65, 0, 1.71], 1.02, 189)


def ground(w, b, land, approach, reserved=None, *, margin=17):
    r = b.plan.rng(776)
    avoid = distance_transform_edt(~b.core[:, :, b.plan.z + 8])
    gap = approach.offset if approach is not None else 90.0
    ok = (land > 9) & (gap > 17) & (avoid > 5)
    if reserved is not None:
        ok &= distance_transform_edt(~reserved) > 20
    ok[:margin] = ok[-margin:] = False
    ok[:, :margin] = ok[:, -margin:] = False
    spots = np.array(np.nonzero(ok)).T
    if len(spots) < 10:
        return
    used = []
    n = {"tide": 59, "knoll": 112, "elder": 79}[b.plan.site]
    for j in range(n * 2):
        x, y = spots[r.integers(0, len(spots))]
        z = int(land[x, y])
        pt = np.array([x, y, z])
        if used and min(norm(pt - p) for p in used) < 9:
            continue
        used.append(pt)
        size = r.uniform(5.4, 14.1)
        if j % 6 == 0:
            w.oval(pt, [size, size * r.uniform(0.6, 1.2), size * 0.59], int(r.choice([143, 144, 145, 146])))
            pt[2] += round(size * 0.42)
            size *= 0.74
        tuft(w, pt, size, r, r.random() < 0.64, int(r.choice([151, 152, 153, 154])))
        # Small meadow scatter. Roots below it are real, even on a steep lip.
        if j % 2 == 0:
            for _ in range(5):
                at = pt[:2] + polar(r.uniform(0, tau)) * r.uniform(8, 21)
                i, m = index(at)
                if ok[i, m]:
                    tuft(w, np.array([i, m, land[i, m]]), r.uniform(2.3, 4.0), r, r.random() < 0.7, 154)
        if len(used) >= n:
            break


def garlands(b):
    p = b.plan
    r = p.rng(778)
    w = b.canvas
    entry = np.asarray(b.details.get("entry", [-100, -100]))[:2]
    anchors = []
    for level in range(1, 5):
        h = p.z + H * level
        if h + 8 >= N:
            continue
        edge = b.core[:, :, h + 7]
        for line in runs(edge):
            length = len(line)
            for j in r.integers(0, length, max(1, length // 93)):
                q = line.xy[j]
                if norm(q - entry) < 28 or line.curvature[j] > 0.9:
                    continue
                if any(norm(q - other) < 42 for other in anchors):
                    continue
                x, y = index(q + line.normal[j] * 4)
                if w.a[x, y, h + 5]:
                    continue
                spread = int(r.integers(12, 26))
                step = r.choice([1, -1])
                inds = (j + np.arange(spread) * step) % length
                sample = line.xy[inds] + line.normal[inds] * 2.7
                hgt = h + 2 + 1.45 * np.sin(np.arange(spread) * 0.32)
                path = np.c_[sample, hgt]
                # The stalk has one socket on the exposed string course.
                w.line([*q, h - 1], path[0], 1.17, 151)
                w.tube(path, 1.28, 151, False)
                for m in range(0, spread, 3):
                    w.oval(path[m], r.uniform(2.45, 4.32), int(r.integers(152, 156)))
                    if m % 2 == 0:
                        w.oval(path[m] + [0.0, 0.0, 2.9], 1.86, int(r.choice([184, 185, 215, 217, 188])))
                anchor = path[spread // 2]
                # Short drapes yield to the door and lit windows below.
                out = line.normal[inds[spread // 2]]
                tip = anchor + [*out * 2.0, 0.0]
                tassels(
                    w,
                    tip,
                    r,
                    r.uniform(9, 21),
                    int(r.integers(1, 4)),
                    180 if p.site != "knoll" else 210,
                    attach=p.method == "workshop",
                )
                anchors.append(q)
    b.details["garlands"] = len(anchors)
