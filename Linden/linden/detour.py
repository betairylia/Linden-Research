"""Change the walk itself if it would cut a mature branch."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy import pi
from scipy.spatial import cKDTree
from scipy.stats import qmc

from .causeway import crossing, make_street


def hard_wood(site):
    pts = []
    radii = []
    for h, p in site.ends:
        g = h.tree.limbs
        far = g.kept[1:]
        near = g.tree.parent[far]
        for u in np.linspace(0.2, 1, 5):
            pts.append(p.apply(g.tree.xyz[near] * (1 - u) + g.tree.xyz[far] * u))
            r0, r1 = g.tree.radius[near], g.tree.radius[far]
            radii.append(np.minimum(np.maximum(r1, (1 - u) * r0 + r1 * u), 1.26 * r1))
        for i in h.choice.roots:
            r = h.tree.sites[i]
            pts.append(p.apply(np.linspace(r.foot, r.head, 36)))
            radii.append(np.full(36, r.radius * 1.2))
    return np.vstack(pts), np.concatenate(radii)


def turn(d, theta):
    c, s = np.cos(theta), np.sin(theta)
    v = d.out @ np.array([[c, s], [-s, c]])
    # Swivel at the edge of the landing. The portal stays fixed.
    return replace(d, out=v, center=d.rim - np.r_[v, 0.0] * d.lip)


def options(site, number=512):
    a, b = site.mouths
    width = np.mean(site.road()[0].width)
    grid = qmc.Halton(8, seed=site.seed + 2301)
    for row in grid.random(number):
        u, v, ta, tb, arc, depth, sl, sr = row
        a0, b0 = (2 * ta - 1) * 0.86, (2 * tb - 1) * 0.86
        street = crossing(
            turn(a, a0),
            turn(b, b0),
            pull=(0.13 + 0.54 * u, 0.13 + 0.54 * v),
            width=width,
            sag=-0.017 + 0.103 * depth,
            drift=(arc - 0.5) * 85.0,
        )
        # A smooth local rise or dip near the abutments avoids having to
        # move a whole street to pass a single low fork.
        x = street.s[::6]
        x = np.unique(np.r_[x, street.length])
        centers = street.at(x)
        for s, weight in [(x, 2 * sl - 1), (street.length - x, 2 * sr - 1)]:
            centers[:, 2] += weight * 16 * np.exp(-(((s - 45) / 39) ** 2)) * np.minimum(1, s / 39) ** 1.25
        centers[[0, -1], 2] = [a.center[2], b.center[2]]
        yield make_street(centers, np.interp(x, street.s, street.width)), a0, b0


def rank(site, count=512):
    xy, radii = hard_wood(site)
    k = cKDTree(xy)
    choices = []
    for i, (street, a, b) in enumerate(options(site, count)):
        peak = max(abs(np.diff(street.points[:, 2]) / np.diff(street.s)))
        warp = max(street.turns * street.width)
        if peak > 0.61 or warp > 0.84:
            continue
        ix = slice(None, None, 6)
        samples = street.points[ix]
        clearance = 20.0
        harm = 0.0
        for height in [0.0, 9.0, 19.0]:
            d, j = k.query(samples + [0, 0, height], k=3)
            gap = (d - radii[j]).min(1)
            clash = np.maximum(0, street.width[ix] + 2.7 - gap)
            clearance = min(clearance, float(gap.min()))
            harm += float(clash @ clash)
        score = harm + street.length * 0.016 + max(abs(a), abs(b)) * 8 + peak * 7 + warp * 7
        choices.append(
            (
                float(score),
                i,
                street,
                dict(
                    launch=[round(float(a * 180 / pi), 2), round(float(b * 180 / pi), 2)],
                    clearance=round(clearance, 3),
                    cost=round(score, 3),
                    option=i,
                ),
            )
        )
    return sorted(choices, key=lambda x: x[0])
