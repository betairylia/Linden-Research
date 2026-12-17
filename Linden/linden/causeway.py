"""A continuously curved walk with two thresholds and a section by arc length."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .ink import Patch
from .volume import norm, unit


@dataclass
class Street:
    points: np.ndarray
    along: np.ndarray
    side: np.ndarray
    s: np.ndarray
    width: np.ndarray
    turns: np.ndarray

    @property
    def length(self):
        return self.s[-1]

    def at(self, s, lateral=0.0, height=0.0):
        a, b, c = np.broadcast_arrays(
            np.asarray(s, float), np.asarray(lateral, float), np.asarray(height, float)
        )
        return np.stack(
            [
                np.interp(a, self.s, self.points[:, i]) + np.interp(a, self.s, self.side[:, i]) * b
                for i in range(2)
            ]
            + [np.interp(a, self.s, self.points[:, 2]) + c],
            axis=-1,
        )

    def edge(self, s, sign=1, height=0, offset=0):
        return self.at(s, sign * (np.interp(s, self.s, self.width) + offset), height)

    def stations(self, margin, interval, *, count=0):
        return np.linspace(
            margin, self.length - margin, max(count + 1, 2, 1 + round((self.length - 2 * margin) / interval))
        )

    def band(self, margin=0):
        xy = self.points[:, :2]
        fall = self.width.max() + margin + 2
        lo = np.floor(xy.min(0) - fall).astype(int)
        hi = np.ceil(xy.max(0) + fall).astype(int)
        # Candidate addresses are collected along a widely spaced polyline.
        # This avoids building a whole image of a long diagonal street.
        mask = np.zeros(hi - lo + 1, bool)
        extent = int(np.ceil(fall + 4))
        for x, y in np.rint(xy[::9]).astype(int) - lo:
            mask[max(0, x - extent) : x + extent + 1, max(0, y - extent) : y + extent + 1] = True
        points = np.column_stack(np.nonzero(mask)) + lo
        near = cKDTree(xy).query(points)[1]
        delta = points - xy[near]
        across = np.sum(delta * self.side[near], axis=1)
        s = self.s[near] + np.sum(delta * self.along[near], axis=1)
        ok = (abs(across) < self.width[near] + margin) & (s > -1) & (s < self.length + 1)
        z = np.rint(np.interp(s[ok], self.s, self.points[:, 2])).astype(int)
        return Band(points[ok], z, s[ok], across[ok], self.width[near[ok]])

    def stats(self):
        return dict(
            run=round(float(self.length), 3),
            climb=round(float(self.points[-1, 2] - self.points[0, 2]), 3),
            steep=round(float(np.max(abs(np.diff(self.points[:, 2]) / np.diff(self.s)))), 3),
            curvature=round(float(np.max(self.turns * self.width)), 3),
        )


@dataclass
class Band:
    xy: np.ndarray
    z: np.ndarray
    s: np.ndarray
    x: np.ndarray
    width: np.ndarray

    def select(self, keep):
        return Band(*(a[keep] for a in (self.xy, self.z, self.s, self.x, self.width)))

    def bounds(self, bottom=0, top=0):
        lo = np.r_[self.xy.min(0), self.z.min() + bottom]
        hi = np.r_[self.xy.max(0), self.z.max() + top] + 1
        return lo, hi

    def local(self, start):
        return (*(self.xy - start[:2]).T, self.z - start[2])

    def deck(self, seed, *, stone=False):
        """One material per board and contrasting tenons; no gaps at switchbacks."""
        rng = np.random.default_rng([seed, 1743])
        s, x = self.s, self.x
        panel = np.floor((s + rng.uniform() * 6) / rng.uniform(3.9, 5.7)).astype(int)
        boards = rng.choice([53, 54, 55, 56, 57], panel.max() + 1, p=[0.08, 0.23, 0.32, 0.25, 0.12])[panel]
        surface = np.where(
            np.mod(s + 0.11 * x + np.sin(x * 0.34), 7.1) < 0.58, np.maximum(52, boards - 1), boards
        )
        if stone:
            slab = (np.floor((s + x * 0.23) / 6.0) + np.floor(x * 0.154) * 3).astype(int)
            surface = 202 + (slab**2 * 3 + slab * 31 + 17 * panel) % 5
        edge = self.width - abs(x)
        surface[edge < 2.4] = 46
        surface[(edge >= 2.4) & (edge < 3.5)] = 105
        # Inlaid pairs of chevrons, each fitted to the local width.
        marks = abs((s - abs(x) * 0.69 + 20) % 40 - 20)
        surface[(marks < 1.4) & (edge > 5.4)] = 48 if not stone else 204
        surface[(marks < 0.7) & (edge > 6.7)] = 106
        surface[(edge < 1.75) & (np.mod(panel, 3) == 1)] = 104
        patch = Patch.blank(*self.bounds(-4, 0))
        i, j, k = self.local(patch.low)
        for h, ink in enumerate([surface, 44, 45, 43, 42]):
            patch.a[i, j, k - h] = ink
        return patch

    def clear(self, w, materials, *, low=1, high=23):
        """Clear only allowed materials. Return a histogram of other contacts."""
        lo, hi = self.bounds(low, high)
        part = w.patch(lo, hi - lo)
        x, y, z = self.local(lo)
        where = (x[:, None], y[:, None], z[:, None] + np.arange(low, high + 1))
        hit = part[where]
        ids = (hit & 255).astype(np.uint8)
        brush = np.zeros(256, bool)
        brush[list(materials)] = True
        erased = brush[ids]
        if erased.any():
            hit[erased] = 0
            part[where] = hit
            w.stamp(part, lo, None, "overwrite")
        before = np.bincount(ids.ravel(), minlength=256)
        before[0] = 0
        before[brush] = 0
        return int(erased.sum()), {int(k): int(before[k]) for k in np.flatnonzero(before)}


def make_street(points, width, step=0.59):
    """Resample spatial control points by horizontal distance."""
    p = np.array(points)
    delta = norm(np.diff(p[:, :2], axis=0))
    if np.min(delta) < 1e-5:
        raise ValueError("Coincident horizontal controls")
    arc = np.r_[0, np.cumsum(delta)]
    s = np.linspace(0, arc[-1], max(3, 1 + int(np.ceil(arc[-1] / step))))
    q = CubicSpline(arc, p, bc_type="natural")(s)
    along = unit(np.gradient(q[:, :2], axis=0))
    normal = np.c_[-along[:, 1], along[:, 0]]
    bend = norm(np.gradient(along, axis=0)) / s[1]
    widths = np.full(len(q), width, float) if np.isscalar(width) else np.interp(s, arc, width)
    return Street(q, along, normal, s, widths, bend)


def crossing(a, b, *, pull=(0.53, 0.53), sag=0.07, width=11.5, drift=0.0, phase=0.0, swell=1.0):
    """Use measured outward directions at both ends; drift is a lateral offset."""
    p, q = a.rim, b.rim
    span = norm((q - p)[:2])
    if span < 21:
        raise ValueError("Street too short")
    t = np.linspace(0, 1, 120)[:, None]
    s = 1 - t
    c0 = p + a.along * span * pull[0]
    c1 = q + b.along * span * pull[1]
    m = s**3 * p + 3 * s * s * t * c0 + 3 * t * t * s * c1 + t**3 * q
    if drift:
        d = unit(q[:2] - p[:2])
        normal = np.array([-d[1], d[0]])
        m[:, :2] += drift * normal * (np.sin(np.pi * t) ** 2)
    arc = np.r_[0, np.cumsum(norm(np.diff(m[:, :2], axis=0)))]
    length = arc[-1]
    # Meet a landing with a level tread, easing into the gradient.
    hold = min(11.0, 0.14 * length)
    s = np.clip((arc - hold) / (length - 2 * hold), 0, 1)
    slope = s - np.sin(s * np.pi * 2) * 0.038
    m[:, 2] = (
        p[2] + (q[2] - p[2]) * slope - sag * span * np.sin(s * np.pi) * (0.77 + 0.23 * np.sin(s * np.pi))
    )
    w = width * (
        1.0
        + swell * np.sin(np.pi * s) ** 2 * (0.055 * np.sin(s * 16 + phase) + 0.040 * np.sin(26 * s - phase))
    )
    w += np.maximum(0, 1 - np.minimum(arc, length - arc) / 27) * 1.3
    return make_street(m, w)
