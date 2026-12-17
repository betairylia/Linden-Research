"""Fit a curved street stair from an inward-facing footprint and audit each try."""

from __future__ import annotations
import numpy as np
from scipy import ndimage as nd
from .volume import Canvas, C, N, norm, unit, spline
from .approach import approach, stair
from .passage import walk
from .operate import FLOOR


def proposals(b, entry):
    p = b.plan
    start = entry.center
    r = p.rng(582)
    out, side = entry.out, entry.tangent
    floor = b.core[:, :, p.z + 6]
    wall = nd.distance_transform_edt(~floor)
    want = max(112.0, (p.z - 15) * r.uniform(2.46, 3.33) + 36.0)
    wish = np.sign(r.normal())
    for sign in (-1.0, 1.0):
        # The first 24 voxels are reserved for the entrance balcony.
        for trial in range(26):
            reach = start[1] - r.uniform(22, min(start[1] - 36, 58))
            span = min(r.uniform(0.54, 1.04) * want, C + (C - start[0]) * sign - r.uniform(27, 43))
            if span < 49 or reach < 33:
                continue
            t = r.uniform(0.55, 0.80)
            bend = r.uniform(-0.11, 0.20)
            h = r.uniform(-0.28, 0.23)
            guide = [
                start,
                start + out * 20,
                start + out * reach * t + side * sign * span * bend * 0.44,
                start + out * reach * 0.93 + side * sign * span * 0.27,
                start + out * reach + side * sign * span * 0.66,
                start + out * reach * (1 + h) + side * sign * span,
            ]
            drop = spline(guide, 1.52)
            if min(drop.min(), N - 1 - drop.max()) < 17:
                continue
            arc = np.r_[0, norm(np.diff(drop, axis=0)).cumsum()]
            length = arc[-1]
            grade = (p.z - 15.0) / (length - 37)
            if grade > 0.75:
                continue
            u = np.clip((arc - 28) / (length - 37), 0, 1)
            # One-voxel risers keep the six-voxel foot disk level even at
            # turns. Use double steps only on long, gentle approaches.
            dz = 1 if grade > 0.41 else 2
            z = np.maximum(15, p.z - np.rint(u * (p.z - 15) / dz) * dz)
            z[-4:] = 15
            tangent = unit(np.gradient(drop, axis=0))
            across = np.c_[tangent[:, 1], -tangent[:, 0]]
            q = np.rint(drop).astype(int)
            turn = norm(np.diff(tangent, axis=0))
            pts = np.rint(
                drop[:, None, :] + np.linspace(-8, 8, 5)[None, :, None] * across[:, None, :]
            ).astype(int)
            x, y = pts.transpose(2, 0, 1)
            heights = z.astype(int)[:, None, None] + np.arange(1, 23, 3)
            touch = b.canvas.a[x[:, :, None], y[:, :, None], heights] != 0
            overlap = np.maximum(0, 18 - wall[tuple(q.T)])
            gradient = max(0.0, grade - 0.45)
            value = (
                0.064 * abs(length - want)
                + turn.max() * 65
                + 0.18 * np.mean(np.maximum(0, norm(drop - C) - 161) ** 1.65)
                + touch[15:].sum() * 0.61
                + np.mean(overlap[16:] ** 1.5) * 0.94
                + gradient**2 * 100
                + (1.76 if sign != wish else 0)
            )
            yield float(value), np.c_[drop, z]


def connect(b, entry, tries=12):
    choices = sorted(proposals(b, entry), key=lambda item: item[0])
    best = None
    for trial, (penalty, path) in enumerate(choices[:tries], 1):
        candidate = Canvas(b.canvas.a.copy())
        way = approach(penalty, path, 9.65, 15)
        stair(candidate, b.plan, way)
        # Include the actual balcony, the railings, lamps and headroom.
        go = walk(candidate, path[-1], materials=FLOOR)
        _, gap = go.nearest(path[0])
        if best is None or gap < best[0]:
            best = (gap, way, candidate)
        if gap == 0:
            break
    if best is None:
        raise ValueError("No front landing within the study volume")
    gap, way, volume = best
    b.canvas = volume
    b.details["street_trials"] = trial
    b.details["approach"] = way.points.round(3).tolist()
    b.details["route_cost"] = round(way.score, 4)
    return way
