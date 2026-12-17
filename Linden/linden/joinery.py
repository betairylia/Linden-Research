"""Small profiles on a local wall frame. All measurements are in voxels."""

from __future__ import annotations

from math import pi
import numpy as np

from .volume import Canvas
from .runs import Frame


def window(w: Canvas, f: Frame, bottom, half, height, style, *, tint=130, stone=False):
    """A recessed opening with a lower ledge and a projecting arch."""
    a, u, d, z = f.patch(w, half + 3.8, 5, bottom - 3, bottom + height + 4)
    x = abs(u)
    y = z - bottom
    frame = 35 if stone else 44
    front = 38 if stone else 47
    if style == "rose":
        a0 = np.hypot(u, y - half)
        dist = a0 - half
        theta = np.arctan2(y - half, u)
        bars = (np.abs(np.sin(4 * theta)) * a0 < 1.45) | (abs(a0 - half * 0.38) < 0.85)
        panes = np.where(a0 < half * 0.30, 132, np.where((theta * 4 / pi) % 2 < 1, tint, tint - 1))
    else:
        # Signed distance of the upper arc, extended vertically below the spring.
        pair = style == "pair"
        peak = style in ("gothic", "pair", "balcony")
        head = half * (1.24 if peak else 0.85)
        if style == "square":
            head = 0
        rise = np.maximum(0, y - (height - head))
        if head > 0:
            rr = half * (1.22 if peak else 1.0)
            offset = rr - half
            dist = np.maximum(
                np.hypot(x + offset, rise * (np.sqrt(rr * rr - offset * offset) / head)) - rr, -y
            )
        else:
            dist = np.maximum(np.maximum(x - half, y - height), -y)
        if pair:
            pane = abs(x - half * 0.49)
            above = np.maximum(0, y - height + half * 1.44)
            bars = (x < 0.89) | (
                (np.hypot(pane, above) > half * 0.45) & (above > 0) & (y < height - half * 0.65)
            )
        else:
            bars = (x < 0.64) & (height >= 11)
        bars = bars | (np.abs(y - height * 0.65) < 0.64) | ((x > half - 1.0) & (y < height - head))
        panes = np.where(y > height * 0.72, tint - 1, np.where(y < height * 0.16, min(tint + 1, 132), tint))
    # The inner band cuts back into the wall. Exterior parts have more depth.
    a[(dist < 0.25) & (d >= -3.2) & (d < 1.38)] = 91
    a[(dist < -0.62) & (d >= -1.85) & (d < 0.25)] = np.broadcast_to(panes, a.shape)[
        (dist < -0.62) & (d >= -1.85) & (d < 0.25)
    ]
    a[(dist < -0.46) & (d >= 0.25) & (d < 1.5)] = 0
    a[(dist < -0.36) & bars & (d >= -0.2) & (d < 1.7)] = frame
    a[(dist >= -0.47) & (dist <= 2.05) & (d >= -1.56) & (d < 2.92)] = frame
    a[(dist >= 0.72) & (dist <= 1.78) & (d >= 1.58) & (d < 3.41)] = front
    a[(dist >= -0.53) & (dist < 0.33) & (d >= 1.6) & (d < 2.56)] = 104
    if style != "rose":
        a[(x < half + 2.45) & (y >= -2) & (y <= 0) & (d >= -1) & (d < 4.43)] = front
        a[(x < half + 2.83) & (y == -1) & (d >= 1) & (d < 4.68)] = frame
        a[(x < half + 1.9) & (y == -3) & (d >= -1) & (d < 2.44)] = frame
        a[(x < half + 1.88) & (abs(y - (height - head)) < 0.75) & (d > 2) & (d < 3.8) & (x > half - 0.78)] = (
            106
        )
    else:
        a[(dist >= 1.7) & (dist < 2.79) & (d >= -1.3) & (d < 2.0)] = 104
        a[(a0 < min(1.56, half * 0.36)) & (d >= 0.12) & (d < 2.31)] = 107


def hanging_lamp(w, p, h=4):
    w.line(p, np.add(p, (0, 0, -h)), 0.86, 101)
    q = p - [0, 0, h + 2]
    w.oval(q, (1.89, 1.89, 3.24), 130)
    for z in (-2, 2):
        w.oval(q + [0, 0, z], (2.35, 2.35, 1.05), 105)
    w.oval(q + [0, 0, -3], 1.1, 102)


def gate(w: Canvas, f: Frame, level, *, lamp=21):
    """A threshold cut through the wall, with a removable planked leaf."""
    a, u, d, z = f.patch(w, 16, 12, level - 5, level + 34, flat=True)
    x = abs(u)
    y = z - level
    dist = np.hypot(u, np.maximum(0, y - 14)) - 8.45
    a[(dist <= 0.1) & (y > 0) & (d > -6) & (d < 8)] = 0
    ring = (dist > 0) & (dist < 4) & (y >= 0) & (d >= -3) & (d < 4)
    a[ring] = 36
    a[(dist < 1.35) & (dist >= -0.28) & (d >= -3) & (d < 4.4) & (y >= 0)] = 42
    a[(dist > 3) & (dist < 4.19) & (d >= -1.5) & (d < 5) & (y >= 0)] = 45
    a[(dist > 1.0) & (dist < 3.3) & (d >= 3.53) & (d < 4.91) & (y >= 0)] = 105
    planks = (dist < 0.08) & (d >= -0.95) & (d < 0.83) & (y > 0)
    a[planks] = np.broadcast_to(112 + np.floor((u + 20) / 2).astype(int) % 3, a.shape)[planks]
    a[(dist < 0) & (y > 0) & (x < 0.71) & (d > -0.6) & (d < 1.48)] = 111
    a[(dist < 0) & (d >= 0.72) & (d < 1.68) & ((y == 3) | (y == 12) | (y == 15))] = 101
    a[(dist < -0.9) & (d >= 0.75) & (d < 1.27) & (y > 15) & (x % 3 > 1.06)] = 130
    a[(dist < 0) & (d >= 1.55) & (d < 2.05) & ((y == 3) | (y == 12)) & (x > 4.2)] = 105
    a[(x < 14) & (d > -5) & (d < 10) & (y <= 0) & (y >= -3)] = 36
    a[(x < 14) & (d >= 8) & (d < 11) & (y == -2)] = 34
    a[(x < 3) & (dist > 1) & (dist < 6.5) & (d >= 3.2) & (d < 6.2)] = 37
    for side in (-1, 1):
        w.oval(f.at(side * 1.85, 2.0, level + 9), 1.24, 106)
        for j in range(3):
            w.line(f.at(side * (12 + j), 0, level), f.at(side * (12 + j), 2, level + 6 - j), 1.38, 34 + j)
        w.line(f.at(side * 13, 0, level + lamp - 2), f.at(side * 13, 7, level + lamp), 1.1, 43)
        hanging_lamp(w, f.at(side * 13, 7, level + lamp), 3)


def balcony(w: Canvas, f: Frame, level, radius=13):
    """A segment of a bowed balcony carried by two visible curved braces."""
    a, u, d, z = f.patch(w, radius + 1, 14, level - 5, level + 2, flat=True)
    rho = np.hypot(u / radius, (d + 2.0) / 13.0)
    a[(rho <= 0.91) & (d >= -5) & (z >= level - 4) & (z <= level)] = 43
    a[(rho <= 1) & (d >= -5) & (z >= level - 2) & (z <= level)] = 55
    a[(rho <= 1) & (rho > 0.93) & (d >= -5) & (z == level - 1)] = 105

    def edge(t, h):
        return f.at(radius * 0.938 * np.sin(t), -2 + 12.5 * np.cos(t), level + h)

    ts = np.linspace(-1.62, 1.62, 34)
    for h, ink, r in ((2, 44, 1.05), (9, 46, 1.16), (10, 105, 0.77)):
        w.tube([edge(t, h) for t in ts], r, ink, smooth=False)
    for t in np.linspace(-1.59, 1.59, 11):
        w.line(edge(t, 0), edge(t, 9), 0.96, 44)
        w.oval(edge(t, 9), 1.17, 104)
    for sign in (-1, 1):
        x = sign * radius * 0.46
        w.tube(
            [
                f.at(x, -3, level - 14),
                f.at(x, 1.32, level - 10),
                f.at(x, 4, level - 6),
                f.at(x, 10, level - 1),
            ],
            1.52,
            45,
        )


def brace(w: Canvas, f: Frame, z, sign, length, ink):
    w.tube(
        [
            f.at(0, 0, z - 12),
            f.at(sign * length * 0.23, 1, z - 7),
            f.at(sign * length * 0.63, 1, z - 4),
            f.at(sign * length, 0.4, z - 2),
        ],
        1.22,
        ink,
    )


def gable_cap(w: Canvas, f: Frame, z0, width, rise, ink=44):
    # A shallow projecting pentice that shades the lintel.
    a, u, d, z = f.patch(w, width + 1, 11, z0 - 4, z0 + rise + 3, flat=True)
    t = abs(u) / width
    q = np.clip(1 - t, 0.0, 1.0)
    top = z0 + np.rint(rise * (0.35 * q + 0.65 * q * q) + (d / 10) ** 2)
    depth = top - z
    cap = (t <= 1) & (d >= -4) & (d < 10.6) & (depth >= 0) & (depth < 4)
    a[cap] = ink
    a[cap & (depth <= 1)] = 4
    a[cap & ((d >= 9) | (t > 0.9)) & (depth == 0)] = 18
    for sign in (-1, 1):
        w.tube(
            [
                f.at(sign * (width - 2), 0, z0 - 10),
                f.at(sign * (width - 2), 3, z0 - 6),
                f.at(sign * (width - 2), 9, z0 - 1),
            ],
            1.3,
            45,
        )
