"""A high arcade with two courses of pointed arches, as a repeatable light screen."""

from __future__ import annotations

import numpy as np

from ..ink import Patch, Pens
from ..palette import palette
from ..world import World


def arcade(root, side=1, *, inset=64, width=176, deck=337):
    """Cross sections in Y,Z. Move only the arcade, keeping the tree fixed."""
    r = side
    edge = width // 2
    half = 201
    origin = np.array(root, int) + [r * (inset + edge), 0, 0]
    base = np.array([-edge - 13, -half - 16, -2])
    a = Patch.blank(base, [edge + 14, half + 17, deck + 48])

    def section(lo, hi, mask):
        a.a[lo - base[0] : hi - base[0] + 1, :, :] = np.where(
            mask, mask, a.a[lo - base[0] : hi - base[0] + 1, :, :]
        )

    x, y, z = [np.arange(o, o + n) for o, n in zip(a.low, a.a.shape)]
    y = y[:, None]
    z = z[None, :]

    def course(level, span, height, radius):
        # Arc centers fall close to the springing. A second band traces the intrados.
        dx = abs((y + 0.5 * span + 192) % span - 0.5 * span)
        spring = level + height - span * 0.44 - 11.0
        u = np.maximum(z - spring, 0)
        dist = np.hypot(span * 0.5 - dx + span * 0.17, u * 1.39)
        rim = dist - (span * 0.67 - radius)
        stones = 33 + ((np.floor_divide(z, 8) + np.floor_divide(y + (z // 8 % 2) * 8, 17)) % 3)
        brick = np.where(rim > 0, stones, 0)
        stripe = 35 + ((dx * 0.47 + z * 0.25).astype(int) // 4) % 2
        brick = np.where((rim > 0) & (rim < 6.0) & (z >= spring), stripe, brick)
        brick = np.where((dx < radius + 4) & (np.abs(z - spring) < 4), 36, brick)
        brick = np.where((dx < radius + 5) & (z < level + 15), 34, brick)
        brick = np.where(z > level + height - 8, 35, brick)
        brick = np.where(abs(z - level - height + 3) < 2, 102, brick)
        return np.where((abs(y) <= 200) & (z >= level - 1) & (z <= level + height), brick, 0)

    foot = course(0, 192, 193, 14)
    upper = course(193, 96, deck - 193, 9)
    wall = np.maximum(foot, upper)
    for s in [-1, 1]:
        x0 = s * (edge - 14)
        section(x0 - 10, x0 + 10, wall)
        # Outer bundled ribs mark the vertical thrust lines at the supports.
        for level, span, top, radius in [(0, 192, 193, 14), (193, 96, deck, 9)]:
            dx = abs((y + span // 2 + 192) % span - span // 2)
            post = (dx < radius * 0.68) & (abs(y) <= 201) & (z >= level) & (z <= top - 10)
            tone = 35 + ((z % 16) > 10)
            post = np.where(post, np.where(abs(z % 32 - 16) < 2, 103, tone), 0)
            section(min(x0, x0 + 17 * s), max(x0, x0 + 17 * s), post)
            lip = np.where((abs(y) <= 204) & (abs(z - top + 4) < 4), 102 + (z >= top - 4), 0)
            section(min(x0, x0 + 19 * s), max(x0, x0 + 19 * s), lip)

    slab = (abs(y) <= 204) & (z >= deck - 10) & (z <= deck)
    section(-edge, edge, np.where(slab, np.where(z == deck, 205, 34), 0))
    for level in (193, deck - 11):
        tie = (abs(y) <= 200) & (abs((y + 288) % 192 - 96) < 10) & (abs(z - level + 8) < 7)
        section(-edge + 7, edge - 7, np.where(tie, 34, 0))
    for i in (-1, 0, 1):
        ties = (abs(192 * i - y) <= 6) & (abs(y) <= 200) & (z >= 191) & (z <= 198)
        section(-edge + 2, edge - 2, np.where(ties, 205, 0))

    rail = Pens()
    for s in (-1, 1):
        x0 = s * (edge - 4)
        for offset, col in ((1, 74), (3, 75), (13, 52), (15, 106)):
            rail.line([x0, -202, deck + offset], [x0, 202, deck + offset], 2.1, col)
        for j in range(-192, 193, 12):
            h = 40 if j % 96 == 0 else 16
            rail.line([x0, j, deck], [x0, j, deck + h - 3], 2.3, 52)
            rail.oval([x0, j, deck + 15], 3.0, 104)
            if h > 16:
                rail.oval([x0, j, deck + 7], (4.5, 4.5, 9), 76)
                rail.oval([x0, j, deck + 30], (4.6, 4.6, 6), 104)
                rail.oval([x0, j, deck + 32], (3.9, 3.9, 5), 131)
                rail.oval([x0, j, deck + 37], (5, 5, 2.8), 74)
                rail.oval([x0, j, deck + 41], (2, 2, 4), 105)
    rail.add_to(a)
    a.low += origin
    return a


def crossroad(root=(704, 704, 32), side=1, size=1408):
    w = World(size)
    p = arcade(root, side)
    p.place(w, w.add(palette("lagoon")))
    return w
