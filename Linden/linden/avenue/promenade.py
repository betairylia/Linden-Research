"""A floor wide enough for the seam between two tenancies, and for feet."""

from __future__ import annotations

import numpy as np

from ..ink import Patch, Pens
from ..interlace import pearl
from ..volume import norm
from .ledger import remap


def to_xy(way, x, y):
    theta = np.arctan2(y, x)
    return theta * way.pitch, np.hypot(x, y)


def floor(plan):
    way = plan.way
    reach = int(np.ceil(plan.outer.max())) + 2
    xy = np.arange(-reach, reach + 1)
    s, r = to_xy(way, xy[:, None], xy)
    inner = plan.inner(s)
    outer = plan.edge(s)
    margin = np.minimum(outer - r, r - inner)
    addr = np.nonzero((margin >= -0.3) & (plan.linear(s) <= plan.end))
    m = margin[addr]
    s = s[addr]
    r = r[addr]
    d = r - way.lane(s)
    a = s / way.pitch
    # Board directions follow the cut of the street. Perimeter moldings
    # use color changes with no height steps at either end of a gangway.
    seam = np.floor((a / np.pi + 1) * 8)
    cut = (seam + 0.5) * np.pi / 8 - np.pi
    tang = r * np.sin(a - cut)
    ink = 54 + np.mod(np.floor(11 * np.sin((np.floor(tang / 4.9) + 2 * np.floor(r / 43.5) + seam) * 2.36)), 3)
    ink = np.where(abs(tang % 4.9) < 0.57, 52, ink)
    ink = np.where(m < 6.6, 45, ink)
    ink = np.where(abs(m - 3.2) < 0.81, 105, ink)
    gate = way.near_mouth(s)
    dy = np.minimum(abs(d), gate * r / way.pitch + np.maximum(0, -d))
    stone = 202 + (np.floor(r * 0.197) + 3 * np.floor(s / 7.2) + plan.seed) % 5
    ink = np.where(dy < 12.0, 44, ink)
    ink = np.where(abs(dy - 10.4) < 0.91, 105, ink)
    ink = np.where(dy < 8.1, stone, ink)
    n = round(way.around / 27)
    wave = (s * n / way.around + 0.5) % 1 - 0.5
    shine = abs(wave) * 10 + np.abs(d) * 1.4
    ink = np.where(shine < 4.25, 47, ink)
    ink = np.where(shine < 3.04, 106, ink)
    ink = np.where(shine < 1.8, 205, ink)
    # A rosette at each turn leads to the bridge.
    petals = np.hypot(d, gate * r / way.pitch) * (1 + 0.155 * np.cos(6 * np.arctan2(gate * r / way.pitch, d)))
    ink = np.where(petals < 14.4, 45, ink)
    ink = np.where(petals < 12.0, 106, ink)
    ink = np.where(petals < 10.3, 204, ink)
    ink = np.where(petals < 7.9, 74, ink)
    ink = np.where(petals < 4.4, 105, ink)
    ink = np.where(petals < 2.3, 206, ink)
    # Towards the saddle, the deck deepens to a laminated fascia.
    p = Patch.blank([-reach, -reach, -24], [reach + 1, reach + 1, 1])
    p.a[*addr, 24] = ink
    h = np.arange(1, 25)
    width = np.minimum(24, 6 + 0.38 * m)
    path = np.where(h < 5, 44, 43)
    band = np.where((h == 3) | (h == 9), 104, np.where(h % 6 == 0, 42, 45))
    underside = np.where(width[:, None] - h < 3, band, path)
    p.a[addr[0][:, None], addr[1][:, None], 24 - h] = np.where(h <= width[:, None], underside, 0)
    return p


def measured(curve, start, end, step=0.68):
    m = max(19, round(abs(end - start) * 1.7))
    s = np.linspace(start, end, m)
    pts = curve(s)
    d = np.r_[0.0, np.cumsum(norm(np.diff(pts, axis=0)))]
    return np.interp(np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1)), d, s)


def guardrail(p, at, start, end, *, spacing=13.5, lantern=6, rng=None):
    loc = measured(at, start, end)
    if len(loc) < 7:
        return
    keys = measured(at, start, end, spacing)
    for z, r, c in [(1.7, 1.74, 43), (5.2, 1.04, 45), (10.2, 1.47, 44), (11.63, 0.93, 105)]:
        p.scatter(at(loc) + [0, 0, z], r, c)
    for i, s in enumerate(keys):
        q = at(s)
        p.line(q - [0, 0, 1.7], q + [0, 0, 12], 1.51, 45)
        if i > 0:
            pre = at(keys[i - 1])
            mid = (pre + q) * 0.5
            p.tube([pre + [0, 0, 9.4], mid + [0, 0, 4.6], q + [0, 0, 9.4]], 0.93, 104)
        p.oval(q + [0, 0, 11.35], 1.94, 105)
        if i == 0 or i == len(keys) - 1 or (lantern and i % lantern == 0):
            p.line(q + [0, 0, 11], q + [0, 0, 15], 1.34, 104)
            pearl(p, q + [0, 0, 16.1], 0.91)
        elif rng is not None and rng.random() < 0.14:
            p.oval(q + [0, 0, 6.5], (3.15, 3.15, 2.9), 173)
            for _ in range(6):
                v = q + rng.normal(0, 1.6, 3) + [0, 0, 8.6]
                p.line(v, q + [0, 0, 6.3], 1.05, 176)
                p.oval(v, 1.27, int(rng.choice([213, 215, 217, 186])))


def rail(plan):
    p = Pens()
    rng = np.random.default_rng([plan.seed, 6186])
    f = plan.way
    start = plan.start if plan.open else f.mouths[0]
    t = np.linspace(start, start + plan.span, max(5, round(plan.span * 3)))
    gate = (plan.edge(t) - 2.0) * np.sin(np.minimum(np.pi * 0.5, f.near_mouth(t) / f.pitch))
    valid = gate > 16.5
    island = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for i, j in island:
        if j - i > 4:
            guardrail(p, lambda s: plan.outside(s, move=-2.1), t[i], t[j - 1], rng=rng)
    guardrail(p, lambda s: f.polar(s, plan.inner(s) + 2.2), plan.start, plan.end, lantern=8)
    return p


def saddles(plan, count=None):
    """Load enters the tree through the centers of these metal cuffs."""
    w = plan.way
    rng = np.random.default_rng([plan.seed, 6191])
    if not count:
        count = max(2, round(plan.span / 188.0))
    x = (np.arange(count) + rng.uniform(-0.09, 0.09, count)) / count
    s = plan.start + (x + (0.5 / count if plan.open else rng.random())) * plan.span
    return w.polar(s, w.lane(s) + 12, rng.uniform(-64, -51, count))


def ribs(plan, heads=None):
    """Fork from each bearing into the deep edge below the shop fronts."""
    w = plan.way
    p = Pens()
    if heads is None:
        heads = saddles(plan)
    s = np.linspace(plan.start, plan.end, round(plan.span * 3))
    for move, z, r, c in [
        (-3, -6, 2.6, 43),
        (-4, -7.8, 1.15, 105),
        (-9, -10, 3.37, 44),
        (-15, -13, 2.59, 74),
    ]:
        p.scatter(plan.outside(s, z, move), r, c)
    for dy, z, r, c in [(3, -6, 2.53, 44), (4, -8, 1.33, 105), (9, -11, 3.60, 45), (13, -14, 2.84, 75)]:
        p.scatter(w.polar(s, plan.inner(s) + dy, z), r, c)
    for y, z, r, c in [(-5, -25, 5.6, 43), (4, -25, 5.15, 44), (12, -29, 6.81, 45), (12, -35, 1.78, 104)]:
        p.scatter(w.at(s[41:-41] if plan.open else s, y, z), r, c)
    n = round(plan.span / 20.0)
    nodes = plan.start + (np.arange(n) + 0.5) * plan.span / n
    for i, t in enumerate(nodes):
        rim = plan.outside(t, -5.0, -3.5)
        pivot = w.at(t, 11.0, -29.0)
        bend = 0.5 * (pivot + rim) - [0, 0, 3.0]
        p.tube([pivot, bend, rim], [4.41, 3.23, 2.8], 44)
        p.line(pivot + [0, 0, 4], rim, 2.13, 104)
        p.line(pivot, w.polar(t, plan.inner(t) + 6.0, -6.0), 3.17, 44)
        if i % 2 == 1:
            hook = plan.outside(t, -9, -8.1)
            p.line(rim, hook, 2.4, 104)
            d = 14 + 6 * np.sin(t * 0.2)
            p.line(hook, hook - [0, 0, d], 1.12, 103)
            pearl(p, hook - [0, 0, d], 1.31)
    t, _ = w.chart(heads[:, :2])
    for h0, b in zip(heads, t):
        for dz, r, c in [(-0.75, 16, 43), (2, 17, 105), (5, 18, 104), (9, 21, 44), (14, 22, 45)]:
            p.oval(h0 + [0, 0, dz], (r, r, 4.61), c)
        p.line(h0, w.at(b, 11.0, -18.0), 14.7, 43)
        for sign in [-1, 1]:
            near = w.at(b + sign * 39, 14.0, -22)
            p.tube([h0 + [0, 0, 8], 0.44 * h0 + 0.56 * near + [0, 0, 2], near], [9.6, 7.3, 5.92], 45)
        take = abs(remap(nodes - b, w.around)) <= plan.span * 0.60 / len(t)
        for sample in nodes[take]:
            outer = plan.outside(sample, -8.0, -7)
            a = h0 + [0, 0, 8]
            q = 0.5 * (a + outer) - [0, 0, 4.31]
            p.tube([a, q, outer], [5.8, 4.6, 2.84], 43)
            p.tube([a - [0, 0, 4.6], q - [0, 0, 4.3], outer - [0, 0, 1.0]], [1.74, 1.44, 1.04], 104)
            p.line(q - [0, 0, 1.9], q + [0, 0, 19], 2.77, 45)
    return p


def erect(plan, world, origin, bank):
    p = floor(plan)
    world.stamp(p.a, p.low + origin, bank)
    heads = saddles(plan)
    ribs(plan, heads).draw(world, bank, origin)
    rail(plan).draw(world, bank, origin)
    return heads + origin
