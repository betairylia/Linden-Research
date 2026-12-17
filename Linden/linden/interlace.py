"""Living spans. Anchor bundles grow from each bank and join under the deck.

The top of the planking follows the traveller's curve. A separate system
of load roots, rail shoots, climbing plants and fixtures uses the same
section coordinates. All are sampled in world space at the last step.
"""

from __future__ import annotations

from math import pi, tau

import numpy as np
from scipy.interpolate import CubicSpline

from .ink import Pens
from .volume import norm, polar, spline, unit
from .wood import tassels


def ripple(s, rng, spacing=29):
    n = max(4, int(np.ceil(np.ptp(s) / spacing)))
    return CubicSpline(np.linspace(s[0], s[-1], n), rng.uniform(-1.0, 1.0, n), bc_type="natural")(s)


def plait(w, path, radius, rng, ink=162, fibers=5):
    """Strips share the local frame and taper into the parent."""
    path = np.array(path, float)
    t = np.linspace(0, 1, len(path))
    size = np.broadcast_to(radius, t.shape)
    w.scatter(path, size, ink)
    if not fibers:
        return
    distance = np.r_[0, norm(np.diff(path, axis=0)).cumsum()]
    tangent = unit(np.gradient(path, axis=0))
    ref = np.array([0.0, 0.0, 1.0])
    if np.max(abs(tangent[:, 2])) > 0.93:
        ref = np.array([0.0, 1.0, 0.0])
    side = unit(np.cross(tangent, ref))
    up = np.cross(side, tangent)
    for j in range(fibers):
        winding = rng.uniform(-0.045, 0.057)
        a = tau * j / fibers + winding * distance + 0.65 * ripple(distance, rng, 35.0)
        out = np.cos(a)[:, None] * side + np.sin(a)[:, None] * up
        strand = path + out * (size * (0.94 + 0.080 * ripple(distance, rng)))[:, None]
        r = np.maximum(1.07, size * rng.uniform(0.18, 0.38) * (0.91 + 0.24 * ripple(distance, rng)))
        w.scatter(strand, r, ink + int(rng.choice([0, 1, 1, 1, 2, 3])))


def stems(w, tr, rng, girth=5.7, *, recessed=False):
    """Paired girders. Uneven ribs broaden into the two end shoes."""
    s = tr.s
    d = np.minimum(s, tr.length - s)
    foot = 1 + 0.44 * np.exp(-d / 26)
    for side in (-1, 1):
        phase = rng.uniform(-2, 2)
        x = side * (tr.width * 0.53 + 1.05 * ripple(s, rng, 23))
        h = -9.3 - 1.54 * ripple(s, rng, 27) - 1.8 * np.exp(-d / 24)
        thickness = girth * (1 + 0.067 * ripple(s, rng)) * foot
        if recessed:
            # Let the flared foot pass below the landing *past* the last
            # plank as well. Inclined planks reduce vertical clearance.
            slope = np.gradient(tr.points[:, 2], s)
            h = np.minimum(h, -1.6 - 1.56 * thickness * np.hypot(1.0, slope))
        line = tr.at(s, x, h)
        plait(w, line, thickness, rng, 162 if side < 0 else 163, 7)
        # Rootlets fork, bow down under the other girder, and graft on
        # again a little farther along. Keep the air between pairs open.
        count = max(2, round(tr.length / 57.0))
        keys = np.linspace(1, tr.length - 1, count + 1)
        keys[1:-1] += rng.uniform(-9, 9, len(keys) - 2)
        for l, r in zip(keys, keys[1:]):
            depth = rng.uniform(6.0, 15.0)
            run = np.linspace(l, r, round((r - l) * 2.1))
            f = (run - l) / (r - l)
            a = phase + 2.15 * np.sin(f * pi)
            reach = side * (0.6 - 0.93 * np.sin(f * pi)) * np.interp(run, s, tr.width)
            z = -8.85 - depth * np.sin(f * pi) + 0.88 * np.sin(a * 4)
            path = tr.at(run, reach, z)
            plait(w, path, (girth * 0.53) * (0.93 + 0.23 * np.cos(f * tau)), rng, 163, 2)
    for s in tr.stations(4, 12):
        w.tube([tr.edge(s, -1, -3.8), tr.at(s, 0, -6.2), tr.edge(s, 1, -3.8)], 2.37, 44)
        for side in [-1, 1]:
            hook = tr.edge(s, side, -5.0, 1)
            w.oval(hook, (2.15, 2.15, 2.6), 105)


def spur(w, start, end, radius, rng):
    """Link the underside to a measured woody attachment point."""
    delta = end - start
    side = np.r_[unit(np.array([-delta[1], delta[0]])), 0]
    p = np.array([start, start + delta * 0.24, start + delta * 0.61, end])
    p[1, 2] -= min(6, abs(delta[2]) * 0.13)
    p[2, 2] += min(4, abs(delta[2]) * 0.16)
    p[1:3] += rng.uniform(-6, 6, (2, 1)) * side
    path = spline(p, 0.74)
    t = np.linspace(0, 1, len(path))
    shape = 1.0 + 0.55 * np.exp(-8 * t) + 0.36 * np.exp(9 * (t - 1)) - 0.095 * np.sin(t * pi)
    plait(w, path, radius * shape, rng, 162, 6)


def stanchion(w, tr, s, ground, radius, rng, foot=None):
    """A downward fork thickens at the foot and at three meeting branches."""
    top = tr.at(s, 0, -10)
    if foot is None:
        foot = top + np.r_[polar(rng.uniform(0, tau)) * rng.uniform(1, 17), ground - top[2]]
    h = top[2] - foot[2]
    if h < 21:
        raise ValueError("Too little space for a fork")
    n = int(h * 1.8) + 1
    t = np.linspace(0, 1, n)
    a = rng.uniform(0, tau)
    turn = a + t * rng.uniform(3.7, 6.9) + 0.17 * np.cos(22 * t)
    shaft = foot + (top - foot) * t[:, None]
    shaft[:, :2] += polar(turn) * np.sin(np.pi * t)[:, None] * rng.uniform(3, 9)
    size = radius * (0.98 + 0.93 * np.exp(-t * 13) + 0.36 * np.exp((t - 1) * 9))
    plait(w, shaft, size * 0.91, rng, 162, 10)
    for j in range(9):
        f = rng.uniform(0.08, 0.38)
        start = shaft[round(f * n)]
        p = foot.copy()
        p[:2] += polar(a + j * 2.4) * radius * rng.uniform(1.9, 4.1)
        half = np.array([start, start + (p - start) * 0.4, start + (p - start) * 0.76, p])
        half[1:3, 2] -= f * h * 0.13
        w.tube(half, radius * np.array([0.56, 0.52, 0.44, 0.23]), int(rng.integers(162, 166)))
    distance = min(s, tr.length - s, 2.2 * radius + 0.22 * h)
    for j, sign in enumerate((-1, 1)):
        head = s + sign * distance
        start = shaft[int(n * max(0.42, 1 - 1.42 * distance / h))]
        end = tr.at(head, sign * 6, -10)
        path = spline(
            [
                start,
                start * 0.67 + end * 0.33 + [0, 0, 8],
                start * 0.42 + end * 0.58,
                tr.at(s + sign * distance * 0.83, sign * 7, -12),
                end,
            ],
            0.77,
        )
        t = np.linspace(0, 1, len(path))
        plait(w, path, radius * (0.62 + 0.24 * np.exp(-t * 9) - 0.25 * t), rng, 162, 5)
        k = round(len(t) * 0.42)
        spur(w, path[k], tr.at(s + sign * distance * 0.58, -sign * 5, -10), radius * 0.34, rng)
        for p in rng.choice(len(path) // 2, 2, replace=False):
            base = path[p + len(path) // 3]
            tail = base + [rng.uniform(-5, 5), rng.uniform(-4, 4), -rng.uniform(17, 51)]
            w.tube([base, (base + tail) / 2 + [1.0, -0.8, 0], tail], [1.93, 1.21, 1.06], 164)
    return foot


def pearl(w, center, scale=1.0, *, dim=False):
    """A glazed lamp with brass cap, foot and tapered finial."""
    c = np.array(center)
    for h, r, z, color in [
        (-4.0, 2.2, 1.8, 103),
        (-2.8, 3.5, 1, 106),
        (0.4, 3.15, 3.7, 130),
        (0.6, 2.87, 2.7, 132),
        (3.1, 3.55, 1.4, 105),
        (4.1, 2.65, 1.2, 45),
        (5.0, 1.43, 1.81, 106),
    ]:
        if dim and color in (130, 132):
            color -= 2
        w.oval(c + [0, 0, h * scale], np.array([r, r, z]) * scale, color)


def greenery(w, tr, s, sign, rng, *, spine=False):
    """Distinct lengths, leaves and flower clusters below the path."""
    h = -0.85
    x = tr.edge(s, sign, h)
    y = tr.edge(s, sign, h, 3.3)
    w.line(x, y, 1.47, 168)
    w.oval(y, (4.51, 4.31, 3.95), 172)
    for k in range(12):
        r = rng.uniform(1.37, 2.82)
        c = tr.edge(s + rng.normal(0, 4.3), sign, h + rng.uniform(-1, 3.41), rng.uniform(1.3, 6.3))
        w.line(y, c, 1.13, 168)
        w.oval(c, (r, r, rng.uniform(1.47, 3.11)), int(rng.integers(172, 178)))
    if rng.random() < 0.84:
        tassels(w, y, rng, rng.uniform(12.0, 42.0), int(rng.integers(2, 6)), 180, attach=True, spine=spine)


def sight_rail(tr, sign, walkers):
    """Share the inside of a bend with anyone looking at the far gate."""
    distance = np.minimum(tr.s, tr.length - tr.s)
    risk = np.zeros_like(tr.s)
    edge = tr.edge(tr.s, sign, 13)
    for eyes, goal in walkers:
        for origin in eyes:
            d = goal - origin
            time = (edge - origin) @ d / max(1.0, d @ d)
            on_line = origin + time[:, None] * d
            gap = (
                np.abs(edge - on_line)
                / np.c_[5 + 15 * time.clip(0, 1), 5 + 15 * time.clip(0, 1), 7 + 8 * time.clip(0, 1)]
            )
            cover = np.exp(-np.sum(gap**2, axis=1)) * (time > 0) * (time < 1.0)
            risk = np.maximum(risk, cover)
    return np.maximum(risk, np.exp(-distance / 21.0))


def balustrade(w, tr, rng, *, lights=54.0, gardens=True, walkers=(), spine=False):
    for sign in (-1, 1):
        s = tr.s
        height = 10.25 + 0.9 * ripple(s, rng, 22) + 0.53 * np.sin(s * 0.15)
        posts = tr.stations(6, lights)
        for a, b in zip(posts, posts[1:]):
            k = (s >= a - 0.61) & (s <= b + 0.61)
            t = (s[k] - a) / (b - a)
            height[k] += 1.43 + 1.8 * np.cos(tau * t)
        if walkers:
            cover = sight_rail(tr, sign, walkers)
            height = 9.12 + (height - 9.12) * np.clip(1.0 - 2.2 * cover, 0.0, 0.82)
        line = tr.edge(s, sign, height)
        w.scatter(line, 1.79, 45)
        w.scatter(line + [0, 0, 1.35], 1.04, 105)
        for start, stop in zip(posts, posts[1:]):
            k = (s >= start - 1.0) & (s <= stop + 1.0)
            run = s[k]
            t = (run - start) / (stop - start)
            freq = rng.choice([1.65, 2.10, 2.56])
            for a in [-1, 1]:
                braid = tr.edge(
                    run, sign, 5.1 + a * 4.95 * np.sin(t * tau * freq), a * np.cos(t * tau * freq) * 1.45
                )
                w.scatter(braid, 1.13, 163 if a == -1 else 165)
            for j, x in enumerate(np.linspace(start, stop, 5)):
                if j == 0 or j == 4:
                    continue
                w.line(tr.edge(x, sign, -4), tr.edge(x, sign, np.interp(x, s, height)), 1.05, 43)
                w.oval(tr.edge(x, sign, 5.9), 1.8, 105)
            if gardens and rng.random() < 0.77:
                greenery(w, tr, start + (stop - start) * rng.uniform(0.24, 0.75), sign, rng, spine=spine)
        for i, x in enumerate(posts):
            high = np.interp(x, s, height)
            bottom = tr.edge(x, sign, -6)
            hand = tr.edge(x, sign, high + 0.4)
            w.line(bottom, hand, 2.12, 44)
            for h in [-5, 2, high - 2.1, high + 0.25]:
                w.oval(tr.edge(x, sign, h), (2.62, 2.62, 1.1), 105)
            if not walkers:
                pearl(w, hand + [0, 0, 4.85], 1.07 if i % 2 == 0 else 0.86)
            elif np.interp(x, s, cover) > 0.085 or (3 * i + sign) % 4 < 2:
                # A recessed lantern sits inside the balustrade. Its cap
                # touches the post but stays below the line of sight.
                jewel = tr.edge(x, sign, 5.6, -2.17)
                pearl(w, jewel, 0.63, dim=True)
                w.oval(hand + [0, 0, 1.1], (2.03, 2.03, 1.85), 105)
            else:
                pearl(w, hand + [0, 0, 3.28], 0.72, dim=True)


def draw(tr, seed, *, anchors=((), ()), piers=(), girth=5.7, lights=54.0, gardens=True, walkers=(), recessed=False):
    """Return the separate structure and walking surface for an installation test."""
    r = np.random.default_rng([seed, 1742])
    w = Pens()
    stems(w, tr, r, girth, recessed=recessed)
    for s, attachments in zip([0.0, tr.length], anchors):
        for i, start in enumerate(attachments):
            spur(w, start, tr.at(s, (-1) ** i * 5.4, -10), girth, r)
    for s, foot, radius in piers:
        personal = np.random.default_rng([seed, 1744, round(s * 10)])
        stanchion(w, tr, s, foot[2], radius, personal, foot)
    balustrade(w, tr, r, lights=lights, gardens=gardens, walkers=walkers, spine=recessed)
    base = w.finish()
    # The planking covers the upper face of the structural roots. Catch
    # bulges where an end shoe broadens just below the threshold.
    strip = tr.band()
    x, y, z = strip.local(base.low)
    for h in range(1, 7):
        part = base.a[x, y, z + h]
        k = (abs(strip.x) < 8.1) & (part >= 160)
        base.a[x[k], y[k], z[k] + h] = 0
    return base, strip.deck(seed)
