"""A bell hanging in an open tower, readable from either end of the street."""

from __future__ import annotations

from math import pi, tau

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..pinion import pennant
from ..port.spine import coords, stamp
from ..port.towers import Spire
from ..volume import polar
from .lantern import face, frame, loft, trace, up


def bell(p, ceiling, r, h):
    a = np.linspace(0.0, tau, max(85, int(13 * r)))
    t = np.linspace(0.0, 1.0, int(h * 2.39))
    profile = PchipInterpolator(
        [0.0, 0.053, 0.116, 0.177, 0.31, 0.69, 0.87, 0.959, 1.0],
        [0.96, 1.0, 0.96, 0.824, 0.681, 0.566, 0.48, 0.281, 0.113],
    )

    def pos(a, t, k=0.0):
        radius = profile(t) * r + k
        return ceiling + coords(radius * np.cos(a), radius * np.sin(a), (t - 1.0) * h)

    u = t[None, :]
    v = a[:, None]
    ink = np.where((u < 0.146) | (u > 0.791), 104, 105)
    ink = np.where(((u - 0.38) * 5.0 - np.cos(v * 12)) ** 2 < 0.074, 103, ink)
    ink = np.where(np.sin(v * 12 + u * 1.63) < -0.687, ink - 1, ink)
    stamp(p, pos(v, u), 1.17, ink)
    for z, th, ink in [
        (0.046, 1.83, 106),
        (0.14, 1.19, 103),
        (0.216, 1.11, 105),
        (0.747, 1.32, 106),
        (0.84, 1.27, 103),
    ]:
        trace(p, pos(a, z), th, ink)
    p.line(ceiling - up(0.87), ceiling - up(h + 1.47), 2.03, 43)
    p.oval(ceiling - up(h + 1.64), r * 0.239, 104)
    p.oval(ceiling - up(h + 2.84), r * 0.194, 106)
    p.oval(ceiling, (r * 0.23, r * 0.23, 4.8), 43)


def chapels(dr, z, count, style, radius, height, rng):
    """Grow smaller lanterns from the strongest corners of the ledge."""
    p = dr.pen
    step = dr.count // count
    for j in range(count):
        a = (step * j - 0.5) * tau / dr.count
        base = dr.local(a, 1.02, z)
        post = Spire(p, base, radius, 6, dr.azimuth + a)
        p.tube([dr.local(a, 0.94, z - 31), dr.local(a, 1.055, z - 16), base], [3.48, 5.47, 8.74], 45)
        p.oval(base, (radius * 1.08, radius * 1.08, 3.26), 104)
        h = rng.uniform(0.94, 1.09) * height
        post.drum(h * 0.41)
        tip = post.hood(h * 0.41, h * 0.59, style)
        p.line(tip, tip + up(12.0), 1.24, 45)
        p.oval(tip + up(13.0), 2.34, 106)


def belfry(site, *, rise=0, sign=None):
    n = int(np.random.default_rng([site.plan.seed, 8462]).choice([4, 4, 5, 6]))
    body, rng = frame(site, n=n, limit=53.0)
    p = body.pen
    foot = body.radius
    h = rng.uniform(118.0, 154.0) + rise
    levels = 2 if foot < 36.0 else 1
    for i in range(levels):
        body.tracery(-23.0 + i * h / levels, h / levels, hue=25, point=0.46, swell=0.036, rose=130)
    z = h - 23.0
    radius = np.clip(foot * 1.42, 44.0, 64.0)
    ledge = loft(body, z, 33.0, radius, r0=0.908)
    z += 33.0
    size = min(radius * np.sin(pi / n) * 0.84, 31.0)
    height = size * 2.51 + 10.0
    ledge.tracery(z, height, hue=35, rose=98, division=2)
    time = (pi * 0.84 + float(rng.uniform(-0.3, 0.3)), pi * 0.156)
    first = len(p.paths)
    for j, phi in enumerate(ledge.facets):
        d = polar(phi)
        center = ledge.local(j * tau / n, 1.01, z + height * 0.51)
        face(p, center, d, size, time)
    if sign is not None:
        sign.paths.extend(p.paths[first:])
    z += height
    # The head is open all the way through to the flaring rim of the bell.
    gallery = loft(ledge, z, 13.0, radius * 1.064, r0=0.91, ink=44)
    z += 13.0
    cavity = rng.uniform(74, 94)
    gallery.tracery(z, cavity, opening=True, swell=-0.038, point=0.43, hue=25)
    center = gallery.origin + up(z + cavity - 4.0)
    bell(p, center, radius * 0.452, cavity * 0.679)
    z += cavity
    gallery.plate(z, 0.991, 2.93)
    roof = Spire(p, up(z), radius * 1.024, n * 2, body.azimuth - pi / n)
    style = str(rng.choice(["spire", "lantern", "lantern", "iris"]))
    rise = rng.uniform(116.0, 176.0)
    tip = roof.hood(0, rise, style)
    chapels(gallery, z - 4.0, n, "spire", radius * 0.246, rise * 0.63, rng)
    pennant(p, tip, height=32, width=45, ink=83, direction=1)
    return p, dict(kind="Belfry", radius=foot, upper=radius, sides=n, roof=style, axis=tip, bell=center)
