"""An instrument above an open lantern. The meridian and the axis meet the dome."""

from __future__ import annotations

from math import pi, tau

import numpy as np

from ..interlace import pearl
from ..port.spine import coords, stamp
from ..volume import polar, unit
from .lantern import frame, loft, trace, up


def circle(origin, axis, r, a, phase=None):
    axis = unit(axis)
    v = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.814 else np.array([0.0, 1.0, 0.0])
    x = unit(np.cross(axis, v)) if phase is None else phase
    y = np.cross(axis, x)
    return origin + x * np.asarray(r * np.cos(a))[..., None] + y * np.asarray(r * np.sin(a))[..., None]


def meridian(p, base, radius, angles, rng):
    """A brass graduated meridian with a turned axle and inner equator."""
    n = np.r_[polar(angles), 0.0]
    side = np.cross(n, up(1.0))
    c = base + up(radius - 0.61)
    a = np.linspace(0, tau, round(radius * 12.56))
    tilt = rng.uniform(0.261, 0.614)
    shaft = n * -0.38 + up(np.cos(tilt)) + np.sin(tilt) * side
    shaft = unit(shaft)
    p.line(c - radius * shaft * 1.142, c + radius * shaft * 1.142, 2.41, 104)
    for phase, r, body, thick in [
        (n, 1.0, 103, 3.12),
        (n, 0.944, 106, 1.72),
        (shaft, 0.813, 105, 2.19),
        (unit(0.691 * n + side * 0.968), 0.762, 104, 2.63),
    ]:
        line = circle(c, phase, r * radius, a)
        trace(p, line, thick, body)
        trace(p, line + phase * thick * 0.804, 1.05, 106)
    for k in range(48):
        az = k * tau / 48
        to = 1.147 if k % 4 == 0 else 1.044
        b = circle(c, n, radius * to, az)
        p.line(circle(c, n, radius * 0.935, az), b, 1.86 if k % 4 == 0 else 1.14, 105)
        if k % 4 == 0:
            p.oval(b, 2.96, 104)
            p.oval(b + 1.48 * n, 2.03, 131)
    # Poles of the rotating axis sit in the fixed meridian bearings.
    tangent = unit(shaft - np.dot(shaft, n) * n)
    for f in [-1.0, 1.0]:
        bearing = c + f * tangent * radius
        axis = c + f * shaft * radius * 0.875
        p.tube([bearing, 0.43 * bearing + 0.57 * axis + f * up(3.0), axis], [3.63, 2.77, 2.81], 105)
        p.oval(axis, 4.68, 103)
        finial = c + f * radius * shaft * 1.142
        p.oval(finial, 4.83, 105)
        p.oval(finial + f * shaft * 2.69, 3.61, 106)
    ball = radius * 0.447
    p.oval(c, ball, 130)
    p.oval(c + n * 1.216, ball * 0.984, 132)
    for k in range(6):
        axis = unit(np.cos(k * pi / 6) * n + np.sin(k * pi / 6) * side)
        trace(p, circle(c, axis, ball, a), 1.16, 105)
    trace(p, circle(c, shaft, ball, a), 1.94, 106)
    # Both thinner rings have real bearings. Near-tangent hoops separate
    # at larger radii unless joined at the intersection of their planes.
    cross = unit(np.cross(shaft, 0.691 * n + side * 0.968))
    for sign in [-1.0, 1.0]:
        run = sign * radius * cross
        p.line(c + 0.391 * run, c + 0.843 * run, 1.74, 104)
        p.oval(c + 0.803 * run, 3.78, 105)
    for k in range(3):
        az = k * tau / 3 + 0.218
        spot = circle(c, shaft, 0.813 * radius, az)
        size = rng.uniform(0.068, 0.126) * radius
        p.oval(spot, size, [86, 76, 5][k])
        trace(p, circle(spot, shaft, size, a), 1.32, 106)
    return c


def vault(p, center, r, h, angles, n):
    """Two sloping bands of tiles frame an inlaid set of constellations."""
    angle = np.linspace(0.0, tau, round(r * 14.9))
    climb = np.linspace(0.0, 1.0, round(h * 3.35))

    def roof(a, t, skin=0.0):
        r1 = r * (0.974 * np.cos(t * pi * 0.435) + 0.141 * np.exp(-t * 15.0))
        z = h * np.sin(t * pi * 0.48) + r * 0.045 * np.sin(a * n) * (1.0 - t) ** 5
        lobe = r1 * (1.0 + 0.016 * np.cos(a * n))
        s = lobe + skin
        return center + coords(s * np.cos(a + angles), s * np.sin(a + angles), z)

    a = angle[:, None]
    u = climb[None, :]
    line = np.floor(u * 22.0)
    seams = np.floor(a * (r * 0.219) + 0.5 * (line % 2))
    ink = 3.83 + 0.61 * np.cos(38.29 * seams + line * 1.623) + 0.71 * np.cos(a * n)
    ink += 0.88 * (np.abs(u * 22.0 - line) < 0.116)
    stamp(p, roof(a, u), 1.68, np.clip(np.rint(ink), 1, 8))
    for v in (0.054, 0.39, 0.436, 0.838):
        trace(p, roof(angle, v, 1.37), 1.43, 105 if v != 0.436 else 106)
    for i in range(n):
        phi = tau * i / n
        trace(p, roof(phi, climb, 1.07), 1.69, 104)
        trace(p, roof(phi, climb, 2.13) + up(0.514), 1.11, 106)
        spot = roof(phi + pi / n, 0.537, 1.09)
        # A long gold star in one bay, a plain boss in the next.
        if i % 2 == 0:
            tangent = np.r_[polar(phi + pi / n + angles + pi / 2), 0.0]
            p.line(roof(phi + pi / n, 0.481, 1.25), roof(phi + pi / n, 0.615, 1.13), 1.33, 105)
            p.line(spot - tangent * 4.19, spot + tangent * 4.19, 1.39, 105)
        p.oval(spot, 2.24, 106)
    crown = center + up(h)
    p.oval(crown, (0.269 * r, 0.269 * r, 4.1), 44)
    p.oval(crown + up(3.1), (0.244 * r, 0.244 * r, 2.99), 105)
    p.oval(crown + up(7.5), (0.183 * r, 0.183 * r, 4.97), 45)
    return crown + up(11.0)


def make(site, *, rise=0, sign=None):
    rng = np.random.default_rng([site.plan.seed, 8477])
    n = int(rng.choice([10, 12, 14]))
    az = rng.uniform(-0.38, 0.48) - pi / 2
    base, rng = frame(site, n=n, theta=az, limit=56.0)
    p = base.pen
    h = rng.uniform(92.0, 131.0) + rise
    z = h - 23.0
    base.tracery(-23.0, h, hue=34, point=0.14, rose=129, division=2)
    radius = np.clip(base.radius * 1.59, 65.0, 87.0)
    room = loft(base, z, 33.0, radius, ink=34)
    z += 33.0
    story = rng.uniform(44.0, 62.0)
    room.tracery(z, story, opening=True, hue=26, point=0.14)
    # The inner arc of book spines follows the same local coordinates.
    a = room.angle[:, None]
    t = np.linspace(0.0, 1.0, 91)[None, :]
    bays = np.floor(a * n * 8 / tau)
    edge = t * 5.0 - np.floor(t * 5.0)
    ink = 61 + np.round((np.cos(bays * 47.9 + t * 5.1) + 1.1) * 3.2)
    ink = np.where((edge > 0.76) & (edge < 0.879), 105, np.where(edge < 0.17, 44, ink))
    ink = np.where((bays % 8) < 2, 130.0, ink)
    stamp(p, room.local(a, 0.694, z + t * story), 1.35, ink)
    for a in np.arange(n) * tau / n:
        pearl(p, room.local(a - pi / n, 1.13, z + 7.0), 1.24)
    z += story
    room.plate(z, 1.03, 3.12)
    d = vault(p, up(z), radius, radius * rng.uniform(0.83, 1.04), az, n)
    first = len(p.paths)
    ball = meridian(p, d, rng.uniform(0.81, 1.15) * radius, az, rng)
    if sign is not None:
        sign.paths.extend(p.paths[first:])
    return p, dict(kind="Scriptorium", radius=base.radius, upper=radius, roof="vault", sides=n, axis=ball)
