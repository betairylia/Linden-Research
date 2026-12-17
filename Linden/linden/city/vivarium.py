"""A ribbed conservatory, its roof in flower and side shoots seeking empty sky."""

from __future__ import annotations

from math import pi, tau

import numpy as np

from ..bell import Bell, sepal, whorl
from ..interlace import pearl
from ..port.spine import coords, stamp
from ..volume import polar, spline
from .lantern import frame, loft, trace, up, vertical


def leaf(p, origin, direction, length, width, height, roll, rng):
    t = np.linspace(0.0, 1.0, round(length * 1.83))[:, None]
    across = np.linspace(-1.0, 1.0, round(width * 2.98))[None, :]
    phase = rng.random() * tau
    d = polar(direction)
    v = np.array([-d[1], d[0]])
    bend = rng.uniform(-0.16, 0.16)
    broad = width * np.sin(pi * t**0.79) ** 0.769
    span = length * t
    rib = bend * length * np.sin(t * pi)
    lift = height * t + length * 0.243 * np.sin(t * pi)
    edge = across * broad * (1.0 + 0.057 * np.sin(t * 38 + phase))
    shade = np.sin(43.0 * t - 4.3 * np.abs(across)) + 0.86 * np.cos(15.0 * t + phase)
    side = 0.24 * width * across**2 * np.sin(t * pi)
    z = lift + roll * edge + side + (np.sin(t * 14.0 + phase) * 0.31) * edge
    xyz = origin + vertical(d, span, z) + vertical(v, rib + edge, 0.0)
    bright = (shade > 1.01) | (np.abs(across) > 0.924)
    color = 171 + np.floor(3.53 * t + np.cos(4.18 * across) * 0.73 + 0.66 * shade)
    stamp(p, xyz, 1.29, np.maximum(171, color + bright))
    center = origin + vertical(d, span[:, 0], lift[:, 0]) + vertical(v, rib[:, 0], 1.04)
    trace(p, center, 1.83 - 1.01 * t[:, 0], 176)
    for side in [-1, 1]:
        for i in range(6):
            x = np.linspace(0, 1, 44)
            a = (0.061 + 0.119 * i + 0.19 * x) * len(t)
            b = (1 + side * x * 0.89) * 0.5 * (across.size - 1)
            q = xyz[a.astype(int), b.astype(int)]
            trace(p, q + up(0.61), 1.04, 175)


def petals(p, rng, center, r, z, lobes, shape, phase):
    k = {"cup": 1.41, "bell": 1.51, "lily": 1.73, "flared": 1.68}[shape]
    roof = Bell(
        0,
        np.asarray(center),
        r,
        z - 32,
        1,
        shape,
        lobes,
        phase,
        r * rng.uniform(1.17, 1.45),
        rng.uniform(-0.21, 0.16),
        rng.uniform(-0.061, 0.056),
        k,
        0.0,
    )
    whorl(p, roof, rng, 0)
    whorl(p, roof, rng, 1)
    sepal(p, roof, rng)
    return roof


def lantern(p, tip, rng, radius):
    """Hollow lantern in a smaller bloom at the end of a pendant stalk."""
    r = radius
    h = 2.5 * r
    a = np.linspace(0, tau, round(13 * r))[:, None]
    t = np.linspace(0.0, 1.0, round(h * 2.04))[None, :]
    radius = r * (0.266 + 0.581 * np.sin(t * pi) ** 0.582 + 0.165 * t)
    post = np.cos(a * 7.0 + 1.37 * t) > 0.887
    q = tip + coords(radius * np.cos(a), radius * np.sin(a), t * h - h)
    stamp(p, q, 1.24, np.where(post, 104, np.where(t < 0.128, 105, 129 + np.floor(2.84 * t))))
    p.oval(tip - up(h), [0.33 * r, 0.33 * r, 0.27 * r], 105)
    pearl(p, tip - up(h + 4.9), 0.88)
    cap = petals(p, rng, tip[:2], r * 1.277, tip[2] - 0.57 * r, 6, "bell", rng.uniform(0.0, 1.0))
    # A curved corolla can part from a glazing held only at the rim.
    # Carry the suspension rod through the flower into the actual socket.
    p.oval(tip - up(0.123 * r), [r * 0.77, r * 0.77, 2.31], 104)
    p.line(tip - up(0.123 * r), cap.grip, r * 0.19, 104)
    return cap.grip


def tendril(p, base, direction, rng, width, rank):
    d = polar(direction)
    v = polar(direction + pi * 0.5)
    run = width * rng.uniform(0.868, 1.082)
    span = width * rng.uniform(0.291, 0.43)
    drop = run * rng.uniform(0.226, 0.378) if rank else -run * rng.uniform(0.028, 0.132)
    tip = base + vertical(d, run, -drop)
    grip = lantern(p, tip, rng, rng.uniform(12.0, 17.0))
    c = np.vstack(
        [
            base,
            base + vertical(d, 0.17 * run, span * 0.81),
            base + vertical(d, 0.51 * run, span + max(0.0, -drop)) + vertical(v, span * 0.33, 0.0),
            grip - vertical(d, run * 0.085, -span * 0.796),
            grip,
        ]
    )
    p.tube(c, [8.8, 7.18, 6.38, 4.77, 3.49], 164)
    p.tube(c + vertical(v, 2.3, 2.07), [3.17, 2.91, 2.22, 1.51, 1.26], 166)
    leaf(p, c[1], direction + 1.17, run * 0.582, run * 0.168, span * 0.49, -0.18, rng)
    leaf(p, c[2], direction - 0.86, run * 0.534, run * 0.114, span * 0.27, 0.24, rng)
    # Growth stretches the distance between scales. A few warm calyx
    # rings turn at right angles to the terminal part of the green stalk.
    stalk = spline(c, 1.22)
    for f in (0.023, 0.077, 0.091):
        loc = stalk[-1 - round(f * len(stalk))]
        p.oval(loc, [5.67, 5.67, 1.49], 105)
    return tip


def greenhouse(site, *, rise=0, sign=None):
    shape = str(np.random.default_rng([site.plan.seed, 8391]).choice(["lily", "bell", "cup", "flared"]))
    n = {"lily": 7, "cup": 10, "bell": 8, "flared": 9}[shape]
    body, rng = frame(site, n=n, limit=56.0)
    h = rng.uniform(87.0, 112.0) + rise
    body.tracery(-24.0, h, hue=154, rose=98, point=0.07, swell=0.024)
    z = h - 24
    p = body.pen
    upper = loft(body, z, 45.0, min(78.0, body.radius * 1.48), r0=0.91, ink=45)
    z += 45.0
    high = upper.radius * rng.uniform(0.942, 1.414)
    upper.tracery(z, high, hue=25, rose=130, point=0.192, swell=0.124)
    for phi in np.arange(n) * tau / n:
        a = phi - pi / n
        x = upper.local(a, 0.956, z + high * 0.08)
        q = np.linspace(0.0, 1.0, 119)
        y = body.local(a, 0.91, z - 65.0)
        axis = y + (x - y) * q[:, None] + vertical(polar(a + body.azimuth), 7.0 * np.sin(pi * q), 0.0)
        trace(p, axis, 3.77 - 1.23 * q, 164)
        if rng.random() < 0.86:
            base = axis[-13]
            leaf(
                p,
                base,
                a + body.azimuth + rng.uniform(-0.42, 0.46),
                rng.uniform(39.0, 66.0),
                16.0,
                rng.uniform(-12.0, 33.0),
                rng.uniform(-0.68, 0.46),
                rng,
            )
    z += high
    upper.plate(z, 0.941, 2.51)
    first = len(p.paths)
    bloom = petals(p, rng, np.zeros(2), upper.radius, z - 2.0, n, shape, body.azimuth)
    if sign is not None:
        sign.paths.extend(p.paths[first:])
    # Rib the junction up to the calyx. The curled petal is a separate
    # curve, so its lower surface can rise well above the glasswork.
    for angle in np.arange(n) * tau / n:
        d = polar(angle + body.azimuth)
        t = np.linspace(0.0, 1.0, 153)
        q = vertical(d, upper.radius * 0.872 * (1.0 - t**1.36), z + bloom.rise * t * 0.986)
        trace(p, q, 3.17 - 1.43 * t, 164)
    center = bloom.grip + up(3.1)
    count = int(rng.integers(2, 5))
    stems = []
    width = min(167.0, upper.radius * 2.02 + 23.0)
    start = rng.choice([0.0, pi]) + rng.uniform(-0.427, 0.48)
    for j in range(count):
        theta = start + j * tau / count + rng.uniform(-0.18, 0.18)
        stems.append(tendril(p, center, theta, rng, width, j))
    return p, dict(kind="Hothouse", radius=body.radius, roof=shape, sides=n, axis=center, buds=stems)
