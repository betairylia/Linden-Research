"""A mill for the foundry bellows. Keep the whole rotor sweep clear."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau

import numpy as np

from ..ink import Pens
from ..interlace import pearl
from ..port.spine import stamp
from ..port.towers import Spire
from ..volume import polar
from .lantern import frame, loft, trace, up, vertical


@dataclass
class Wind:
    hub: np.ndarray
    axis: np.ndarray
    radius: float
    blades: int
    phase: float

    @property
    def right(self):
        return np.cross(up(1.0), self.axis)

    def point(self, x, y, z):
        return self.hub + (
            np.asarray(x)[..., None] * self.right
            + np.asarray(y)[..., None] * up(1.0)
            + np.asarray(z)[..., None] * self.axis
        )

    def reserve(self, pitch=6.0):
        """Cover the full revolution with the same point spacing as a wall."""
        r = self.radius + 6
        s = np.arange(-r, r + pitch, pitch)
        x, y = np.meshgrid(s, s)
        mask = x * x + y * y < r * r
        z = np.arange(-13.0, 13.0 + pitch, pitch)
        return self.point(x[mask, None], y[mask, None], z).reshape(-1, 3)

    def wheel(self, angle=0.0):
        p = Pens()
        r = self.radius
        for j in range(self.blades):
            phi = self.phase + j * tau / self.blades + angle

            def blade(s, t):
                a = phi + 0.245 * s**1.35
                y = r * (0.021 + 0.151 * np.sin(pi * s**1.234) ** 0.57) * t
                x = s * r
                z = 6.12 * t * (1.0 - 0.41 * s) + 1.35 * np.sin(pi * t) * np.sin(pi * s)
                return self.point(x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z)

            s = np.linspace(0.185, 1.0, round(1.84 * r))[:, None]
            t = np.linspace(-1.0, 1.0, 74)[None, :]
            # Narrow sails with stitched bands and a comb of timber slats.
            slat = np.abs(((s + 0.12) * 14) % 1.0 - 0.5) < 0.086
            fabric = np.where(slat, 23, np.where(t < -0.08, 25, 27))
            ink = np.where((s > 0.779) & (s < 0.928), np.where(slat, 82, 85), fabric)
            ink = np.where((np.abs(t) > 0.859), 45, ink)
            stamp(p, blade(s, t), 1.18, ink)
            for x, rad, shade in [(-1.0, 1.83, 44), (1.0, 1.44, 105), (0.0, 1.68, 46)]:
                trace(p, blade(s[:, 0], x), rad, shade)
            for f in (0.237, 0.743, 0.958):
                trace(p, blade(f, t[0]), 1.15, 103)
            arm = blade(np.linspace(0.0, 0.424, 110), -0.73)
            trace(p, arm, np.linspace(4.41, 1.81, len(arm)), 44)
            p.line(self.hub, blade(0.29, 0.693), 2.12, 105)
        for d, r, c in [
            (-4.0, 13.6, 43),
            (1.0, 12.9, 104),
            (4.0, 10.7, 105),
            (9.0, 8.1, 74),
            (14.0, 6.1, 106),
        ]:
            p.oval(self.hub + d * self.axis, (r, r, r), c)
        return p


def smoke_stack(p, origin, r, height, n, rng):
    """The flue remains open through the brick courses and copper hoops."""
    spire = Spire(p, origin, r, n, rng.uniform(-0.19, 0.19))
    t = np.linspace(0.0, 1.0, round(height * 1.6))[None, :]
    a = spire.a[:, None]
    radius = 1.0 - 0.32 * t
    h = t * height
    row = np.floor(h / 3.8)
    column = np.floor(a * n / pi + row * 0.5)
    brick = 64 + np.rint(np.sin(column * 5.2 + row * 1.71) + 0.41 * np.sin(column * 31.21))
    stamp(p, spire.point(a, h, radius), 1.38, brick)
    for z in [0.0, 0.15, 0.36, 0.71, 0.806, 0.93, 1.0]:
        s = 1.0 - 0.32 * z
        spire.ring(z * height - 2.33, s + 0.08, 2.31, 43)
        spire.ring(z * height, s + 0.14, 1.61, 104)
    spire.ring(height + 1.13, 0.83, 1.79, 106)


def mint(site, *, spinning=False, rise=0):
    plan = site.plan
    rng = np.random.default_rng([plan.seed, 8331])
    azimuth = -pi * 0.5 + rng.uniform(-0.92, 0.81)
    foot, rng = frame(site, n=8, theta=azimuth, limit=51.0)
    p = foot.pen
    d = polar(azimuth)
    # The upper radius and swept width adapt to the same square of shops.
    wheel = min(144.0, foot.radius * 2.78)
    height = float(rng.uniform(161.0, 191.0) + wheel + rise)
    lower = height - 156.0
    foot.tracery(-23.0, lower + 20.0, point=0.138, hue=65, rose=130, division=2)
    cornice = loft(foot, lower - 3.0, 22.0, foot.radius * 1.11, r0=0.931)
    z = lower + 19.0
    r = foot.radius
    loft(cornice, z, height - z - 23.0, r * 0.726, ink=24)
    tower = Spire(p, up(height - 25.0), r * 0.743, 8, azimuth - pi / 8)
    tower.drum(47.0)
    tower.hood(47.0, r * 1.23, "lantern")
    # Steel collars around the tapering mill. The platform behind the
    # axle collects the flue loads on either side of the drive shaft.
    for j in range(8):
        angle = j * pi / 4.0 - pi / 8
        a = cornice.local(angle, 1.0, z)
        t = np.linspace(0.0, 1.0, 150)
        q = cornice.local(angle, 1.026 - 0.334 * t**2, z + t * (height - z - 23.0))
        trace(p, q, 2.43, 43)
        p.tube([q[4], q[28] + up(5.0), q[59]], 2.02, 105)
        pearl(p, a + up(9.0), 1.396)
        # Inlaid diamond stays tie the tapering panels together.
        for direction in [-1.0, 1.0]:
            s = np.linspace(0.0, 1.0, 103)
            f = 0.291 + 0.434 * s
            turn = angle + pi / 4.0 * (0.5 + 0.5 * direction * (2 * s - 1.0))
            line = cornice.local(turn, (1.018 - 0.333 * f**2), z + f * (height - z - 23.0))
            trace(p, line, 1.44, 44)
        post = cornice.local(angle + pi / 8, 1.014 - 0.334 * 0.51**2, z + 0.51 * (height - z - 23.0))
        p.oval(post, 3.94, 104)
    # Two or three chimneys sit on a cantilever behind the vanes.
    count = int(rng.choice([2, 2, 3]))
    for i in range(count):
        phi = azimuth + pi + (i - (count - 1) * 0.5) * 0.737
        rr = r * rng.uniform(0.223, 0.316)
        center = vertical(polar(phi), r * 1.205, z + 4.0)
        base = cornice.local(phi - azimuth, 0.56, z - 13.0)
        p.tube([base, center - up(12.0), center + up(2.0)], [7.81, rr * 0.76, rr * 1.13], 45)
        p.oval(center, (rr * 1.17, rr * 1.17, 3.44), 104)
        smoke_stack(p, center, rr, rng.uniform(81.0, 167.0), int(rng.integers(8, 13)), rng)
    axis = np.r_[d, 0.0]
    center = vertical(d, r * 1.76 + 19.0, height)
    p.line(up(height), center, 6.6, 43)
    p.line(up(height - 10.0), center - 9.0 * axis, 2.24, 104)
    for u in (r * 0.79, r * 1.03, r * 1.29):
        p.oval(up(height) + u * axis, 8.66, 104)
    rotor = Wind(center, axis, wheel, int(rng.choice([4, 4, 5, 6])), rng.uniform(-0.075, 0.44))
    if not spinning:
        p.paths.extend(rotor.wheel().paths)
    return p, dict(kind="Mint", roof="mill", sides=8, radius=r, axis=center, stacks=count, motion=vars(rotor))
