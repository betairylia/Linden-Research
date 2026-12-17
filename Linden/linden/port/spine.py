"""Swept concourse. The passenger lane widens wherever an activity needs space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from ..ink import Patch
from ..interlace import pearl


def ease(t):
    q = np.clip(t, 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def coords(*xyz):
    return np.stack(np.broadcast_arrays(*xyz), axis=-1)


def stamp(w, q, r, ink):
    shape = q.shape[:-1]
    c = np.broadcast_to(ink, shape).ravel()
    size = np.broadcast_to(r, shape).ravel()
    w.scatter(q.reshape(-1, 3), size, c)


@dataclass
class Stop:
    role: str
    s: float
    side: int
    depth: float
    span: float

    def open_at(self, s):
        x = (np.asarray(s) - self.s) / self.span
        return self.depth * np.exp(-x * x * 0.71)


class Spine:
    def __init__(self, seed, run=273, lateral=41.0, *, queue=1, market=True, fit_height=True):
        """The spindle of the boarding bridge is the origin. +Y leads to the ship."""
        self.seed = seed
        self.run = int(run)
        self.low = -107 - self.run
        self.dx = float(lateral)
        if self.run < 200 or self.run > 435 or abs(self.dx) > 0.55 * self.run:
            raise ValueError("Insufficient length for the programmed stops")
        rng = np.random.default_rng([seed, 3161])
        self.start = round(self.run * rng.uniform(0.104, 0.171))
        self.end = round(self.run * (1.0 - rng.uniform(0.127, 0.19)))
        self.lift = np.array([round(lateral), self.low - 13, 0])
        self.bow = rng.uniform(-33.0, 33.0)
        self.wave = rng.uniform(-9.1, 9.1)
        self.tilt = rng.uniform(-3.6, 3.6)
        self.gable = rng.uniform(23.0, 38.0)
        self.cornice = rng.uniform(30.0, 40.0)
        if queue not in (-1, 1):
            raise ValueError("Choose a left or right ticket window")
        self.queue = queue
        self.stops = []

        def add(name, t, side, depth, length):
            self.stops.append(Stop(name, self.start + t * (self.end - self.start), side, depth, length))

        add("tickets", rng.uniform(0.14, 0.235), queue, rng.uniform(22.0, 29.0), 33.0)
        add("seats", rng.uniform(0.25, 0.42), -queue, rng.uniform(13.0, 19.0), 42.0)
        add("luggage", rng.uniform(0.72, 0.83), -queue, rng.uniform(18.0, 24.0), 28.0)
        if market:
            add("tea", rng.uniform(0.57, 0.71), queue, rng.uniform(32.0, 41.0), 34.0)
        self.market = market
        self.style = rng.choice(["sail", "round", "batten"])
        self.fit_height = fit_height
        self.build_profile()
        self.spacing = np.linspace(self.start, self.end, round((self.end - self.start) / 25.0) + 1)

    def build_profile(self):
        s = np.linspace(0, self.run, 81)
        q = ease((s - 19) / (self.run - 38))
        x = self.dx * (1.0 - q) + np.sin(np.pi * q) * (self.bow + self.wave * np.sin(2 * np.pi * q))
        self.center = CubicSpline(s, x, bc_type="clamped")
        from .stalls import display

        headroom = np.zeros_like(s)
        if self.fit_height:
            for stop in self.stops:
                height = display(stop.role).shape[2]
                extension = height + 11.0
                # The cupola's lower cap and trim extend below the cornice.
                base = (
                    self.cornice
                    + 5.1 * np.cos(((s - self.start) / (self.end - self.start) - 0.37) * 4.5)
                    + stop.side * self.tilt
                )
                dx = np.maximum(0.0, abs(s - stop.s) - 22.0)
                delta = np.maximum(extension - base, 0.0) * np.exp(-((dx / 26.0) ** 2))
                headroom = np.maximum(delta, headroom)
        self.rise = CubicSpline(s, headroom, bc_type="clamped")
        a = ease((s - 8) / (self.start + 7)) * ease((self.run - s - 6) / (self.run - self.end + 5))
        keep = 13 + 3.4 * ease(s / self.run)
        self.sizes = {}
        for side in (-1, 1):
            pads = [z.open_at(s) for z in self.stops if z.side == side]
            # A fourth-order soft maximum of the activity margins.
            envelope = np.sum(np.vstack(pads) ** 4, axis=0) ** 0.25
            radius = keep + a * (16.8 + envelope) + 0.6 * a * np.sin(0.14 * s + side)
            self.sizes[side] = CubicSpline(s, radius, bc_type="clamped")

    def stop(self, name):
        return next(z for z in self.stops if z.role == name)

    def point(self, s, u=0.0, h=0.0):
        return coords(self.center(s) + u, self.low + np.asarray(s), h)

    def edge(self, s, side, h=0.0, inset=0.0):
        return self.point(s, side * (self.sizes[side](s) - inset), h)

    def eave(self, s, side):
        pos = (s - self.start) / (self.end - self.start)
        return self.cornice + 5.1 * np.cos((pos - 0.37) * 4.5) + side * self.tilt + self.rise(s)

    def middle(self, s):
        return 0.46 * (self.sizes[1](s) - self.sizes[-1](s))

    def crown(self, s):
        q = np.clip((s - self.start) / (self.end - self.start), 0.0, 1.0)
        return (
            self.cornice + self.gable + 10.0 * np.sin(np.pi * q) ** 2 + 4.2 * np.cos(q * 4.3) + self.rise(s)
        )


def platform(tr):
    """Direct inverse sampling of the deck for an exact walkable top."""
    s = np.arange(tr.run + 1)
    l = tr.center(s) - tr.sizes[-1](s)
    r = tr.center(s) + tr.sizes[1](s)
    lo = int(np.floor(l.min() - 3.0))
    hi = int(np.ceil(r.max() + 4.0))
    p = Patch.blank([lo, tr.low, -18], [hi, -106, 1])
    x = np.arange(lo, hi)[:, None]
    u = x - tr.center(s)
    wall = np.minimum(x - l, r - x)
    plank = (np.floor_divide(s, 4) + np.floor_divide(x + 3 * (s % 2), 42) + tr.seed) % 5
    top = 53 + plank
    top = np.where((s % 4 == 0) & (wall > 5), 52, top)
    top = np.where(wall < 5, 45, top)
    top = np.where((wall >= 2.0) & (wall < 3.2), 105, top)
    stripe = np.abs(u)
    top = np.where(stripe < 9.2, 46, top)
    top = np.where(abs(stripe - 7.1) < 0.91, 105, top)
    top = np.where(stripe < 5.9, 201 + ((s // 5 + tr.seed) % 3), top)
    # Small diamond center markings pick up the two bends of the route.
    pattern = np.abs((s + 9) % 18 - 9) + stripe * 0.94
    top = np.where((pattern < 4.4) & (stripe < 5.9), 104, top)
    top = np.where(pattern < 2.3, 206, top)
    depth = 6 + np.floor(np.clip(wall / 2.4, 0.0, 8.0))
    z = np.arange(-18, 1)
    border = np.where(z == -3, 104, np.where(z < -8, 43, 44))
    body = np.where(wall[:, :, None] < 5.0, border, 43)
    ink = np.where(z == 0, top[:, :, None], body)
    p.a[:] = np.where((wall[:, :, None] >= 0.0) & (z >= -depth[:, :, None]), ink, 0)
    return p


def railing(w, tr):
    for sign in (-1, 1):
        for a, b in [(3, tr.start + 2), (tr.end - 2, tr.run - 3)]:
            s = np.linspace(a, b, int((b - a) * 2.1))
            for h, r, ink in ((4.0, 1.31, 45), (10.0, 1.53, 43), (11.43, 1.09, 105)):
                w.scatter(tr.edge(s, sign, h, 1.8), r, ink)
            posts = np.linspace(a, b, 2 + round((b - a) / 9.0))
            for i, k in enumerate(posts):
                p = tr.edge(k, sign, 0.0, 1.8)
                w.line(p - [0, 0, 2.0], p + [0, 0, 12.0], 1.64, 45)
                w.oval(p + [0, 0, 12.0], 2.09, 105)
                if i == 1 or i == len(posts) - 2:
                    pearl(w, p + [0, 0, 16.0], 0.86)
        s = np.linspace(4, tr.run - 3, 600)
        for z, r, c in [(-5.0, 1.86, 44), (-4.0, 0.92, 105), (-8.0, 1.67, 73)]:
            w.scatter(tr.edge(s, sign, z, 1.68), r, c)


def saddles(w, tr):
    """An arched girder spreads the floor to three bearing points on the tree."""
    count = 3 if tr.run < 305 else 4
    t = np.linspace(0, tr.run, 530)
    for side in (-1, 1):
        p = tr.point(t, side * 8.0, -10.0)
        for i in range(2):
            w.scatter(p - [0, 0, 5.0 * i], 3.54, 44 + i)
        w.scatter(p - [0, 0, 7.5], 1.84, 103)
    for s in tr.spacing:
        for side in (-1, 1):
            a = tr.point(s, side * 7.0, -15.0)
            b = tr.edge(s, side, -5.0, 2.4)
            w.tube(
                [a, a * 0.72 + b * 0.28 - [0.0, 0.0, 4.0], a * 0.26 + b * 0.74, b], [3.8, 3.1, 2.55, 2.7], 44
            )
            w.line(a + [0, 0, 4.0], b, 1.75, 104)
    joints = []
    for s in np.linspace(tr.start + 0.043 * tr.run, tr.end - 0.038 * tr.run, count):
        p = np.rint(tr.point(s, tr.middle(s) * 0.56, -34.0)).astype(int)
        joints.append(p)
        for h, r, c in [
            (0.0, 14.0, 43),
            (4.0, 16.0, 105),
            (9.0, 17.5, 44),
            (14.0, 20.5, 45),
            (19.0, 21.0, 43),
        ]:
            w.oval(p + [0, 0, h], (r, r * 0.91, 4.35), c)
        for v in (-1, 1):
            for sign in (-1, 1):
                u = s + sign * 24
                b = tr.edge(u, v, -7.0, 6.0)
                a = p + np.array([v * 8.0, sign * 6.0, 3.0])
                w.tube([a, a * 0.59 + b * 0.41 + [0, 0, 5.0], b], [4.1, 3.72, 2.8], 45)
                w.line(a - [0, 0, 1.0], b, 1.7, 103)
    return np.array(joints)
