"""The boarding ramp folds up into the end gate of a quay.

Local origin is the spindle at deck level. The craft is to the north (+Y).
Only the board and its integral rails rotate. Two cable lengths vary.
"""

from __future__ import annotations

from functools import cached_property
from math import pi

import numpy as np

from .aerostat import stack
from .ink import Patch, Pens
from .turning import sparsify


def leaf_panel(run):
    """Plank top, inlay and a pair of raised handrails."""
    w = Patch.blank([-14, 0, -6], [15, run, 18])
    i, j, k = np.ogrid[-14:15, 0:run, -6:18]
    half = 10.88 - 1.5 * (j > (run - 6))
    area = abs(i) < half
    beam = np.where(k == 0, 53 + (j // 4 * 71) % 5, 44)
    beam = np.where((abs(i) >= 8) & (k == 0), 105, beam)
    beam = np.where(abs(i) >= 9, 45, beam)
    seam = (abs(i) >= 7) & (k == -4)
    bottom = np.where(seam, -4, -3)
    w.a[:] = np.where(area & (k >= bottom) & (k <= 0), beam, 0)
    X, Y = i, j - 0.5 * run
    r = np.hypot(X, Y)
    phi = np.arctan2(Y, X)
    rose = (abs(X) + abs(Y) * 0.53 < 6.1) | (r < 4.6 + 2.91 * np.cos(phi * 4))
    disk = np.where(rose, 106, 0)
    disk = np.where(r < 3.4, 44, disk)
    disk = np.where(r < 1.84, 105, disk)
    disk = np.where(abs(r - 8.15) < 0.61, 104, disk)
    for y in [14.0, run - 15.0]:
        disk = np.where(abs(abs(X) * 0.66 - np.sign(y - run * 0.5) * (j - y)) < 1.1, 48, disk)
    mark = (disk != 0) & (k == 0) & area
    np.copyto(w.a, disk.astype("u1"), where=mark)
    pen = Pens()
    for sign in [-1.0, 1.0]:
        x = sign * 9.0
        for h, rad, ink in [(11.0, 1.31, 44), (12.0, 1.08, 105), (4.5, 1.04, 47)]:
            pen.line([x, 6, h], [x, run - 8, h], rad, ink)
        for z in np.linspace(6, run - 8, 1 + round((run - 14) / 9)):
            pen.line([x, z, -1], [x, z, 11], 1.33, 44)
            pen.oval([x, z, 11], 1.81, 105)
        pen.oval([x, run - 8, 10], 2.58, 104)
        pen.line([x, run - 8, 10], [sign * 11.28, run - 8, 10], 1.51, 105)
    pen.add_to(w)
    return w


class Plank:
    def __init__(self, run=66):
        if not 44 <= run <= 154:
            raise ValueError("Out of range for this drawbridge")
        self.run = int(run)
        self.panel = leaf_panel(self.run)

    @property
    def mouth(self):
        """Center at the leading edge of the porch, one after the last plank."""
        return np.array([0, self.run, 0])

    def top(self, side):
        return np.array([side * 21.0, -22.0, self.run + 9.0])

    def lift(self, side, opening):
        angle = (1.0 - opening) * pi * 0.5
        co, si = np.cos(angle), np.sin(angle)
        t = self.run - 8.0
        return np.array([side * 11.0, co * t - si * 10.0, si * t + co * 10.0])

    def rotate(self, opening):
        if not 0.0 <= opening <= 1.0:
            raise ValueError("Expected progress from zero to one")
        if opening == 1:
            return self.panel
        angle = (1.0 - opening) * pi * 0.5
        co, si = np.cos(angle), np.sin(angle)
        low = np.array([-14, -19, -7])
        stop = np.array([15, self.run + 9, self.run + 11])
        w = Patch.blank(low, stop)
        j, k = np.ogrid[low[1] : stop[1], low[2] : stop[2]]
        t = np.rint(j * co + k * si).astype(int)
        h = np.rint(-j * si + k * co).astype(int) + 6
        ok = (t >= 0) & (t < self.run) & (h >= 0) & (h < self.panel.a.shape[2])
        w.a[:, ok] = self.panel.a[:, t[ok], h[ok]]
        return w

    def cables(self, opening):
        pen = Pens()
        for side in [-1.0, 1.0]:
            p = self.top(side)
            q = self.lift(side, opening)
            pen.line(p, q, 1.11, 42)
            pen.oval(q, 1.77, 105)
            pen.oval(0.88 * q + 0.12 * p, 1.41, 105)
        return pen.finish()

    def frame(self, opening):
        return stack([self.rotate(opening), self.cables(opening)])

    def grille(self, up):
        """Two short cables raise the barrier after the bridge seats."""
        if not 0 <= up <= 1:
            raise ValueError("Expected gate lift from zero to one")
        pen = Pens()
        bottom = round(up * 24.0)
        for h, r, ink in [(2.0, 1.25, 44), (10.0, 1.5, 45), (11.6, 1.06, 105)]:
            pen.line([-14.0, -38.0, bottom + h], [14.0, -38.0, bottom + h], r, ink)
        for x in np.linspace(-12.0, 12.0, 5):
            pen.line([x, -38.0, bottom + 2.0], [x, -38.0, bottom + 11.0], 1.1, 44)
        for x in (-11.0, 11.0):
            pen.line([x, -38.0, bottom + 11.0], [x, -38.0, 43.0], 1.09, 42)
            pen.oval([x, -38.0, bottom + 11.0], 1.9, 106)
        pen.oval([0.0, -38.0, bottom + 8.0], (4.5, 2.4, 4.5), 105)
        pen.oval([0.0, -40.0, bottom + 8.0], (3.0, 1.34, 3.0), 132 if up >= 1 else 113)
        return pen.finish()

    def phase(self, t):
        """A single interlocked sequence, reversible for departure."""
        return min(1.0, max(0.0, t / 0.77)), min(1.0, max(0.0, t * 5.0 - 4.0))

    def mechanism(self, t):
        open_, up = self.phase(t)
        return stack([self.frame(open_), self.grille(up)])

    @cached_property
    def poses(self):
        """Closed and latched poses used for the traversal checks."""
        return self.frame(0.0), self.frame(1.0)

    def motion(self, opening, offset, bank):
        p, v = sparsify(self.mechanism(opening))
        return p + offset, v.astype("u2") + 256 * bank
