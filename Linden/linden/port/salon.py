"""Compile the programme, the swept hall and the rigid fittings into a local volume."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ink import Patch, Pens
from ..interlace import pearl
from ..palette import palette
from .bays import awning
from .spine import Spine, platform, railing, saddles
from .stalls import fit
from .towers import towers


@dataclass
class Salon:
    tr: Spine
    patch: Patch
    bearings: np.ndarray
    kiosks: dict
    tower: dict
    theme: str

    def install(self, w, spindle, *, strict=True):
        b = w.add(palette(self.theme))
        w.stamp(self.patch.a, spindle + self.patch.low, b, mode="strict" if strict else "paint")
        return b

    @property
    def entry(self):
        return self.tr.lift + [0, 20, 0]

    @property
    def exit(self):
        return np.array([0, -114, 0])


def chandeliers(p, tr):
    # Emerge from hoops already inside the vault.
    for k in tr.spacing[1:-1:2]:
        h = tr.crown(k)
        g = tr.point(k, tr.middle(k), h)
        z = max(40.0 if tr.fit_height else 34.0, h * 0.56)
        a = g - [0.0, 0.0, h - z]
        p.line(g, a, 1.14, 44)
        pearl(p, a, 1.57)
        v = np.linspace(0.0, 2 * np.pi, 83)
        band = np.c_[np.cos(v), np.sin(v), v * 0.0]
        p.scatter(a + band * 9.4 + [0.0, 0.0, 1.1], 1.06, 105)
        for j in range(6):
            q = a + band[round(j * 82 / 6)] * 9.4
            p.tube([a + [0, 0, 2.0], a * 0.36 + q * 0.64 - [0, 0, 2.0], q], 1.03, 104)
            pearl(p, q + [0, 0, 3.6], 0.64)


def build(tr, theme="juniper", furnished=True):
    p = Pens()
    railing(p, tr)
    joints = saddles(p, tr)
    awning(p, tr)
    info = towers(p, tr)
    chandeliers(p, tr)
    deck = platform(tr)
    # The two docking planes are exact, so the flat passable surfaces meet
    # face to face even if the decorative rim projects past those planes.
    patch = p.finish()
    shell = Patch.blank(
        [min(patch.low[0], deck.low[0]), tr.low, patch.low[2]],
        [max(patch.stop[0], deck.stop[0]), -106, patch.stop[2]],
    )
    x, y, z = patch.low - shell.low
    shell.a[x : x + patch.a.shape[0], :, z:] = patch.a[:, -y : -y + tr.run + 1, :]
    x, y, z = deck.low - shell.low
    target = shell.a[x : x + deck.a.shape[0], :, z : z + deck.a.shape[2]]
    np.copyto(target, deck.a, where=deck.a != 0)
    kiosks = {}
    if furnished:
        for stop in tr.stops:
            kiosks[stop.role] = fit(shell, tr, stop)
    return Salon(tr, shell, joints, kiosks, info, theme)
