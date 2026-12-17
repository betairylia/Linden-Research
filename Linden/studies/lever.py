"""A rigid-body transfer experiment.

Translate one weighed house by an integer number of voxels. Do not reorient,
resample or redraw it. Use the full, unpruned stand for all load evaluations.
The display leaves the tree bare to show the force path into the branches.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree

from linden.balance import weigh
from linden.cambium import fibers
from linden.design import design
from linden.perch import Seat, host, placed, saddle
from linden.shell import raise_shell
from linden.terrace import veranda
from linden.facade import dress
from linden.crest import embellish
from linden.volume import ROOT, Canvas, N
from linden.palette import palette


@dataclass(frozen=True)
class LoadCase:
    dx: int
    factor: float
    response: str


CASES = {
    "close": LoadCase(0, 1.0, "hold"),
    "away": LoadCase(46, 1.0, "hold"),
    "heavy": LoadCase(0, 4.0, "hold"),
    "rings": LoadCase(0, 4.0, "rings"),
    "built": LoadCase(0, 4.0, "full"),
    "braced": LoadCase(46, 1.0, "full"),
}


def material():
    """Blue means lightly loaded. The hot end starts at the stated threshold."""
    p = palette("oxblood")
    colors = [
        "c7d6d1",
        "8fc4c8",
        "46b2c4",
        "2787ad",
        "3767a8",
        "6558a0",
        "c19b40",
        "eca334",
        "fa7526",
        "ee4732",
        "cf3044",
        "a11437",
        "760d2b",
    ]
    for i, color in enumerate(colors):
        p[221 + i] = [*bytes.fromhex(color), 255]
    for i in range(1, 133):
        a = np.mean(p[i, :3])
        p[i, :3] = np.array([211, 197, 172]) * (0.69 + 0.34 * a / 234)
    p[45] = [79, 59, 62, 255]
    p[44] = [102, 73, 68, 255]
    return p


def stress_wood(tree, w, e):
    """Use nearest nodes for coloring only. Positions, growth and loads use the tree."""
    ids = np.column_stack(np.nonzero(w.a))
    nearest = cKDTree(tree.xyz).query(ids)[1]
    value = np.zeros(len(tree.xyz))
    value[e.anchors] = e.demand
    ramp = np.interp(value[nearest], [0, 0.25, 0.7, 0.95, 1.0, 1.8, 3.2], [0, 3, 6, 8, 9, 11, 12])
    w.a[tuple(ids.T)] = 221 + np.floor(ramp).astype(int)


class Rig:
    def __init__(self, seed=88):
        p = design("perch", seed, "elder")
        self.tree = host(p)
        self.seat = Seat(p, self.tree)
        self.pose, _ = self.seat.search(seed)
        p = placed(p, self.pose)
        b = raise_shell(p)
        doorway = dress(b)
        embellish(b)
        veranda(b, doorway)
        self.b = b
        # Selected for a clear lateral test corridor. Move the raster, the
        # floor mask, and the support samples by exactly the same translation.
        delta = np.array([30, -17, 15])
        original = weigh(b)
        self.pose[:3] += delta
        self.mass = original.pose(np.eye(2), delta[:2])
        self.mass.height += delta[2]
        b.plan.datum += int(delta[2])
        for a in [b.canvas.a, b.core]:
            for axis, k in enumerate(delta):
                occupied = np.flatnonzero(a.any(axis=tuple(i for i in range(3) if i != axis)))
                assert occupied.min() + k > 0 and occupied.max() + k < N - 1
            a[:] = np.roll(a, delta, axis=(0, 1, 2))

        self.tree_wood = fibers(self.tree, root_scale=0.87)
        self.model = self.seat.model

    def draw(self, name, heat=True):
        case = CASES[name]
        b = copy.copy(self.b)
        b.details = {}
        b.core = np.roll(self.b.core, case.dx, axis=0)
        x = np.flatnonzero(self.b.canvas.a.any(axis=(1, 2))) + case.dx
        assert x.min() > 0 and x.max() < N - 1
        body = np.roll(self.b.canvas.a, case.dx, axis=0)
        b.canvas = Canvas()
        load = self.mass.pose(np.eye(2), np.array([case.dx, 0])).scale(case.factor)
        raw, adapt, r, piers = self.model.react(load, b.plan.z, case.response == "full")
        if case.response == "hold":
            r = self.tree.radius
            adapt = raw
        saddle(b, self.tree, adapt, load, r, piers)
        if case.response == "hold":
            w = Canvas(self.tree_wood.a.copy())
        else:
            w = fibers(self.tree, r, root_scale=0.87)
        if heat:
            stress_wood(self.tree, w, adapt)
        wood = w.a > 0
        intrusion = int(np.sum(wood & (body > 0)))
        area = int(np.sum(body > 0))
        np.copyto(b.canvas.a, body, where=body > 0)
        np.copyto(b.canvas.a, w.a, where=wood)
        note = dict(
            dx=case.dx,
            factor=case.factor,
            response=case.response,
            weight=round(load.weight, 5),
            body_count=area,
            wood_overlap=intrusion,
            position=(self.pose + [case.dx, 0, 0, 0]).round(3).tolist(),
            seed=self.tree.seed,
            neutral_hash=hashlib.sha256(np.roll(body, -case.dx, axis=0)).hexdigest(),
            center=load.center.round(2).tolist(),
            pier_share=round(float(load.loads[piers].sum() / load.weight), 4),
            max_growth=round(float((r / self.tree.radius).max()), 4),
            poles=piers,
            raw=raw.summary(),
            final=adapt.summary(),
        )
        return b.canvas, note


def run():
    rig = Rig()
    out = ROOT / "plates" / "support"
    out.mkdir(exist_ok=True, parents=True)
    notes = {}
    for name in CASES:
        w, note = rig.draw(name)
        notes[name] = note
        print(
            name,
            note["wood_overlap"],
            note["final"]["peak"],
            note["final"]["root_bend"],
            note["poles"],
            note["max_growth"],
            flush=True,
        )
        w.image(material(), 850, -30, 8, 30, frame=(209, 188, 175, 411)).save(
            out / (name + ".webp"), quality=96
        )
    assert len({n["neutral_hash"] for n in notes.values()}) == 1
    assert not any(n["wood_overlap"] for n in notes.values())
    (out / "lever.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")


if __name__ == "__main__":
    run()
