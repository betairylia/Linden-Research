"""Compose a complete experiment or an ablation from the same seed."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd

from .design import design
from .buds import refine
from .shell import raise_shell
from .facade import dress
from .crest import embellish
from .land import landform
from .wood import make_tree
from .approach import route, stair
from .garden import ground, garlands
from .volume import Canvas


@dataclass
class Study:
    budding: bool = True
    finish: bool = True
    surroundings: bool = True
    leaves: bool = True
    straight: bool = False
    order: bool = False
    crops: bool = True
    frontage: bool = True


def generate(method, seed, site, options=None):
    o = options or Study()
    if method == "calyx":
        from .calyx import flowerbed

        if site != "pond":
            raise ValueError("calyx requires a pond")
        return flowerbed(seed, o)
    if method == "crag":
        from .citadel import settlement

        if site != "tide":
            raise ValueError("crag requires a tide site")
        return settlement(seed, options=o)
    p = design(method, seed, site)
    if o.budding and method != "perch":
        refine(p)
    tree = None
    wood = None
    exclusion = None
    if method == "perch" and o.surroundings and site == "elder":
        from .perch import dock

        b, entry, tree, wood = dock(p, foliage=o.leaves, order=o.order)
        p = b.plan
    else:
        if site == "elder" and o.surroundings:
            raw = raise_shell(p, plain=True)
            tree, root, targets = make_tree(
                p, raw.core[:, :, p.z + 8], raw.top, straight=o.straight, leaves=o.leaves
            )
            wood = (tree.a >= 160) & (tree.a < 170)
            exclusion = nd.maximum_filter(wood, size=3)
            p.traces["limbs"] = root.records()
            p.traces["contacts"] = targets
            p.traces["joint_volume"] = int(np.sum(raw.core & exclusion))
            del raw
        b = raise_shell(p, order=o.order, cut=exclusion)
        entry = None
        if o.finish:
            entry = dress(
                b, None if wood is None else wood[:, :, p.z : p.z + 31].any(axis=2), frontage=o.frontage
            )
            embellish(b)
    if o.finish and o.crops and o.surroundings:
        garlands(b)
    if not o.surroundings:
        return b
    w = Canvas()
    walk = route(b, entry, wood)
    land = landform(w, b, walk, wood)
    if o.crops:
        ground(w, b, land, walk)
    np.copyto(w.a, b.canvas.a, where=b.canvas.a != 0)
    b.canvas = w
    if tree is not None:
        # Root tips disappear into the bank. No clipped disk beneath it.
        visible = wood.copy()
        visible[:, :, :5] = False
        np.copyto(w.a, tree.a, where=visible)
        np.copyto(w.a, tree.a, where=(tree.a >= 170) & ~b.core & (w.a == 0))
    stair(w, p, walk)
    if walk:
        b.details["approach"] = walk.points.round(2).tolist()
        b.details["route_cost"] = round(walk.score, 3)
    return b
