"""Condition a fixed tree and house without changing which branches exist."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import numpy as np

from linden.arbor import leaves
from linden.bend import fields, Reorient
from linden.brief import request
from linden.cambium import fibers
from linden.design import Plan
from linden.eaves import shape
from linden.perch import daylight, light_profiles
from linden.siting import Site, Siting
from linden.volume import ROOT, BUILD, Canvas, C
from linden.palette import palette
from linden.workshop import nursery, house

OUT = ROOT / "plates" / "canopy"
VIEWS = ((0, 27), (-33, 26), (37, 22), (82, 29), (-141, 26))
MODES = ("raw", "prune", "contact", "bend")


def setup(seed, level):
    tree, z = nursery(seed)
    z += level
    site = Site.sketch(tree, z)
    q = Siting(request(seed), site, seed).fit()
    p = shape(Plan("workshop", seed, "elder", datum=z), q, site.upper)
    b, _ = house(p, q, None)
    return tree, b


def responses(tree, b):
    yield "raw", tree, None
    pruned, _ = daylight(tree, light_profiles(b), (C, C, b.plan.z, 0))
    yield "prune", pruned, None
    barriers = fields(b)
    for key, weight in [("contact", 0.0), ("bend", 1.0)]:
        tr, stats = Reorient(tree, barriers, b.plan.z, light=weight).solve()
        yield key, tr, stats


def observe(w, b, size=444):
    # Only the first hit can be foliage or bark. All rays that would have
    # reached the house without the tree keep exactly the same second hit.
    a = b.canvas.a
    assert a.max() < 235
    mixed = Canvas(a.copy())
    visible = (w.a != 0) & (a == 0)
    mixed.a[visible] = 235 + (w.a[visible] >= 170).astype(np.uint8)
    cameras = [(*angle, C, C, 184, 506) for angle in VIEWS]
    path = BUILD / f"light-{os.getpid()}.rgb"
    # Fixed unit steps share the same arithmetic at exact brick corners.
    mixed.track(
        path,
        palette(b.plan.theme),
        cameras,
        size,
        1,
        mode="materials",
        env={**os.environ, "LINDEN_REFERENCE": "1"},
    )
    image = np.fromfile(path, dtype=np.uint8).reshape(len(VIEWS), size, size, 3)
    samples = []
    for (yaw, pitch), pixels in zip(VIEWS, image):
        near = pixels[:, :, 0]
        far = pixels[:, :, 1]
        lit = (far >= 128) & (far <= 132)
        roof = ((far > 0) & (far < 21)) | ((far > 70) & (far < 91))

        def count(i):
            return int(np.count_nonzero(i))

        samples.append(
            dict(
                yaw=yaw,
                pitch=pitch,
                lights=count(lit),
                roof=count(roof),
                leaves=count(near == 236),
                eclipse=count((near >= 235) & lit),
                hidden=count((near >= 235) & roof),
            )
        )
    return samples


def measure(b, tr):
    w = fibers(tr, root_scale=0.81)
    z = b.plan.z
    above = np.s_[:, :, z + 32 :]

    def intrusions(part, zone):
        return int(np.count_nonzero(part & zone))

    wood = w.a != 0
    growth = dict(
        tips=len(tr.tips),
        nodes=len(tr.xyz),
        interior=intrusions(wood, b.core),
        upper=intrusions(wood[above], b.core[above]),
        wall=intrusions(wood, b.canvas.a != 0),
    )
    leaves(w, tr, scale=0.93)
    green = w.a >= 170
    growth.update(foliage=intrusions(green, b.core), volume=int(green.sum()), light=observe(w, b))
    return growth, w


def run(task):
    seed, level, shots = task
    tree, b = setup(seed, level)
    result = dict(seed=seed, z=b.plan.z, level=level)
    for key, tr, changes in responses(tree, b):
        data, w = measure(b, tr)
        if changes:
            data["changes"] = changes
        result[key] = data
        if key != "raw":
            for before, view in zip(result["raw"]["light"], data["light"]):
                assert before["lights"] == view["lights"] and before["roof"] == view["roof"], (
                    seed,
                    key,
                    before,
                    view,
                )
        if seed <= shots:
            # Show the tree on top of the intact house where it would intrude.
            host = b.canvas.a != 0
            np.copyto(w.a, b.canvas.a, where=host & (w.a == 0))
            w.a[:, :, :5] = 0
            w.image(palette(b.plan.theme), 630, 25, 22, 9, frame=(192, 192, 178, 450), mode="portrait").save(
                OUT / f"{level}-{seed}-{key}.webp", quality=94
            )
        del w
    (BUILD / f"bending-{level}-{seed}.json").write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=56)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--level", nargs="+", type=int, default=[0, 72])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for h in args.level:
            results = []
            for row in pool.map(run, [(k, h, args.views) for k in range(1, args.count + 1)]):
                results.append(row)
                if len(results) % 5 == 0:
                    print(h, len(results), flush=True)
            (OUT / f"checks-{h}.json").write_text(json.dumps(results, separators=(",", ":")), encoding="utf8")
