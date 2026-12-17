"""Build the full archipelago, its physical checks and a lens set.

All poses, windows and root contacts are measured in the final voxel field.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import replace

import numpy as np

from linden.city.canopy import MAY, cultivate
from linden.city.outcrop import Coast
from linden.port.grove import overlap
from linden.volume import BUILD
from linden.world import World

from .festival import at_height
from .ports import serialize
from .vespers import OUT


def checks(town):
    counts = town.audit()
    field = town.stage
    p = field.pieces()
    counts.update(parts=len(p), outside=int(p[1:, 0].sum()), mass=int(p[:, 0].sum()))
    if len(p) > 1:
        codes = field.sample(p[1:, 1:4]) % 256
        counts["loose"] = [[*row, ink] for row, ink in zip(p[1:21], codes[:20])]
        counts["types"] = {int(i): int(p[1:, 0][codes == i].sum()) for i in np.unique(codes)}
    return counts


def village(town, style, *, mode="arcade", reserve=0.36, log=lambda *a: None):
    e = cultivate(town, style, mode=mode, reserve=reserve, log=log)
    r = e.record()
    log("canopy", r["canopy"])
    coast = Coast(e)
    log("reefs", len(coast.heads))
    w, info = e.draw(bed=coast)
    log("joints", info)
    r["contacts"] = info
    r["water"] = coast.place(w.stage)
    r["terrain"] = coast.record()
    r["collision"] = int(overlap(town.stage, coast.rocks))
    r["moves"] = town.moves
    log("landed", [(i["height"], i["roots"]["tips"], i["roots"]["anchored"]) for i in r["terrain"]])
    del coast, e
    r["audit"] = checks(w)
    log("audit", r["audit"])
    return w, r


def design(seed, log):
    style = replace(MAY, ground=139, relief=210, years=10, scale=1.47, budget=5490, flower=0.21)
    town = at_height(seed, rise=514)
    log("raised", len(town.streets), town.origin)
    return village(town, style, log=log)


def images(cache, album, log, *, size=(2048, 1380), spp=5, views=None):
    if views is None:
        views = [(1, 16), (-22, 25), (41, 27), (177, 23)]
    for j, (a, b) in enumerate(views):
        picture = World(4096).image(a, b, size=size, spp=spp, mode="sun", cache=cache)
        picture.save(album / f"{j}.jpg", quality=96, subsampling=0)
        log("view", a, b)


def create(seed, *, home=OUT / "lagoon", run=design, render=True):
    start = time.time()

    def log(*a):
        print(seed, round(time.time() - start, 1), *a, flush=True)

    place = home / f"{seed:03}"
    place.mkdir(exist_ok=True, parents=True)
    cache = BUILD / f"{home.name}-{seed}.lnd"
    town, r = run(seed, log)
    (place / "record.json").write_text(json.dumps(r, default=serialize, indent=2), encoding="utf8")
    log("freeze", len(town.stage.tiles))
    town.stage.native_file(cache)
    del town
    gc.collect()
    log("volume", cache.stat().st_size)
    if render:
        images(cache, place, log)
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("ids", type=int, nargs="+")
    a = cli.parse_args()
    for i in a.ids:
        create(i)
