"""Full cities with distinctive civic landmarks in an unbroken lagoon.

python -m studies.pageant 2 8 12 6 42 211
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from linden.city.canopy import MAY
from linden.city.drive import unship
from linden.city.walkway import tour
from linden.volume import BUILD

from .festival import at_height
from .lagoon import images, village
from .ports import serialize
from .vespers import OUT
from .visibility import cameras, capture, compare, ratio

SPRING = replace(MAY, ground=139, relief=210, years=10, scale=1.47, budget=5490, flower=0.21, crown=1.26)
VIEWS = cameras(z=1020.0, span=3060.0)


def visibility(ref, current, works):
    visible = compare(ref, current)
    same = (ref == current).all(axis=3)
    for work in works:
        mask = (ref[..., 0] != 0) & (ref[..., 1] == work.bank)
        for m, a, r in zip(mask, same, visible):
            r[work.facts["kind"]] = [int((m & a).sum()), int(m.sum())]
        if not mask.any():
            raise ValueError("Missing landmark bank")
    return visible


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=serialize), encoding="utf8")


def compose(
    seed,
    *,
    series="promenade",
    mode="vista",
    style=SPRING,
    shoot=True,
    frames=VIEWS,
    verify=True,
    spp=6,
    save=True,
):
    start = time.time()

    def log(*a):
        print(seed, round(time.time() - start, 1), *a, flush=True)

    album = OUT / series / f"{seed:03}"
    album.mkdir(parents=True, exist_ok=True)
    cache = BUILD / f"{series}-{seed}.lnd"
    town = at_height(seed, rise=514, monuments=True)
    log("streets", len(town.streets))
    with TemporaryDirectory(dir=BUILD) as tmp:
        path = Path(tmp) / "base.lnd"
        town.stage.native_file(path)
        base = capture(path, frames)
    w, r = village(town, style, mode=mode, reserve=0.37, log=log)
    del town
    r["works"] = [vars(item) for item in w.works]
    r["sites"] = w.map.sites
    r["uses"] = w.map.graph.uses
    r["edges"] = w.map.graph.edges
    r["roads"] = [s.points for s in w.map.road]
    r["loads"] = [vars(v) for v in w.bearings()]
    write(album / "record.json", r)
    a = r["audit"]
    if not a["changed"] and not a["missing"] and verify:
        _, _, r["walk"] = tour(w, verify=True)
        log("verified walks", r["walk"]["hits"], r["walk"]["best"])
    w.stage.native_file(cache)
    log("volume", cache.stat().st_size)
    works = w.works
    drive = unship(w)
    r["drive"] = drive.audit
    log("mill", r["drive"])
    if save:
        w.stage.native_file(BUILD / f"{series}-{seed}-fixed.lnd")
    write(album / "record.json", r)
    del w
    gc.collect()
    seen = capture(cache, frames)
    r["seen"] = visibility(base, seen, works)
    for k in ["all", "Belfry", "Hothouse", "Mint", "Scriptorium"]:
        log(k, ratio(r["seen"], k).round(3))
    write(album / "record.json", r)
    if shoot:
        images(cache, album, log, spp=spp)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="+", type=int)
    p.add_argument("--spp", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--series", default="promenade")
    p.add_argument("--mode", default="vista")
    args = p.parse_args()
    failed = []
    for i in args.ids:
        place = OUT / args.series / f"{i:03}"
        if args.resume and (place / "3.jpg").exists():
            continue
        try:
            compose(i, series=args.series, mode=args.mode, spp=args.spp, save=i in [2, 8, 12, 211])
        except Exception:
            traceback.print_exc()
            failed.append(i)
        gc.collect()
    if failed:
        raise SystemExit(f"Review seeds {failed}")
