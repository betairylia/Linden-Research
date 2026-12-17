"""Fit independent civic works. Measure mass and travel on the same streets."""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from linden.avenue.district import build
from linden.avenue.turn import blocked, clear_landing
from linden.city.commission import FORMS, stamp
from linden.city.streets import columns
from linden.city.vespers import plan_city
from linden.world import World

from .ports import serialize
from .vespers import OUT

SAVE = OUT / "spires"


def compare(m, name, *, portrait=False):
    k = m.graph.uses.index(name)
    w = World(1024)
    site = build(m.plots[k], w, np.array([512, 512, 192]), repairs=[])
    site, _ = clear_landing(w, site)
    old = columns(w)[1].sum()
    item = stamp(site, w, k, name)
    shift = blocked(w, site)
    points, mass = columns(w)
    parts = w.pieces()
    changed = sum(1 for stall in site.stalls if stall.check(w) != (0, True))
    data = dict(
        seed=m.seed,
        use=name,
        earlier=float(old),
        weight=float(mass.sum()),
        gravity=np.average(points, axis=0, weights=mass),
        blocked=shift,
        changes=changed,
        fragments=parts[1:11],
        outside=int(parts[1:, 0].sum()),
        solid=int(parts[:, 0].sum()),
        targets=len(site.landmarks()),
        **vars(item),
    )
    if portrait:
        album = SAVE / name
        album.mkdir(parents=True, exist_ok=True)
        for yaw in (7,):
            w.image(yaw, 18, size=(1152, 1248), spp=6, mode="sun").save(
                album / f"{m.seed:03}.jpg", quality=96, subsampling=0
            )
    return data


def good(a):
    return "fail" not in a and not any((a["outside"], a["changes"], len(a["blocked"]), a["touches"]))


def trial(option):
    i, portrait = option
    m = plan_city(i)
    rows = []
    for name in FORMS:
        try:
            rows.append(compare(m, name, portrait=portrait))
        except (ValueError, IndexError) as e:
            rows.append(dict(seed=i, use=name, fail=str(e)))
    return rows


def batch(ids, *, workers=1, portraits=(), resume=False):
    SAVE.mkdir(exist_ok=True, parents=True)
    path = SAVE / "measure.json"
    previous = json.loads(path.read_text()) if path.exists() and resume else []
    rows = {(r["seed"], r["use"]): r for r in previous}
    skip = {i for i in ids if all(good(rows.get((i, k), {"fail": "missing"})) for k in FORMS)}
    todo = [(i, i in portraits) for i in ids if i not in skip]
    with Pool(workers) as pool:
        t = time.time()
        for run in pool.imap_unordered(trial, todo):
            for r in run:
                rows[r["seed"], r["use"]] = r
                if not good(r):
                    print(
                        "review",
                        r["seed"],
                        r["use"],
                        r.get("fail", r.get("fragments")),
                        r.get("blocked"),
                        r.get("changes"),
                        flush=True,
                    )
            path.write_text(json.dumps([rows[k] for k in sorted(rows)], default=serialize))
            print(
                run[0]["seed"],
                len(rows),
                sum(good(v) for v in rows.values()),
                round(time.time() - t),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--portraits", type=int, nargs="*", default=[2, 8, 3, 12, 42, 0])
    p.add_argument("--resume", action="store_true")
    opt = p.parse_args()
    batch(
        opt.ids or [*dict.fromkeys([2, 8, 6, *range(opt.n)])],
        workers=opt.workers,
        portraits=opt.portraits,
        resume=opt.resume,
    )
