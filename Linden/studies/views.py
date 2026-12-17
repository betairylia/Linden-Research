"""Separate order of construction, clearance along the deck and line of sight."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.lookout import Survey, guide
from linden.twins import pair

from .bridges import OUT, TMP


def one(i, views):
    t = {"seed": i}
    base = pair(i)
    street, j = base.road()
    t["street"] = j
    survey = Survey(base, street)
    sim = base.design(street)
    best = sim.search(2)
    t["indices"] = list(best.sites)
    for name, light in [("deck", None), ("train", 0.0), ("eyes", 1.6)]:
        if light is None:
            site, trace = base, []
        else:
            site, trace = guide(base, street, light=light)
        if light is not None:
            follow = site.design(street)
            np.testing.assert_allclose(sim.anchors, follow.anchors)
            installed = follow.trial(best.sites)
        else:
            follow = sim
            installed = best
        w, tags, r = site.install(follow, installed)
        t[name] = dict(
            motion=trace, sag=round(float(installed.peaks.max()), 6), views=survey.counts(w, tags), **r
        )
        if i <= views:
            w.image(12, 17, size=(824, 468), spp=4).save(OUT / f"{i:03}-{name}.webp", quality=94)
        del w, site, follow
    (TMP / f"walk{i:03}.json").write_text(json.dumps(t, allow_nan=False))
    return i, [t[k]["reached"] for k in ("deck", "train", "eyes")]


def run(workers, count, views, first, resume):
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)
    ids = range(first, first + count)
    todo = [i for i in ids if not resume or not (TMP / f"walk{i:03}.json").exists()]
    with ProcessPoolExecutor(workers) as ex:
        for n, result in enumerate(ex.map(one, todo, [views] * len(todo)), 1):
            print(n, result, flush=True)
    result = [json.loads((TMP / f"walk{i:03}.json").read_text()) for i in ids]
    if first == 0 and count == 129:
        (OUT / "views.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--count", type=int, default=129)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    run(**vars(ap.parse_args()))
