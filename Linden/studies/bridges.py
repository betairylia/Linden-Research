"""Paired loading and traversal of two living doorways."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from linden.twins import pair
from linden.volume import BUILD, ROOT

OUT = ROOT / "plates" / "bridges"
TMP = BUILD / "bridges"


def test(i, views):
    trial = dict(seed=i)
    try:
        site = pair(i)
        street, attempt = site.road()
        trial.update(
            trees=[g.seed for g, _ in site.ends],
            pose=[int(p.quarter) for _, p in site.ends],
            plan=attempt,
            dimensions=street.stats(),
            inside=[int(round((d.center - g) @ d.along)) for g, d in zip(site.goals, site.mouths)],
        )
        sim = site.design(street)
        trial.update(
            mass=round(float(sim.mass), 5),
            budget=round(float(sim.budget), 2),
            positions=sim.s[sim.pos].round(2).tolist(),
            bare=sim.trial().summary(),
            middle=sim.trial([6]).summary(),
            single=sim.search().summary(),
            thirds=sim.trial([3, 9]).summary(),
        )
        best = sim.search(2)
        trial.update(double=best.summary(), triple=sim.search(3).summary())
        w, _, report = site.install(sim, best, keep_braid=True)
        trial.update(report)
        if i <= views:
            w.image(12, 17, size=(824, 468), spp=4).save(OUT / f"{i:03}.webp", quality=94)
    except (ValueError, IndexError) as error:
        trial["error"] = str(error)
    (TMP / f"{i:03}.json").write_text(json.dumps(trial))
    return trial


def run(workers, count, views, first, resume):
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)
    ids = range(first, first + count)
    todo = [i for i in ids if not resume or not (TMP / f"{i:03}.json").is_file()]
    with ProcessPoolExecutor(workers) as ex:
        for t in ex.map(test, todo, [views] * len(todo)):
            print(t["seed"], t.get("reached"), t.get("double", {}).get("max_sag"), t.get("error", ""))
    result = [json.loads((TMP / f"{i:03}.json").read_text()) for i in ids]
    (OUT / "crossings.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--count", type=int, default=129)
    ap.add_argument("--views", type=int, default=20)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    run(**vars(ap.parse_args()))
