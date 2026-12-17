"""Matched test over all trees, including those without an adult vacancy."""

from __future__ import annotations
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from linden.training import GrowAround
from linden.fig import Grove
from linden.lantern import lantern
from linden.habits import grow
from linden.foliage import swatches
from linden.volume import BUILD
from .bearings import OUT, breeze


def row(job):
    i, views, tries = job
    t = grow(i, "banyan")
    g = Grove(t)
    h = lantern(i, clean_foliage=True)
    method = GrowAround(g, h)
    trial = dict(seed=i)
    for k, s in [("left", -1), ("right", 1)]:
        fit, log = method.fit(s, tries)
        if fit:
            w, fresh, final = fit
            wind = [fresh.limbs.frame.loaded(breeze(fresh, h, final.place, j)) for j in (-1, 1)]
            energy = [round(fresh.props.support(state, final.roots).energy, 6) for state in wind]
            log["result"].update(wind=energy)
            if i <= views:
                w.image(
                    swatches("banyan", h.theme), 580, 9, 12, 8, frame=(192, 192, 165, 432), mode="portrait"
                ).save(OUT / f"train{i:03}-{k}.webp", quality=94)
            del fit, w, fresh
        trial[k] = log
    (BUILD / "training" / f"{i:03}.json").write_text(json.dumps(trial))
    return trial


def run(workers, count, views, tries, first=1, resume=False):
    home = BUILD / "training"
    home.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    ids = list(range(first, first + count))
    todo = [i for i in ids if not resume or not (home / f"{i:03}.json").exists()]
    with ProcessPoolExecutor(workers) as p:
        for n, res in enumerate(p.map(row, [(i, views, tries) for i in todo]), 1):
            print(
                n,
                res["seed"],
                *[r.get("result", {}).get("down", None) for r in (res["left"], res["right"])],
                flush=True,
            )
    data = [json.loads((home / f"{i:03}.json").read_text()) for i in ids]
    (OUT / "young.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--count", type=int, default=256)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    run(**vars(ap.parse_args()))
