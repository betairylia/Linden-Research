"""Paired geological and passage controls on a common island brief."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from linden.palette import palette
from linden.reef.fairway import Envelope
from linden.reef.skiff import Passage
from linden.reef.strata import Haven
from linden.reef.water import Spring, ocean
from linden.volume import BUILD
from linden.world import World

from .plates import PLATES

OUT = PLATES / "harbor"
RAW = BUILD / "headland"


def example(i):
    return Haven(i, [[790, 667, 69], [919, 588, 64]], [49.0, 43.0], [948, 400, 35], 26)


def shore(g, p):
    a = p.a
    layer = g.sea - g.base
    rock = a[:, :, layer:] != 0
    # One water-level column can contain a bridge deck or an overhang.
    over = ~rock[:, :, 0] & rock[:, :, 8:].any(axis=2)
    top = np.sum(rock[:, :, 1:] & (~rock[:, :, :-1]))
    return dict(mass=int(rock.sum()), over=int(over.sum()), soffit=int(top))


def routes(g, p, spring, heights, *, banks=False):
    wet = spring.carve(p)
    ocean(g, p, banks=banks)
    w = World(1920)
    c = w.add(palette("lagoon"))
    p.place(w, c)
    spring.paint().draw(w, c)
    path = Passage.follow(g)
    checks = [path.audit(w, m) for m in heights]
    pieces = w.pieces()
    i, j = (np.rint(g.track()).astype(int) - g.low[:2]).T
    column = p.a[i, j, g.sea - g.base :]
    water = np.count_nonzero((column[:, 0] >= 190) & (column[:, 0] < 200))
    crown = np.count_nonzero(((column >= 140) & (column < 150)), axis=1)
    return dict(
        route=checks,
        water=int(water),
        covered=int((crown > 0).sum()),
        roof10=int((crown >= 10).sum()),
        loose=int(pieces[1:, 0].sum()),
        wet=int(wet.sum()),
    )


def measure(seed):
    g = example(seed)
    q = g.chart()
    spring = Spring(g, q)
    spring.channel(q)
    row = dict(seed=seed)
    for name, controls in [
        ("solid", dict(scour=0.0, relief=0.0)),
        ("faults", dict(scour=0.0)),
        ("surface", {}),
        ("pass", {}),
    ]:
        if name == "pass":
            Envelope.fit(g, 56).apply(g, q)
        p, fall = replace(g.setting, simultaneous=0.0, **controls).run(q, g.low)
        data = dict(**shore(g, p), **fall)
        if name in ("surface", "pass"):
            data.update(routes(g, p, spring, [34, 56] if name == "surface" else [56]))
        row[name] = data
        del p
    (RAW / f"{seed}.json").write_text(json.dumps(row))
    return row


def main(n, workers, resume=False):
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    seeds = range(1, n + 1)
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(measure, [i for i in seeds if not resume or not (RAW / f"{i}.json").exists()]):
            if row["pass"]["loose"] or row["pass"]["route"][0]["state"] != "clear":
                print(row, flush=True)
    rows = [json.loads((RAW / f"{i}.json").read_text()) for i in seeds]
    (OUT / "headland.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    main(**vars(ap.parse_args()))
