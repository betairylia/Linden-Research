"""Retest the same 96 conditioned arches after the final deposit of sediment."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.reef.fairway import Envelope
from linden.reef.shingle import dredge
from linden.reef.water import Spring
from linden.volume import BUILD

from .headland import OUT, example, routes

RAW = BUILD / "talus"


def measure(item):
    i, control = item
    g = example(i)
    q = g.chart()
    spring = Spring(g, q)
    spring.channel(q)
    Envelope.fit(g, 56).apply(g, q)
    g.setting.simultaneous = float(not control)
    p, fall, log = g.rock(q, record=True)
    before = int(np.count_nonzero(p.a))
    k = dredge(g, p, q, None if control else log)
    after = int(np.count_nonzero(p.a))
    row = dict(seed=i, moved=k, conserved=before == after, rock=after, **fall)
    row.update(routes(g, p, spring, [56], banks=True))
    (RAW / f"{i}-{int(control)}.json").write_text(json.dumps(row))
    return row


def main(n, workers, resume=False, control=False):
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    seeds = range(1, n + 1)
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(
            measure,
            [(i, control) for i in seeds if not resume or not (RAW / f"{i}-{int(control)}.json").exists()],
        ):
            if row["water"] != 374 or row["loose"] or row["route"][0]["state"] != "clear":
                print(row, flush=True)
    rows = [json.loads((RAW / f"{i}-{int(control)}.json").read_text()) for i in seeds]
    (OUT / ("gravel.json" if control else "talus.json")).write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--control", action="store_true")
    main(**vars(ap.parse_args()))
