"""Build independent complete streets, one to five external entrances."""

import argparse
import json
from multiprocessing import Pool

import numpy as np

from linden.avenue.district import build
from linden.avenue.ledger import market
from linden.avenue.ruler import scheme
from linden.volume import ROOT
from linden.world import World

from .ports import serialize


def spec(i, *, share=None, circuit=False):
    rng = np.random.default_rng([811, i])
    n = int(rng.integers(1, 6))
    theta = (np.arange(n) + rng.uniform(-0.13, 0.13, n)) * np.pi * 2 / n + i
    return market(i, theta, 61 + i % 66, share=share, circuit=circuit)


def trial(i):
    w = World(896)
    try:
        p = spec(i)
        d = build(p, w, [448, 448, 273])
    except (ValueError, IndexError) as e:
        return dict(seed=i, fail=str(e))
    goals = d.local_walk(w)
    pieces = w.pieces()
    checks = np.array([k.check(w) for k in d.stalls])
    shape = [(r.form, r.top, r.frontage) for r in (scheme(p, j) for j in range(len(p.runs)))]
    return dict(
        seed=i,
        shop=shape,
        groups=[len(b.orders) for b in p.runs],
        floors=[(k.row.id, len(k.floors) - 1) for k in d.stairs],
        heights=[int(k.stand[2] - d.o[2]) for k in d.stalls],
        served=[k.item for k in d.stalls],
        moved=[k.adjust for k in d.stalls],
        openings=len(p.way.angle),
        share=round(p.span / p.way.around, 5),
        lengths=goals,
        lost=checks[:, 0].sum(),
        hidden=len(checks) - checks[:, 1].sum(),
        outside=int(pieces[1:, 0].sum()),
        worst=int(pieces[1:, 0].max(initial=0)),
        mass=int(pieces[:, 0].sum()),
    )


def batch(n, first, workers, out):
    rows = []
    path = ROOT / out
    path.parent.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as queue:
        for row in queue.imap(trial, range(first, first + n)):
            rows.append(row)
            if "fail" in row or row["hidden"] or row["lost"] or None in row["lengths"]:
                print(row, flush=True)
            if len(rows) % 12 == 0:
                path.write_text(json.dumps(rows, default=serialize))
                print(len(rows), flush=True)
    path.write_text(json.dumps(rows, default=serialize))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--first", type=int, default=1)
    cli.add_argument("--n", type=int, default=96)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--out", default="build/daybook.json")
    opt = cli.parse_args()
    batch(opt.n, opt.first, opt.workers, opt.out)
