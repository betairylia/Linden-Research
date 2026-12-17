"""Compare return stairs on the same fitted streets, at equal landings."""

import argparse
import json
from multiprocessing import Pool

import numpy as np

from linden.avenue.delivery import load, rebuild
from linden.avenue.district import build
from linden.ferry import WALKABLE
from linden.passage import walk
from linden.world import World

from .bazaar import spec
from .galleries import OUT
from .ports import serialize


def original(i):
    w = World(928)
    d = build(spec(i), w, [464, 464, 270])
    f = max(d.stairs, key=lambda q: q.floors[-1])
    return w, d, f


def compare(w, d, old, f, *, trace=False):
    # Use the previous physical origin for all trials, even if the rail
    # at the far end changes along with the outer wall.
    g = walk(w, old.gates[0], materials=WALKABLE)
    marks = d.landmarks()
    # Keep new thresholds in the test as well as every original goal.
    q = np.vstack([marks, old.gates])
    keys = np.ravel_multi_index(q.T, (w.size,) * 3)
    occupied = np.ravel_multi_index(g.xyz.T, (w.size,) * 3)
    where = np.flatnonzero(np.isin(occupied, keys, kind="sort"))
    hit = {tuple(g.xyz[i]): int(i) for i in where}
    target = next(k for k in d.stalls if k.row == f.row.id and k.number == 1 - len(f.floors))
    index = hit.get(tuple(target.stand))
    path = g.path(index)
    if trace:
        return path
    blind = []
    for k in d.stalls:
        lost, sight = k.check(w)
        if lost or not sight:
            blind.append([k.row, k.number, lost, sight])
    failed = [j for j, p in enumerate(q) if tuple(p) not in hit]
    parts = w.pieces()
    val = load(w)
    val.update(
        steps=len(path) - 1 if len(path) else None,
        blocked=failed,
        items=blind,
        outside=int(parts[1:, 0].sum()),
    )
    return val


def trial(job):
    i, choices = job
    w, d, f = original(i)
    row = dict(
        seed=i,
        stories=len(f.floors),
        row=f.row.id,
        run=round(float(f.length), 3),
        base=compare(w, d, d, f),
        new={},
    )
    del w
    for extra in choices:
        v = World(928)
        try:
            other = rebuild(d, v, f, extra)
            val = compare(v, other, d, f)
        except (ValueError, IndexError) as exc:
            val = dict(fail=str(exc))
        row["new"][extra] = val
        del v
    return row


def batch(limit, first, workers, out, choices):
    prior = json.loads((OUT / "promenades.json").read_text())
    ids = [r["seed"] for r in prior if any(count >= 2 for _, count in r["floors"])]
    rows = []
    with Pool(workers) as queue:
        for row in queue.imap(trial, [(i, choices) for i in ids[first : first + limit]]):
            rows.append(row)
            if len(rows) % 5 == 0:
                print(
                    len(rows),
                    row["seed"],
                    row["base"]["steps"],
                    [k.get("steps") for k in row["new"].values()],
                    flush=True,
                )
                (OUT / out).write_text(json.dumps(rows, default=serialize))
    (OUT / out).write_text(json.dumps(rows, default=serialize))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--limit", type=int, default=182)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--out", default="service.json")
    cli.add_argument("--choices", nargs="+", type=int, default=[0, 2, 4, 5, 7, 10, 15, 20])
    batch(**vars(cli.parse_args()))
