"""Change the use of a single crate by rewiring only its one graph edge."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import numpy as np

from linden.brief import request
from linden.operate import walking_surface, FLOOR
from linden.passage import walk
from linden.volume import BUILD, N
from linden.workshop import workshop
from .footing import OUT


def contract(order):
    coal = request(0)
    assert coal.nodes[-1] == "Crates" and coal.edges[-1] == (3, 6)
    if order == "fuel":
        return coal
    assert order == "delivery"
    front = replace(coal, edges=(*coal.edges[:-1], (1, 6)))
    np.testing.assert_array_equal(front.rest(), coal.rest())
    return front


def scene(seed, order, paths=False):
    return workshop(seed, graph=contract(order), paths=paths)


def get_distances(b, paths=False):
    a = b.details["audit"]
    anchors = b.details["work"]["anchors"]
    g = b.details["work"]["graph"]
    assert len(anchors) == 7
    crate = anchors[6]["stand"]
    w = walking_surface(b)
    entry = dict(
        usable=bool(a["complete"] and a["street"]["reached"]),
        site=b.plan.z,
        mass=b.details["gravity"]["weight"],
        piers=len(b.details["gravity"]["added_piers"]),
        strokes=len(b.plan.strokes),
        path=g["edges"][-1],
        places=[s["stand"][:2] for s in anchors],
    )
    for j, key in [(1, "counter"), (3, "furnace")]:
        search = walk(w, anchors[j]["stand"], materials=FLOOR)
        i, d = search.nearest(crate)
        line = search.path(i) if d == 0 else []
        entry[key] = int(len(line) - 1) if len(line) else None
        if paths and len(line):
            entry[key + "_path"] = line.tolist()
        if j == g["edges"][-1][0] and entry["usable"]:
            assert entry[key] == a["edges"][-1]["steps"]
    return entry


def compare(one, two):
    return round(1 - np.count_nonzero(one & two) / np.count_nonzero(one | two), 6)


def pair(seed):
    row = dict(seed=seed)
    layers = []
    for order in ("fuel", "delivery"):
        try:
            b = scene(seed, order)
        except ValueError as e:
            row["error"] = str(e)
            return row
        item = get_distances(b)
        floor = b.core[:, :, b.plan.z].copy()
        item["floor"] = int(floor.sum())
        x, y = item["places"][0]
        aligned = np.zeros((2 * N, 2 * N), bool)
        aligned[N - x : 2 * N - x, N - y : 2 * N - y] = floor
        layers.append((floor, aligned, b.core.any(axis=1)))
        row[order] = item
        del b
    row["ground"], row["door"], row["facade"] = [compare(a, b) for a, b in zip(*layers)]
    (BUILD / "cargo" / f"{seed:03}.json").write_text(json.dumps(row))
    return row


def trials(count, workers, first=1):
    (BUILD / "cargo").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(pair, range(first, first + count)))
    (OUT / "cargo.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--first", type=int, default=1)
    args = ap.parse_args()
    trials(args.count, args.workers, args.first)
