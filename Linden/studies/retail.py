"""A same-graph reroll and a single-socket edit at each of the cargo sites."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .cargo import scene, get_distances, contract, compare
from .footing import OUT
from linden.workshop import workshop
from linden.remodel import relocate
from linden.volume import BUILD, N
from linden.fixtures import stamp


def footprint(b):
    x, y, z = b.details["work"]["anchors"][0]["stand"]
    mask = b.core[:, :, z].copy()
    aligned = np.zeros((N * 2, N * 2), bool)
    aligned[N - x : 2 * N - x, N - y : 2 * N - y] = mask
    return mask, aligned, b.core.any(axis=1)


def changed(a, b):
    pts = np.nonzero(a.canvas.a != b.canvas.a)
    zone = np.zeros(a.canvas.a.shape[:2], bool)
    z = a.plan.z
    for x in (a, b):
        r = x.details["work"]["anchors"][6]
        sl, mask, _ = stamp(r)
        zone[sl[:2]] |= mask
    assert np.all(zone[pts[:2]]) and min(pts[2]) > z and max(pts[2]) <= z + 15
    assert a.details["work"]["anchors"][:6] == b.details["work"]["anchors"][:6]
    return len(pts[0])


def pair(seed):
    reference = json.loads((OUT / "cargo.json").read_text())
    row = dict(seed=seed)
    old = scene(seed, "fuel")
    initial = footprint(old)
    info = get_distances(old)
    old_stats = reference[seed - 1]["fuel"]
    assert all(info[k] == old_stats[k] for k in ["places", "strokes", "counter", "furnace", "usable"])
    try:
        new = relocate(old, contract("delivery"), 6, paths=False)
        stats = get_distances(new)
        assert all(np.array_equal(a, b) for a, b in zip(initial, footprint(new)))
        row["local"] = dict(
            counter=stats["counter"],
            furnace=stats["furnace"],
            usable=stats["usable"],
            changed=changed(old, new),
            stand=stats["places"][6],
            trial=new.details["edit"]["trial"],
        )
        del new
    except ValueError as e:
        row["local"] = dict(usable=False, error=str(e))
    del old
    try:
        reroll = workshop(seed, graph=contract("fuel"), attempt=1)
        row["repeat"] = get_distances(reroll)
        row["ground"], row["door"], row["facade"] = [
            compare(a, b) for a, b in zip(initial, footprint(reroll))
        ]
    except ValueError as e:
        row["repeat"] = dict(usable=False, error=str(e))
    (BUILD / "retail" / f"{seed:03}.json").write_text(json.dumps(row))
    return row


def run(workers, count):
    (BUILD / "retail").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as p:
        rows = list(p.map(pair, range(1, count + 1)))
    (OUT / "retail.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--count", type=int, default=128)
    run(**vars(ap.parse_args()))
