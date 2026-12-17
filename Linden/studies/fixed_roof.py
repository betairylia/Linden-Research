"""Hold the roof profile, style, route, clock and seed fixed when varying the programme."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.operate import FLOOR
from linden.passage import walk
from linden.port.salon import build
from linden.world import World

from .concourse import ORIGIN, OUT
from .tickets import matched


def evaluate(seed):
    results = []
    for i in range(3):
        tr = matched(seed, i)
        h = build(tr, "juniper")
        w = World(800)
        h.install(w, ORIGIN)
        goals = [h.entry, *[p["stand"] for p in h.kiosks.values()], h.exit]
        reach = [walk(w, g + ORIGIN, materials=FLOOR) for g in [h.entry, h.exit]]
        for tree in reach:
            if not all(tree.nearest(p + ORIGIN)[1] == 0 for p in goals):
                raise ValueError(f"Unreachable service at {seed}")
        k, _ = reach[0].nearest(h.exit + ORIGIN)
        patch = h.patch
        deck = int(np.count_nonzero(patch.a[:, :, -patch.low[2]]))
        weight = int(np.count_nonzero(patch.a))
        arrow = h.tower["base"][:2].round(2).tolist()
        results.append(
            dict(
                area=deck,
                occupied=weight,
                style=tr.style,
                markers=arrow,
                steps=len(reach[0].path(k)) - 1,
                pieces=len(w.pieces()),
            )
        )
    return dict(seed=seed, options=results)


def main(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(evaluate, range(1, 129)))
    (OUT / "fixed_roof.json").write_text(json.dumps(rows, separators=(",", ":")))
    for field in ("steps", "occupied", "area", "pieces"):
        values = np.array([[r[field] for r in row["options"]] for row in rows])
        print(
            field,
            np.min(values, axis=0),
            np.median(values, axis=0),
            np.max(values, axis=0),
            "ratios",
            np.median(values[:, 2] / values[:, 0]),
            np.sum(values[:, 2] < values[:, 0]),
        )
    xy = np.array([[r["markers"] for r in row["options"]] for row in rows])
    print("towers", np.median(np.linalg.norm(xy[:, 1:] - xy[:, 0:1], axis=2), axis=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    main(**vars(ap.parse_args()))
