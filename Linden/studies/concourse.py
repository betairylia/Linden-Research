"""Change the side of passenger services or omit the optional tea counter."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.operate import FLOOR
from linden.passage import walk
from linden.port.salon import Spine, build
from linden.volume import BUILD
from linden.world import World

from .plates import PLATES

OUT = PLATES / "harbor"
RAW = BUILD / "salons"
ORIGIN = np.array([384, 672, 56])
THEMES = ("juniper", "lagoon", "iris", "oxblood")


def layout(seed, variant, *, fit_height=True):
    rng = np.random.default_rng([seed, 3168])
    length = int(rng.integers(228, 348))
    shift = int(rng.integers(-112, 113))
    q = (1, -1, 1)[variant]
    return Spine(seed, length, shift, queue=q, market=variant < 2, fit_height=fit_height)


def measure(item):
    seed, v, raw = item
    tr = layout(seed, v, fit_height=not raw)
    result = dict(seed=seed, variant=v, run=tr.run, x=int(tr.dx), bow=round(tr.bow, 1), style=tr.style)
    try:
        h = build(tr, THEMES[seed % 4])
    except ValueError as err:
        result["failure"] = str(err)
        return result
    w = World(800)
    h.install(w, ORIGIN)
    row = w.pieces()
    dest = [h.entry, *[b["stand"] for b in h.kiosks.values()], h.exit]
    root = walk(w, h.entry + ORIGIN, materials=FLOOR)
    back = walk(w, h.exit + ORIGIN, materials=FLOOR)
    cross, target = root.nearest(ORIGIN + h.exit)
    x, y, z = h.tower["base"]
    result.update(
        connected=bool(len(row) == 1),
        loose=int(row[1:, 0].sum()),
        occupied=int(row[:, 0].sum()),
        routes=len(dest) - 1,
        failures=int(sum(tree.nearest(p + ORIGIN)[1] != 0.0 for tree in (root, back) for p in dest)),
        changes=[x["score"] for x in h.kiosks.values()],
        nose=h.tower["style"],
        tower_x=round(float(x), 2),
        tower_y=round(float(y), 2),
        s=h.bearings[:, 0].tolist(),
        path=len(root.path(cross)) - 1 if target == 0 else None,
    )
    return result


def run(item):
    row = measure(item)
    ((RAW if not item[2] else RAW / "low") / ("%d-%d.json" % item[:2])).write_text(json.dumps(row))
    return row


def main(workers, n, resume, raw):
    rawdir = RAW / "low" if raw else RAW
    rawdir.mkdir(exist_ok=True, parents=True)
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    tasks = [(i, j, raw) for i in range(1, n + 1) for j in range(3)]
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(
            run, [q for q in tasks if not resume or not (rawdir / ("%d-%d.json" % q[:2])).is_file()]
        ):
            if "failure" in row or row["loose"] or row["failures"]:
                print(row)
    rows = [json.loads((rawdir / ("%d-%d.json" % q[:2])).read_text()) for q in tasks]
    (OUT / ("low.json" if raw else "salons.json")).write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--resume", action="store_true")
    main(**vars(ap.parse_args()))
