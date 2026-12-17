"""Move no goalpost. Keep the winning house, pose and both root choices fixed."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from scipy import ndimage as nd

from .bearings import OUT
from linden.foliage import drape
from linden.volume import N, BUILD
from linden.habits import grow
from linden.fig import Grove
from linden.lantern import lantern
from linden.cambium import fibers


def one(record):
    i = record["seed"]
    tree = grow(i, "banyan")
    h = lantern(i, clean_foliage=True)
    g = Grove(tree)
    w = fibers(tree, root_scale=0.79)
    result = dict(seed=i)
    for k in ("left", "right"):
        q = record[k].get("result")
        if q is None:
            continue
        sl = h.extent(np.array(q["at"]))
        patch = w.a[sl]
        bare = int((patch[h.occupied] != 0).sum())
        new = type(w)(w.a.copy())
        omit = np.zeros((N, N), bool)
        omit[sl[:2]] = h.occupied.any(2)
        omit = nd.maximum_filter(omit, size=26)
        g.paint(new, q["roots"], fringe=True, blocked=omit)
        patch = new.a[sl]
        wood = int((patch[h.occupied] != 0).sum())
        direct = int((patch[h.part > 0] != 0).sum())
        drape(new, tree, scale=0.91)
        leaves = int((patch[h.occupied] >= 170).sum())
        result[k] = dict(bare=bare, plus_roots=wood, solid=direct, leaves=leaves)
        del new
    (BUILD / "locked" / f"{i:03}.json").write_text(json.dumps(result))
    return result


def run(workers):
    (BUILD / "locked").mkdir(exist_ok=True)
    data = json.loads((OUT / "young.json").read_text())
    with ProcessPoolExecutor(workers) as p:
        rows = list(p.map(one, data))
    (OUT / "locked.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    run(**vars(ap.parse_args()))
