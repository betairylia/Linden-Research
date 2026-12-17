"""Independently replay each car and walk to it on the finished model."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np

from linden.citadel import settlement
from linden.hoist import position
from linden.ferry import Ferry
from linden.volume import BUILD
from .plates import PLATES

OUT = PLATES / "shore"


def run(seed):
    b = settlement(seed)
    f = Ferry(b)
    route = f.plan()
    example = route.record()
    example["seed"] = seed
    example["standing"] = f.seats()
    example["home"] = bool(np.array_equal(b.canvas.a, f.stop(f.home).a))
    for h in (f.low, f.high):
        assert np.array_equal(position(b.canvas, f.info, h).a, f.stop(h).a)
    example["stops"] = f.high - f.low + 1
    lengths = []
    for h in range(f.low, f.high + 1):
        at, ink = f.pose(h)
        if np.any(f.fixed.a.ravel()[at]) or len(at) != len(np.unique(at)):
            raise ValueError(f"Overlap in {seed} stop {h}")
        lengths.append(int(np.count_nonzero(ink >= 233)))
    assert max(lengths) == min(lengths)
    example["suspended"] = lengths[0]
    (BUILD / "ride" / f"{seed:03}.json").write_text(json.dumps(example))
    return example


def study(count, workers):
    OUT.mkdir(exist_ok=True)
    (BUILD / "ride").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(run, range(1, count + 1)))
    (OUT / "crossings.json").write_text(json.dumps(data, separators=(",", ":")))
    for row in data:
        if not (row["complete"] and row["home"] and row["standing"]):
            print(row["seed"], row["error"], len(row["lower"]), len(row["upper"]))
    print("traversed", sum(row["complete"] for row in data), len(data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--count", type=int, default=192)
    study(**vars(ap.parse_args()))
