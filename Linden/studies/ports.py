"""Full passage through a passenger terminal with independent landscape and vehicle seeds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from linden.port.grove import Variety
from linden.port.harbor import Harbor
from linden.port.terminal import Route
from linden.volume import BUILD

from .concourse import OUT, THEMES

RAW = BUILD / "harbors"


def options(i):
    if i == 1:
        return Route(), Variety()
    r = np.random.default_rng([i, 3314])
    pivot = (880, 870, int(r.integers(266, 322)))
    route = Route(
        hall=i,
        run=int(r.integers(235, 339)),
        shift=int(r.integers(-104, 106)),
        theme=THEMES[(i - 1) % 4],
        rig=("twin", "trio", "koi")[(i - 1) % 3],
        ship=(35 + 37 * (i - 1)) % 96,
        fore=(i % 4) < 2,
        queue=1 if i % 2 else -1,
        market=i % 5 != 0,
        spindle=pivot,
    )
    species = ("coast", "linden", "cherry", "acacia", "cypress")
    leaf = ("coast", "spring", "cherry", "acacia", "teal", "gold", "jacaranda", "linden")
    habit = Variety(
        kind=species[(i - 1) % 5],
        leaves=leaf[(i - 1) % 8],
        scale=float(r.uniform(0.74, 1.08)),
        spring=int(r.integers(9, 13)),
        autumn=3,
        flowers=float(r.uniform(0.03, 0.19)),
        ground=int(r.integers(60, 77)),
        spread=float(r.uniform(0.89, 1.27)),
        twist=float(r.uniform(0.71, 1.33)),
    )
    return route, habit


def problems(row):
    if "error" in row:
        return ["exception"]
    why = []
    lift = row["lift"]
    if lift["motion"] or lift["passenger"] or not lift["cabin"]:
        why.append("lift")
    if any(v is None for v in row["steps"].values()):
        why.append("walk")
    if any(row["clearance"].values()):
        why.append("ramp")
    dock = row["dock"]
    if dock["approach"] or dock["propeller"]["swept"] or not dock["open"]["steps"]:
        why.append("approach")
    if not dock["approach"] and (dock["closed"]["steps"] is not None or dock["lowered"]["steps"] is not None):
        why.append("gate")
    if row["loose"]:
        why.append("pieces")
    if row["overlap"]["wood"] or row["overlap"]["approach"]:
        why.append("wood")
    if row["skiff"]["state"] != "clear":
        why.append("skiff")
    return why


def serialize(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def measure(item):
    i, guarded = item
    path = BUILD / "inlets" if guarded else RAW
    route, habit = options(i)
    row = dict(seed=i, route=asdict(route), habit=asdict(habit))
    stage = "assembly"
    try:
        h = Harbor.build(i, route, habit, guarded=guarded)
        row["overlap"] = h.footprint
        stage = "passage"
        row.update(h.audit())
        stage = "mooring"
        scene = h.display()
        parts = scene.pieces()
        row.update(
            volume=int(parts[:, 0].sum()),
            count=len(parts),
            loose=int(parts[1:, 0].sum()),
            first=parts[1:5],
            ink=scene.sample(parts[1:5, 1:4]) % 256,
        )
    except (ValueError, IndexError, RuntimeError) as ex:
        row.update(error=str(ex), step=stage)
    row["issues"] = problems(row)
    (path / f"{i}.json").write_text(json.dumps(row, default=serialize))
    return i, row["issues"], row.get("error", "")


def main(n, workers, resume, initial=False):
    path = RAW if initial else BUILD / "inlets"
    path.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    seeds = range(1, n + 1)
    with ProcessPoolExecutor(workers) as pool:
        for i, issues, error in pool.map(
            measure, [(i, not initial) for i in seeds if not resume or not (path / f"{i}.json").exists()]
        ):
            print(i, issues, error, flush=True)
    rows = [json.loads((path / f"{i}.json").read_text()) for i in seeds]
    (OUT / ("ports.json" if initial else "inlets.json")).write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--initial", action="store_true")
    main(**vars(ap.parse_args()))
