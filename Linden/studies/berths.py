"""Moor under a tree without cutting it, with a gangway and a fenced waiting area."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.docking import PIVOT, reserve
from linden.ink import Patch
from linden.turning import crop
from linden.volume import BUILD, ROOT, C
from linden.world import World

from .aerostat import prepare
from .herbarium import specimen

TMP = BUILD / "berths"
OUT = ROOT / "plates/regatta"


def coastal(seed):
    rng = np.random.default_rng([seed, 2691])
    # A tall individual already near one edge of the site.
    w = World(1152)
    side = int(rng.choice([-1, 1]))
    species = str(rng.choice(["cedar", "willow", "pine", "banyan", "blossom"]))
    t, p, _ = specimen(species, seed + 1)
    offset = PIVOT + [side * int(rng.integers(139, 236)), int(rng.integers(-43, 101)), 0]
    offset[2] = int(rng.integers(7, 90))
    patch = crop(Patch(offset - [C, C, 0], t.a))
    tag = w.add(p)
    patch.place(w, tag)
    return w, side, dict(kind=species, at=offset.tolist())


def fit(seed):
    w, sign, data = coastal(seed)
    index = (seed, seed % 3, seed // 3 % 2)
    flight = prepare(index)
    shifts = [[0, 0, 0], [-sign * 65, 0, 0], [-sign * 131, 0, 0], [-sign * 185, 0, 0], [-sign * 232, 0, 0]]
    dock = reserve(flight, prior=w, shifts=shifts)
    return w, dock, dict(seed=seed, tree=data, index=index)


def run(seed):
    data = dict(seed=seed)
    try:
        w, dock, data = fit(seed)
        data["station"] = dock.spindle.tolist()
        data["clear"] = dock.moving_clearance(w)
        data.update(dock.measure(w, rotations=48))
    except (ValueError, IndexError) as exc:
        data["failure"] = str(exc)
    (TMP / f"{seed:04}.json").write_text(json.dumps(data), encoding="utf8")
    return seed, len(data.get("choices", [])), data.get("failure", "ok")


def all_rows(n=None):
    return [json.loads(p.read_text(encoding="utf8")) for p in sorted(TMP.glob("*.json"))[:n]]


def status(rows):
    good = [r for r in rows if r.get("approach") == 0]
    mounted = [
        r
        for r in good
        if r["open"]["steps"] and r["open"]["returnSteps"] and all(x["steps"] for x in r["open"]["inside"])
    ]
    print("all / docked / reached", len(rows), len(good), len(mounted))
    print("first blocked", sum(len(q["choices"]) > 1 for q in good))
    print("shifted", sum(q["station"] != PIVOT.tolist() for q in good))
    print("longer", sum(q["run"] != 52 for q in good))
    print("blocked on approach", [q["seed"] for q in rows if q not in good])
    for q in good:
        if (
            any(q["clear"].values())
            or q["propeller"]["swept"]
            or q["propeller"]["outside"]
            or q["propeller"]["changed"]
            or q["closed"]["steps"] is not None
            or q["lowered"]["steps"] is not None
            or q["open"]["pieces"] != 2
            or q not in mounted
        ):
            print(
                "check",
                q["seed"],
                q["clear"],
                q["propeller"],
                q["closed"]["furthest"],
                q["lowered"]["furthest"],
                q["open"]["pieces"],
                q["open"]["steps"],
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--save", action="store_true")
    opt = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    if not opt.summary:
        todo = [s for s in range(opt.n) if opt.redo or not (TMP / f"{s:04}.json").exists()]
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            for r in pool.map(run, todo):
                print(r, flush=True)
    rows = all_rows(opt.n)
    status(rows)
    if opt.save:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "berths.json").write_text(json.dumps(rows), encoding="utf8")


if __name__ == "__main__":
    main()
