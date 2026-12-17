"""Compare real journeys, support topologies and movement on the same charters."""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import numpy as np

from linden.city.copse import Habit, Obstacles, forces, train
from linden.city.streets import streets
from linden.city.vespers import plan_city
from linden.city.walkway import tour
from linden.city.weld import close, solve

from .ports import serialize
from .vespers import OUT


def at_height(seed, *, rise=352, monuments=False):
    city = plan_city(seed)
    city.sites[:, 2] += rise
    for road in city.road:
        road.points[:, 2] += rise
    return streets(city, monuments=monuments)


def passage(town, verify):
    _, _, result = tour(town, verify=verify)
    choices = result["alternatives"]
    count = result["by_hops"]["hops"]
    tied = [r["steps"] for r in choices if r["hops"] == count]
    result.update(fewest=min(tied), longest=max(tied), tie=len(tied), moves=town.moves)
    return result


def posture(town):
    """In this ablation the visible crowns are absent in all six cases."""
    seed = town.map.seed
    style = Habit()
    block = Obstacles(town.stage)
    frame, groups, loads, pins, arms = train(town, block, style, seed)
    water, weight = forces(frame.network(), pins, loads)
    loose = solve(frame, water, weight, style)
    bound = solve(frame, water, weight, style, platforms=pins)
    values = dict(loose=loose.measure(pins), bound=bound.measure(pins))
    for method in ("bend", "distance"):
        for count in (1, 3):
            other = close(bound, groups, arms, style, method, count)
            values[f"{method}{count}"] = other.measure(pins)
    wood = np.array([r["wood"] for r in values.values()])
    if np.ptp(wood) > 1.0e-5:
        raise ArithmeticError("Unequal volume comparison")
    return dict(seed=seed, groves=[list(g.indices) for g in groups], values=values)


def trial(i):
    try:
        town = at_height(i)
        link = passage(town, i in (2, 8, 73, 211))
        branch = posture(town)
        return dict(seed=i, walk=link, beam=branch)
    except (ValueError, IndexError, ArithmeticError) as e:
        return dict(seed=i, fail=str(e))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--extra", type=int, nargs="+", default=[197, 211, 354, 370, 426, 444, 490])
    p.add_argument("--resume", action="store_true")
    opt = p.parse_args()
    f = OUT / "festival.json"
    old = json.loads(f.read_text()) if f.exists() and opt.resume else []
    rows = {r["seed"]: r for r in old if "fail" not in r}
    ids = list(dict.fromkeys([*range(opt.first, opt.first + opt.n), *opt.extra]))
    with Pool(opt.workers) as pool:
        for r in pool.imap_unordered(trial, [i for i in ids if i not in rows]):
            rows[r["seed"]] = r
            if "fail" in r:
                print(r, flush=True)
            elif len(rows) % 4 == 0:
                print(len(rows), r["seed"], r["walk"]["best"], flush=True)
            f.write_text(json.dumps([rows[i] for i in sorted(rows)], default=serialize))


if __name__ == "__main__":
    main()
