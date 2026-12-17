"""Audit landmark cities. Compare four responses to the actual added weight.

The first 96 cities are built twice, at identical elevations, with all
stalls refitted before installing additional landmarks in one member.
The skeleton experiment keeps young shoots absent so the forces are
traceable to architecture and the weight of mature wood.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from linden.city.copse import Obstacles, forces, train
from linden.city.drive import unship
from linden.city.weld import solve

from .festival import at_height
from .pageant import SPRING
from .ports import serialize
from .vespers import OUT, examine, passed


def plan(town, field=None):
    if field is None:
        sweeps = [w for a in town.works if (w := a.wind()) is not None]
        field = Obstacles(town.stage, sweeps=sweeps)
    f, g, weight, pins, arms = train(town, field, SPRING, town.map.seed)
    water, load = forces(f.network(), pins, weight)
    return f, g, weight, pins, water, load


def rethink(new, old):
    # The measured city is a load case. The same streets, fittings and
    # bearings must be present even after installing the full towers.
    for a, b in zip(old.bearings(), new.bearings(), strict=True):
        if not np.array_equal(a.xyz, b.xyz):
            raise ValueError("Displaced support")
    f, g, w, p, water, load = plan(old)
    before = solve(f, water, load, SPRING, platforms=p)
    volume = before.network.wood(before.growth.radius)
    h, gs, carried, pins, need, force = plan(new)
    _, heavier = forces(f.network(), p, carried)
    # Superimpose just the added load on the unchanged old frame.
    net = before.network
    r = before.growth.radius
    current = net.evaluate(r, water, heavier + net.weight(r))
    frozen = replace(before, force=heavier, actual=current)
    thicker = solve(f, water, heavier, SPRING, wood=volume, platforms=p)
    # Then let the roots move, allowing a different partition into trees.
    shifted = solve(h, need, force, SPRING, wood=volume, platforms=pins)
    mass = sum(q.load.sum() for q in w)
    gross = sum(q.load.sum() for q in carried)
    growth = solve(h, need, force, SPRING, wood=volume * gross / mass, platforms=pins)
    data = dict(
        bare=before.measure(p),
        frozen=frozen.measure(p),
        girth=thicker.measure(p),
        shifted=shifted.measure(pins),
        more=growth.measure(pins),
    )
    if max(abs(data[k]["wood"] / volume - 1.0) for k in ["frozen", "girth", "shifted"]) > 1.0e-7:
        raise ArithmeticError("Unequal volume")
    moments = []
    for index, (a, b) in enumerate(zip(w, carried)):
        start = np.average(a.gravity, axis=0, weights=a.load)
        end = np.average(b.gravity, axis=0, weights=b.load)
        moments.append([float(a.load.sum()), float(b.load.sum()), float(np.linalg.norm(start - end))])
    delta = thicker.growth.radius - r
    return dict(
        mass=mass,
        gross=gross,
        streets=moments,
        original=[list(t.indices) for t in g],
        revised=[list(t.indices) for t in gs],
        changes=[float(delta.min()), float(delta.max())],
        cases=data,
    )


def trial(seed):
    record = dict(seed=seed)
    try:
        town = at_height(seed, rise=514, monuments=True)
        record.update(examine(town))
        record.update(
            moves=town.moves,
            towers=[
                dict(
                    name=w.facts["kind"],
                    district=w.district,
                    added=w.volume,
                    join=w.join,
                    clear=w.rise,
                    height=w.summit,
                    attempts=w.facts["obstructions"],
                )
                for w in town.works
            ],
        )
        if seed < 96:
            record["loads"] = rethink(town, at_height(seed, rise=514))
        record["mill"] = unship(town).audit
    except (ValueError, IndexError, RuntimeError, ArithmeticError) as exc:
        record["fail"] = str(exc)
    return record


def good(row):
    if not passed(row):
        return False
    if row["seed"] < 96 and "loads" not in row:
        return False
    if len(row["towers"]) != 4:
        return False
    rotor = row["mill"]
    return rotor["covered"] and not rotor["swept"]


def run(ids, workers, resume):
    path = OUT / "towers.json"
    rows = {r["seed"]: r for r in json.loads(path.read_text())} if resume and path.exists() else {}
    todo = [i for i in ids if i not in rows or not good(rows[i])]
    start = time.time()

    def persist():
        data = [rows[i] for i in sorted(rows)]
        path.write_text(json.dumps(data, default=serialize), encoding="utf8")

    with Pool(workers, maxtasksperchild=36) as lab:
        for step, row in enumerate(lab.imap_unordered(trial, todo), 1):
            rows[row["seed"]] = row
            if not good(row):
                print(
                    "review",
                    row["seed"],
                    row.get("fail") or [row[k] for k in ("changed", "outside", "missing", "mill")],
                    flush=True,
                )
            if step % 4 == 0 or step <= workers:
                persist()
            if step % 8 == 0 or step <= workers:
                print(len(rows), sum(good(r) for r in rows.values()), round(time.time() - start), flush=True)
    persist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--ids", type=int, nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--n", type=int, default=96)
    cli.add_argument("--resume", action="store_true")
    a = cli.parse_args()
    run(a.ids or range(a.first, a.first + a.n), a.workers, a.resume)
