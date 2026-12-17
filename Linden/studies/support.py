"""Compare the effect of siting, weight, radial growth and contact points.

Run with python -m studies.support. By default each design has the same
370-proposal budget per site search. Rescoring at the *same position* separates
the response of the tree from the response of the placement algorithm.
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from linden.design import design
from linden.perch import Seat, host, transform
from linden.volume import ROOT

OUT = ROOT / "plates" / "support"


def compact(node, e, radii, piers):
    # Compact enough for the offline viewer as well as source inspection.
    alive = np.setdiff1d(np.arange(len(e.gaps)), piers)
    return dict(
        peak=round(e.peak, 5),
        bend=round(float(e.moment[0]), 3),
        radius=round(float(np.max(radii / node.radius)), 4),
        n=len(piers),
        beyond=int(np.sum(e.gaps[alive] > 89)),
        piers=list(piers),
        max_reach=round(float(e.gaps[alive].max()), 3),
    )


def reaction(seat, pose, multiplier):
    tree = seat.tree
    load = seat.mass.pose(*transform(pose)).scale(multiplier)
    before, grown, r, none = seat.model.react(load, pose[2], False)
    _, after, r2, piers = seat.model.react(load, pose[2])
    return dict(
        base=compact(tree, before, tree.radius, []),
        ring=compact(tree, grown, r, none),
        brace=compact(tree, after, r2, piers),
        weight=round(load.weight, 3),
        pier_share=round(float(load.loads[piers].sum() / load.weight), 4),
    )


def trial(seed, steps=370):
    plan = design("perch", seed, "elder")
    tree = host(plan)
    seat = Seat(plan, tree)
    row = dict(
        seed=seed,
        habit=tree.habit,
        tips=len(tree.tips),
        nodes=len(tree.parent),
        mass=round(seat.mass.weight, 3),
    )
    for name, factor, see in (("light", 1.0, False), ("load", 1.0, True), ("heavy", 4.0, True)):
        test = copy.copy(seat)
        test.mass = seat.mass.scale(factor)
        pose, notes = test.search(seed, gravity=see, steps=steps)
        row[name] = dict(
            best=notes["best"],
            start=notes["start"],
            accepted=notes["accepted"],
            normal=reaction(seat, pose, 1.0),
            heavy=reaction(seat, pose, 4.0),
        )
    return row


def report(rows):
    result = {}
    for siting in ["light", "load", "heavy"]:
        result[siting] = {}
        for weight in ["normal", "heavy"]:
            stats = {}
            for change in ["base", "ring", "brace"]:
                entries = [r[siting][weight][change] for r in rows]
                peak = np.array([r["peak"] for r in entries])
                gaps = np.array([r["beyond"] for r in entries])
                stats[change] = {
                    "median": round(float(np.median(peak)), 4),
                    "p90": round(float(np.percentile(peak, 90)), 4),
                    "over": int(np.sum(peak > 1)),
                    "long": int(np.sum(gaps > 0)),
                    "unresolved": int(np.sum((peak > 1) | (gaps > 0))),
                    "with_piers": sum(r["n"] > 0 for r in entries),
                    "piers": sum(r["n"] for r in entries),
                }
            result[siting][weight] = stats
    return result


def run(count=48, workers=5, steps=370, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(trial, k, steps) for k in range(1, count + 1)]
        rows = []
        for i, job in enumerate(jobs, 1):
            rows.append(job.result())
            if i % 8 == 0:
                print(i, "of", count, flush=True)
    stats = report(rows)
    (out / "paired.json").write_text(
        json.dumps(dict(steps=steps, samples=rows, summary=stats), indent=1), encoding="utf-8"
    )
    for k, v in stats.items():
        for w, details in v.items():
            print(k, w, [(a, *b.values()) for a, b in details.items()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--steps", type=int, default=370)
    ap.add_argument("--out", default=OUT, type=Path)
    run(**vars(ap.parse_args()))
