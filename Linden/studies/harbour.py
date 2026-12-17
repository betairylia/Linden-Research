"""Run an independent set of shore and elevator checks."""

from __future__ import annotations
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from linden.volume import ROOT
from linden.citadel import settlement
from linden.hoist import passengers
from linden.palette import palette


def study(k, render=False):
    b = settlement(k)
    s = b.details.get("lift")
    if render:
        b.canvas.image(palette(b.plan.theme), 620, 16, 17, 7).save(ROOT / "build" / f"bay{k}.png")
    row = dict(
        seed=k,
        family=b.plan.traces["rock"]["family"],
        chosen=b.plan.traces["pads"],
        deck=b.plan.z,
        hewn=b.details["hewn"],
        plinths=b.details["plinths"],
        boat=b.details.get("boat"),
        dock_cut=b.details.get("dock_cut"),
    )
    row.update(dials=b.details.get("dials", 0), rope=len(b.details.get("hanging", [])))
    if s:
        row.update({a: b for a, b in s.items() if a != "walk"})
        if s["overwritten"] == 0 and s["collisions"] == 0:
            row["ports"] = passengers(b)
    return row


def run(count=24, workers=5, render=False, output=ROOT / "plates" / "harbour.json"):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(study, i, render) for i in range(1, count + 1)]
        rows = []
        for i, job in enumerate(jobs, 1):
            r = job.result()
            rows.append(r)
            print(
                i,
                r["family"],
                r["deck"],
                r.get("positions"),
                r.get("collisions"),
                r.get("overwritten"),
                [k["connected"] for k in r.get("ports", [])],
                r.get("sitting_cost"),
                r.get("first_hit"),
                flush=True,
            )
    output.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--render", action="store_true")
    run(**vars(ap.parse_args()))
