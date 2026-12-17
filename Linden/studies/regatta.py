"""Swap equal cargo masses end for end, then rebalance three different rigs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from linden.aerostat import OFF, RIGS, fly, load, wardrobe
from linden.courier import courier
from linden.volume import BUILD

TMP = BUILD / "regatta"
OUT = Path("plates/regatta")
PAYLOAD = 0.81


def freight(q):
    t = PAYLOAD * q.empty
    return [(t, 0.0), (0.0, t)]


def check(ship, kind, case, *, tied=False, stress=False):
    weights = freight(ship)
    free = fly(ship, kind, weights[case], tied=tied)
    # Keep everything installed and move the same cargo to the opposite hold.
    stale = load(ship, weights[1 - case]) + free.rigging
    shift = np.linalg.norm(free.lift.center[:2] - stale.center[:2])
    w = free.model()
    reach = ship.travel(model=w, offset=OFF)
    parts = w.pieces()
    stats = free.stats()
    stats.update(
        positions=[r["steps"] for r in reach],
        dye=wardrobe(ship.seed, kind),
        frozen=round(float(shift), 3),
        stern=case == 0,
        spans=[float(c.extent) for c in free.cells],
        joints=len(parts),
        loose=int(parts[1:, 0].sum()),
        count=int(parts[:, 0].sum()),
        floor=int(parts[:, 4].min()),
        peak=int(parts[:, 5].max()),
    )
    if len(parts) > 1:
        stats["islands"] = parts[1:16].tolist()
    if stress:
        from linden.tether import check as tension

        stats["lines"] = [
            dict(
                tension(cell), snapped=tension(cell, snap=True), radii=[round(x.cable, 4) for x in cell.lines]
            )
            for cell in free.cells
        ]
    return stats


def describe(q):
    info = dict(q.details)
    info.update(
        seed=q.seed,
        theme=q.theme,
        mass=round(q.empty, 4),
        center=q.center.round(2).tolist(),
        holds=[r["socket"] for r in q.kit],
        steps=[r["steps"] for r in q.travel()],
    )
    return info


def run(seed):
    path = TMP / f"{seed:04}.json"
    row = dict(seed=seed)
    try:
        q = courier(seed)
        row = describe(q)
        for kind in RIGS:
            row[kind] = [check(q, kind, c) for c in (0, 1)]
    except (ValueError, IndexError) as exc:
        row["failed"] = str(exc)
    path.write_text(json.dumps(row), encoding="utf8")
    return seed, row.get("failed", "ok")


def batch(count, workers, retry):
    TMP.mkdir(parents=True, exist_ok=True)
    todo = [s for s in range(count) if retry or not (TMP / f"{s:04}.json").exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, res in pool.map(run, todo):
            print(s, res, flush=True)


def all_rows(count=None):
    paths = sorted(TMP.glob("*.json"))[:count]
    return [json.loads(p.read_text(encoding="utf8")) for p in paths]


def performance(rows):
    print("hulls", len(rows))
    print("failures", [(q["seed"], q["failed"]) for q in rows if "failed" in q][:20])
    print("shelter", sum(q.get("requested") == q.get("inside") for q in rows))
    for k in RIGS:
        r = [s for q in rows if k in q for s in q[k]]
        if not r:
            continue
        print(k, len(r))
        for key in ["arm", "frozen", "error", "rigging", "peak", "joints", "clashes", "loose"]:
            a = np.abs([s[key] for s in r])
            print(key, *np.round(np.percentile(a, [0, 50, 95, 100]), 5))
        print(
            "failures",
            [
                (q["seed"], j, s["arm"], s["clashes"], s["loose"], s["peak"])
                for q in rows
                if k in q
                for j, s in enumerate(q[k])
                if s["arm"] > 1.0
                or abs(s["error"]) > 0.006
                or s["clashes"]
                or s["loose"]
                or None in s["positions"]
            ][:20],
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=7)
    opt = ap.parse_args()
    if not opt.summary:
        batch(opt.n, opt.workers, opt.redo)
    performance(all_rows(opt.n))


if __name__ == "__main__":
    main()
