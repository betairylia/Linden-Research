"""Draw and audit the same city charters, including failures.

python -m studies.vespers --plans --n 512 --workers 4
python -m studies.vespers --n 96 --workers 3
"""

import argparse
import json
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

from linden.city.streets import columns, streets
from linden.city.vespers import plan_city
from linden.volume import ROOT, norm

from .ports import serialize

OUT = ROOT / "plates" / "city"


def describe(city):
    """Check the actual curves independently of the initial straight layout."""
    select = []
    for j, (i, k) in enumerate(city.graph.edges):
        road = city.road[j]
        others = np.array(
            [b for b, (a, c) in enumerate(city.graph.edges[:j]) if a not in (i, k) and c not in (i, k)], int
        )
        if not len(others):
            continue
        cloud = np.vstack([city.road[x].points[::6] for x in others])
        d, _ = cKDTree(cloud[:, :2]).query(road.points[:, :2])
        select.append(float(d.min()))
    return dict(
        seed=city.seed,
        sites=city.sites.tolist(),
        uses=city.graph.uses,
        edges=city.graph.edges.tolist(),
        min_curve_gap=round(min(select), 2),
        wells=[round(float(min(p.inner(np.linspace(p.start, p.end, 1024)))), 2) for p in city.plots],
        streets=[len(p.runs) for p in city.plots],
        **city.stats,
    )


def examine(town):
    r = town.audit(find_pieces=True)
    pieces = town.bearings()
    load = np.concatenate([q.load for q in pieces])
    xy = np.vstack([q.gravity for q in pieces])
    seats = np.vstack([q.xyz[:, :2] for q in pieces])
    # Measure the finished field once independently after the last join.
    pts, total = columns(town.stage)
    actual = np.average(pts, axis=0, weights=total)
    received = np.average(xy, axis=0, weights=load)
    r.update(
        weight=round(float(load.sum()), 4),
        arms=len(load),
        bridges=round(float(town.loads.sum()), 4),
        worst_arm=round(float(load.max()), 3),
        peak_lever=round(float(norm(xy - seats).max()), 3),
        mass_error=float(abs(total.sum() - load.sum())),
        gravity_error=float(norm(received - actual)),
        floors=[len(x.stairs) for x in town.streets],
        above=sum(k.number < 0 for x in town.streets for k in x.stalls),
        landmarks=[town.worker(j).stand.tolist() for j in range(len(town.streets))],
    )
    return r


def trial(job):
    seed, turn, plans, refit = job
    row = dict(seed=seed, turn=turn)
    try:
        city = plan_city(seed, turn=turn, grade=not plans)
        if plans:
            row.update(describe(city))
        else:
            town = streets(city, refit=refit)
            row.update(examine(town))
            if refit:
                row["moves"] = town.moves
    except (ValueError, IndexError, RuntimeError) as e:
        row["fail"] = str(e)
    return row


def passed(row):
    return (
        "fail" not in row
        and not any(row.get(k) for k in ("missing", "changed", "outside"))
        and max(row.get("mass_error", 0.0), row.get("gravity_error", 0.0)) < 1e-6
    )


def batch(ids, workers, *, plans=False, turn=0, resume=False, name=None, refit=False):
    OUT.mkdir(exist_ok=True)
    dest = OUT / (name or ("plans.json" if plans else "refit.json" if refit else "districts.json"))
    saved = json.loads(dest.read_text()) if resume and dest.exists() else []
    rows = {r["seed"]: r for r in saved}

    def persist():
        dest.write_text(json.dumps([rows[j] for j in sorted(rows)], default=serialize), encoding="utf8")

    with Pool(workers) as p:
        todo = [(i, turn, plans, refit) for i in ids if i not in rows or not passed(rows[i])]
        for r in p.imap_unordered(trial, todo):
            rows[r["seed"]] = r
            if not passed(r):
                print(
                    "review",
                    r["seed"],
                    r.get("fail") or [r.get("missing", [])[:5], r.get("changed", [])[:3], r.get("outside")],
                    flush=True,
                )
            if not plans or len(rows) % 32 == 0:
                persist()
            if len(rows) % (32 if plans else 6) == 0:
                print(len(rows), sum(passed(v) for v in rows.values()), flush=True)
    persist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--n", type=int, default=96)
    cli.add_argument("--ids", type=int, nargs="+")
    cli.add_argument("--turn", type=int, default=0)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--name")
    cli.add_argument("--plans", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--refit", action="store_true")
    a = cli.parse_args()
    batch(
        a.ids or range(a.first, a.first + a.n),
        a.workers,
        plans=a.plans,
        turn=a.turn,
        resume=a.resume,
        name=a.name,
        refit=a.refit,
    )
