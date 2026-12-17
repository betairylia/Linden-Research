"""Do shrouds on individual bags balance even when gross lift checks pass?"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.aerostat import RIGS
from linden.courier import courier
from linden.volume import BUILD

from .regatta import check, describe, performance

TMP = BUILD / "tensions"


def run(seed):
    path = TMP / f"{seed:04}.json"
    row = {"seed": seed}
    kind, case = "hull", -1
    try:
        q = courier(seed)
        row = describe(q)
        for kind in RIGS:
            row[kind] = []
            for case in range(2):
                record = check(q, kind, case, tied=True, stress=True)
                before = check(q, kind, case, stress=True)
                record["before"] = before
                row[kind].append(record)
    except (ValueError, IndexError, RuntimeError) as exc:
        row["failed"] = f"{kind} {case}: {exc}"
    path.write_text(json.dumps(row), encoding="utf8")
    return seed, row.get("failed", "ok")


def measures(group):
    result = {}
    for k in ("force", "torque", "residual", "snapped", "share", "bracket"):
        s = np.array([c[k] for c in group])
        result[k] = dict(
            zip(["min", "median", "p95", "max"], np.round(np.percentile(s, [0, 50, 95, 100]), 9).tolist())
        )
    return dict(
        n=len(group),
        feasible=sum(c["residual"] < 1.0e-5 for c in group),
        taut=sum(c["residual"] < 1.0e-5 and c["share"] > 1.0e-6 for c in group),
        **result,
    )


def all_rows(count=None):
    return [json.loads(p.read_text(encoding="utf8")) for p in sorted(TMP.glob("*.json"))[:count]]


def compare(rows):
    metrics = {}
    for k in RIGS:
        records = [r for q in rows if k in q for r in q[k]]
        if not records:
            continue
        report = {}
        for key, group in [("before", [r["before"] for r in records]), ("after", records)]:
            table = measures([c for r in group for c in r["lines"]])
            report[key] = table
            print(k, key, table["taut"], table["feasible"], table["n"], table["residual"], table["snapped"])
        metrics[k] = report
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=7)
    opt = ap.parse_args()
    if not opt.summary:
        TMP.mkdir(exist_ok=True, parents=True)
        bad = set(q["seed"] for q in all_rows() if "failed" in q)
        todo = [
            s
            for s in range(opt.n)
            if opt.redo or (opt.retry and s in bad) or not (TMP / f"{s:04}.json").exists()
        ]
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            for seed, s in pool.map(run, todo):
                print(seed, s, flush=True)
    rows = all_rows(opt.n)
    performance(rows)
    print(compare(rows))


if __name__ == "__main__":
    main()
