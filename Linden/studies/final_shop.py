"""A fresh, compact final-pass check against each recorded 'doors' result."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from .counters import one, OUT


def check(before):
    k = before["seed"]
    p = before["program"]
    now = one(("trim", p, k, 0, {}))
    keys = ["audit", "work", "gravity", "habit", "level", "trials", "bending"]
    if "error" in now:
        return dict(seed=k, program=p, error=now["error"], usable=False)
    return dict(
        seed=k,
        program=p,
        usable=now["usable"],
        changed=[
            key
            for key in keys
            if json.dumps(now[key], sort_keys=True) != json.dumps(before[key], sort_keys=True)
        ],
        level=now["level"],
        geometry=now["shape"]["area"],
        chips=now["chips"],
        loose=now["loose"],
        shed=now["shed"],
        margin=int(min(min(now["lower"]), 383 - max(now["upper"]))),
    )


def run(workers):
    data = json.loads((OUT / "doors" / "checks.json").read_text(encoding="utf8"))
    with ProcessPoolExecutor(workers) as p:
        results = list(p.map(check, data))
    (OUT / "clean.json").write_text(json.dumps(results, separators=(",", ":")))
    print("pass", sum(r["usable"] for r in results))
    print("changed", sum(bool(r.get("changed")) for r in results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    run(ap.parse_args().workers)
