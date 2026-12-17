"""Compare optimizing a single new edge against protecting existing paths."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json

from .cargo import scene, contract, get_distances, OUT
from .retail import changed
from linden.remodel import relocate
from linden.volume import BUILD


def compare(seed):
    a = scene(seed, "fuel")
    row = {"seed": seed}
    before = a.details["audit"]["edges"]
    for limit in (0, 192):
        name = "aisles" if limit else "direct"
        try:
            b = relocate(a, contract("delivery"), 6, screen=limit, paths=False)
        except ValueError as e:
            row[name] = {"error": str(e)}
            continue
        value = get_distances(b)
        alt = b.details["audit"]["edges"]
        assert all((u["a"], u["b"]) == (v["a"], v["b"]) for u, v in zip(before[:-1], alt[:-1]))
        row[name] = dict(
            counter=value["counter"],
            stand=value["places"][6],
            changed=changed(a, b),
            usable=value["usable"],
            trial=b.details["edit"]["trial"],
            proposal=b.details["edit"]["proposal"],
            extra=[v["steps"] - u["steps"] for u, v in zip(before[:-1], alt[:-1])],
        )
        del b
    (BUILD / "aisles" / f"{seed:03}.json").write_text(json.dumps(row))
    return row


def run(count, workers):
    (BUILD / "aisles").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(compare, range(1, count + 1)))
    original = json.loads((OUT / "retail.json").read_text())
    for r, p in zip(data, original):
        assert r["direct"]["counter"] == p["local"]["counter"]
        assert r["direct"]["changed"] == p["local"]["changed"]
    (OUT / "aisles.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--count", type=int, default=128)
    run(**vars(ap.parse_args()))
