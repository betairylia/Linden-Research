"""Does a different path for timber improve supports on 96 occupied piers?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.port.grove import Nursery
from linden.port.harbor import Harbor
from linden.port.strain import graft, grow, response, turns
from linden.port.terminal import Terminal
from linden.volume import BUILD

from .ports import OUT, options, problems, serialize

RAW = BUILD / "windward"


def cases(i):
    route, habit = options(i)
    t = Terminal(route)
    a = Nursery(t, moving=True).train(i, habit)
    frame, steps = turns(a)
    control = grow(a, a.frame)
    free = grow(a, frame) if steps else control
    socket = grow(a, a.frame, socket=True)
    extra, branch = graft(a)
    general = grow(a, frame, socket=True) if steps else socket
    all_terms, final = graft(general, socket=True)
    choices = dict(
        original=a,
        continue_only=control,
        turned=free,
        collar=socket,
        bypass=extra,
        open=general,
        both=all_terms,
    )
    return choices, dict(turns=steps, bypass=branch, combined=final)


def order(table):
    """Prioritize lower peak stress within explicit budgets on two other costs."""
    a = table["original"]
    choices = []
    for k, q in table.items():
        if q["work"] <= 1.03 * a["work"] and q["water"] <= 1.06 * a["water"]:
            choices.append((q["stress"], q["work"], q["water"], k))
    return [v[-1] for v in sorted(choices)]


def measure(i):
    models, change = cases(i)
    table = {k: response(v) for k, v in models.items() if v is not None}
    row = dict(seed=i, options=table, change=change, candidates=order(table), tried=[])
    for v in table.values():
        if not np.isclose(v["wood"], table["original"]["wood"], rtol=1e-9):
            raise RuntimeError("Timber budget changed")
    for k in row["candidates"]:
        item = dict(option=k)
        row["tried"].append(item)
        try:
            h = Harbor.onshore(models[k], i)
            audit = h.audit(rotations=12)
            w = h.display()
            parts = w.pieces()
            audit["loose"] = int(parts[1:, 0].sum())
            item.update(issues=problems(audit), loose=audit["loose"], overlap=h.footprint)
            if not item["issues"]:
                row.update(choice=k, roots=audit["roots"], voxels=int(parts[0, 0]), steps=len(audit["steps"]))
                break
        except (ValueError, IndexError) as ex:
            item.update(error=str(ex))
    (RAW / f"{i}.json").write_text(json.dumps(row, default=serialize))
    return i, row.get("choice"), len(row["tried"])


def main(n, workers, resume):
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    seeds = range(1, n + 1)
    items = [i for i in seeds if not resume or not (RAW / f"{i}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(measure, items):
            print(*result, flush=True)
    rows = [json.loads((RAW / f"{i}.json").read_text()) for i in seeds]
    (OUT / "strain.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--n", type=int, default=96)
    arg.add_argument("--workers", type=int, default=4)
    arg.add_argument("--resume", action="store_true")
    main(**vars(arg.parse_args()))
