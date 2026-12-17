"""Repeat the transfer of every displaced free shoot in the holdout set."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.port.harbor import Harbor
from linden.port.refit import change
from linden.port.strain import response
from linden.volume import BUILD

from .concourse import OUT
from .ports import problems, serialize
from .weather import load_cases
from .windward import cases, order

RAW = BUILD / "refit"


def evaluation(host, i):
    r = host.fresh.report
    row = dict(
        nodes=len(r.tree.xyz),
        shoots=len(r.tree.tips),
        demand=round(float(r.signal.sum()), 6),
        response=response(host),
        exposure=load_cases(host),
    )
    try:
        h = Harbor.onshore(host, i)
        audit = h.audit(rotations=12)
        p = h.display().pieces()
        audit["loose"] = int(p[1:, 0].sum())
        row.update(issues=problems(audit), overlap=h.footprint, steps=len(audit["steps"]))
    except (IndexError, ValueError, RuntimeError) as exc:
        row.update(issues=["assembly"], error=str(exc))
        scene = host.art()
        test = host.garden.scene.static(pier=True)
        hits = []
        for k, a in scene.tiles.items():
            if k in test.tiles:
                pts = np.argwhere((test.tiles[k] != 0) & (a != 0)) + np.array(k) * 32
                if len(pts):
                    hits.append(
                        dict(
                            at=pts.min(0),
                            end=pts.max(0),
                            n=len(pts),
                            building=np.unique(test.sample(pts) % 256),
                            wood=np.unique(scene.sample(pts) % 256),
                        )
                    )
        row.update(hits=hits)
    return row


def job(seed):
    models, edit = cases(seed)
    selected = order({k: response(m) for k, m in models.items() if m})[0]
    m = models[selected]
    row = dict(seed=seed, choice=selected, turns=edit["turns"])
    row["shift"] = evaluation(m, seed)
    for option in ("divert", "replay"):
        sample = change(models["original"], m, option, socket=selected in ("open", "collar", "both"))
        row[option] = evaluation(sample, seed)
    (RAW / f"{seed}.json").write_text(json.dumps(row, default=serialize))
    return seed, [row[k]["issues"] for k in ("shift", "divert", "replay")]


def main(seeds, workers, resume):
    RAW.mkdir(exist_ok=True)
    if not seeds:
        data = json.loads((OUT / "weather.json").read_text())
        seeds = [q["seed"] for q in data if q.get("turns", 0)]
    jobs = [i for i in seeds if not resume or not (RAW / f"{i}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(job, jobs):
            print(row, flush=True)
    (OUT / "refit.json").write_text(
        json.dumps([json.loads((RAW / f"{i}.json").read_text()) for i in seeds], separators=(",", ":"))
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--seeds", type=int, nargs="+")
    arg.add_argument("--workers", type=int, default=2)
    arg.add_argument("--resume", action="store_true")
    main(**vars(arg.parse_args()))
