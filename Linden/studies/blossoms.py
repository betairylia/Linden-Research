"""Walk from the first pad to every front door on completed flower models."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from linden.volume import ROOT, N
from linden.assemble import generate
from linden.passage import porch_test
from linden.palette import palette


def trial(k, folder, render):
    b = generate("calyx", k, "pond")
    audit = porch_test(b)
    d = b.details
    stem = d["stems"]
    c = b.canvas
    p = b.plan
    ids, areas = c.components()
    orphan = int(areas.sum() - areas.max())
    xyz = np.array(np.nonzero(c.a))
    margin = int(min(xyz.min(), N - 1 - xyz.max()))
    big = int(np.sort(areas)[-2]) if len(areas) > 1 else 0
    detached = None
    if big > 14:
        index = int(np.argsort(areas)[-2])
        v = ids == index
        at = np.array(v.nonzero())
        detached = dict(center=at.mean(axis=1).round(1).tolist(), ink=np.unique(c.a[v]).tolist())
    row = dict(
        seed=k,
        theme=p.theme,
        family=d["heads"][0]["family"],
        flowers=len(d["heads"]),
        hanging=[h["weight"] for h in d["heads"]],
        radius=stem["diameter"] * 0.5,
        shift=stem["shift"],
        before=stem["initial"],
        after=stem["after"],
        grips=stem["gripped"],
        intrusion=stem["intrusion"],
        overlap=sum(d["overlap"]),
        edges=[e["between"] for e in d["walks"]],
        attempts=d["routes_tried"],
        audit=audit,
        near=sum(e["reached"] for e in audit["gates"]),
        blades=d["foliage"],
        lamps=d["lamps"],
        orphan=orphan,
        largest=big,
        detached=detached,
        occupied=int(areas.sum()),
        margin=margin,
    )
    if render:
        c.image(palette(b.plan.theme), 664, 17, 17, 10).save(folder / f"{k:03}.webp", quality=92)
    return row


def run(count=192, workers=6, frames=24, output="blossoms"):
    folder = ROOT / "plates" / output
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(trial, k, folder, k <= frames) for k in range(1, count + 1)]
        for job in jobs:
            row = job.result()
            print(
                row["seed"],
                row["flowers"],
                row["near"],
                row["intrusion"],
                row["largest"],
                row["margin"],
                flush=True,
            )
            rows.append(row)
    (folder / "checks.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=192)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--output", default="blossoms")
    run(**vars(ap.parse_args()))
