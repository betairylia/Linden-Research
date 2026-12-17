"""Audit the actual script-generated finished shops and their occupants."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np

from linden.workshop import workshop
from linden.palette import palette
from linden.volume import ROOT
from .footing import OUT


def one(row):
    group, source, i, samples, options = row
    try:
        b = workshop(i, source=source, **options)
    except ValueError as e:
        return dict(seed=i, program=source, error=str(e))
    v = b.details
    a = b.canvas.a
    report = dict(
        seed=i,
        program=source,
        habit=int(b.plan.traces["habit"]),
        level=b.plan.z,
        audit=v["audit"],
        work=v["work"],
        gravity=v["gravity"],
        trials=v["street_trials"],
    )
    report["bending"] = v.get("bending")
    report["shed"] = v.get("shed")
    report["chips"] = v.get("chips")
    g = v["audit"]
    street = g["street"]
    report["usable"] = bool(g["complete"] and street and street["reached"])
    report["shape"] = dict(
        roof=len(b.plan.strokes),
        height=int(b.top.max()),
        floor=int(b.core[:, :, b.plan.z].sum()),
        area=int(np.count_nonzero(a)),
    )
    xyz = np.column_stack(a.nonzero())
    report["lower"] = xyz.min(0).tolist()
    report["upper"] = xyz.max(0).tolist()
    del xyz
    labels, sizes = b.canvas.components()
    order = np.argsort(-sizes)
    report["loose"] = [int(v) for v in sizes[order[1:]] if v > 0]
    if len(report["loose"]) and report["loose"][0] >= 12:
        k = order[1]
        q = np.column_stack((labels == k).nonzero())
        report["piece"] = dict(
            size=len(q), lo=q.min(0).tolist(), hi=q.max(0).tolist(), ink=np.unique(a[labels == k]).tolist()
        )
    del labels
    if i <= samples:
        for suffix, angle, pitch in [("view", 19, 19), ("floor", 0, 72)]:
            if suffix == "floor":
                a[:, :, b.plan.z + 22 :] = 0
            b.canvas.image(palette(b.plan.theme), 552, angle, pitch, 8, mode="portrait").save(
                OUT / group / f"{source}-{i:03}-{suffix}.webp", quality=93
            )
    # Persist one checked row at a time so an interrupted batch can be surveyed.
    partial = ROOT / "build" / group
    partial.mkdir(exist_ok=True)
    (partial / f"{source}-{i:03}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return report


def collect(args):
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    options = dict(site_mode=args.site)
    rows = [(args.tag, p, i, args.views, options) for p in args.source for i in range(1, args.count + 1)]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(one, rows):
            results.append(item)
            if item["seed"] % 8 == 0:
                print(item["program"], item["seed"], sum(1 for p in results if p.get("usable")), flush=True)
    (out / "checks.json").write_text(
        json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="first")
    ap.add_argument("--site", default="axis")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--source", nargs="+", default=["smith", "clinic"])
    collect(ap.parse_args())
