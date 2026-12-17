"""Sample the four grammars without a site. The first 24 seeds are paired.

We also write packed 3-view masks to let a future comparison be run without
the generator, renderer or the original houses on disk.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
from scipy import ndimage as nd

from linden.assemble import generate, Study
from linden.design import CORE_METHODS
from linden.measure import projections, diversity
from linden.measure import spaces
from linden.palette import palette
from linden.volume import ROOT


def sample(name, k, folder, render, buds, finish):
    b = generate(name, k, "knoll", Study(surroundings=False, budding=buds, finish=finish))
    a = b.canvas.a
    size = (360, 360)
    if k <= render:
        image = b.canvas.image(palette(b.plan.theme), size, 26, 21, 16, clay=True)
        image.save(folder / f"{name}-{k}.webp", quality=91)
    view = projections(a)
    bounds = nd.find_objects(a > 0, max_label=1)[0]
    labels, counts = b.canvas.components()
    parts = counts.argsort()[::-1]
    large = []
    for i in parts[1:]:
        if counts[i] < 150:
            break
        x, y, z = np.nonzero(labels == i)
        large.append(
            [
                int(counts[i]),
                *[round(float(u.mean()), 1) for u in (x, y, z)],
                int(np.bincount(a[x, y, z]).argmax()),
            ]
        )
    dims = [s.stop - s.start for s in bounds]
    edges = [min(s.start, a.shape[i] - s.stop) for i, s in enumerate(bounds)]
    row = dict(
        seed=k,
        dimensions=dims,
        margins=edges,
        sha=hashlib.sha256(a).hexdigest()[:20],
        total=int(counts.sum()),
        outside=int(counts.sum() - counts.max()),
        second=int(counts[parts[1]]),
        large=large,
        strokes=len(b.plan.strokes),
        punctures=len(b.plan.voids),
        spires=sum(s.tip for s in b.plan.strokes),
        door=bool(b.details.get("entry")),
        floors=spaces(b),
    )
    return row, view


def run(
    names=CORE_METHODS,
    count=24,
    workers=5,
    render=24,
    folder=ROOT / "plates" / "shapes",
    buds=True,
    finish=True,
):
    folder = ROOT / Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LINDEN_THREADS", str(max(1, min(8, (os.cpu_count() or 6) // workers))))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            m: [pool.submit(sample, m, k, folder, render, buds, finish) for k in range(1, count + 1)]
            for m in names
        }
        for m in names:
            rows = []
            masks = []
            for job in jobs[m]:
                r, mask = job.result()
                rows.append(r)
                masks.append(mask)
                print(
                    m,
                    r["seed"],
                    r["dimensions"],
                    min(r["margins"]),
                    r["second"],
                    r["outside"],
                    r["door"],
                    r["large"],
                    flush=True,
                )
            np.savez_compressed(folder / f"{m}.npz", views=masks)
            record = dict(method=m, buds=buds, finish=finish, rows=rows)
            for n in (6, 24):
                if len(masks) >= n:
                    record[f"first{n}"] = gaps = diversity(masks[:n])
                    print(m, n, "median", round(np.median(gaps), 4), flush=True)
            (folder / f"{m}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", default=CORE_METHODS, choices=CORE_METHODS)
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--render", type=int, default=24)
    ap.add_argument("--folder", type=Path, default=ROOT / "plates" / "shapes")
    ap.add_argument("--buds", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--finish", action=argparse.BooleanOptionalAction, default=True)
    run(**vars(ap.parse_args()))
