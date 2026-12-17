"""How strong a proxy is needed for the *first* furniture proposal?"""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scipy import ndimage as nd

from linden.volume import N, X, Y
from linden.brief import request
from linden.siting import Site, Siting, signed, branch_field
from linden.workshop import nursery, materialize

from .footing import verify, OUT


def fits(site, tree):
    x, y = np.nonzero(site.trunk < 0)
    u, v = X - x.mean(), Y - y.mean()
    radius = np.sqrt(len(x) / np.pi)
    yield "center", np.hypot(u, v) - radius
    # Same area, principal directions and ratio of RMS spreads.
    variances, axes = np.linalg.eigh(np.cov([x, y]))
    r = radius * (variances / np.sqrt(variances.prod())) ** 0.5
    a = u * axes[0, 0] + v * axes[1, 0]
    b = u * axes[0, 1] + v * axes[1, 1]
    yield "ellipse", signed((a / r[0]) ** 2 + (b / r[1]) ** 2 <= 1)
    yield "axis", branch_field(tree, site.height - 2, site.height + 30)
    # Downsample an actual occupied section and interpolate its distance.
    # Pool by a conservative maximum, not a majority vote.
    for step in (4, 12, 24):
        m = N // step
        grid = (site.trunk < 0).reshape(m, step, m, step).any(axis=(1, 3))
        interp = np.linspace(0, m - 1, N) if step == 1 else ((np.arange(N) + 0.5) / step - 0.5)
        field = signed(grid) * step
        field -= np.sign(field) * step * 0.5
        yield (
            f"pooled{step}",
            nd.map_coordinates(field, np.meshgrid(interp, interp, indexing="ij"), order=1, mode="nearest"),
        )


def run(args):
    seed, level = args
    tr, z = nursery(seed)
    w, site = materialize(tr, z + level)
    g = request(seed)
    actual = site.trunk < 0
    res = dict(seed=seed)
    for label, field in fits(site, tr):
        mask = field <= 0
        s = Site(site.root, site.height, field.astype("f"), site.upper)
        q = Siting(g, s, seed).fit()
        row = verify(site, w, q, seed)
        row["iou"] = round(float(np.sum(actual & mask) / np.sum(actual | mask)), 6)
        row["area_ratio"] = round(float(mask.sum() / actual.sum()), 6)
        res[label] = row
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--level", type=int, nargs="+", default=[0, 72, 136])
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for level in args.level:
            cases = [(i, level) for i in range(1, args.count + 1)]
            results = []
            for row in pool.map(run, cases):
                results.append(row)
                if row["seed"] % 10 == 0:
                    print(level, row["seed"], flush=True)
            (OUT / f"proxies-{level}.json").write_text(
                json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
            )
