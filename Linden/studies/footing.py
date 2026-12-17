"""Compare a blind layout, an equal-area trunk disk and the real occupied field."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scipy import ndimage as nd

from linden.brief import request
from linden.fixtures import instance
from linden.siting import Siting
from linden.workshop import nursery, materialize
from linden.volume import X, Y, ROOT, norm
from linden.design import Plan
from linden.eaves import shape, walking_field

OUT = ROOT / "plates" / "workshop"


def verify(site, w, q, seed):
    z = site.height
    at = q.records(z)["anchors"]
    trunk = w.a[:, :, z - 2 : z + 31].any(axis=2)
    above = w.a[:, :, z + 1 : z + 19].any(axis=2)
    hit = []
    for r in at[1:]:
        sl, mask, a, b = instance(r["socket"], r["look"], r["size"])
        hit.append(int(np.count_nonzero(w.a[sl][mask])))
    intrude = []
    samples = nd.distance_transform_edt(~above)
    clearance = []
    for a, b in q.brief.edges:
        steps = int(np.ceil(norm(q.feet[a] - q.feet[b]) * 2)) + 1
        xy = np.rint(np.linspace(q.feet[a], q.feet[b], steps)).astype(int)
        d = samples[tuple(xy.T)]
        clearance.append(float(d.min()))
        intrude.append(bool((d <= 3).any()))
    p = Plan("workshop", seed, "elder", datum=z)
    shape(p, q, site.upper)
    foot = walking_field(p.strokes[0].field)
    contact = np.count_nonzero(nd.binary_dilation(foot, iterations=3) & trunk)
    area = np.count_nonzero(foot)
    first = norm(q.feet[1] - site.root)
    length = norm(q.feet[np.array(q.brief.edges)[:, 0]] - q.feet[np.array(q.brief.edges)[:, 1]])
    return dict(
        rating=q.components,
        displaced=int(sum(hit)),
        sockets=int(np.count_nonzero(hit)),
        aisles=int(sum(intrude)),
        nearest=round(min(clearance), 2),
        contact=int(contact),
        inside=int(np.count_nonzero(foot & trunk)),
        area=int(area),
        arm=round(float(norm(q.centers[1:].mean(0) - site.root)), 2),
        front=round(float(first), 2),
        length=round(float(length.mean()), 2),
        delta=round(float(np.mean(abs(length - q.brief.rest()))), 2),
        xy=q.feet.tolist(),
    )


def run(args):
    k, level = args
    tr, z = nursery(k)
    z += level
    w, site = materialize(tr, z)
    g = request(k)
    variants = dict(empty=site.empty(), disk=site.cylinder(), bark=site)
    # Match the crown term in two extra arms to split the effect of the field
    # at work height from the term for an upper-storey gable.
    a = site.empty()
    a.upper = site.upper
    variants["air"] = a
    a = site.cylinder()
    a.upper = site.upper
    variants["round"] = a
    res = dict(
        seed=k,
        z=z,
        origin=site.root.tolist(),
        area=int((site.trunk < 0).sum()),
        nodes=len(g.nodes) - 1,
        edges=len(g.edges),
    )
    radius = np.sqrt(res["area"] / np.pi)
    disk = np.hypot(X - site.root[0], Y - site.root[1]) <= radius
    actual = site.trunk < 0
    res["iou"] = round(float(np.sum(actual & disk) / np.sum(actual | disk)), 6)
    for name, guide in variants.items():
        q = Siting(g, guide, k).fit()
        res[name] = verify(site, w, q, k)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--level", type=int, nargs="+", default=[0, 72, 136])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for h in args.level:
            cases = [(i, h) for i in range(1, args.count + 1)]
            results = []
            for row in pool.map(run, cases):
                results.append(row)
                if row["seed"] % 10 == 0:
                    print(h, row["seed"], flush=True)
            (OUT / f"footing-{h}.json").write_text(
                json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
            )
