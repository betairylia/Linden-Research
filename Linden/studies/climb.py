"""Measure how many formerly visible lights are eclipsed by growth.

All treatments start on the same dated scene. Entries and passenger space
stay protected across all treatments. The 'free' leaders choose terminal
nodes; the other treatments navigate to those same nodes with different costs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from linden.assemble import generate, Study
from linden.design import HABITATS as METHODS
from linden.hoist import passengers
from linden.palette import palette
from linden.vine import train
from linden.volume import ROOT


def count_lights(b, views=(22, -54, 138), size=512):
    stats = []
    for yaw in views:
        result = np.asarray(
            b.canvas.image(
                palette(b.plan.theme), size, yaw, 19, 1, mode="materials", frame=(192, 192, 171, 509)
            )
        )
        lit = (result[:, :, 1] >= 128) & (result[:, :, 1] <= 132)
        covered = result[:, :, 0] >= 235
        stats.append(
            dict(yaw=yaw, light=int(lit.sum()), eclipsed=int((lit & covered).sum()), ivy=int(covered.sum()))
        )
    return stats


def crop_vines(base, xyz, ink, target):
    """Retain a connected prefix at the same voxel budget in every treatment.

    Start at contacts, prefer the woody skeleton, then shoots and petals.
    The traversal consults no window tag, viewing angle or image. A cheap
    edge to an earlier voxel is retained for every nonroot selected voxel.
    """
    if len(xyz) == target:
        return xyz, ink
    touches = np.zeros(len(xyz), bool)
    for axis in range(3):
        for step in (-1, 1):
            u = xyz.copy()
            u[:, axis] = np.clip(u[:, axis] + step, 0, base.shape[axis] - 1)
            touches |= base[tuple(u.T)] != 0
    i, j = cKDTree(xyz).query_pairs(1.001, output_type="ndarray").T
    roots = np.flatnonzero(touches)
    node = len(xyz)
    src = np.r_[i, j, np.full(len(roots), node)]
    dst = np.r_[j, i, roots]
    cost = np.where(ink[dst] <= 238, 0.065, np.where(ink[dst] < 245, 1.0, 1.41))
    g = csr_matrix((cost, (src, dst)), shape=(node + 1, node + 1))
    d = dijkstra(g, directed=True, indices=node)[:node]
    if not np.isfinite(d).all():
        raise ValueError("component without contact")
    order = np.argsort(d, kind="stable")[:target]
    return xyz[order], ink[order]


def trial(name, k, folder, frames):
    site = {"perch": "elder", "crag": "tide"}.get(name, "knoll")
    b = generate(name, k, site, Study(crops=False))
    source = b.canvas.a.copy()
    stock = ("rose", "rain", "ivy", "gold")[(k + METHODS.index(name)) % 4]
    result = dict(method=name, seed=k, stock=stock)
    targets = None
    samples = {}
    for mode in ("free", "near", "outlook"):
        b.canvas.a[:] = source
        train(b, stock, roots=3, branches=5, protect=False if mode == "free" else mode, targets=targets)
        stats = b.details["vines"]
        if targets is None:
            targets = stats["targets"]
        assert result.get("free", stats)["sources"] == stats["sources"]
        assert stats["portal_after"] == 0
        if mode != "free":
            assert stats["windows_after"] == 0
        stats["light"] = count_lights(b)
        xyz = np.column_stack(np.nonzero(b.canvas.a >= 235))
        samples[mode] = (xyz, b.canvas.a[tuple(xyz.T)])
        assert [i["light"] for i in result.get("free", stats)["light"]] == [
            i["light"] for i in stats["light"]
        ]
        stats["mixed"] = sum(a["building"] > 0 and (a["rock"] > 0 or a["bark"] > 0) for a in stats["arcs"])
        stats["on_tree"] = sum(a["bark"] for a in stats["arcs"])
        stats["on_rock"] = sum(a["rock"] for a in stats["arcs"])
        stats["on_house"] = sum(a["building"] for a in stats["arcs"])
        stats["realized"] = len(stats.pop("arcs"))
        stats["goals"] = sum(map(len, targets))
        stats.pop("targets")
        if b.details.get("lift"):
            stats["access"] = [r["connected"] for r in passengers(b)]
        result[mode] = stats
        if k <= frames:

            def render(key):
                b.canvas.image(palette(b.plan.theme), 650, 22, 19, 14).save(
                    folder / f"{name}-{k}-{key}.webp", quality=93
                )

            render(mode)
            if mode == "outlook":
                b.canvas.a[:] = source
                render("host")
    target = min(len(pts) for pts, _ in samples.values())
    result["matched"] = target
    for mode, (pts, ink) in samples.items():
        chosen, inks = crop_vines(source, pts, ink, target)
        b.canvas.a[:] = source
        b.canvas.a[tuple(chosen.T)] = inks
        assert (b.canvas.a >= 235).sum() == target
        result[mode]["same_volume"] = count_lights(b)
    return result


def run(workers=4, count=6, frames=2, folder=ROOT / "plates" / "vines"):
    folder = ROOT / folder
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LINDEN_THREADS", "4")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(trial, m, i, folder, frames) for i in range(1, count + 1) for m in METHODS]
        rows = []
        for work in tasks:
            row = work.result()
            info = row["outlook"]
            print(
                row["method"],
                row["seed"],
                info["goals"],
                info["realized"],
                info["spread"],
                info["mixed"],
                info.get("access"),
                flush=True,
            )
            rows.append(row)
    (folder / "light.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--folder", type=Path, default=ROOT / "plates" / "vines")
    run(**vars(p.parse_args()))
