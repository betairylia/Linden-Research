"""Repeated tree controls and paired winter/summer volumes."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from linden.crown.grain import bark
from linden.crown.petiole import foliage, swatches
from linden.crown.seasons import KINDS, Season
from linden.volume import BUILD
from linden.world import World

from .plates import GREEN, INK, MUTED, PAPER, PLATES, frame, write

OUT = PLATES / "seasons"
RAW = BUILD / "seasons"
NAMES = ["椴树", "高柏", "金合欢", "海风树", "花樱"]
ROOT = np.array([1024, 1024, 32])
VIEW = (1024, 1024, 430, 1012)


def grow(seed, kind):
    s = Season(seed, kind=kind).start()
    s.run(17)
    return s.ramify()


def specimen(seed, kind, show=None):
    r = grow(seed, kind)
    w = World(2048)
    w.add(swatches(kind))
    pen = bark(r.tree)
    pen.draw(w, 0, ROOT)
    skeleton = w.pieces()
    if show:
        show(w, "wood")
    leaf = foliage(r, tassels=0.145 if kind == "coast" else 0.0)
    leaf.draw(w, 0, ROOT)
    pen.draw(w, 0, ROOT)
    components = w.pieces()
    if show:
        show(w, "full")
    return (
        w,
        r,
        dict(
            seed=seed,
            kind=kind,
            **r.brief(),
            green=int(r.fresh.sum()),
            volume=int(components[:, 0].sum()),
            wood=int(skeleton[:, 0].sum()),
            clearance=int(components[:, 4].min() - ROOT[2]),
            loose=int(components[1:, 0].sum()),
            detached=int(skeleton[1:, 0].sum()),
        ),
    )


def one(task):
    seed, kind, views = task
    key = f"{kind}-{seed:03d}"

    def render(w, part):
        if part == "wood" and seed > 2:
            return
        w.image(20, 9, size=(840, 840), frame=VIEW, spp=9, mode="sun").save(
            OUT / f"{key}-{part}.webp", quality=95
        )

    _, _, data = specimen(seed, kind, render if seed <= views else None)
    (RAW / f"{key}.json").write_text(json.dumps(data))
    return data


def poster():
    page = Image.new("RGB", (2588, 2700), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 58, 53, "L I N D E N       /       同 一 粒 种 子", 24, GREEN, True)
    write(d, 55, 125, "一颗顶芽长过二十一个生长季", 52, INK, True)
    write(d, 2532, 126, "前两列是同一棵树    ·    所有树采用相同视角与比例", 26, MUTED, anchor="rm")
    for i, s in enumerate(("001  枝干", "001  整株", "002", "003", "004")):
        write(d, 188 + i * 470, 213, s, 26, GREEN, True)
    for i, kind in enumerate(KINDS):
        y = 249 + i * 470
        write(d, 96, y + 226, NAMES[i], 31, INK, True, "mm")
        for j, (seed, part) in enumerate([(1, "wood"), (1, "full"), (2, "full"), (3, "full"), (4, "full")]):
            frame(page, OUT / f"{kind}-{seed:03d}-{part}.webp", (183 + j * 470, y), (460, 460))
    write(
        d,
        58,
        2648,
        "每列共用种子，横向只换种子。每行有各自的分叉角度、顶芽优势、向上趋势和风。树名描述轮廓，未作物种标定。",
        24,
        MUTED,
    )
    page.save(OUT / "seasons.jpg", quality=95, subsampling=0)


def main(count, workers, views, resume):
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    keys = [(i, k, views) for i in range(1, count + 1) for k in KINDS]
    tasks = keys
    if resume:
        tasks = [q for q in keys if not (RAW / f"{q[1]}-{q[0]:03d}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(one, tasks):
            if row["loose"] or row["detached"] or row["clearance"] < -4:
                print(row)
    data = [json.loads((RAW / f"{k}-{i:03d}.json").read_text()) for i, k, _ in keys]
    (OUT / "checks.json").write_text(json.dumps(data, separators=(",", ":")))
    if min(count, views) >= 4:
        poster()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--views", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    main(**vars(ap.parse_args()))
