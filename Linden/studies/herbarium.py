"""Draw a winter and summer contact sheet at a single scale and camera."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from PIL import Image, ImageDraw
import numpy as np

from linden.volume import BUILD
from linden.habits import grow, SPECIES
from linden.foliage import drape, swatches
from linden.fig import Grove
from linden.cambium import fibers
from .plates import PLATES, PAPER, GREEN, MUTED, INK, write, frame

OUT = PLATES / "herbarium"
NAMES = dict(cedar="雪松", willow="垂柳", pine="风松", banyan="榕树", blossom="花树")
SHOT = (192, 192, 173, 421)


def specimen(kind, seed, write_bare=None):
    t = grow(seed, kind)
    w = fibers(t, root_scale=0.77)
    roots = Grove(t).paint(w) if kind == "banyan" else ()
    w.a[:, :, :4] = 0
    lab, n = w.components()
    bare = len(n) - 1
    del lab
    p = swatches(kind)
    if write_bare:
        write_bare(w, p)
    drape(w, t)
    lab, n = w.components()
    keep = n.argmax()
    loose = np.delete(n, keep)
    w.a[lab != keep] = 0
    del lab
    canopy = w.a >= 170
    xy = canopy.any(2)
    x, y = np.nonzero(xy)
    z = np.flatnonzero(canopy.any(axis=(0, 1)))
    edge = int(min(x.min(), y.min(), z.min(), 383 - x.max(), 383 - y.max(), 383 - z.max()))
    row = dict(
        seed=seed,
        habit=kind,
        joints=len(t.xyz),
        tips=len(t.tips),
        bare=bare,
        roots=len(roots),
        detached=int(loose.sum()),
        largest=int(loose.max()),
        wood=int(n[keep] - canopy.sum()),
        leaf=int(canopy.sum()),
        extent=[int(np.ptp(x) + 1), int(np.ptp(y) + 1), int(np.ptp(z) + 1)],
        low=int(z.min()),
        high=int(z.max()),
        margin=edge,
        projected=[int(canopy.any(axis=i).sum()) for i in range(3)],
    )
    return w, p, row


def one(item):
    k, i, views = item
    show = i <= views
    stem = f"{k}-{i:03}"

    def save_bare(w, p):
        w.image(p, 710, 17, 12, 9, frame=SHOT, mode="portrait").save(OUT / f"{stem}-bare.webp", quality=94)

    w, p, row = specimen(k, i, save_bare if show and i <= 3 else None)
    if show:
        w.image(p, 766, 17, 12, 12, frame=SHOT, mode="portrait").save(OUT / f"{stem}.webp", quality=94)
    (BUILD / "herbarium" / f"{stem}.json").write_text(json.dumps(row))
    return row


def poster():
    page = Image.new("RGB", (2300, 2690), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 60, 50, "L I N D E N       /       从 主 干 到 末 梢", 23, GREEN, True)
    write(d, 57, 117, "拿掉叶子，还能认出是哪一种树吗", 49, INK, True)
    write(d, 2235, 116, "五种生长习惯    /    相同镜头和比例", 24, MUTED, False, "rm")
    for j, label in enumerate(("001  枝干", "001  整株", "002", "003", "004")):
        write(d, 290 + j * 399, 207, label, 24, GREEN, True)
    for r, key in enumerate(SPECIES):
        y = 251 + r * 468
        write(d, 55, y + 174, NAMES[key], 36, INK, True)
        a, b = [
            ("主梢一直向上", "侧枝分层下探"),
            ("先向外分叉", "再垂下细枝"),
            ("主轴反复转向", "新梢横向铺开"),
            ("横枝再长小冠", "气根入地成柱"),
            ("疏枝往上举", "花簇露出空隙"),
        ][r]
        write(d, 55, y + 236, a, 24, MUTED)
        write(d, 55, y + 278, b, 24, MUTED)
        for j, i in enumerate(("001-bare", "001", "002", "003", "004")):
            frame(page, OUT / f"{key}-{i}.webp", (284 + j * 399, y + 22), (390, 390))
    write(
        d,
        59,
        2623,
        "左两列用同一棵树。每行固定生长规则，再换四个种子。名称描述形态，未按实测物种校准。",
        25,
        MUTED,
    )
    page.save(OUT / "habit.jpg", quality=95, subsampling=0)


def run(workers, count, views):
    OUT.mkdir(exist_ok=True)
    (BUILD / "herbarium").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as p:
        results = list(p.map(one, [(k, s, views) for s in range(1, count + 1) for k in SPECIES]))
    (OUT / "checks.json").write_text(json.dumps(results, separators=(",", ":")))
    if min(views, count) >= 4:
        poster()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--views", type=int, default=6)
    run(**vars(ap.parse_args()))
