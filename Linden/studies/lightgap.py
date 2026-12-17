"""Does the crown consistently respond to the side of a neighbouring viaduct?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from linden.crown.arcade import crossroad
from linden.crown.grain import bark
from linden.crown.light import Gaps, Sun
from linden.crown.petiole import foliage, swatches
from linden.crown.relief import Relief, occupied
from linden.crown.seasons import Season
from linden.volume import BUILD
from linden.world import World

from .plates import GREEN, INK, MUTED, PAPER, PLATES, frame, write

OUT = PLATES / "seasons"
RAW = BUILD / "arcades"
ORIGIN = np.array([768, 768, 32])
MODES = ("raw", "light", "space", "both")
KEYS = ("自由生长", "只看桥影", "只摸边界", "桥影与边界")
LEVEL = 15


@lru_cache(maxsize=2)
def site(side):
    w = crossroad(ORIGIN, side, 1536)
    cell = occupied(w, 4)
    return w, Relief.cells(cell, 4), cell * 4 + 1.5


def grow(seed, mode, side):
    _, b, o = site(side)
    sun = Sun(o if mode in ("light", "both") else None, pitch=4)
    block = b if mode in ("space", "both") else None
    s = Season(seed, ground=float(ORIGIN[2]), sun=sun, gaps=Gaps(block)).start(ORIGIN)
    s.run(LEVEL)
    return s.ramify(3), block


def contact(w, bridge):
    hits = [tile[bridge.tiles[k] != 0] for k, tile in w.tiles.items() if k in bridge.tiles]
    common = np.concatenate(hits) % 256 if hits else np.zeros(0)
    return int(np.count_nonzero(common)), int(np.count_nonzero((common >= 160) & (common < 170)))


def draw(seed, side, mode, check=True):
    bridge, b, o = site(side)
    r, block = grow(seed, mode, side)
    t = r.tree
    w = World(bridge.size)
    w.add(swatches("linden"))
    foliage(r, block=block).draw(w)
    bark(t, block=block).draw(w)
    count, brown = contact(w, bridge)
    tips = t.xyz[t.tips][r.fresh]
    stem = t.xyz[:, 2] - ORIGIN[2]
    center = 0 if not len(tips) else (tips[:, 0] - ORIGIN[0]).mean()
    central = (stem > 180) & (stem <= 370)
    num = int(np.count_nonzero(central & (t.xyz[:, 0] * side > ORIGIN[0] * side)))
    limbs = int(central.sum())
    report = dict(
        seed=seed,
        side=side,
        mode=mode,
        **r.brief(),
        green=len(tips),
        offset=round(float(-center * side), 3),
        inner=num,
        band=limbs,
        hits=count,
        wood_hits=brown,
    )
    if check:
        pieces = w.pieces()
        report.update(loose=int(pieces[1:, 0].sum()), volume=int(pieces[:, 0].sum()))
    return w, report


def frame_site(seed, side, mode):
    bridge, _, _ = site(side)
    w, r = draw(seed, side, mode, check=False)
    for k, t in bridge.tiles.items():
        if k in w.tiles:
            np.copyto(w.tiles[k], t, where=t != 0)
        else:
            w.tiles[k] = t
    return w, r


def shot(item):
    seed, side, mode = item
    w, r = frame_site(*item)
    w.image(6, 10, size=(864, 850), spp=11, frame=(*ORIGIN[:2], 329, 774), mode="sun").save(
        OUT / f"light-{seed}-{side}-{mode}.webp", quality=96
    )
    return r


def task(item):
    seed, side, mode = item
    _, r = draw(*item)
    (RAW / f"{seed}-{side}-{mode}.json").write_text(json.dumps(r))
    return r


def poster(seed):
    page = Image.new("RGB", (2536, 1712), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 62, 52, "L I N D E N       /       一 棵 树 和 一 座 桥", 26, GREEN, True)
    write(d, 59, 124, "只换高架桥的位置，树冠会往哪长", 52, INK, True)
    write(d, 2470, 129, f"种子 {seed:03d}   ·   主干出生位置、相机与生长季数固定", 26, MUTED, anchor="rm")
    data = json.loads((OUT / "light.json").read_text())
    wid = 592
    for j, mode in enumerate(MODES):
        x = 65 + (wid + 12) * j
        write(d, x, 226, KEYS[j], 30, GREEN, True)
        for i, side in enumerate([-1, 1]):
            y = 267 + i * 660
            row = next(q for q in data if (q["seed"], q["side"], q["mode"]) == (seed, side, mode))
            frame(page, OUT / f"light-{seed}-{side}-{mode}.webp", (x, y), (wid, 582))
            dx = -row["offset"] * side
            label = f"芽尖中心{'向右' if dx > 0 else '向左'} {abs(dx):.0f} 格"
            write(d, x + 4, y + 617, label, 24, INK)
            write(d, x + wid - 8, y + 617, f"相交 {row['hits']:,} 格", 24, MUTED, anchor="rm")
    write(
        d,
        64,
        1648,
        "左列先长树再放桥。中间两列分别开遮光和避障。最后一列两者都开。相交按落到同一个体素的两种实体计数。",
        25,
        MUTED,
    )
    page.save(OUT / f"light-{seed:03d}.jpg", quality=95, subsampling=0)


def main(workers, n, photos, resume):
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(i, s, m) for i in range(1, n + 1) for s in [-1, 1] for m in MODES]
    with ProcessPoolExecutor(workers) as pool:
        todo = tasks if not resume else [q for q in tasks if not (RAW / ("%d-%d-%s.json" % q)).exists()]
        for r in pool.map(task, todo):
            if (r["mode"] == "both" and r["hits"]) or r["loose"]:
                print(r)
    data = [json.loads((RAW / ("%d-%d-%s.json" % q)).read_text()) for q in tasks]
    (OUT / "light.json").write_text(json.dumps(data, separators=(",", ":")))
    for mode in MODES:
        group = [q for q in data if q["mode"] == mode]
        delta = np.mean(np.array([q["offset"] for q in group]).reshape(-1, 2), axis=1)
        print(
            mode,
            "shift",
            np.median(delta),
            int((delta > 0.05).sum()),
            "any hits",
            sum(q["hits"] > 0 for q in group),
            "median",
            np.median([q["hits"] for q in group]),
            "tip count",
            np.median([q["green"] for q in group]),
        )
    if photos:
        with ProcessPoolExecutor(min(workers, 4)) as pool:
            list(pool.map(shot, [q for q in tasks if q[0] in photos]))
        for seed in photos:
            poster(seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--photos", type=int, nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    main(**vars(ap.parse_args()))
