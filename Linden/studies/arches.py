"""Paired structural ablation. No green shoot or pad moves between load cases."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageDraw

from linden.crown.arch import BASE, draw, experiment, solve
from linden.volume import BUILD

from .plates import GREEN, INK, MUTED, PAPER, PLATES, frame, write

OUT = PLATES / "seasons"
RAW = BUILD / "arches"
GOALS = ("equal", "water", "mixed", "weight")


def run(seed):
    plant = experiment(seed)
    options = solve(plant)
    greens = plant[1].draw(scale=1.08, tassels=0.117)
    rows = []
    for (side, mode), (radius, state, data) in options.items():
        if mode == "mixed":
            w = draw(plant, options, side, mode, greens=greens, check=data)
            comp = w.pieces()
            data.update(occupied=int(comp[:, 0].sum()), loose=int(comp[1:, 0].sum()))
            del w
        rows.append(data)
    (RAW / f"{seed}.json").write_text(json.dumps(rows))
    return rows


def snaps(task):
    seed, side = task
    a = experiment(seed)
    q = solve(a)
    for k in ("tree", *GOALS):
        tree = k == "tree"
        mode = "mixed" if tree else k
        w = draw(a, q, side, mode, bare=not tree, tint=not tree)
        shot = (*BASE[:2], 330, 756) if tree else (*BASE[:2], 188, 594)
        w.image(10, 10, size=(1120, 1120) if tree else (968, 756), frame=shot, spp=12, mode="sun").save(
            OUT / f"arch-{seed}-{side}-{k}.webp", quality=96
        )


def poster(seed, rows):
    data = {(r["side"], r["method"]): r for r in rows if r["seed"] == seed}
    page = Image.new("RGB", (2430, 2788), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 60, 51, "L I N D E N       /       长 在 一 起 的 两 棵 树", 24, GREEN, True)
    write(d, 57, 124, "把同一座小楼从左枝搬到右枝", 56, INK, True)
    write(d, 2360, 128, "保留两边的托盘和树冠   ·   枝架木材总量固定", 28, MUTED, anchor="rm")
    for j in range(2):
        x = 56 + 1168 * j
        frame(page, OUT / f"arch-{seed}-{j}-tree.webp", (x, 212), (1149, 1149))
    write(d, 58, 1436, "拿掉树冠看枝架", 39, INK, True)
    write(d, 479, 1438, "同一根枝条的着色，表示半径相对于起始值的变化。", 24, MUTED)
    for i, c in enumerate(
        "253650 30537c 4377a3 6a9fb7 aacfd0 ebe9c7 ffc571 f38e40 dd522f af2a33 6b1527".split()
    ):
        x = 1631 + i * 63
        d.rectangle([x, 1410, x + 64, 1438], fill="#" + c)
    for x, t in [(1632, "变细"), (1968, "起始粗细"), (2304, "增粗")]:
        write(d, x, 1468, t, 22, MUTED, anchor="mm")
    for i, (mode, caption) in enumerate(zip(GOALS, ("初始粗细", "只管输水", "兼顾树冠和小楼", "只管承重"))):
        x = 56 + i * 584
        write(d, x, 1556, caption, 29, GREEN, True)
        for j in range(2):
            y = 1604 + j * 532
            row = data[j * 2 - 1, mode]
            frame(page, OUT / f"arch-{seed}-{j}-{mode}.webp", (x, y), (566, 442))
            write(d, x, y + 477, f"托点下沉 {row['sag']:.3f} 格", 24, INK)
            ratio = row["water"] / data[j * 2 - 1, "equal"]["water"]
            write(d, x + 555, y + 478, f"输水损耗 {ratio:.2f} 倍", 23, MUTED, anchor="rm")
    write(
        d,
        59,
        2729,
        f"种子 {seed:03d}。上排照片采用兼顾两者的方案。下沉是相对单位的估计，输水损耗以同一枝架的初始值为 1。",
        24,
        MUTED,
    )
    page.save(OUT / f"arch-{seed:03d}.jpg", quality=95, subsampling=0)


def main(n, workers, photos, resume):
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    ids = list(range(1, n + 1))
    with ProcessPoolExecutor(workers) as pool:
        for group in pool.map(run, [i for i in ids if not resume or not (RAW / f"{i}.json").is_file()]):
            for a in group:
                if a["method"] == "mixed" and (a["guard"] or a["loose"]):
                    print(a)
    rows = [q for i in ids for q in json.loads((RAW / f"{i}.json").read_text())]
    (OUT / "arches.json").write_text(json.dumps(rows, separators=(",", ":")))
    if photos:
        with ProcessPoolExecutor(min(3, workers)) as p:
            list(p.map(snaps, [(i, s) for i in photos for s in (0, 1)]))
        for i in photos:
            poster(i, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--photos", type=int, nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    main(**vars(ap.parse_args()))
