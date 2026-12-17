"""A matched plate of the two ways up the same shop."""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from linden.avenue.delivery import load, rebuild
from linden.avenue.ruler import scheme
from linden.world import World

from .galleries import OUT, WORK, annotate, marks, radial_cut
from .plates import GREEN, INK, MUTED, PAPER, write
from .ports import serialize
from .switchback import compare, original


def images(world, d, old, flight, spp, key):
    path = compare(world, d, old, flight, trace=True)
    floors = flight.floors
    steps = len(path) - 1
    bulk = load(world)
    print(key, steps, bulk, flush=True)
    view = world.copy()
    annotate(view, path)
    radial_cut(view, d, scheme(d.plan, flight.row.id))
    # Orient toward the tall shop so that both ends of the pair are visible.
    view.image(-11, 10, size=(1072, 818), spp=spp, mode="sun", frame=(*(d.o + [10, 122, 65]), 212)).save(
        WORK / f"view-{key}.png"
    )
    for j, h in enumerate(floors):
        v = world.copy()
        low = floors[max(0, j - 1)]
        for k, tile in v.tiles.items():
            z = np.arange(32) + k[2] * 32 - d.o[2]
            tile[:, :, (z > h + 10) | (z < low - 4)] = 0
        hit = (path[:, 2] - d.o[2] >= low) & (path[:, 2] - d.o[2] <= h + 10)
        marks(v, path[hit], radius=1.86)
        v.image(-12, 74, size=(540, 382), spp=spp, mode="sun", frame=(*(d.o + [9, 122, h + 0.5]), 165)).save(
            WORK / f"deck-{key}-{j}.png"
        )
    return dict(steps=steps, path=path, **bulk)


def pairs(spp=6):
    WORK.mkdir(exist_ok=True, parents=True)
    w, d, f = original(13)
    alt = World(w.size)
    new = rebuild(d, alt, f, 5)
    for a, b in zip(d.stalls, new.stalls, strict=True):
        assert np.array_equal(a.stand, b.stand)
        assert np.array_equal(a.socket, b.socket)
        assert b.check(alt) == (0, True)
    rows = [images(w, d, d, f, spp, 0), images(alt, new, d, f, spp, 1)]
    (OUT / "steps.json").write_text(json.dumps(rows, default=serialize))


def compose():
    a, b = json.loads((OUT / "steps.json").read_text())
    sheet = Image.new("RGB", (2272, 1790), PAPER)
    d = ImageDraw.Draw(sheet)
    write(d, 52, 47, "L I N D E N    /    合 欢 市       ×       013", 23, GREEN, True)
    write(d, 50, 112, "同一个桥头，同一张书桌，改一段楼梯能省多少路", 54, INK, True)
    write(
        d,
        52,
        183,
        f"两跑并排，后窗外推 5 格。少走 {a['steps'] - b['steps']} 步，全街估重增加 {(b['weight'] / a['weight'] - 1):.1%}。六件家具都留在原位。",
        30,
        MUTED,
    )
    for i, case in enumerate([a, b]):
        x = 52 + 1096 * i
        write(d, x, 270, ("每层穿过店铺" if i == 0 else "上完一层直接掉头"), 35, GREEN, True)
        write(d, x + 1072, 269, f"{case['steps']:,} 步", 35, INK, True, anchor="rm")
        sheet.paste(Image.open(WORK / f"view-{i}.png"), (x, 314))
    for j, label in enumerate(["一楼", "二楼", "三楼", "四楼"]):
        x = 52 + j * 548
        key = j // 2
        floor = j % 2 + 1
        image = Image.open(WORK / f"deck-{key}-{floor}.png")
        sheet.paste(image.resize((524, 371), Image.Resampling.LANCZOS), (x, 1180))
        write(d, x, 1600, ["二楼", "三楼"][floor - 1], 32, GREEN, True)
    write(
        d,
        52,
        1682,
        "青线标出从桥头到顶楼的最短路。斜着看时楼板会遮住一截楼梯，下排从上往下看同两层。",
        28,
        INK,
    )
    write(
        d,
        52,
        1738,
        "两种路线都经过成品检查。右边的楼梯仍能到达长凳和陈列架，直接上楼时不再经过它们。",
        26,
        MUTED,
    )
    sheet.save(OUT / "switchback.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--spp", type=int, default=8)
    args = cli.parse_args()
    if args.spp:
        pairs(args.spp)
    compose()
