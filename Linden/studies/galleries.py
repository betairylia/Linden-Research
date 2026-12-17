"""Follow the same 1,174 steps from landing to top desk in four projections."""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from linden.avenue.stair import inverse
from linden.ferry import WALKABLE
from linden.ink import Pens
from linden.passage import walk
from linden.traveller import costume
from linden.volume import BUILD, ROOT
from linden.world import World

from .bazaar import build, scheme, spec
from .plates import GREEN, INK, MUTED, PAPER, write
from .ports import serialize

WORK = BUILD / "cut"
OUT = ROOT / "plates" / "avenue"


def address(i=13):
    w = World(896)
    p = spec(i)
    d = build(p, w, [448, 448, 273])
    target = max(d.stalls, key=lambda x: x.stand[2])
    reach = walk(w, d.gates[0], materials=WALKABLE)
    idx, dist = reach.nearest(target.stand)
    if dist:
        raise ValueError("The desk is unreachable")
    path = reach.path(idx)
    return w, d, target, path


def marks(w, path, *, radius=1.63):
    p = Pens()
    a = w.banks[0].copy()
    a[3, :3] = [22, 138, 157]
    a[4, :3] = [101, 255, 231]
    bank = w.add(a)
    p.scatter(path + [0, 0, 0.86], radius, 3)
    p.scatter(path + [0, 0, 1.65], radius * 0.74, 4)
    p.draw(w, bank)


def radial_cut(w, d, row):
    """Remove the short side walls and the rising roof, never a flight."""
    mask = {}
    for key, a in w.tiles.items():
        x, y, z = key
        if (x, y) not in mask:
            offsets = np.indices((32, 32)).reshape(2, -1).T
            u, f, _ = inverse(row, offsets + [x * 32, y * 32] - d.o[:2])
            mask[x, y] = ((u > 2.8) & (u < row.length - 2.8) & (f > 0.07) & (f < 1.23)).reshape(32, 32)
        height = z * 32 + np.arange(32) - d.o[2]
        a[:, :, height > row.levels[-1] - 1.5] = 0
        keep = np.where(height <= 0.0, True, mask[x, y][:, :, None])
        a[~keep] = 0
        if y * 32 - d.o[1] < 0:
            a[:] = 0


def annotate(w, path):
    # The colored trace lies on top of the recorded contacts.
    marks(w, path)
    xyz, ink = costume(path[-1], [0.1, 1.0], 0)
    lo = xyz.min(0)
    a = np.zeros(xyz.max(0) - lo + 1, np.uint8)
    a[tuple((xyz - lo).T)] = ink
    w.stamp(a, lo, 0)


def photograph(spp=4):
    WORK.mkdir(exist_ok=True)
    w, d, target, path = address()
    row = scheme(d.plan, target.row)
    print("steps", len(path) - 1, "top", target.stand - d.o, flush=True)
    stage = w.copy()
    annotate(stage, path)
    radial_cut(stage, d, row)
    stage.image(-11, 14, size=(1240, 945), spp=spp, mode="sun", frame=(*(d.o + [10, 122, 65]), 216)).save(
        WORK / "slice.png"
    )
    w.image(31, 26, size=(850, 850), spp=spp, mode="sun").save(WORK / "house.png")
    f = d.stairs[0]
    arc = f.route(0) + d.o
    first = arc[15] + [0, 0, 15]
    scene = w.look(first, arc[126] + [0, 0, 13], 72, size=(990, 676), spp=spp, mode="sun")
    scene.save(WORK / "along.png")
    print("perspective", first, flush=True)
    for i, z in enumerate(f.floors):
        sw = w.copy()
        for k, tile in sw.tiles.items():
            h = np.arange(32) + k[2] * 32 - d.o[2]
            tile[:, :, (h > z + 16) | (h < z - (50 if i else 9))] = 0
        seg = path[(path[:, 2] - d.o[2] >= z - (50 if i else 0)) & (path[:, 2] - d.o[2] <= z + 16)]
        marks(sw, seg, radius=2.12)
        sw.image(-11, 68, size=(634, 489), spp=spp, mode="sun", frame=(*(d.o + [9, 122, z + 3]), 167)).save(
            WORK / f"floor{i}.png"
        )
    info = dict(origin=d.o, gate=d.gates[0], desk=target.stand, path=path)
    (OUT / "highest.json").write_text(json.dumps(info, default=serialize))


def plate():
    sheet = Image.new("RGB", (2584, 1856), PAPER)
    d = ImageDraw.Draw(sheet)
    write(d, 54, 43, "L I N D E N      /      合 欢 市       ×       013", 24, GREEN, True)
    write(d, 52, 107, "从桥头走到四楼书桌，1,174 步", 56, INK, True)
    write(d, 54, 174, "沿着青色的脚印走。上楼靠后窗，下一个楼梯口却在另一端，得先从店里绕回来。", 30, MUTED)

    def place(file, x, y, w, h):
        im = Image.open(WORK / (file + ".png"))
        sheet.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y))

    place("slice", 54, 224, 1220, 945)
    place("house", 1291, 224, 640, 640)
    place("along", 1946, 224, 584, 402)
    write(d, 1950, 679, "抬头看第一段楼梯", 34, INK, True)
    write(d, 1950, 742, "视点从脚下往上抬了 15 格。", 26, MUTED)
    write(d, 1950, 785, "扶手沿着梯级走，外墙越来越弯。", 26, MUTED)
    write(d, 1294, 945, "到达楼层，高度与站位要同时对上", 38, INK, True)
    write(d, 1294, 1017, "每张小图只留地面和矮墙，能看见桌椅、楼梯洞和通道的位置。", 28, MUTED)
    write(d, 1294, 1068, "顶层的路线绕到了书桌右侧。书桌前那个小人身高 18 格。", 28, MUTED)
    write(d, 1294, 1123, "所有路径都在完整建筑里测量，画完路线才拿开墙壁。", 26, GREEN, True)
    for i, caption in enumerate(
        ["一楼   ·   绕过水槽", "二楼   ·   经过长凳", "三楼   ·   绕过陈列架", "四楼   ·   停在书桌前"]
    ):
        x = 54 + 622 * i
        place(f"floor{i}", x, 1228, 605, 463)
        write(d, x + 2, 1743, caption, 31, INK, True)
    sheet.save(OUT / "fourth-floor.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--spp", type=int, default=3)
    a = arg.parse_args()
    photograph(a.spp)
    plate()
