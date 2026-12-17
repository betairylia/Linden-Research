"""Illustrate gross trim, individual tether balance and the remaining family resemblance."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from linden.aerostat import OFF, RIGS, fly, load
from linden.courier import courier
from linden.tether import check
from linden.volume import BUILD, C

from .plates import ACCENT, GREEN, INK, MUTED, PAPER, write
from .regatta import OUT, freight
from .tensions import all_rows, compare

TMP = BUILD / "flight"
FRAMES = [
    (35, 0, 1),
    (67, 0, 1),
    (14, 0, 1),
    (8, 0, 0),
    (2, 1, 1),
    (22, 1, 0),
    (94, 1, 0),
    (72, 1, 1),
    (3, 2, 0),
    (21, 2, 0),
    (0, 2, 1),
    (49, 2, 1),
]
STYLES = ["双灯", "三灯", "锦鲤"]
ATLAS = [
    "lantern",
    "watch",
    "shoal",
    "observatory",
    "wings",
    "comet",
    "shore",
    "carmine",
    "koi",
    "ochre",
    "orchid",
    "violet",
]


def prepare(item):
    seed, style, case = item
    q = courier(seed)
    return fly(q, RIGS[style], freight(q)[case])


def shoot(i):
    item = FRAMES[i]
    scene = prepare(item)
    w = scene.model()
    im = w.image(20, 16, size=(836, 836), spp=10, mode="sun")
    im.save(TMP / f"{i}.png")
    if i in [0, 1, 4, 7, 8, 10]:
        w.image(19.0, 16.0, size=(1616, 1616), spp=22, mode="sun").save(
            OUT / f"{ATLAS[i]}.jpg", quality=96, subsampling=0
        )
    return i


def album():
    size = 596
    page = Image.new("RGB", (size * 4 + 170, size * 3 + 445), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 48, 58, "L I N D E N      /      甲 板 与 气 囊", 21, GREEN, True)
    write(d, 48, 129, "同一副龙骨规则，十二张货单", 51, INK, True)
    write(
        d, page.width - 46, 127, "节选     /     每行固定一种吊法，标注重货所在的方向", 27, MUTED, False, "rm"
    )
    for i, (seed, style, case) in enumerate(FRAMES):
        x = 48 + i % 4 * (size + 24)
        y = 194 + i // 4 * (size + 76)
        with Image.open(TMP / f"{i}.png") as im:
            page.paste(im.resize((size, size), Image.Resampling.LANCZOS), (x, y))
        write(d, x, y + size + 31, f"{STYLES[style]}     /     {seed:03d}", 25, GREEN, True)
        write(d, x + size, y + size + 31, "重货在船头" if case else "重货在船尾", 24, MUTED, False, "rm")
    page.save(OUT / "fleet.jpg", quality=94, subsampling=0)


def vessel(q, side):
    return fly(q, "twin", freight(q)[side])


def balance(seed=14):
    q = courier(seed)
    a, b = vessel(q, 0), vessel(q, 1)
    total = 646
    page = Image.new("RGB", (total * 3 + 148, total + 495), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 47, 49, "L I N D E N      /      重 量 改 变 轮 廓", 20, GREEN, True)
    write(d, 47, 115, "把同一批货从船尾移到船头", 49, INK, True)
    write(
        d, page.width - 47, 114, f"种子 {seed:03d}     /     货重为带舱船体质量的 81%", 25, MUTED, False, "rm"
    )
    labels = ["A    船尾装货", "B    货已移走，保留原来的吊装", "C    船头装货，重新算气囊"]
    pivot = 210.0
    span = 442.0
    shots = []
    for rig in (a, b):
        frame = (*OFF[:2] + C, pivot, span)
        shots.append(rig.model().image(0, 0, size=(total, total), frame=frame, spp=15, mode="sun"))
    for j in range(3):
        r = a if j < 2 else b
        body = r.ballast if j != 1 else a.rigging + load(q, freight(q)[1])
        x = 49 + j * (total + 25)
        y = 191
        page.paste(shots[0 if j < 2 else 1], (x, y))
        err = float(np.linalg.norm(body.center[:2] - r.lift.center[:2]))

        def px(u):
            return round(x + total * (0.5 + (u - C) / span))

        def py(z):
            return round(y + total * (0.5 + (pivot - z) / span))

        # The inset measures the horizontal displacement, and the two
        # markers show its projection on the length of the ship.
        left, right = px(body.center[0]), px(r.lift.center[0])
        h = y + total - 31
        d.line((x + 89, h, x + total - 89, h), fill="#9d9279", width=2)
        d.line((left, h, right, h), fill=INK, width=6)
        d.ellipse((left - 8, h - 8, left + 8, h + 8), fill=ACCENT)
        d.polygon([(right - 10, h - 24), (right + 10, h - 24), (right, h - 7)], fill=GREEN)
        crate = q.kit[0 if j == 0 else -1]["socket"]
        x1 = px(crate[0])
        y1 = py(crate[2] + 6.0)
        d.ellipse((x1 - 16, y1 - 16, x1 + 16, y1 + 16), outline="#ffffff", width=4)
        d.ellipse((x1 - 13, y1 - 13, x1 + 13, y1 + 13), outline=ACCENT, width=4)
        write(d, x, y + total + 35, labels[j], 27, INK, True)
        write(
            d,
            x,
            y + total + 86,
            f"重心与浮心的水平距离     {err:.2f} 格",
            26,
            ACCENT if err > 1 else GREEN,
            True,
        )
        v = [c.volume / 1.0e4 for c in r.cells]
        write(d, x, y + total + 130, f"气囊体积     左 {v[0]:.1f} 万     右 {v[1]:.1f} 万", 23, MUTED)
    y = page.height - 91
    d.line((49, y, page.width - 49, y), fill="#abc0b6", width=2)
    write(
        d,
        49,
        y + 41,
        "红圈标出货舱。下方横线投影出船身方向上的重心（红点）和浮心（绿三角）。三幅图的镜头与比例相同。",
        24,
        MUTED,
    )
    page.save(OUT / "cargo.jpg", quality=96, subsampling=0)


def tether(seed=1):
    q = courier(seed)
    total = 837
    page = Image.new("RGB", (2 * total + 127, total + 530), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 45, 45, "L I N D E N      /      一 只 气 囊 一 次 检 查", 20, GREEN, True)
    write(d, 45, 105, "整条船已经平了，每只气囊还会往哪边飘？", 47, INK, True)
    write(
        d,
        45,
        163,
        "左图从船舷找避开屋顶的吊点。右图允许伸出支架，让每组绳索的延长线交在对应气囊的净升力线上。",
        23,
        MUTED,
    )
    for j in range(2):
        r = fly(q, "trio", freight(q)[1], tied=bool(j))
        h = 209
        x = 48 + j * (total + 31)
        frame = (*OFF[:2] + C, 221.0, 481.0)
        shot = r.model().image(13, 9, size=(total, total), frame=frame, spp=17, mode="sun")
        page.paste(shot, (x, h))
        err = [check(c, snap=True) for c in r.cells]
        for cell, s in zip(r.cells, err):
            c = round(
                x
                + total / 2
                + total / 481.0 * np.dot([np.cos(np.deg2rad(13)), np.sin(np.deg2rad(13))], cell.place[:2] - C)
            )
            write(d, c, h + total + 35, f"{s:.4f}", 31, GREEN if s < 0.02 else ACCENT, True, "mm")
        write(d, x, h + total + 96, ["只管整船配平", "再平衡每一组绳索"][j], 30, INK, True)
        write(d, x, h + total + 147, f"整船的重心与浮心相隔 {r.arm:.2f} 格", 24, MUTED)
    y = page.height - 109
    d.line((48, y, page.width - 48, y), fill="#abc0b6", width=2)
    write(
        d,
        48,
        y + 38,
        "三列数字对应左、中、右气囊。将吊点取整后，仅允许绳子拉，剩余的力和力矩越接近零越好。",
        23,
        MUTED,
    )
    write(d, 48, y + 76, "同一条船、同样的货物。按静止且无风的情况估算，气囊视作刚体。", 23, MUTED)
    page.save(OUT / "tether.jpg", quality=96, subsampling=0)


def save():
    rows = all_rows(96)
    if len(rows) != 96:
        raise ValueError("Run studies.tensions first")
    details = dict(groups=compare(rows), cases=rows)
    (OUT / "experiments.json").write_text(json.dumps(details, separators=(",", ":")), encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=["album", "balance", "tether", "save"])
    ap.add_argument("--workers", type=int, default=4)
    opt = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    if opt.only is None or opt.only == "album":
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            print(list(pool.map(shoot, range(len(FRAMES)))))
        album()
    if opt.only is None or opt.only == "balance":
        balance()
    if opt.only is None or opt.only == "tether":
        tether()
    if opt.only is None or opt.only == "save":
        save()


if __name__ == "__main__":
    main()
