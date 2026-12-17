"""Inspect motion at the hinge and placement beside a protected tree."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from linden.boarding import cruise
from linden.docking import PIVOT, reserve
from linden.volume import BUILD
from linden.world import World

from .aerostat import prepare
from .berths import fit
from .plates import ACCENT, GREEN, INK, MUTED, PAPER, write
from .regatta import OUT


def board():
    # Deliberately show the joints in isolation, without the rock underneath.
    chosen = prepare((35, 0, 1))
    moor = reserve(chosen, runs=[86])
    world = World(1152)
    moor.install(world)
    stages = [0.0, 0.39, 0.795, 1.0]
    t = len(stages)
    actors, poses = cruise(moor, world, np.ones(t), stages, np.linspace(0.15, 2.8, t))
    camera = np.tile([56.0, 18.0, *PIVOT + [0, 2, 46], 229.0], (t, 1))
    k = 642
    with TemporaryDirectory(dir=BUILD) as folder:
        file = Path(folder) / "r.rgb"
        world.track(file, camera, actors=actors, poses=poses, size=(k, k), spp=14, mode="sun")
        data = np.fromfile(file, np.uint8).reshape(t, k, k, 3)
    page = Image.new("RGB", (k * t + 166, k + 383), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 45, 48, "L I N D E N      /      登 船 机 构", 22, GREEN, True)
    write(d, 45, 108, "跳板放平以后，钟楼才放行", 50, INK, True)
    write(d, page.width - 45, 110, "零件特写    /    省略下方地基与岸边地形", 26, MUTED, False, "rm")
    for j, (label, text) in enumerate(
        [
            ("收起", "升降栏杆挡住候船区的出口"),
            ("放桥", "绳索放长，跳板绕底部转轴转动"),
            ("接住", "最外一块踏板和船舷相邻，栏杆仍关闭"),
            ("放行", "栏杆升高，路线接进甲板"),
        ]
    ):
        x = 45 + j * (k + 25)
        page.paste(Image.fromarray(data[j]), (x, 179))
        write(d, x, k + 222, label, 29, INK, True)
        write(d, x, k + 269, text, 24, MUTED)
    write(
        d,
        45,
        k + 338,
        "画面使用连续转动。游戏栅格按每半度一次取样，另查桥面、栏杆与拉索经过的全部位置。",
        24,
        GREEN,
    )
    page.save(OUT / "gate.jpg", quality=96, subsampling=0)


def compare(seed=35):
    old, after, data = fit(seed)
    before = reserve(after.vehicle.flight)
    pictures = []
    for dock in (before, after):
        w = old.copy()
        dock.arrive(w, t=1.0, strict=False)
        k = 870
        images = []
        for yaw, pitch in [(0.0, 90.0), (49.0, 19.0)]:
            img = w.image(yaw, pitch, size=(k, k), mode="sun", spp=11, frame=(532, 305, 291, 652))
            images.append(img)
        pictures.append(images)
    page = Image.new("RGB", (2 * k + 133, 2 * k + 421), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 48, 49, "L I N D E N      /      进 港 空 间", 22, GREEN, True)
    write(d, 48, 109, "留住雪松，延长登船桥", 49, INK, True)
    write(d, page.width - 48, 110, f"泊位 {seed:03d}     /     两排镜头都固定", 25, MUTED, False, "rm")
    for j, frames in enumerate(pictures):
        x = 48 + j * (k + 35)
        lead = "原位置" if j == 0 else "重新选跨度"
        g = after if j == 1 else before
        v = after.tries[0]["count"] if j == 0 else after.tries[-1]["count"]
        write(d, x, 205, f"{lead}    /    跳板 {g.board.run} 格", 30, INK, True)
        write(d, x + k, 205, f"侵入 {v:,} 格", 30, ACCENT if v else GREEN, True, "rm")
        for i, im in enumerate(frames):
            page.paste(im, (x, 246 + i * (k + 26)))
    h = page.height - 115
    d.line((48, h, page.width - 48, h), fill="#abc0b6", width=2)
    write(
        d,
        48,
        h + 41,
        "侵入量按滑向泊位的整段行程统计，包含一格余量。左图允许相交以显示起始方案，右图沿原来的轴线改变跨度。",
        23,
        MUTED,
    )
    write(d, 48, h + 80, "树和码头单独布置，以便测相对位置。试验台没有地基和海面。", 23, MUTED)
    page.save(OUT / "arrival.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    board()
    compare()
