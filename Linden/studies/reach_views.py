"""Hold the actual camera and both endpoints when comparing canopy training."""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from linden.lookout import Survey, guide
from linden.twins import pair

from .bridges import OUT
from .plates import ACCENT, GREEN, INK, MUTED, PAPER, frame, write

CASES = [("deck", "沿原树架桥", None), ("train", "给行人让路", 0.0), ("eyes", "再让出一部分视线", 1.6)]


def series(i, which, shots, spp):
    orig = pair(i)
    street, _ = orig.road()
    survey = Survey(orig, street)
    positions = [survey.angles[which * survey.steps + j] for j in shots]
    for key, _, light in CASES:
        model = orig if light is None else guide(orig, street, light=light)[0]
        run = model.design(street)
        best = orig.design(street).search(2)
        choice = run.trial(best.sites)
        w, tags, r = model.install(run, choice)
        print(i, key, r["reached"])
        name = OUT / f"view{i:03}-{which}-{key}"
        w.image(14, 21, size=(840, 504), spp=spp).save(str(name) + ".webp", quality=95)
        for k, (a, b, *view) in enumerate(positions):
            w.image(a, b, size=(860, 580), spp=spp, frame=view).save(f"{name}-{k}.webp", quality=96)


def page(i, which, shots, spp, cache=False):
    if not cache:
        series(i, which, shots, spp)
    raw = OUT / "views.json"
    target = OUT.parents[1] / "build" / "bridges" / f"walk{i:03}.json"
    data = json.loads(raw.read_text())[i] if raw.exists() else json.loads(target.read_text())
    page = Image.new("RGB", (2368, 1736), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 50, 45, "L I N D E N        /        街 上 的 视 线", 21, GREEN, True)
    write(d, 48, 113, "走过拐角，什么时候能看清这栋屋", 51, INK, True)
    write(
        d, 2314, 115, f"{i:03}    —    {i + 128:03}      /      桥两端和相机位置固定", 26, MUTED, False, "rm"
    )
    dims = [(52, 493), (560, 574), (1149, 574), (1738, 574)]
    for (x, w), title in zip(dims, ["桥和两岸", "远处", "转弯时", "门前"]):
        write(d, x, 207, title, 23, GREEN, True)
    for j, (k, label, _) in enumerate(CASES):
        x0 = 52
        y = 244 + j * 453
        stem = OUT / f"view{i:03}-{which}-{k}"
        write(d, x0, y + 24, label, 28, INK, True)
        write(
            d,
            x0 + 493,
            y + 23,
            "双向走通" if data[k]["reached"] else "未走通",
            23,
            GREEN if data[k]["reached"] else ACCENT,
            True,
            "rm",
        )
        frame(page, str(stem) + ".webp", (x0, y + 62), (493, 295))
        value = np.array(data[k]["views"]["house"]["fraction"][which])
        write(d, x0, y + 395, f"11 个视点平均可见 {value.mean():.1%}", 23, MUTED)
        for c, idx in enumerate(shots):
            x, w = dims[c + 1]
            draw = ImageDraw.Draw(page)
            write(draw, x + w, y + 25, f"{value[idx]:.1%}", 27, INK, True, "rm")
            frame(page, f"{stem}-{c}.webp", (x, y + 54), (w, 387))
    d.line((52, 1630, 2313, 1630), width=2, fill="#b8c6bf")
    write(
        d,
        53,
        1668,
        "百分比按相同视角下单独渲染这栋屋时的投影面积计算。第一行即使道路受阻，也在同一组坐标上取样。",
        24,
        MUTED,
    )
    page.save(OUT / f"sight{i:03}-{which}.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--which", type=int, default=1)
    p.add_argument("--shots", type=int, nargs=3, default=[1, 6, 9])
    p.add_argument("--spp", type=int, default=14)
    p.add_argument("--cache", action="store_true")
    a = p.parse_args()
    page(a.seed, a.which, a.shots, a.spp, a.cache)
