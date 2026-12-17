"""Four controls from each site. Compare the walks as well as the silhouettes."""

from __future__ import annotations

import argparse
import json
import numpy as np
from PIL import Image, ImageDraw

from .transfer import OUT, captures, floor, INK, MUTED, GREEN, PAPER, PALE, BLUE, ORANGE, write


def distances():
    a, b = [json.loads((OUT / f"{name}.json").read_text()) for name in ["cargo", "retail"]]
    rows = []
    for i, j in zip(a, b, strict=True):
        assert i["seed"] == j["seed"]
        items = i["fuel"], j["repeat"], i["delivery"], j["local"]
        assert all(e["usable"] for e in items)
        rows.append([e["counter"] for e in items])
    return np.array(rows)


def panel(d, x, y, values, seed, caption, tint):
    side = 343
    a, b = values.T
    width = side / 260.0
    write(d, x, y + 24, caption, 27, tint, True)
    offset = x + 56
    top = y + 78
    baseline = top + side
    d.rectangle((offset, top, offset + side, baseline), PALE)
    for k in [0, 100, 200]:
        g = k * width
        d.line((offset + g, top, offset + g, baseline), "#d9ded9", width=2)
        d.line((offset, baseline - g, offset + side, baseline - g), "#d9ded9", width=2)
        write(d, offset - 10, baseline - g, str(k), 18, MUTED, False, "rm")
        write(d, offset + g, baseline + 20, str(k), 18, MUTED, False, "mm")
    d.line((offset, baseline, offset + side, top), "#8c949b", width=2)
    for i, (u, v) in enumerate(values):
        px = offset + u * width
        py = baseline - v * width
        d.ellipse((px - 4, py - 4, px + 4, py + 4), tint)
    for i in {seed - 1, 30}:
        u, v = values[i]
        px = offset + u * width
        py = baseline - v * width
        color = ORANGE if i == seed - 1 else INK
        d.ellipse((px - 9, py - 9, px + 9, py + 9), color, PALE, 2)
        sign = 1 if i == seed - 1 else -1
        write(d, px + sign * 13, py - 16, f"{i + 1:03}", 18, color, True, "lm" if sign == 1 else "rm")
    stat = x + 440
    write(d, stat, y + 107, "变近的店", 23, MUTED)
    write(d, stat, y + 167, f"{sum(b < a)} / {len(a)}", 36, tint, True)
    write(d, stat, y + 251, "平均变化", 23, MUTED)
    write(d, stat, y + 310, f"{(b - a).mean():+.1f} 步", 35, INK, True)


def poster(seed):
    img = Image.new("RGB", (2196, 1598), PAPER)
    d = ImageDraw.Draw(img)
    write(d, 56, 47, "L I N D E N        /        更 改 货 箱 用 途", 22, GREEN, True)
    write(d, 54, 117, "要把货从前台交给客人，房子得改多少", 47, INK, True)
    write(d, 2135, 113, f"前台 ② 到货箱 ⑦     /     铁匠铺 {seed:03}", 26, MUTED, False, "rm")
    keys = ["fuel", "repeat", "delivery", "local"]
    labels = ["原店 · 炉边燃料", "同用途 · 另抽布局", "新用途 · 整栋重长", "新用途 · 只挪货箱"]
    tints = [ORANGE, "#765480", BLUE, GREEN]
    q = distances()
    for j, key in enumerate(keys):
        m, view, cut = captures(seed, key)
        assert q[seed - 1, j] == m["counter"]
        x = 56 + j * 526
        write(d, x, 213, labels[j], 28, tints[j], True)
        write(d, x + 495, 213, f"{m['counter']} 步", 28, INK, True, "rm")
        image = floor(cut, m, "fuel" if j < 2 else "delivery")
        img.paste(image.resize((506, 405), Image.Resampling.LANCZOS), (x, 252))
        if j in (0, 1, 2):
            img.paste(view.resize((266, 266), Image.Resampling.LANCZOS), (x + 116, 668))
        else:
            write(d, x + 251, 747, "沿用左一的房子", 30, GREEN, True, "mm")
            write(d, x + 251, 800, "门、其余工位、屋顶、树都保留", 22, INK, False, "mm")
            write(d, x + 251, 849, "再确认所有站位和路径", 23, INK, False, "mm")
    d.line((56, 957, 2138, 957), "#acb8af", 2)
    for k in range(1, 4):
        panel(d, 65 + 699 * (k - 1), 989, q[:, [0, k]], seed, labels[k], tints[k])
    write(
        d, 56, 1519, "每点一家店。横轴是原来要走的步数，纵轴是变更后的步数。落在斜线下方就变近了。", 25, INK
    )
    write(d, 2138, 1519, "031 是反例，光挪箱子会更远。", 24, MUTED, False, "rm")
    img.save(OUT / "inplace.jpg", quality=95, subsampling=0)


def corner():
    a = json.loads((OUT / "aisles.json").read_text())
    q = a[30]
    img = Image.new("RGB", (2080, 1084), PAPER)
    d = ImageDraw.Draw(img)
    write(d, 54, 43, "L I N D E N        /        铁 匠 铺   0 3 1", 22, GREEN, True)
    write(d, 52, 114, "箱子挡了路，客人就得绕过水槽", 51, INK, True)
    write(d, 2022, 114, "平面、门和其他工位固定", 24, MUTED, False, "rm")
    for j, name in enumerate(["fuel", "local", "aisles"]):
        var = ["原店", "只顾交货路程", "留意原有通道"][j]
        tint = [MUTED, ORANGE, GREEN][j]
        x = 54 + j * 664
        write(d, x, 211, var, 30, tint, True)
        info, _, photo = captures(31, name)
        paths = info["walks"]
        if name == "fuel":
            original = len(paths[0]) - 1
        if j > 0:
            record = q["direct" if j == 1 else "aisles"]
            assert info["counter"] == record["counter"]
            assert original + record["extra"][0] == len(paths[0]) - 1
        panel = floor(photo, info, name)
        img.paste(panel.resize((644, 515), Image.Resampling.LANCZOS), (x, 258))
        for i, (label, value) in enumerate(
            [("前台 ② 至货箱 ⑦", info["counter"]), ("入口 ① 至前台 ②", len(paths[0]) - 1)]
        ):
            y = 832 + i * 55
            write(d, x, y, label, 25, INK)
            write(d, x + 621, y, str(value) + " 步", 31, tint, True, "rm")
    d.line((54, 954, 2020, 954), "#acb8af", 2)
    write(
        d,
        54,
        1011,
        "128 家店，合计 640 条原有路线。装好箱子再走一次，累计多走的步数从 1,528 降到 22。",
        27,
        INK,
    )
    img.save(OUT / "aisles.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=29)
    poster(ap.parse_args().seed)
    corner()
