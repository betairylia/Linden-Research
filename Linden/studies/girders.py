"""Turn the six load cases into curves drawn on the same vertical scale."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from linden.twins import pair

from .bridges import OUT
from .plates import ACCENT, GREEN, INK, MUTED, PAPER, frame, write


def scan():
    a = pair(0)
    t, _ = a.road()
    v = a.design(t)
    choices = [v.trial(), v.trial([6]), v.search(), v.search(2)]
    items = []
    for i, q in enumerate(choices):
        w, banks, test = a.install(v, q)
        stem = f"span{i}"
        if i == 3:
            w.image(9, 13, size=(1970, 1010), spp=21, frame=(470, 453, 218, 433)).save(
                OUT / "walk.webp", quality=96
            )
            w.look(
                t.at(t.length - 102, 0, 16.5), t.at(t.length + 1, 0, 34), 63, size=(1270, 998), spp=28
            ).save(OUT / "bend.webp", quality=96)
        # Pull back the foliage only for the structural views.
        for tile in w.tiles.values():
            code = tile & 255
            tile[(code >= 170) & (code < 190)] = 0
        for palette in w.banks[:-1]:
            palette[160:170, :3] = [132, 155, 148]
        # Distinguish below-deck root support from both trees.
        pat = w.banks[-1]
        pat[160:170, :3] = [16, 130, 129]
        w.image(6, 10, size=(802, 433), spp=12, frame=(474, 490, 219, 431)).save(
            OUT / (stem + ".webp"), quality=95
        )
        items.append(
            dict(
                **q.summary(),
                profile=q.curve.round(5).tolist(),
                both=test["reached"],
                steps=[r["steps"] for r in test["routes"]],
            )
        )
    doc = dict(
        samples=v.s.round(5).tolist(),
        loads=v.passengers.tolist(),
        mass=round(v.mass, 4),
        budget=v.budget,
        variants=items,
    )
    (OUT / "span.json").write_text(json.dumps(doc, separators=(",", ":")))
    return doc


def curves(d, x, y, profile, stations, loc, box):
    w, h = box
    left = x + 35
    width = w - 51
    length = max(stations)
    at = lambda s: left + int(s * width / length)
    level = lambda v: y + round(h * (0.05 + v / 14.0))
    for s in loc:
        px = at(s)
        d.line((px, level(0), px, level(12.8)), fill="#5c938c", width=2)
        d.polygon([(px - 7, y - 1), (px + 7, y - 1), (px, y + 9)], fill=GREEN)
    for u in [0, 6, 12]:
        height = level(u)
        d.line((left, height, left + width, height), fill="#c6cdc9", width=2)
        write(d, left - 9, height, str(u), 17, MUTED, False, "rm")
    samples = np.asarray(profile)
    peak = np.unravel_index(np.argmax(samples), samples.shape)
    for i, row in enumerate(samples.T):
        line = [(at(s), level(t)) for s, t in zip(stations, row)]
        d.line(line, width=2, fill="#b2b9b4", joint="curve")
    d.line(
        [(at(s), level(t)) for s, t in zip(stations, samples[:, peak[1]])],
        fill=ACCENT,
        width=4,
        joint="curve",
    )
    px = at(stations[peak[0]])
    py = level(samples[peak])
    d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=ACCENT)
    for u, s, a in [(0, "左岸", "lm"), (length, "右岸", "rm")]:
        write(d, at(u), y + h + 12, s, 18, MUTED, False, a)


def plate(cache=False):
    data = json.loads((OUT / "span.json").read_text()) if cache else scan()
    page = Image.new("RGB", (2208, 1604), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 54, 46, "L I N D E N       /       榕 树 的 桥", 23, GREEN, True)
    write(d, 52, 114, "支点应该落在哪里", 52, INK, True)
    write(d, 2155, 119, "083   —   053      /      桥长约 464 格，落差 41 格", 26, MUTED, False, "rm")
    frame(page, OUT / "walk.webp", (52, 174), (1264, 648))
    frame(page, OUT / "bend.webp", (1333, 174), (823, 648))
    write(d, 53, 858, "两端各接到两处分叉，桥上选五处放同一份货物，逐次重算整棵树的形变。", 23, MUTED)
    write(d, 1334, 858, "沿桥转过最后一道弯，右边塔楼的钟面露了出来。", 23, MUTED)
    width = 513
    for j, (r, label) in enumerate(
        zip(data["variants"], ["两岸支撑", "正中间加一根", "偏左加一根", "同样的柱材分成两根"])
    ):
        x = 52 + j * 530
        write(d, x, 934, label, 27, INK, True)
        write(d, x + width - 4, 934, f"{r['max_sag']:.2f} 格", 28, ACCENT, True, "rm")
        frame(page, OUT / f"span{j}.webp", (x, 971), (width, 277))
        curves(d, x, 1274, r["profile"], data["samples"], r["positions"], (width, 181))
    y = 1517
    d.line((52, y, 2153, y), fill="#bdc8c0", width=2)
    write(
        d,
        53,
        y + 39,
        "纵轴向下表示下沉。灰色为各次试验，橙色为下沉最大的一次，绿色竖线标出根柱。数值来自小形变模型，只用于比较游戏布局。",
        23,
        MUTED,
    )
    page.save(OUT / "loads.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    plate()
