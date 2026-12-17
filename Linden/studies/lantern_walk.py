"""Two walks at dusk with exactly the same camera."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from .bridges import OUT, TMP
from .plates import GREEN, INK, MUTED, PAPER, frame, write

if __name__ == "__main__":
    trial = json.loads((TMP / "light000.json").read_text())
    (OUT / "lights000.json").write_text(json.dumps(trial, indent=2))
    page = Image.new("RGB", (2234, 1320), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 50, 50, "L I N D E N      /      桥 上 的 灯", 22, GREEN, True)
    write(d, 47, 114, "远处看得见门，近处照得见路", 51, INK, True)
    write(d, 2185, 118, "083   —   053      /      入口两侧、门洞和门灯一起测量", 24, MUTED, False, "rm")
    for j, (name, label) in enumerate([("tall", "两侧立灯"), ("low", "弯道内收低")]):
        row = trial[name]
        y = 216 + j * 507
        ratio = np.mean(np.array(row["seen"]) / row["target"])
        portion = np.sum(row["lamps"]) / row["pixels"]
        write(d, 50, y, label, 33, GREEN, True)
        write(
            d,
            2185,
            y,
            f"入口平均可见  {ratio:.1%}        桥灯占画面  {portion:.2%}        板面亮度  {row['mean']:.1f}",
            25,
            INK,
            True,
            "rm",
        )
        for n, k in enumerate([0, 1, 2]):
            frame(page, OUT / f"lights000-{name}-0-{k}.webp", (50 + n * 718, y + 45), (700, 440))
    d.line((49, 1233, 2184, 1233), fill="#bbc4ba", width=2)
    write(
        d,
        50,
        1270,
        "每组从两端共取 18 个视点拍门，再朝脚下拍 18 次。亮度只量两组都能看见的同一片木板，以显示图像的 0 到 255 表示。",
        23,
        MUTED,
    )
    page.save(OUT / "lights.jpg", quality=96, subsampling=0)
