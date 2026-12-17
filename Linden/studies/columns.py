"""Which root is doing the work? The full model and a color-coded exposed view."""

from __future__ import annotations

import argparse
import json
import numpy as np
from PIL import Image, ImageDraw

from linden.volume import Canvas
from linden.habits import grow
from linden.fig import Grove, pillar
from linden.lantern import lantern, braces
from linden.training import GrowAround
from linden.foliage import swatches
from linden.cambium import fibers
from .plates import PAPER, INK, MUTED, GREEN, write, frame
from .bearings import OUT

BROWN = "#6b4834"
AQUA = "#06787d"
RED = "#c34f32"
COLORS = (BROWN, AQUA, RED)
FR = (192, 192, 167, 428)


def cut(g, h, choice):
    t = g.tree
    pal = swatches("banyan", h.theme)
    w = fibers(t, root_scale=0.79)
    # Expose the structure in a low contrast bark tone. Color by birth
    # group only. Lengths, profiles and attachment points are unchanged.
    w.a[w.a > 0] = 210
    pal[210] = [180, 193, 190, 255]
    w.a[..., :75][w.a[..., :75] > 0] = 211
    pal[211] = [137, 95, 65, 255]
    for j, i in enumerate(choice.roots):
        other = Canvas()
        pillar(other, g.sites[i], t.seed)
        v = other.a != 0
        w.a[v] = 212 + j
        pal[212 + j] = ([16, 152, 159, 255], [244, 98, 50, 255])[j]
    braces(w, t, choice.place)
    sl = h.extent(choice.place.loc)
    np.copyto(w.a[sl], h.part, where=h.part != 0)
    w.a[:, :, :4] = 0
    return w, pal


def shoot(seed):
    g = Grove(grow(seed, "banyan"))
    h = lantern(seed, clean_foliage=True)
    method = GrowAround(g, h)
    report = []
    for j, side in enumerate((-1, 1)):
        (w, fresh, r), info = method.fit(side)
        key = f"{seed:03}-{j}"
        w.image(swatches("banyan", h.theme), 1030, 6, 9, 18, frame=FR, mode="portrait").save(
            OUT / f"support-{key}.webp", quality=96
        )
        bones, pal = cut(fresh, h, r)
        bones.image(pal, 1030, 6, 9, 18, frame=FR, mode="portrait").save(
            OUT / f"under-{key}.webp", quality=96
        )
        p = info["result"]
        p.update(
            foot=[fresh.tree.xyz[0].round(2).tolist()]
            + [fresh.sites[i].foot.round(2).tolist() for i in r.roots]
        )
        report.append(p)
    (OUT / f"plate-{seed:03}.json").write_text(json.dumps(report, indent=1))
    return report


def plate(seed, cache=False):
    report = json.loads((OUT / f"plate-{seed:03}.json").read_text()) if cache else shoot(seed)
    page = Image.new("RGB", (2062, 1784), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 51, 44, "L I N D E N        /        树 的 支 撑", 23, GREEN, True)
    write(d, 48, 106, "房子换一边，哪些气根会长成柱子", 51, INK, True)
    write(d, 2010, 112, f"榕树 {seed:03}   /   同一棵起始树和同一栋屋", 24, MUTED, False, "rm")
    write(d, 51, 199, "留出树屋的位置", 26, GREEN, True)
    write(d, 768, 199, "拿掉树叶和悬空的细根", 26, GREEN, True)
    write(d, 1504, 199, "三处支撑各托住多少", 26, GREEN, True)
    for j, r in enumerate(report):
        y = 243 + 707 * j
        box = 677
        for c, name in enumerate(("support", "under")):
            frame(page, OUT / f"{name}-{seed:03}-{j}.webp", (51 + c * 711, y), (box, box))
        x = 1499
        write(d, x, y + 53, ["A   左侧", "B   右侧"][j], 32, GREEN, True)
        v = np.array(r["vertical"])
        share = v / v.sum()
        for i, color in enumerate(COLORS):
            top = y + 139 + i * 127
            write(d, x, top, ["主干", "青色支柱", "橘色支柱"][i], 28, color, True)
            write(d, x + 472, top, f"{share[i]:.1%}", 36, color, True, "rm")
            d.rounded_rectangle((x, top + 37, x + 472, top + 67), 5, "#dce3de")
            d.rounded_rectangle((x, top + 37, x + round(472 * share[i]), top + 67), 5, color)
        write(d, x, y + 540, "承重点平均下沉", 24, MUTED)
        write(d, x + 472, y + 540, f"{r['down']:.2f} 格", 30, INK, True, "rm")
        write(d, x, y + 612, f"枝端平均让开 {r['motion']['avg_move']:.1f} 格", 24, MUTED)
    d.line((51, 1671, 2012, 1671), "#a6b3ad", 2)
    write(
        d,
        51,
        1721,
        "百分比包含树和屋的自重，按地面三处竖直反力估算。支柱从已有侧枝落地。颜色用来认位置。",
        25,
        INK,
    )
    page.save(OUT / "columns.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--cache", action="store_true")
    plate(**vars(ap.parse_args()))
