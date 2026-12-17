"""Curate comparison prints from the exported volumes and their measured paths."""

import json
from PIL import Image, ImageDraw, ImageFont
from run import ROOT, PREVIEW, OUT, render

PAPER = "#f9f6ec"
INK = "#174537"


def font(size, bold=False):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)


def sites(quality):
    # Same seed, method, job and camera in all four panels.
    width = 800
    plate = Image.new("RGB", (2 * width + 36, 2 * width + 36), PAPER)
    for i, key in enumerate(("tree", "flower", "cliff", "cave")):
        name = f"growth-{key}-smith-3"
        if quality:
            render(name, 1200, 18, tag="-print")
        file = PREVIEW / (name + ("-print" if quality else "") + ".png")
        image = Image.open(file).resize((width, width), Image.Resampling.LANCZOS)
        plate.paste(image, (12 + i % 2 * (width + 12), 12 + i // 2 * (width + 12)))
    plate.save(ROOT / "sites.jpg", quality=96, subsampling=0)


def pairs():
    for method, seed in [("search", 1), ("growth", 3)]:
        names = [f"{method}-tree-{job}-{seed}" for job in ("smith", "rush")]
        rows = [json.loads((OUT / (n + ".json")).read_text(encoding="utf8")) for n in names]
        pods = [p for r in rows for p in r["layout"]["pods"]]
        x = min([p["x"] - p["r"] - 10 for p in pods] + [110])
        x1 = max([p["x"] + p["r"] + 10 for p in pods] + [146])
        y = max(p["y"] + p["r"] + 10 for p in pods)
        size = max(x1 - x, y - 6, 143)
        left = max(0, min(256 - size, (x + x1 - size) / 2))
        crop = tuple(round(4 * d) for d in (left, 250 - size, left + size, 250))
        card = Image.new("RGB", (1480, 882), PAPER)
        pen = ImageDraw.Draw(card)
        title = "全局搜索" if method == "search" else "分枝生长"
        pen.text((32, 16), f"锻炉到铁砧    /    {title} · 种子 {seed}", font=font(29, True), fill=INK)
        for col, row in enumerate(rows):
            tile = (
                Image.open(PREVIEW / (row["id"] + "-plan.png"))
                .crop(crop)
                .resize((700, 700), Image.Resampling.NEAREST)
            )
            x = 30 + col * 720
            card.paste(tile, (x, 76))
            label = "加急" if col else "平日"
            n = row["workflow"][1]["steps"]
            pen.text((x, 790), f"{label}   ·   {n} 步", font=font(31, True), fill=INK)
            loc = row["places"]
            s = "同室" if loc["anvil"]["pod"] == loc["forge"]["pod"] else "跨房间"
            pen.text(
                (x, 840),
                f"{s}    /    往返权重 {row['workflow'][1]['weight']}    /    {len(row['layout']['pods'])} 间房",
                font=font(21),
                fill="#52665d",
            )
        card.save(ROOT / (method + "-pair.png"))


if __name__ == "__main__":
    import sys

    pairs()
    sites("--print" in sys.argv)
