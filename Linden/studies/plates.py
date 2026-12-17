"""Contact sheets for procedural model renders. The original frames stay available."""

from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont

from linden.volume import ROOT

PAPER = "#f6f2e9"
INK = "#122e36"
MUTED = "#536969"
ACCENT = "#ab442b"
GREEN = "#145951"
FONT = Path("C:/Windows/Fonts")
PLATES = ROOT / "plates"


def font(size, bold=False):
    paths = [
        FONT / ("msyhbd.ttc" if bold else "msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    return ImageFont.truetype(str(next(p for p in paths if p.exists())), size)


def write(d, x, y, s, size=26, color=INK, bold=False, anchor="lm"):
    d.text((x, y), s, fill=color, font=font(size, bold), anchor=anchor)


def frame(image, path, xy, size):
    with Image.open(path) as src:
        image.paste(src.convert("RGB").resize(size, Image.Resampling.LANCZOS), xy)


def lever():
    from .lever import material

    out = PLATES / "support"
    data = json.loads((out / "lever.json").read_text(encoding="utf-8"))
    width = 520
    page = Image.new("RGB", (3 * width + 164, 2 * width + 500), PAPER)
    draw = ImageDraw.Draw(page)
    write(draw, 52, 46, "L I N D E N     /     0 8 8      +      承 重 试 验", 20, GREEN, True)
    write(draw, 52, 108, "把同一栋房子往外推 46 格", 50, INK, True)
    write(draw, 52, 165, "颜色反映各处承重的吃力程度。红色超过试验阈值，浅灰色树枝在测量范围外。", 24, MUTED)
    pal = material()
    x0 = page.width - 482
    for i in range(13):
        x = x0 + i * 31
        draw.rectangle((x, 87, x + 30, 110), fill=tuple(pal[221 + i, :3]))
    for i, label in [(0, "轻"), (9, "1.0"), (12, "重")]:
        x = x0 + i * 31 + 15
        write(draw, x, 136, label, 21, MUTED, False, "mm")
    notes = [
        ("close", "原位置", "树干承担整栋房子"),
        ("away", "向外平移 46 格", "重量相同，力臂变长"),
        ("braced", "外移后增加落地柱", "5 处跨度过大，落地柱分担 76.6%"),
        ("heavy", "回到原位置，加重到 4 倍", "建筑外形和树干粗细都固定"),
        ("rings", "允许树干增粗", "半径最多增加 36%，仍然超线"),
        ("built", "再加一根落地柱", "落地柱分担 20.7% 的重量"),
    ]
    for j, (key, name, hint) in enumerate(notes):
        x = 51 + j % 3 * (width + 31)
        y = 210 + j // 3 * (width + 106)
        frame(page, out / (key + ".webp"), (x, y), (width, width))
        val = data[key]["final"]["peak"]
        write(draw, x + 20, y + 29, chr(65 + j), 23, GREEN, True)
        write(draw, x + width - 19, y + 30, f"{val:.3f}", 29, ACCENT if val > 1 else GREEN, True, "rm")
        write(draw, x, y + width + 31, name, 27, INK, True)
        write(draw, x, y + width + 69, hint, 21, MUTED)
    y = page.height - 64
    draw.line((53, y, page.width - 53, y), fill="#acb7b3", width=2)
    write(
        draw,
        52,
        y + 30,
        "六张图采用相同的视角、比例和树木骨架。右上角是轴向荷载与弯矩合成的最大相对值，1.0 为试验阈值。",
        21,
        MUTED,
    )
    page.save(PLATES / "lever.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    lever()
