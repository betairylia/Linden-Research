"""A coastal formation in three stages with measured seats under its towers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw
import json
import numpy as np

from linden.citadel import settlement
from linden.littoral import coast
from linden.palette import palette
from linden.volume import BUILD
from .plates import PAPER, INK, MUTED, GREEN, write
from .ride import OUT

NAMES = dict(headland="岬角", pillars="离岸岩柱", arc="海蚀拱", double="双洞")
EXAMPLES = (5, 2, 15, 4)
ANGLE = (16, 18)


def draw_map(shore, row):
    # Elevation, actual voids below the shelf and the section of each tower.
    height = shore.height.astype(float)
    s = np.clip(height / 168, 0, 1)
    pal = np.array([[98, 148, 162], [206, 206, 179], [194, 183, 152], [127, 142, 116], [61, 101, 88]])
    t = s * 3 + 1
    band = 1 + (s * 3).astype(int)
    left = np.minimum(3, band)
    c = pal[left] * (1 - t[..., None] + left[..., None]) + pal[left + 1] * (t[..., None] - left[..., None])
    c[height == 0] = [224, 237, 237]
    c[(height == 0) & (shore.sea > 0)] = [163, 202, 209]
    x, y = np.gradient(height)
    c *= np.clip(1 - 0.05 * x + 0.03 * y, 0.63, 1.25)[..., None]
    edges = (height > 19) & (height % 12 == 0)
    c[edges] *= 0.85
    obj = Image.fromarray(np.clip(c[:, ::-1].transpose(1, 0, 2), 0, 255).astype("u1")).resize(
        (1152, 1152), Image.Resampling.BICUBIC
    )
    d = ImageDraw.Draw(obj)
    for k, p in enumerate(row["chosen"]):
        x, y = p["xy"]
        x *= 3
        y = (383 - y) * 3
        r = p["radius"] * 3
        d.ellipse((x - r, y - r, x + r, y + r), fill=None, width=8, outline="#ffecb4")
        d.ellipse((x - 22, y - 22, x + 22, y + 22), fill="#882a1a", outline="#ffe6b3", width=4)
    x, y = row["x"] * 3, (383 - row["y"]) * 3
    d.rectangle((x - 41, y - 37, x + 41, y + 37), fill="#136d7d", outline="#fdf6df", width=6)
    d.rectangle((x + row["side"] * 90 - 11, y - 18, x + row["side"] * 90 + 11, y + 18), fill="#136d7d")
    return obj


def case(seed):
    folder = BUILD / "coast"
    row = json.loads((OUT.parent / "harbour.json").read_text())[seed - 1]
    if not (folder / f"{seed}-3.png").exists():
        for i, flags in enumerate([(False, False), (True, True)]):
            a = coast(seed, jointed=flags[0], weather=flags[1])
            if i:
                draw_map(a, row).save(folder / f"{seed}-2.png")
            # Match geometry, not shading from embedded seam pigments.
            if not i:
                for layer in [140, 150]:
                    a.canvas.a[(a.canvas.a >= layer) & (a.canvas.a < layer + 10)] = layer + 4
            a.canvas.image(
                palette("lagoon"), (726, 594), *ANGLE, 13, mode="portrait", frame=(192, 192, 88, 351)
            ).save(folder / f"{seed}-{i}.png")
        b = settlement(seed)
        b.canvas.image(palette(b.plan.theme), 816, *ANGLE, 15, mode="portrait").save(folder / f"{seed}-3.png")
    return row


def main(workers=2):
    OUT.mkdir(exist_ok=True)
    (BUILD / "coast").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(case, EXAMPLES))
    x0 = 46
    w = 538
    step = 493
    page = Image.new("RGB", (2225, step * 4 + 353), PAPER)
    d = ImageDraw.Draw(page)
    write(d, x0, 44, "L I N D E N      /      海 岸", 21, GREEN, True)
    write(d, x0, 108, "读出悬崖上的落脚点", 48, INK, True)
    write(
        d,
        page.width - 46,
        114,
        "同一排使用同一份原生岩体     /     前两幅同角度同尺度",
        25,
        MUTED,
        False,
        "rm",
    )
    for i, t in enumerate(["岩脊和孔洞", "裂隙、风化与崩落", "台地和井道", "盖房，通到码头"]):
        write(d, [x0, 609, 1180, 1656][i], 194, t, 28, INK, True)
    for j, row in enumerate(data):
        seed = row["seed"]
        y = 236 + step * j
        for i, (x, a, h) in enumerate([(46, w, 441), (609, w, 441), (1180, 441, 441), (1656, 518, 518)]):
            with Image.open(BUILD / "coast" / f"{seed}-{i}.png") as f:
                if i == 3:
                    a = h = 466
                page.paste(f.resize((a, h), Image.Resampling.LANCZOS), (x, y))
        write(d, 66, y + 33, f"{seed:03}   /   " + NAMES[row["family"]], 23, INK, True)
        write(d, 1198, y + 415, f"{len(row['chosen'])} 个主落脚点", 21, INK, True)
    y = page.height - 103
    d.line((x0, y, page.width - x0, y), fill="#aabbb9", width=2)
    write(
        d,
        x0,
        y + 46,
        "白圈是主塔的半径，红点是选中的支点。蓝色标出轿厢和配重。没有房屋时，岩拱、窄缝和台地就已存在。",
        25,
        INK,
    )
    page.save(OUT / "coast.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    main(**vars(ap.parse_args()))
