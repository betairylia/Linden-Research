"""Present a paired observation experiment alongside the measured scores."""

from __future__ import annotations
import json
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw
from .plates import write, PLATES, INK, GREEN, PAPER, MUTED
from .orchard import POSE, colors
from .conditional import TRIALS, targets, describe
from linden.grammar import infer

FOLDER = PLATES / "conditional"


def sample(row):
    label = row["label"]
    target, front = targets(row["character"])
    method, t, wood, habit = TRIALS[label]
    states, stats = infer(target, row["seed"], row["steps"], t, method, wood, habit, front)
    views = ["start", "best"] if label == "cool" else ["best"]
    for state in views:
        name = label if state == "best" else "start"
        model = states[state]
        expected = row["model"] if state == "best" else row["start"]
        assert describe(model, target, front) == expected
        w = model.paint()
        for lens, pitch in (("front", 5), ("top", 90)):
            im = w.image(colors(0), 828, 0.0, pitch, 17, frame=POSE, mode="portrait")
            im.save(FOLDER / f"{name}-{lens}.webp", quality=96)
    return stats["seed"]


def board():
    rows = json.loads((FOLDER / "results.json").read_text())
    summary = json.loads((FOLDER / "summary.json").read_text())
    average = summary["paired"]["cool-branches"]["side"]["mean"]
    # Choose a middle case by side improvement, independent of the top score.
    groups = {n: {i["label"]: i for i in rows if i["seed"] == n} for n in set(i["seed"] for i in rows)}
    seed = min(
        groups,
        key=lambda n: abs(
            groups[n]["cool"]["model"]["side"] - groups[n]["branches"]["model"]["side"] - average
        ),
    )
    g = groups[seed]
    names = ["start", "draw", "greedy", "branches", "cool"]
    titles = ["同一起点", "整棵重抽", "只保留改善", "暂时放开侧影", "再加侧影目标"]
    with ProcessPoolExecutor(5) as pool:
        assert all(n == seed for n in list(pool.map(sample, [g[n] for n in names[1:]])))
    tile = 373
    img = Image.new("RGB", (5 * tile + 4 * 22 + 130, tile * 2 + 424), PAPER)
    d = ImageDraw.Draw(img)
    write(d, 65, 53, f"L I N D E N     /     {seed:03}      +      两 个 视 角", 23, GREEN, True)
    write(d, 65, 127, "把相同的树交给不同的规则", 51, INK, True)
    write(d, img.width - 65, 130, "每列两张图是同一棵树   ·   48,000 次提案", 24, MUTED, False, "rm")
    for j, (name, title) in enumerate(zip(names, titles)):
        x = 65 + j * (tile + 22)
        write(d, x, 213, title, 30, INK, True)
        for i, lens in enumerate(("front", "top")):
            original = Image.open(FOLDER / f"{name}-{lens}.webp")
            img.paste(original.resize((tile, tile), Image.Resampling.LANCZOS), (x, 255 + (tile + 7) * i))
        stats = g["cool"]["start"] if name == "start" else g[name]["model"]
        a, b = stats["side"], stats["whole"]
        write(d, x, 255 + tile * 2 + 50, f"侧影 {a:.0%}     俯视 {b:.0%}", 25, GREEN, True)
    y = img.height - 80
    d.line((65, y, img.width - 65, y), fill="#aec7bc", width=2)
    write(
        d,
        65,
        y + 36,
        "侧影只量叶片，俯视包含树干和根。最后两列都用退火搜索，唯一差别是有没有要求侧面也接近一张树冠草图。",
        24,
        MUTED,
    )
    img.save(FOLDER / "variants.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    board()
