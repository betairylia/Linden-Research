"""Grow words. Every view of a letter is the same unmasked 3-D plant."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, json

import numpy as np
from PIL import Image, ImageDraw

from linden.volume import ROOT, BUILD
from linden.arbor import Arbor
from linden.grammar import compile_grammar, Derivation, infer, outline, evaluate
from linden.palette import palette
from linden.topiary import glyph, similarity
from .conditional import WORDS
from .plates import write, INK, MUTED, PAPER, GREEN

OUT = ROOT / "plates" / "grove"
POSE = (192, 192, 181, 396)
COLORS = [
    "0a2631 0f3639 144946 1b6050 247756 329458 51b65f 77d66f ace986",
    "11232b 173136 1b4747 175952 147865 229475 3db782 74dd90 b2eda4",
    "152637 1b363f 234c45 306349 467c48 68a648 8bc552 b3db74 d5eea1",
    "09222c 123235 11413b 145a3c 207241 41904d 67b657 99d869 cfef97",
]


def colors(index=0):
    p = palette("lagoon")
    for j, c in enumerate(COLORS[(index * 3 + 2) % len(COLORS)].split(), 170):
        p[j] = (*bytes.fromhex(c), 255)
    return p


def label(i):
    return f"{i:02}-" + "".join(WORDS)[i]


def save(path, t):
    np.savez_compressed(
        path,
        slots=t.slots,
        parent=t.tree.parent,
        xyz=t.tree.xyz,
        radius=t.tree.radius,
        tips=t.tree.tips,
        sizes=t.sizes,
        seed=t.tree.seed,
        loss=t.loss,
    )


def load(path):
    with np.load(path) as f:
        tree = Arbor(f["xyz"], f["parent"], f["radius"], f["tips"], int(f["seed"]), "grammar")
        return Derivation(tree, f["sizes"], f["slots"], float(f["loss"]))


def plant(i):
    return load(OUT / (label(i) + ".npz"))


def grow(i, repeat, steps):
    code = label(i)
    seed = 31 + i + 101 * repeat
    goal = glyph(code[-1])
    states, stats = infer(goal, seed, steps, 0.76, "cool", 0.99, 0.31)
    winner = states["best"]
    save(BUILD / f"grove-{code}-{repeat}.npz", winner)
    summary = winner.measure()
    summary.update(
        seed=seed,
        repeat=repeat,
        start=stats["trace"][0][1],
        accepted=stats["accepted"],
        resized=stats["accepted_resize"],
        trace=[round(q[2], 2) for q in stats["trace"][::8]],
    )
    return i, summary


def paint(i, path=None, size=652, spp=15):
    code = label(i)
    if path is None:
        tree = plant(i)
    else:
        tree = load(path)
        save(OUT / (code + ".npz"), tree)
    w = tree.paint()
    stats = evaluate(w, glyph(code[-1]))
    elev = ((w.a >= 170) & (w.a < 180)).any(axis=1)
    stats.update(elevation=round(similarity(elev, outline()), 6))
    loc = np.column_stack(w.a.nonzero())
    stats["margin"] = int(min(loc.min(), 383 - loc.max()))
    _, area = w.components()
    stats["loose"] = int(area.sum() - area.max())
    del _
    for view, yaw, angle in [("top", 0, 90), ("front", 0, 5)]:
        src = w.image(colors(i), size, yaw, angle, spp, mode="portrait", frame=POSE)
        src.save(OUT / (code + "-" + view + ".webp"), quality=95)
    return stats


def board(indices, px=328):
    frame = Image.new("RGB", (len(indices) * px, px * 2), "white")
    for j, i in enumerate(indices):
        for k, view in enumerate(("front", "top")):
            im = Image.open(OUT / (label(i) + "-" + view + ".webp"))
            frame.paste(im.resize((px, px), Image.Resampling.LANCZOS), (j * px, k * px))
    return frame


def plates():
    x = 68
    step = 256
    w = step * 9 + x * 2
    h = step * 4 + 434
    img = Image.new("RGB", (w, h), PAPER)
    draw = ImageDraw.Draw(img)
    write(draw, x, 57, "L I N D E N    /    1 7      +      条 件 生 长", 26, GREEN, True)
    write(draw, x, 131, "先看树，再飞到树的上方", 59, INK, True)
    write(draw, w - x, 135, "每列是一棵树   ·   上排平视   /   下排俯视", 32, MUTED, False, "rm")
    y = 212
    for n, word in enumerate(WORDS):
        first = [0, len(WORDS[0])][n]
        idx = list(range(first, first + len(word)))
        board0 = board(idx, step)
        board(idx, 386).save(OUT / (word + ".jpg"), quality=97, subsampling=0)
        img.paste(board0, ((w - board0.width) // 2, y))
        y += board0.height + 76
    line = img.height - 91
    draw.line((x, line, w - x, line), fill="#b4c4bb", width=2)
    write(
        draw,
        x,
        line + 44,
        "每棵树从同一套分枝规则长出。字形只参与打分。细枝、根和叶片都保留在画面里。",
        28,
        MUTED,
    )
    img.save(OUT / "atlas.jpg", quality=96, subsampling=0)


def orchard(starts=12, steps=112000, workers=7):
    OUT.mkdir(parents=True, exist_ok=True)
    compile_grammar()
    count = len("".join(WORDS))
    trials = [[] for _ in range(count)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(grow, i, r, steps) for i in range(count) for r in range(starts)]
        for k, f in enumerate(as_completed(jobs), 1):
            i, row = f.result()
            trials[i].append(row)
            if k % starts == 0:
                print(k, len(jobs), flush=True)
        winners = []
        rendered = []
        for i, rows in enumerate(trials):
            rows.sort(key=lambda s: s["repeat"])
            best = min(rows, key=lambda s: s["loss"])
            path = BUILD / f"grove-{label(i)}-{best['repeat']}.npz"
            rendered.append(pool.submit(paint, i, path))
            winners.append(dict(id=label(i), **best))
        for i, f in enumerate(rendered):
            winners[i]["measured"] = f.result()
    log = dict(
        starts=starts,
        steps=steps,
        coefficients=dict(wood=0.99, habit=0.31, temp=0.76),
        winners=winners,
        trials=trials,
    )
    (OUT / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    plates()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--starts", type=int, default=12)
    ap.add_argument("--steps", type=int, default=112000)
    ap.add_argument("--workers", type=int, default=7)
    orchard(**vars(ap.parse_args()))
