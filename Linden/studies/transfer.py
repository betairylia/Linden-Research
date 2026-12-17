"""Illustrate one link intervention, including paths walked on the final solids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from linden.volume import BUILD
from linden.palette import palette
from .cargo import scene, get_distances, contract
from .footing import OUT
from .plates import write, PAPER, INK, MUTED, GREEN

ORANGE = "#cc482b"
BLUE = "#007586"
PALE = "#fefdf9"
MAIN = "#293537"
MARK = "#f6d884"
COOL = "#a8efe6"
LABELS = ["门", "前台", "铁砧", "锻炉", "鼓风机", "水槽", "货箱"]
ORDERS = ("fuel", "delivery")


def captures(seed, order):
    filename = BUILD / "cargo" / f"large{seed}-{order}"
    filename.parent.mkdir(parents=True, exist_ok=True)
    meta = Path(str(filename) + ".json")
    if not meta.exists():
        if order in ("local", "aisles"):
            from linden.remodel import relocate

            b = relocate(scene(seed, "fuel"), contract("delivery"), 6, screen=192 if order == "aisles" else 0)
        elif order == "repeat":
            from linden.workshop import workshop

            b = workshop(seed, graph=contract("fuel"), attempt=1, paths=True)
        else:
            b = scene(seed, order, True)
        p = palette(b.plan.theme)
        z = b.plan.z
        d = get_distances(b, True)
        d["walks"] = [v["path"] for v in b.details["audit"]["edges"]]
        entry = b.details["audit"]["street"]
        d["steps"] = entry["steps"]
        d["color"] = b.plan.theme
        w = b.canvas
        w.image(p, 960, 18, 19, 16, mode="portrait", frame=(192, 192, 184, 443)).save(str(filename) + ".png")
        w.a[:, :, :z] = 0
        w.a[:, :, z + 24 :] = 0
        # Centre around the actual walking floor, keeping some of the stair.
        xy = np.column_stack(np.nonzero(b.core[:, :, z]))
        x, y = (xy.min(0) + xy.max(0)) / 2 + 0.5
        span = max(189, np.ptp(xy[:, 0]) * 0.83 + 39, np.ptp(xy[:, 1]) * 0.96 + 40)
        d["frame"] = [x, y, z + 9, float(span)]
        w.image(p, (1120, 896), 0, 71, 16, mode="portrait", frame=d["frame"]).save(str(filename) + "-cut.png")
        meta.write_text(json.dumps(d))
    with Image.open(str(filename) + ".png") as a, Image.open(str(filename) + "-cut.png") as pic:
        return json.loads(meta.read_text()), a.copy(), pic.copy()


def number(d, at, r, i, tint, ring=PALE):
    x, y = at
    d.ellipse((x - r, y - r, x + r, y + r), fill=tint, outline=ring, width=max(2, r // 8))
    write(d, x, y - 1, str(i + 1), round(r * 1.14), PALE, True, "mm")


def diagram(d, x, y, order, box):
    # The seven labels stay in the same place in both rows.
    pts = [(100, 152), (220, 152), (386, 152), (386, 286), (501, 382), (505, 60), (218, 286)]
    at = [(x + a, y + b) for a, b in pts]
    edges = contract(order).edges
    highlight = set(edges[-1])
    tint = ORANGE if order == "fuel" else BLUE
    for j, (a, b) in enumerate(edges):
        focus = j == len(edges) - 1
        d.line([at[a], at[b]], fill=tint if focus else "#a1b2ac", width=9 if focus else 5)
    for i, (u, v) in enumerate(at):
        number(d, (u, v), 24, i, tint if i in highlight else INK)
        c = tint if i in highlight else INK
        if i in [1, 2]:
            write(d, u, v - 49, LABELS[i], 24, c, True, "mm")
        elif i == 3:
            write(d, u, v + 48, LABELS[i], 24, c, True, "mm")
        elif i == 4:
            write(d, u, v + 47, LABELS[i], 24, c, True, "mm")
        else:
            write(d, u, v + 48, LABELS[i], 24, c, True, "mm")
    write(d, x + 61, y + 395, "从锻炉走到货箱", 23, MUTED)
    write(d, x + 61, y + 445, "从前台走到货箱", 23, MUTED)
    for k, axis in enumerate(["furnace", "counter"]):
        good = (axis == "furnace") == (order == "fuel")
        write(d, x + 371, y + 395 + k * 50, f"{box[axis]} 步", 30, tint if good else INK, True, "rm")


def floor(pic, box, order):
    factor = 2
    pic = pic.resize(tuple(i * factor for i in pic.size), Image.Resampling.LANCZOS)
    g = ImageDraw.Draw(pic)
    x, y, h, span = box["frame"]
    pitch = np.deg2rad(71)
    scale = pic.height / span
    accent = ORANGE if order == "fuel" else BLUE

    def px(q):
        a, b, z = q
        return (
            round(pic.width / 2 + (a + 0.5 - x) * scale),
            round(pic.height / 2 - ((b + 0.5 - y) * np.sin(pitch) + (z + 1.0 - h) * np.cos(pitch)) * scale),
        )

    paths = [[px(point) for point in p] for p in box["walks"]]
    for pass_num in [0, 1]:
        for j, path in enumerate(paths):
            marked = j == len(paths) - 1
            base = PALE if marked else "#293536"
            color = accent if marked else COOL
            width = 11 if marked else 5
            g.line(
                path,
                fill=base if not pass_num else color,
                width=(width + (6 if not pass_num else 0)) * factor,
                joint="curve",
            )
    for i, (u, v) in enumerate(box["places"]):
        pos = px((u, v, box["site"]))
        number(g, pos, 26 * factor, i, accent if i in box["path"] else INK)
    return pic.resize((775, 620), Image.Resampling.LANCZOS)


def poster(seed):
    page = Image.new("RGB", (2158, 1696), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 53, 44, "L I N D E N       /       一 条 关 系 的 影 响", 21, GREEN, True)
    write(d, 53, 107, "同一只货箱，今天装什么", 49, INK, True)
    write(
        d,
        2104,
        108,
        f"铁匠铺    /    图 000    /    树与建筑 {seed:03}    /    基准间距均为 42 格",
        24,
        MUTED,
        False,
        "rm",
    )
    write(d, 54, 189, "使用关系", 26, GREEN, True)
    write(d, 658, 189, "切开屋顶，走一遍地板", 26, GREEN, True)
    write(d, 1484, 189, "长出的房子", 26, GREEN, True)
    for j, order in enumerate(ORDERS):
        box, view, pic = captures(seed, order)
        y = 232 + 676 * j
        page.paste(view.resize((620, 620), Image.Resampling.LANCZOS), (1484, y))
        page.paste(floor(pic, box, order), (657, y))
        d.rounded_rectangle((51, y, 603, y + 619), radius=5, fill=PALE)
        tint = ORANGE if not j else BLUE
        write(d, 82, y + 51, ["A    炉边的燃料", "B    交付给客人的成品"][j], 33, tint, True)
        diagram(d, 36, y + 93, order, box)
        write(d, 82, y + 583, f"从梯脚走到店门要 {box['steps']} 步", 21, MUTED)
    d.line((54, 1572, 2104, 1572), fill="#96a9a6", width=2)
    write(
        d, 53, 1618, "只改货箱接在哪个工位。色线描出实际走过的最短路径，编号落在每件家具前的站位上。", 26, INK
    )
    write(d, 2104, 1618, "人物半径 3 格    /    身高 18 格    /    一步横移 1 格", 22, MUTED, False, "rm")
    page.save(OUT / "transfer.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=29)
    poster(ap.parse_args().seed)
