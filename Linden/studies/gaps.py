"""Matched before / after images around one kept volume."""

from __future__ import annotations
import argparse
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

from linden.cambium import fibers
from linden.training import GrowAround
from linden.habits import grow
from linden.fig import Grove
from linden.lantern import lantern
from linden.foliage import swatches
from linden.volume import N
from .bearings import OUT
from .plates import PAPER, INK, GREEN, MUTED, write, frame


def capture(seed, side):
    g = Grove(grow(seed, "banyan"))
    h = lantern(seed, clean_foliage=True)
    (w, final, choice), trace = GrowAround(g, h).fit(side)
    loc = choice.place.loc
    sl = h.extent(loc)
    original = json.loads((OUT / "locked.json").read_text())[seed - 1]["left" if side < 0 else "right"]
    pal = swatches("banyan", h.theme)
    full = (192, 192, 165, 430)
    cx, cy, cz = loc
    zoom = (cx, cy, cz + 28, 174)
    yaw = side * 28.0
    stem = f"lock{seed:03}"

    def render(model, name, p, shot, size, pitch=17):
        model.image(p, size, yaw, pitch, 14, frame=shot, mode="portrait").save(
            OUT / f"{stem}-{name}.webp", quality=96
        )

    render(w, "all", pal, full, 900)
    render(w, "detail", pal, zoom, 748)
    for tag, y in [("before", g), ("after", final)]:
        x = fibers(y.tree, root_scale=0.79)
        omit = np.zeros((N, N), bool)
        omit[sl[:2]] = h.occupied.any(2)
        y.paint(x, choice.roots, blocked=nd.maximum_filter(omit, size=26))
        test = x.a[sl]
        contact = (test != 0) & h.occupied
        direct = contact & (h.part != 0)
        assert int(direct.sum()) == (original["solid"] if tag == "before" else 0)
        assert int(contact.sum()) == (original["plus_roots"] if tag == "before" else 0)
        # A cut plane through the collision centroid exposes the house
        # section and the wood crossing it. Do the same cut on both trees.
        if tag == "before":
            plane = int(np.median(np.nonzero(direct)[1])) + 6
        part = h.part.copy()
        cut = part.copy()
        cut[:, :plane] = 0
        old = test.copy()
        x.a[x.a > 0] = 153
        np.copyto(test, cut, where=(cut != 0) & (old == 0))
        test[contact] = 210
        test[direct] = 211
        special = pal.copy()
        special[153] = [135, 101, 75, 255]
        special[210] = [251, 151, 41, 255]
        special[211] = [255, 40, 14, 255]
        render(x, tag, special, zoom, 748)
    return original, trace["result"]


def plate(seed, side):
    original, record = capture(seed, side)
    name = f"lock{seed:03}"
    page = Image.new("RGB", (2346, 1016), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 49, 48, "L I N D E N        /        固 定 房 屋 和 支 点", 22, GREEN, True)
    write(d, 47, 113, "只让细枝换方向", 50, INK, True)
    write(
        d,
        2294,
        120,
        f"榕树 {seed:03}    /    原有 {record['edges']:,} 段枝条全部保留",
        24,
        MUTED,
        False,
        "rm",
    )
    for j, (tag, label) in enumerate(
        [
            ("before", "原来的枝条"),
            ("after", "转向后的枝条"),
            ("detail", "加回斜撑、墙和树叶"),
            ("all", "整棵树"),
        ]
    ):
        x = 48 + 566 * j
        write(d, x, 199, label, 28, GREEN, True)
        frame(page, OUT / f"{name}-{tag}.webp", (x, 247), (547, 547))
    direct, occupied = original["solid"], original["plus_roots"]
    tip = record["motion"]["avg_move"]
    write(
        d, 48, 853, f"前两格在同一位置剖开墙。红色是直接穿进房屋实体的木头，橘色落在其余预留范围内。", 26, INK
    )
    write(
        d,
        48,
        932,
        f"原有 {occupied:,} 格木头侵入，其中 {direct:,} 格碰上实物。末梢平均移动 {tip:.2f} 格后，两项冲突都消失。",
        26,
        INK,
    )
    page.save(OUT / f"{name}.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=83)
    ap.add_argument("--side", type=int, default=-1)
    plate(**vars(ap.parse_args()))
