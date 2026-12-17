"""Isolate two sources of bending in the same material budget."""

import json

import numpy as np
from PIL import Image, ImageDraw

from linden.palette import palette
from linden.port.strain import response
from linden.volume import BUILD
from linden.world import World

from .plates import ACCENT, GREEN, INK, MUTED, PAPER, write
from .windward import OUT, cases

WORK = BUILD / "joints"
CASES = {
    58: (("original", "枝梢可用空间太窄"), ("turned", "枝梢向外让出 32 格"), ("open", "再放宽承托座")),
    91: (("original", "托座下方过细"), ("collar", "让木头长满托座"), ("both", "再从下方接一根斜枝")),
}
COLORS = np.array(
    [
        [42, 80, 150],
        [44, 153, 184],
        [87, 184, 147],
        [216, 202, 90],
        [252, 156, 54],
        [243, 62, 49],
        [178, 11, 71],
    ],
    float,
)
VALUES = np.array([0.03, 0.11, 0.26, 0.52, 1.0, 2.0, 4.0])


def tint(x):
    return 31 + np.rint(
        np.interp(np.log(np.maximum(x, 1e-6)), np.log(VALUES), np.arange(len(VALUES)) * 15)
    ).astype(int)


def swatch():
    a = palette("lagoon")
    rows = np.arange(len(VALUES)) * 15
    a[31:122, :3] = np.array([np.interp(np.arange(91), rows, c) for c in COLORS.T]).T
    a[31:122, 3] = 255
    return a


def view(h, plate):
    cam = {
        58: (21, 0, 740, 653, 260, 467),
        91: (115, -11, 837, 667, 211, 344),
    }[plate]
    arch = h.garden.scene
    w = World(arch.route.space)
    arch.hall.install(w, arch.pivot)
    arch.dock.install(w)
    h.attach(w)
    for i, p in enumerate(w.banks):
        col = p[:, :3].mean(1)
        grey = np.clip(156 + col * 0.38, 130, 253)
        p = p.copy()
        p[:, :3] = np.c_[grey * 0.95, grey * 0.98, grey]
        w.banks[i] = p
    bank = w.add(swatch())
    stress = h.net.stress(h.design.radius, h.response)
    pen = h.frame.ink(h.design.radius, roots=False, tint=tint(stress))
    pen.draw(w, bank)
    photo = w.image(*cam[:2], size=(800, 641), spp=10, mode="matte", frame=cam[2:])
    # Locate the current peak edge even when it moves to a new branch.
    at = h.net.xyz[h.net.links[np.argmax(stress)]].mean(axis=0)
    yaw, pitch = np.deg2rad(cam[:2])
    u = np.array([np.cos(yaw), np.sin(yaw), 0])
    v = np.array([-np.sin(yaw) * np.sin(pitch), np.cos(yaw) * np.sin(pitch), np.cos(pitch)])
    dx, dy = (at - cam[2:5] + 0.5) @ np.stack([u, v]).T * photo.height / cam[-1]
    x, y = photo.width / 2 + dx, photo.height / 2 - dy
    d = ImageDraw.Draw(photo)
    r = 35 if plate == 58 else 44
    for k, col in [(6, "#fff7eb"), (3, INK)]:
        d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=k)
        d.line((x - r - 13, y, x - r + 5, y), col, width=k)
        d.line((x + r - 5, y, x + r + 13, y), col, width=k)
    return photo


def draw(seed, models):
    WORK.mkdir(exist_ok=True)
    for name, title in CASES[seed]:
        item = models[name]
        image = view(item, seed)
        image.save(WORK / f"{seed}-{name}.png")
        print(seed, name, response(item)["stress"], flush=True)


def page():
    dbase = {a["seed"]: a for a in json.loads((OUT / "strain.json").read_text())}
    page = Image.new("RGB", (2360, 2100), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 55, 54, "L I N D E N       /       树 冠 港         ×         支 承", 22, GREEN, True)
    write(d, 54, 122, "同样多的木头，该长在哪里", 56, INK, True)
    write(
        d,
        55,
        190,
        "每一圈标出当下最吃力的一小段。色阶按对数排列，深红色封顶。隐藏升降机和上部细枝，保留枝叶载荷。",
        28,
        MUTED,
    )
    pal = swatch()
    for i in range(91):
        x = 1554 + i * 8
        d.rectangle((x, 87, x + 8, 119), tuple(pal[31 + i, :3]))
    for i, v in enumerate(VALUES):
        write(d, 1558 + i * 120, 151, str(v) if i < 6 else "≥ 4", 21, MUTED, False, "mm")
    for j, seed in enumerate(CASES):
        k = 0
        y = 245 + j * 855
        write(
            d,
            55,
            y + 18,
            f"0{seed}     /     " + ("枝梢原先最吃力" if j == 0 else "楼底原先最吃力"),
            32,
            GREEN,
            True,
        )
        if j == 0:
            label = "枝梢移开后，峰值落在了托座附近。"
        else:
            label = "把托座用满，仍有一段独自承担很大弯矩。"
        write(d, 2305, y + 18, label, 27, MUTED, False, "rm")
        for name, desc in CASES[seed]:
            x = 55 + 758 * k
            photo = Image.open(WORK / f"{seed}-{name}.png")
            page.paste(photo.resize((734, 588), Image.Resampling.LANCZOS), (x, y + 67))
            resp = dbase[seed]["options"][name]
            write(d, x, y + 703, desc, 32, INK, True)
            write(
                d,
                x + 731,
                y + 703,
                "%.3f" % resp["stress"],
                38,
                ACCENT if resp["stress"] > 1 else GREEN,
                True,
                "rm",
            )
            write(
                d,
                x,
                y + 754,
                "圈内半径  %.1f      /      整体变形代价  %.1f" % (resp["radius"], resp["work"]),
                25,
                MUTED,
            )
            k += 1
    d.line((55, 1955, 2305, 1955), fill="#a1aba8", width=2)
    write(d, 55, 2016, "96 个港口各试 7 种方案，逐对比较，选中方案的峰值中位降幅为 60.4%。", 28, INK, True)
    write(d, 2305, 2016, "相对量，未校准真实树材强度。", 26, MUTED, False, "rm")
    page.save(OUT / "joints.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    for seed in CASES:
        draw(seed, cases(seed)[0])
    page()
