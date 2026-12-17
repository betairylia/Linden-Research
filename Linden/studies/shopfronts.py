"""Photos of two archived design iterations, and a contact sheet of the live generator."""

import argparse
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw

from linden.avenue.district import build
from linden.volume import BUILD
from linden.world import World

from .bazaar import spec
from .galleries import OUT
from .plates import GREEN, INK, MUTED, PAPER, frame, write

EARLY = (2, 15, 24)
ARCHIVE = OUT / "archive"
CASES = [
    (198, 22, 21),
    (338, -53, 19),
    (7, 152, 28),
    (30, 202, 33),
    (13, 24, 19),
    (22, -107, 32),
    (24, 137, 20),
    (27, 88, 22),
    (12, -62, 30),
    (261, -108, 29),
    (194, 44, 22),
    (320, 18, 33),
]


def preserve(path):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for key in ("high", "noon"):
        for i in EARLY:
            f = f"{key}{i}-0.jpg"
            copyfile(path / f, ARCHIVE / f)


def comparison():
    sheet = Image.new("RGB", (2272, 1722), PAPER)
    d = ImageDraw.Draw(sheet)
    write(d, 52, 49, "L I N D E N    /    合 欢 市       ×       02     15     24", 23, GREEN, True)
    write(d, 49, 114, "当每一截街道都长满店铺", 53, INK, True)
    write(
        d,
        52,
        185,
        "第一版把能开的窗都开了，每排店都争着冒尖。三条街的种子不同，远看却像同一座环楼。",
        30,
        MUTED,
    )
    for j, key in enumerate(["high", "noon"]):
        for i, seed in enumerate(EARLY):
            frame(sheet, ARCHIVE / f"{key}{seed}-0.jpg", (52 + 726 * i, 235 + 714 * j), (716, 625))
    write(
        d,
        52,
        907,
        "第二版先放主店，再留出通往各座桥的路。空出来的地方可以长树、摆摊，或干脆让人看到水面。",
        30,
        GREEN,
        True,
    )
    write(
        d,
        52,
        1650,
        "对应列使用相同的种子、路口、树洞和视角。每张图各自取景，便于辨认轮廓。这是两轮设计的存档。",
        26,
        MUTED,
    )
    sheet.save(OUT / "fronts.jpg", quality=96, subsampling=0)


def gallery(spp):
    work = BUILD / "shopfronts"
    work.mkdir(exist_ok=True)
    sheet = Image.new("RGB", (2528, 1880), PAPER)
    d = ImageDraw.Draw(sheet)
    write(d, 48, 52, "L I N D E N    /    合 欢 市       ×       512", 23, GREEN, True)
    write(d, 45, 116, "从一间小铺，到十七个工位的整条街", 51, INK, True)
    write(
        d,
        48,
        184,
        "街面顺着人要走的路线展开。下方标出每处实际接桥的数量和装入的工位。各图独立取景。",
        28,
        MUTED,
    )
    for k, (i, az, el) in enumerate(CASES):
        w = World(896)
        district = build(spec(i), w, [448, 448, 273])
        path = work / f"{i}.png"
        if spp:
            w.image(az, el, mode="sun", spp=spp, size=(904, 694)).save(path)
        x, y = 48 + k % 4 * 612, 241 + k // 4 * 538
        frame(sheet, path, (x, y), (596, 458))
        write(d, x, y + 493, f"{i:03d}", 28, GREEN, True)
        write(d, x + 95, y + 493, f"{len(district.gates)} 处桥口    {len(district.stalls)} 个工位", 24, INK)
    sheet.save(OUT / "range.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--spp", type=int, default=6)
    args = p.parse_args()
    if args.archive:
        preserve(args.archive)
    comparison()
    gallery(args.spp)
