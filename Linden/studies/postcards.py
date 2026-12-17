"""An uncurated, fixed-view contact print of every assembled sky port."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageDraw

from linden.port.harbor import Harbor
from linden.volume import BUILD

from .concourse import OUT
from .plates import GREEN, INK, MUTED, PAPER, write
from .ports import options

TMP = BUILD / "fleetports"
NAME = {"coast": "海岸树", "cypress": "柏", "linden": "椴", "cherry": "樱", "acacia": "金合欢"}
SHIP = {"twin": "双灯", "trio": "三灯", "koi": "锦鲤"}


def stamp(i):
    h = Harbor.build(i, *options(i))
    w = h.display()
    photo = w.image(42, 13, size=(648, 612), spp=7, mode="sun")
    photo.save(TMP / f"{i:03d}.jpg", quality=94, subsampling=0)
    return i


def photo(i):
    h = Harbor.build(i, *options(i))
    w = h.display()
    cache = TMP / f"{i}-stop.lnd"
    w.native_file(cache)
    for k, (yaw, pitch, mode) in enumerate([(42, 13, "sun"), (31, 19, "blue")]):
        x = w.image(yaw, pitch, size=(2380, 2090), spp=22, mode=mode, cache=cache)
        suffix = "day" if k == 0 else "lights"
        x.save(OUT / f"{i:03d}-{suffix}.jpg", quality=96, subsampling=0)
    return i


def plate(k):
    start = k * 16 + 1
    n = 4
    page = Image.new("RGB", (2462, 2647), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 48, 51, "L I N D E N        /        飞 艇 港        +        林 冠", 22, GREEN, True)
    write(d, 48, 116, "一条进站路线，九十六处停靠", 48, INK, True)
    write(
        d,
        page.width - 48,
        116,
        f"{start:03d}   —   {start + 15:03d}       /       096",
        31,
        GREEN,
        True,
        "rm",
    )
    write(d, 48, 176, "连续种子    ·    同机位方向，各自适配取景    ·    小船和轿厢都在画面中", 25, MUTED)
    for j in range(16):
        i = start + j
        x = 48 + 597 * (j % n)
        y = 218 + 602 * (j // n)
        with Image.open(TMP / f"{i:03d}.jpg") as im:
            page.paste(im.resize((575, 543), Image.Resampling.LANCZOS), (x, y))
        route, style = options(i)
        write(d, x, y + 569, f"{i:03d}      {NAME[style.kind]}", 23, GREEN, True)
        write(
            d,
            x + 575,
            y + 569,
            f"{SHIP[route.rig]}   /   行程 {route.spindle[2] - 35}",
            22,
            MUTED,
            False,
            "rm",
        )
    page.save(OUT / f"fleet-{k + 1}.jpg", quality=94, subsampling=0)


def main(workers, select, resume, plates):
    OUT.mkdir(exist_ok=True, parents=True)
    TMP.mkdir(exist_ok=True, parents=True)
    if not plates:
        with ProcessPoolExecutor(workers) as pool:
            if select:
                items = select
            else:
                items = [i for i in range(1, 97) if not resume or not (TMP / f"{i:03d}.jpg").exists()]
            for i in pool.map(photo if select else stamp, items):
                print(i, flush=True)
    if not select:
        for i in range(6):
            plate(i)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--workers", type=int, default=4)
    arg.add_argument("--select", type=int, nargs="+")
    arg.add_argument("--resume", action="store_true")
    arg.add_argument("--plates", action="store_true")
    main(**vars(arg.parse_args()))
