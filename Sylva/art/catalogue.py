"""Render the current on-disk artist kit with Sylva's CPU renderer."""

from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from atelier import Kit, ROOT, World
from vox import VoxScene, VoxModel, write_vox

ART = Path(__file__).parent
BUILD = ROOT / "build"
INK = "#173044"
BRASS = "#f9c370"
WHITE = "#fff6e0"


def render(world, width, height, yaw, pitch):
    path = BUILD / "art-sample.vox"
    rgb = path.with_suffix(".rgb")
    write_vox(path, VoxScene([VoxModel(world.a)], world.k.palette))
    subprocess.run(
        [BUILD / "render", path, rgb, str(width * 2), str(height * 2), str(yaw), str(pitch), "4"], check=True
    )
    return Image.frombytes("RGB", (width * 2, height * 2), rgb.read_bytes()).resize(
        (width, height), Image.Resampling.LANCZOS
    )


def roof(k, name, **shape):
    w = World(k)
    w.spin("keel", (128, 128, 80), 24, inverted=True, shell=3)
    w.spin("arcade", (128, 128, 80), 24, shell=3)
    w.spin(name, (128, 128, 104), 24, shell=3, **shape)
    return render(w, 420, 448, 19, 18)


def piece(k, name):
    w = World(k)
    w.put(name, (128, 128, 80))
    sign = name in ("inn", "smith", "post")
    return render(w, 280, 202, 16 if sign else 27, 13 if sign else 25)


def font(size, bold=False):
    for family in ("georgiab.ttf", "DejaVuSerif-Bold.ttf") if bold else ("georgia.ttf", "DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def sheet():
    kit = Kit.load(ART / "kit")
    page = Image.new("RGB", (1680, 1300), INK)
    d = ImageDraw.Draw(page)
    d.text((40, 44), "S Y L V A", BRASS, font(38, True), "lm")
    d.text((310, 44), "The village atelier", WHITE, font(30), "lm")
    d.text((1640, 44), "arcade   /   keel      +      four hats", BRASS, font(24), "rm")

    caps = {
        "bell": dict(bend=(5, 0)),
        "petal": dict(petals=6, wave=0.095, lift=3, twist=1.3),
        "spire": dict(petals=8, wave=0.035, bend=(-6, 0)),
        "hood": dict(petals=9, wave=0.045, lift=1),
    }
    for i, (name, shape) in enumerate(caps.items()):
        page.paste(roof(kit, name, **shape), (420 * i, 88))
        d.text((420 * i + 210, 560), name, BRASS, font(25, True), "mm")
    rows = [
        ["smith", "forge", "anvil", "bellows", "barrel", "chest"],
        ["inn", "counter", "bed", "table", "stove", "flowers"],
        ["post", "desk", "mail", "sacks", "lantern", "window"],
    ]
    for i, row in enumerate(rows):
        y = 584 + 239 * i
        for j, name in enumerate(row):
            x = j * 280
            page.paste(piece(kit, name), (x, y))
            d.text((x + 140, y + 218), name, WHITE if j else BRASS, font(22, not j), "mm")
    page.save(ART / "catalogue.png")


if __name__ == "__main__":
    sheet()
