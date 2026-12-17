"""Render the exact rigid asset library with an avatar for scale."""

from PIL import Image, ImageDraw
from linden.fixtures import ART, KIT, asset, visitor
from linden.palette import palette
from linden.volume import Canvas
from .plates import PLATES, write, PAPER, MUTED, INK, GREEN


def sheet():
    im = Image.new("RGB", (1776, 1516), PAPER)
    d = ImageDraw.Draw(im)
    write(d, 46, 38, "L I N D E N      /      P R O G R A M     +     预 制 件", 20, GREEN, True)
    write(d, 46, 106, "先量好人的身高，再给他留位置", 46, INK, True)
    write(d, 1728, 116, "11 件固定大小的物品   /   1 名访客", 24, MUTED, False, "rm")
    for i, role in enumerate([*ART, "Figure"]):
        w = Canvas()
        a = visitor() if role == "Figure" else asset(role)
        name = "访客" if role == "Figure" else KIT[role].label
        h, b, k = a.shape
        w.a[192 - h // 2 : 193 + h // 2, 192 - b // 2 : 193 + b // 2, 100 : 100 + k] = a
        x = i % 4 * 427 + 48
        y = i // 4 * 444 + 168
        pic = w.image(
            palette("lagoon"), (400, 354), 30, 27, 23, frame=(192, 192, 100 + k * 0.46, 40), mode="portrait"
        )
        im.paste(pic, (x, y))
        write(d, x, y + 389, name, 25, INK, True)
        write(d, x + 400, y + 389, " × ".join(map(str, a.shape)), 23, MUTED, False, "rm")
    (PLATES / "workshop").mkdir(exist_ok=True)
    im.save(PLATES / "workshop" / "kit.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    sheet()
