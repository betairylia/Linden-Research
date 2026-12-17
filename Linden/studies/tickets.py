"""Removing or mirroring one stall changes the unbroken station hall."""

from PIL import Image, ImageDraw

from linden.operate import FLOOR
from linden.passage import walk
from linden.port.salon import build
from linden.world import World

from .concourse import ORIGIN, OUT, layout
from .plates import GREEN, INK, MUTED, PAPER, write

NAMES = {"tickets": "票", "seats": "座", "tea": "茶", "luggage": "箱"}


def diagram(q, points, span, center, path):
    d = ImageDraw.Draw(q, "RGBA")
    w, h = q.size

    def screen(x):
        xy = (x[:2] - center[:2]) * h / span
        return (w * 0.5 + xy[1], h * 0.5 + xy[0])

    way = [screen(i) for i in path]
    d.line(way, (21, 36, 38, 178), width=12, joint="curve")
    d.line(way, (161, 248, 218, 255), width=6, joint="curve")
    for k in points:
        x, y = screen(points[k]["center"] + ORIGIN)
        d.ellipse((x - 28, y - 28, x + 28, y + 28), fill=(21, 44, 43, 240), outline="#e6d9b2", width=3)
        write(d, x, y - 1, NAMES[k], 31, "#ffffee", True, "mm")


def matched(seed, variant):
    # The optional kiosk has its own position jitter. Pin the ridge type in
    # all three cases so that skipping this draw cannot switch the roof model.
    tr = layout(seed, variant)
    tr.style = layout(seed, 0).style
    return tr


def example(variant):
    tr = matched(1, variant)
    a = build(tr, "juniper")
    w = World(800)
    a.install(w, ORIGIN)
    search = walk(w, a.entry + ORIGIN, materials=FLOOR)
    i, d = search.nearest(ORIGIN + a.exit)
    assert d == 0.0
    way = search.path(i)
    center = ORIGIN + [38, tr.low + tr.run / 2.0, 80.0]
    shell = w.image(65, 11, size=(1216, 623), spp=14, mode="sun", frame=(*center, 296.0))
    if variant == 0:
        for k, (s, u, t, v, h) in enumerate(
            [(9, 0, 80, 0, 19), (65, 0, 132, 5, 18), (105, -3, 159, 13, 20), (150, -7, 192, 22, 17)]
        ):
            at = tr.point(tr.start + s, u, 16.0) + ORIGIN
            goal = tr.point(tr.start + t, v, h) + ORIGIN
            w.look(at, goal, vfov=77, size=(1226, 717), spp=13, mode="sun").save(
                OUT / f"aisle-{k}.jpg", quality=95, subsampling=0
            )
    # Audit the entire hall before removing the roof for display.
    w = World(800)
    p = a.patch
    p.a[:, :, 23 - p.low[2] :] = 0
    a.install(w, ORIGIN)
    span = 211.0
    center = ORIGIN + [43, tr.low + tr.run / 2.0, 3.0]
    q = w.image(90, 90, size=(1216, 706), spp=10, mode="sun", frame=(*center, span))
    diagram(q, a.kiosks, span, center, way)
    return q, shell, len(way) - 1


def main():
    width = 965
    page = Image.new("RGB", (2066, 2265), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 48, 48, "L I N D E N        /        树 冠 候 船 厅            0 0 1", 22, GREEN, True)
    write(d, 46, 115, "茶摊搬家，楼顶的月亮也跟着走", 48, INK, True)
    write(d, 48, 174, "左侧剖到柜台上方，绿色线是装好屋顶后找到的一条最短通路。右侧看外形。", 25, MUTED)
    title = ["售票和茶摊都在右手边", "四处服务点换到对侧", "恢复原侧并撤掉茶摊"]
    caption = [
        "塔楼坐在茶摊上方，月牙标记休息处。",
        "中线保持原状，左右檐口和塔座交换位置。",
        "塔楼回到票窗上面，原来摆摊的地板和屋檐一起收进来。",
    ]
    for j in range(3):
        y = 227 + j * 664
        plan, hall, n = example(j)
        write(d, 49, y + 4, chr(65 + j) + "    " + title[j], 31, GREEN, True)
        write(d, 1012, y + 3, f"{n} 步", 24, MUTED, False, "rm")
        write(d, 1050, y + 3, caption[j], 24, MUTED)
        for k, photo in enumerate([plan, hall]):
            x = 48 + 1005 * k
            h = round(photo.height * width / photo.width)
            page.paste(photo.resize((width, h), Image.Resampling.LANCZOS), (x, y + 43 + (562 - h) // 2))
    write(
        d,
        49,
        page.height - 53,
        "票    售票柜台            座    候船椅            茶    可选茶摊            箱    托运行李",
        24,
        MUTED,
    )
    page.save(OUT / "counters.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    main()
