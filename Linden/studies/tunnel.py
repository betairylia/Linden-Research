"""Ablation views of the cliffs and the same mast at the same instant."""

import json
from dataclasses import replace

from PIL import Image, ImageDraw

from linden.palette import palette
from linden.reef.fairway import Envelope
from linden.reef.shingle import dredge
from linden.reef.skiff import Passage
from linden.reef.water import Spring, ocean
from linden.volume import BUILD
from linden.world import World

from .headland import OUT, example
from .plates import ACCENT, GREEN, INK, MUTED, PAPER, write

TMP = BUILD / "tunnel"


def draw(case, i, *, cut=False):
    g = example(i)
    q = g.chart()
    spring = Spring(g, q)
    spring.channel(q)
    if case == 3:
        Envelope.fit(g, 56).apply(g, q)
    settings = replace(
        g.setting, relief=float(case > 0), scour=float(case > 1), simultaneous=float(case == 3)
    )
    p, fall, log = settings.run(q, g.low, record=True)
    if case == 3:
        dredge(g, p, q, log)
    spring.carve(p)
    w = World(1920)
    bank = w.add(palette("lagoon"))
    if not cut:
        p.place(w, bank)
        image = w.image(
            38.0,
            13.0,
            size=(1392, 670),
            spp=13,
            mode="portrait",
            frame=(*g.xy(g.port - 9.0, 37.0), 67.0, 181.0),
        )
        image.save(TMP / f"cliff{case}.png")
        return
    ocean(g, p)
    path = Passage.follow(g)
    data = json.loads((OUT / "headland.json").read_text())[i - 1]
    incident = data["surface"]["route"][1]
    t = incident["time"]
    u, v = g.plane()
    across = u - g.path(v)
    # Longitudinal section through the course. Keep the full boat and
    # color its overlap with the original cliff red.
    boat = path.at(t, 56)
    a = boat.low - p.low
    ink = p.a[tuple(slice(j, j + k) for j, k in zip(a, boat.a.shape))]
    hit = (boat.a != 0) & (ink != 0) & (ink < 190)
    print("cut", i, case, incident["obstacle"], int(hit.sum()))
    boat.a[hit] = 247
    p.a[(across < 0.0) | (across > 5.0)] = 0
    # Make the overlap readable on the exposed cut face.
    boat.place(w, bank)
    p.place(w, bank)
    c = path.pose(t)[0][0]
    frame = (*c[:2], g.sea + 36.0, 123.0)
    image = w.image(-49.29, 3.0, size=(1520, 793), spp=16, mode="sun", frame=frame)
    image.save(TMP / f"cut{case}.png")


def plate():
    width, height = 934, 445
    page = Image.new("RGB", (width * 2 + 142, 196 + 2 * (height + 106) + 595), PAPER)
    d = ImageDraw.Draw(page)
    write(
        d,
        51,
        47,
        "L I N D E N        /        海 岸 地 质        +        航 道            0 7 0",
        21,
        GREEN,
        True,
    )
    write(d, 49, 111, "先让岩层断开，再让船来定洞口", 48, INK, True)
    write(d, 51, 165, "同一组岸线和泉眼。上两排拿掉海水和草木，保留落石，镜头不动。", 25, MUTED)
    names = [
        ("A   大轮廓", "保留岩层色带和贯穿水道，关闭裂隙起伏。"),
        ("B   让层理与两组节理改变轮廓", "裂隙附近更容易剥落，硬岩突出。"),
        ("C   加入潮位附近的侵蚀", "海浪从下方掏空软层，悬挑增加。"),
        ("D   让高桅船通过", "洞口拓宽、洞顶抬起，阻塞航道的碎块回填到水下。"),
    ]
    for j, (a, b) in enumerate(names):
        x = 50 + (j % 2) * (width + 42)
        y = 209 + (j // 2) * (height + 101)
        with Image.open(TMP / f"cliff{j}.png") as p:
            page.paste(p.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        write(d, x, y + height + 28, a, 28, GREEN, True)
        write(d, x, y + height + 64, b, 22, MUTED)
    y = 209 + 2 * (height + 101) + 17
    for j in (0, 1):
        x = 50 + j * (width + 42)
        with Image.open(TMP / f"cut{j + 2}.png") as p:
            page.paste(p.resize((width, 477), Image.Resampling.LANCZOS), (x, y))
        title = ["C   桅杆撞进洞顶", "D   船的位置与姿态相同，整段航路可通行"][j]
        write(d, x, y + 512, title, 26, [ACCENT, GREEN][j], True)
    page.save(OUT / "arches.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    TMP.mkdir(exist_ok=True, parents=True)
    for i in [2, 3]:
        draw(i, 70, cut=True)
    for i in range(4):
        draw(i, 70)
    plate()
