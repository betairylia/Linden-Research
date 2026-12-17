"""Plan views of a known cylinder failure. Draw the same bark and real sockets."""

from __future__ import annotations
import json
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw

from linden.arbor import leaves
from linden.brief import request
from linden.fixtures import instance
from linden.siting import Site, Siting
from linden.workshop import nursery, materialize
from linden.palette import palette
from linden.volume import N
from .footing import OUT
from .plates import INK, GREEN, MUTED, PAPER, write

BARK = "#643e32"
FALSE = "#cd432f"
ROUND = "#bd7e10"
ZONE = "#c6ded6"
FLOOR = "#e8f0ec"


def plan(w, site, q, show, r=496, estimate=None):
    k = 4
    data = q.records(site.height)["anchors"]
    collision = np.zeros((N, N), bool)
    hit = []
    for j, rc in enumerate(data[1:], 1):
        sl, mask, *_ = instance(rc["socket"], rc["look"], rc["size"])
        actual = mask & w.a[sl].any(axis=2)
        if actual.any():
            hit.append(j)
        collision[sl[:2]] |= actual
    trunk = site.trunk < 0
    bg = Image.new("RGB", (k * N, k * N), FLOOR)

    def layer(mask, col):
        bitmap = Image.fromarray(mask.T).resize(bg.size, Image.Resampling.NEAREST)
        bg.paste(col, mask=bitmap)

    def point(p):
        return tuple((np.asarray(p) + 0.5) * k)

    def circle(p, r):
        return [point(p - r), point(p + r)]

    layer(trunk, BARK)
    layer(trunk & ~nd.binary_erosion(trunk, iterations=2), "#3e292a")
    draw = ImageDraw.Draw(bg)
    if estimate is not None:
        boundary = estimate <= 0
        layer(nd.binary_dilation(boundary) & ~nd.binary_erosion(boundary), ROUND)
    elif show:
        radius = np.sqrt(trunk.sum() / np.pi)
        for a in np.arange(0, 360, 9):
            draw.arc(circle(site.root, radius), a, a + 6, ROUND, 2 * k)
    else:
        layer((~trunk) & nd.binary_dilation(trunk, iterations=2), GREEN)
    for i, j in q.brief.edges:
        draw.line([point(q.feet[i]), point(q.feet[j])], GREEN, 2 * k)
    for j, (spot, c, v, item) in enumerate(zip(q.feet, q.centers, q.forward, q.brief.furniture)):
        if j == 0:
            draw.polygon([point(spot + t) for t in [[-9, -9], [9, -9], [0, 5]]], INK)
            continue
        right = np.array([v[1], -v[0]])
        rect = [
            point(c + a * right * (item.half + 0.5) + b * v * (item.back + 0.5))
            for a, b in [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        ]
        draw.polygon(
            rect, ZONE if j not in hit else "#febba6", outline=GREEN if j not in hit else FALSE, width=k
        )
        draw.line([point(spot), point(c)], INK, k)
        draw.ellipse(circle(spot, 3.6), GREEN, outline=PAPER, width=k)
        if j in hit:
            draw.ellipse(circle(c, 23), outline=FALSE, width=k * 2)
    layer(collision, FALSE)
    return bg.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((r, r), Image.Resampling.LANCZOS), len(hit)


def plate(k=98):
    tr, z = nursery(k)
    graph = request(k)
    w, site = materialize(tr, z)
    size = 526
    pad = 48
    page = Image.new("RGB", (3 * size + 4 * pad, 1540), PAPER)
    d = ImageDraw.Draw(page)
    write(d, pad, 43, f"L I N D E N      /      {k:03}      +      树 皮 与 插 槽", 20, GREEN, True)
    write(d, pad, 108, "树干弯了，圆柱就错位了", 48, INK, True)
    write(
        d,
        page.width - pad,
        115,
        "同一棵树   /   同一张工位图   /   相距 72 格的两个切片",
        24,
        MUTED,
        False,
        "rm",
    )
    for j, t in enumerate(["沿树干取一个高度范围", "用等面积圆柱安排工位", "根据实际树皮重新摆放"]):
        write(d, pad + j * (size + pad), 200, t, 27, INK, True)
    for j, (level, name) in enumerate([(72, "高处"), (0, "低处")]):
        y = 235 + j * 612
        full = Site.survey(w.a, z + level, tr.xyz[0, :2])
        along = full.cylinder()
        along.upper = full.upper
        for i, site in enumerate((along, full), 1):
            q = Siting(graph, site, k).fit()
            saved = json.loads((OUT / f"footing-{level}.json").read_text(encoding="utf8"))[k - 1][
                "round" if i == 1 else "bark"
            ]
            assert saved["xy"] == q.feet.tolist()
            pic, errors = plan(w, full, q, i == 1, size)
            assert errors == saved["sockets"]
            x = pad + i * (size + pad)
            page.paste(pic, (x, y))
            msg = (
                f"{errors} 件家具撞树   ·   {saved['aisles']} 段路穿树"
                if errors
                else f"{len(graph.nodes) - 1} 件家具   ·   {len(graph.edges)} 段路均避开树干"
            )
            write(d, x, y + size + 32, msg, 24, FALSE if errors else GREEN, True)
        # Two photographs of the same tree, with the same physical slab marked.
        if j == 0:
            from linden.volume import Canvas

            tree = Canvas(w.a.copy())
            leaves(tree, tr, scale=0.91)
            span = 396
            frame = tree.image(
                palette("lagoon"), size, 0, 0, 14, frame=(192, 192, 178, span), mode="portrait"
            )
        h = full.height
        x = pad
        page.paste(frame, (x, y))
        corners = [y + size * 0.5 + (178 - (h + dz)) * size / span for dz in [31, -2]]
        dim = ImageDraw.Draw(page, "RGBA")
        dim.rectangle([x, corners[0], x + size, corners[1]], fill=(251, 183, 36, 84))
        for v in corners:
            dim.line([x, v, x + size, v], ROUND, width=2)
        write(d, x + 15, sum(corners) / 2, "B" if j else "A", 23, INK, True)
        write(d, x, y + size + 32, f"{name}   ·   地板高度 {h}   ·   预查 {h - 2} 到 {h + 30} 格", 24, INK)
    for i, (color, t) in enumerate(
        [(BARK, "实际木头"), (ROUND, "估计边界"), (GREEN, "工位与路径"), (FALSE, "碰撞")]
    ):
        x = pad + i * 222
        d.ellipse((x, 1470, x + 19, 1489), fill=color)
        write(d, x + 32, 1480, t, 22, MUTED)
    write(
        d,
        page.width - pad,
        1480,
        "挑选了圆柱误差较大的样本。右两列共用上方树冠信息。",
        21,
        MUTED,
        False,
        "rm",
    )
    page.save(OUT / "sections.jpg", quality=96, subsampling=0)


def compare(k=98):
    from .proxies import fits

    tr, z = nursery(k)
    graph = request(k)
    w, _ = materialize(tr, z)
    size = 520
    pad = 42
    page = Image.new("RGB", (4 * size + 5 * pad, 1540), PAPER)
    d = ImageDraw.Draw(page)
    write(d, pad, 48, f"L I N D E N      /      {k:03}      +      三 级 边 界", 20, GREEN, True)
    write(d, pad, 115, "把楼板从树干抬到树冠", 48, INK, True)
    write(
        d,
        page.width - pad,
        116,
        "四种估计都能看见上方的树枝，站位和插槽在每列重新求解。",
        24,
        MUTED,
        False,
        "rm",
    )
    labels = ["圆心跟着树干走", "顺着截面的长轴改成椭圆", "沿每根树枝放一串球", "直接读整段树皮"]
    for j, label in enumerate(labels):
        write(d, pad + j * (size + pad), 202, label, 26, INK, True)
    for j, level in enumerate([0, 136]):
        y = 235 + j * 607
        site = Site.survey(w.a, z + level, tr.xyz[0, :2])
        geometry = dict(fits(site, tr))
        geometry["bark"] = site.trunk
        stats = {}
        for file in ["footing", "proxies"]:
            stats.update(json.loads((OUT / f"{file}-{level}.json").read_text(encoding="utf8"))[k - 1])
        for i, key in enumerate(["center", "ellipse", "axis", "bark"]):
            field = geometry[key]
            fit = Site(site.root, site.height, field.astype("f"), site.upper)
            q = Siting(graph, fit, k).fit()
            saved = stats[key]
            assert saved["xy"] == q.feet.tolist()
            pic, hit = plan(w, site, q, False, size, field if key != "bark" else None)
            assert hit == saved["sockets"]
            x = pad + i * (size + pad)
            page.paste(pic, (x, y))
            write(d, x + 16, y + 27, f"z = {site.height}", 21, INK, True)
            msg = (
                f"{hit} 件家具撞树  ·  {saved['aisles']} 段路穿树"
                if hit or saved["aisles"]
                else "工位和路径均避开树干"
            )
            write(d, x, y + size + 32, msg, 24, FALSE if hit else GREEN, True)
            overlap = saved.get("iou", 1.0)
            write(d, x + size, y + size + 32, f"重合 {overlap * 100:.0f}%", 22, MUTED, False, "rm")
    for i, (color, t) in enumerate(
        [(BARK, "实际木头"), (ROUND, "估计边界"), (GREEN, "工位与路径"), (FALSE, "碰撞")]
    ):
        x = pad + i * 222
        d.ellipse((x, 1466, x + 19, 1485), fill=color)
        write(d, x + 32, 1476, t, 22, MUTED)
    write(
        d,
        page.width - pad,
        1476,
        "同一棵树，连续 33 层木头的俯视投影。重合度按投影交并比计算。",
        23,
        MUTED,
        False,
        "rm",
    )
    page.save(OUT / "forks.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    plate()
    compare()
