"""Recreate the paired route and beam comparisons."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from linden.city.canopy import choose
from linden.city.walkway import tour

from .festival import at_height
from .plates import GREEN, INK, MUTED, PAPER, write
from .vespers import OUT

CORAL = "#b34528"
RULE = "#cdccc1"
SITES = ["船埠", "铸坊", "书楼", "温室", "钟塔"]


def summaries():
    return [v for v in json.loads((OUT / "festival.json").read_text()) if v["seed"] < 96]


def heading(size, label, title, hint):
    page = Image.new("RGB", size, PAPER)
    d = ImageDraw.Draw(page)
    write(d, 56, 54, "L I N D E N     /     夜 钟 节     +     " + label, 21, GREEN, True)
    write(d, 53, 135, title, 55, INK, True)
    write(d, 55, 211, hint, 26, MUTED)
    return page, d


def routes():
    row = next(r for r in summaries() if r["seed"] == 46)
    town = at_height(row["seed"])
    graph, path, walk = tour(town)
    assert walk["distances"] == row["walk"]["distances"]
    tied = walk["by_hops"]
    best = walk["best"]
    diff = tied["steps"] - best["steps"]
    out, d = heading(
        (1856, 1248),
        "路线    046",
        f"同样跨九条边，路程相差 {diff:,} 步",
        "船埠出发，集齐音锤、谱页和花，再去钟塔。图上的线经过角色实际可以站立的位置。",
    )
    colors = [GREEN, CORAL, "#415a89", "#644275"]
    for j, r in enumerate([tied, best]):
        x = 56 + j * 916
        write(d, x, 299, ["按任务图的枚举顺序打破平局", "按铺好的路面量距离"][j], 31, INK, True)
        write(d, x + 826, 295, f"{r['steps']:,} 步", 37, CORAL if j == 0 else GREEN, True, "rm")
        d.line([x, 343, x + 826, 343], RULE, 2)
        xy = graph.points[:, :2]
        sf = min(799.0 / np.ptp(xy[:, 0]), 645.0 / np.ptp(xy[:, 1]))
        center = (xy.min(0) + xy.max(0)) * 0.5

        def proj(points):
            return np.rint((points[..., :2] - center) * [sf, -sf] + [x + 413, 712]).astype(int)

        coords = np.unique(proj(graph.points), axis=0)
        d.point(list(map(tuple, coords)), "#c5ccc1")
        for k, st in enumerate(town.streets):
            if k in walk["nodes"]:
                continue
            a, b = proj(st.o)
            d.ellipse((a - 4, b - 4, a + 4, b + 4), fill="#657d73")
        order = r["route"]
        segments = []
        for k, (a, b) in enumerate(zip(order, order[1:])):
            q = proj(graph.points[path[a, b]])
            xy = list(map(tuple, q))
            d.line(xy, PAPER, 11, joint="curve")
            d.line(xy, colors[k], 6, joint="curve")
            segments.append(len(q) - 1)
        for k, place in enumerate(np.array(walk["places"])[order]):
            a, b = proj(place)
            d.ellipse((a - 22, b - 22, a + 22, b + 22), INK, PAPER, width=3)
            write(d, a, b - 1, str(k + 1), 23, "white", True, "mm")
        for k, name in enumerate(order):
            u = x + 22 + 197 * k
            write(d, u, 1111, SITES[name], 23, INK, True, "mm")
            if k < 4:
                d.line((u + 35, 1111, u + 162, 1111), colors[k], 4)
                write(d, u + 96, 1149, f"{segments[k]:,}", 22, colors[k], True, "mm")
    write(d, 53, 1206, "俯视投影会折叠上下楼和往返路段。步数按角色每次向相邻列移动一格计。", 21, MUTED)
    out.save(OUT / "routes.jpg", quality=95, subsampling=0)


def beams():
    data = summaries()
    assert len(data) == 96
    sheet, d = heading(
        (1940, 1360),
        "承托    000 – 095",
        "木材一样多，哪一种支撑更稳？",
        "每个点代表一座城。以楼板联结支点的结果为基准，横轴量整体变形能，纵轴量支点的最大下沉。",
    )
    designs = [
        ("loose", "各自承重"),
        ("distance1", "最近处接一枝"),
        ("bend1", "随相对位移接一枝"),
        ("bend3", "最多接三枝"),
    ]
    values = [v["beam"]["values"] for v in data]
    saved = []
    for pos, (name, label) in enumerate(designs):
        x = 64 + pos * 476
        write(d, x, 312, label, 31, INK, True)

        def ratio(k):
            return np.array([v[name][k] / v["bound"][k] for v in values])

        delta = np.c_[ratio("energy"), ratio("worst")] - 1.0
        good = (delta < -1.0e-5).all(axis=1)
        saved.append(int(good.sum()))
        # A shared origin matters more than an arbitrarily cropped outlier.
        half = np.ceil((abs(delta).max() + 0.01) * 10.0) * 0.1
        low = -half if pos else -0.05
        high = half

        def project(xy):
            px, py = (np.array(xy) - low) / (high - low)
            return int(x + 48 + px * 365), int(780 - py * 365)

        ox, oy = project([0, 0])
        d.rectangle([x + 48, 415, x + 413, 780], "#fffdf6")
        d.rectangle([x + 48, oy, ox, 780], "#cbdfcf")
        d.line([x + 48, oy, x + 413, oy], MUTED, 2)
        d.line([ox, 415, ox, 780], MUTED, 2)
        for idx in np.argsort(good):
            i, j = project(delta[idx])
            c = GREEN if good[idx] else CORAL
            d.ellipse((i - 5, j - 5, i + 5, j + 5), c, PAPER)
        write(d, x + 45, 807, f"{low:+.0%}", 20, MUTED)
        write(d, x + 412, 808, f"{high:+.0%}", 20, MUTED, False, "rm")
        write(d, x + 46, 385, f"下沉  +{high:.0%}", 20, MUTED)
        write(d, x + 225, 811, "变形能", 19, MUTED, False, "mm")
        write(d, x, 879, "同时下降", 22, MUTED)
        write(d, x + 416, 877, f"{good.sum()} / 96", 34, GREEN if pos else CORAL, True, "rm")
        write(d, x, 934, "变形能中位变化", 22, MUTED)
        write(d, x + 416, 932, f"{np.median(delta[:, 0]):+.1%}", 25, INK, True, "rm")
        write(d, x, 983, "下沉中位变化", 22, MUTED)
        write(d, x + 416, 981, f"{np.median(delta[:, 1]):+.1%}", 25, INK, True, "rm")
    d.line([54, 1045, 1882, 1045], RULE, 2)
    picked = sum(choose(v) != "bound" for v in values)
    write(
        d,
        54,
        1113,
        f"逐城挑选后，有 {picked} 座保留新枝，另 {96 - picked} 座保留原来的楼板支撑。",
        33,
        INK,
        True,
    )
    write(
        d,
        54,
        1187,
        "左下绿色区域代表两项都改善。第一张和其余图的零点不同，坐标范围依各组极值调整。",
        24,
        MUTED,
    )
    write(
        d,
        54,
        1240,
        "每座城固定木量和货物，重新分配各段粗细。未放叶冠，根部固定，楼板视为刚体。这里只测静态趋势。",
        24,
        MUTED,
    )
    write(
        d,
        54,
        1294,
        "变形能衡量整个骨架在载重下储存的弹性能。两项一起变好时，个别截面的受力仍可能恶化。",
        24,
        MUTED,
    )
    print("both", saved)
    sheet.save(OUT / "supports.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    beams()
    routes()
