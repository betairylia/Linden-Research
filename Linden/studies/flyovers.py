"""Test and photograph four independent directions of travel at each crossing."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from linden.city.streets import lookup, span
from linden.city.vespers import plan_city
from linden.ferry import WALKABLE
from linden.palette import palette
from linden.passage import walk
from linden.world import World

from .plates import GREEN, INK, MUTED, PAPER, write
from .ports import serialize
from .vespers import OUT


def layer(m, j):
    w = World(4096)
    k = w.add(palette(m.theme))
    for p in span(m, j):
        p.place(w, k)
    return w


def check(m, i, j):
    first, second = m.road[i], m.road[j]
    a, b = first.points, second.points
    d, v = cKDTree(b[:, :2]).query(a[:, :2])
    k = d.argmin()
    ab = a[k]
    cd = b[v[k]]
    hub = 0.5 * (ab + cd)
    base = layer(m, i)
    other = layer(m, j)
    hits = 0
    for key, tile in other.tiles.items():
        if key not in base.tiles:
            base.tiles[key] = tile
        else:
            old = base.tiles[key]
            hits += np.count_nonzero((old != 0) & (tile != 0))
            np.copyto(old, tile, where=tile != 0)
    goals = np.vstack([np.rint(r.at([5, r.length - 5])).astype(int) for r in (first, second)])
    routes = []
    for point in goals:
        r = walk(base, point, materials=WALKABLE)
        routes.append([None if x is None else len(r.path(x)) - 1 for x in lookup(base, r, goals)])
    blocks = base.pieces()
    record = dict(
        overlap=int(hits),
        parts=len(blocks),
        vertical=round(float(ab[2] - cd[2]), 2),
        steps=routes,
        center=hub.tolist(),
        terminals=goals.tolist(),
    )
    return record, base


def plate(a, b):
    sheet = Image.new("RGB", (2300, 1150), PAPER)
    d = ImageDraw.Draw(sheet)
    write(d, 50, 50, "L I N D E N     /     合 欢 市      ×      211", 23, GREEN, True)
    write(d, 48, 120, "桥从哪里过，由两岸的坡度一起决定", 51, INK, True)
    write(d, 51, 189, "两座桥各走两个方向。每次都要走到自己的对岸，还要确定到不了另一层。", 29, MUTED)
    for j, (rec, w) in enumerate((a, b)):
        x = 50 + 1116 * j
        u = np.array(rec["center"])
        frame = (*u, 221.0)
        img = w.image(6, 16, frame=frame, size=(1084, 752), spp=9, mode="sun")
        sheet.paste(img, (x, 240))
        write(d, x, 1037, ["各走各的坡度", "一起分配高度"][j], 34, INK, True)
        write(d, x, 1095, f"交点处相差 {abs(rec['vertical']):.1f} 格，重叠 {rec['overlap']:,} 格", 26, GREEN)
    sheet.save(OUT / "crossing.jpg", quality=96, subsampling=0)


def batch():
    rows = json.loads((OUT / "plans.json").read_text())
    stats = []
    for r in rows:
        if r["min_curve_gap"] > 72:
            continue
        m = plan_city(r["seed"])
        previous = plan_city(r["seed"], grade=False)
        for rec in m.stats["flyovers"]:
            i, j = rec["upper"], rec["lower"]
            a = check(previous, i, j)
            b = check(m, i, j)
            assert not b[0]["overlap"]
            assert b[0]["parts"] == 2
            for k, paths in enumerate(b[0]["steps"]):
                assert [(t is not None) for t in paths] == [k // 2 == q // 2 for q in range(4)]
            stats.append(
                dict(
                    seed=r["seed"],
                    before=a[0],
                    after=b[0],
                    info=rec,
                    changes=(m.sites[:, 2] - previous.sites[:, 2]).tolist(),
                )
            )
            print(r["seed"], a[0]["overlap"], b[0]["overlap"], b[0]["steps"], flush=True)
            if r["seed"] == 211:
                plate(a, b)
    (OUT / "flyovers.json").write_text(json.dumps(stats, default=serialize))


if __name__ == "__main__":
    batch()
