"""When a woody joint is fixed, give the walk a different tangent."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from linden.detour import rank
from linden.lookout import guide
from linden.twins import pair

from .bridges import OUT
from .plates import ACCENT, GREEN, INK, MUTED, PAPER, frame, write


def shots(i, w, street, p, key):
    a = street.length
    start = street.at(a - 68, 0, 16)
    end = street.at(a - 24, 0, 11.0)
    w.look(start, end, 69, size=(966, 644), spp=12).save(OUT / f"{i:03}-{key}-eye.webp", quality=95)
    # Both models share a crop and orientation. Keep wood that extends
    # through the occupied width, including the two original trees.
    for tile in w.tiles.values():
        ids = tile & 255
        tile[(ids >= 170) & (ids < 190)] = 0
    for pal in w.banks[:-1]:
        pal[160:170, :3] = [161, 166, 153]
    w.banks[-1][160:170, :3] = [14, 131, 119]
    w.image(10, 75, size=(942, 615), spp=12, frame=(*p, 178.0)).save(
        OUT / f"{i:03}-{key}-structure.webp", quality=95
    )


def run(i):
    orig = pair(i)
    t, _ = orig.road()
    seed = orig.design(t).search(2).sites
    site, _ = guide(orig, t, light=1.6)
    old = site.design(t)
    w, _, report = site.install(old, old.trial(seed))
    where = report["routes"][0]["last"]
    center = np.array(where, float) + [0, 15, 10]
    doc = dict(seed=i, original=dict(plan=t.stats(), **report), tested=512, ranking=[])
    print("before", i, report["reached"], len(report["contacts"]), flush=True)
    shots(i, w, t, center, "entry")
    del w
    options = rank(orig, doc["tested"])
    doc["usable"] = len(options)
    for cost, j, street, info in options[:12]:
        replacement, change = guide(orig, street, light=1.6)
        sim = replacement.design(street)
        selection = sim.search(2)
        w, _, after = replacement.install(sim, selection)
        doc["ranking"].append(dict(**info, geometry=street.stats(), **after))
        if after["reached"]:
            doc["installed"] = dict(roots=selection.summary(), motion=change)
            print("after", i, j, after["routes"][0], flush=True)
            shots(i, w, street, center, "exit")
            break
    return doc


def plate(q):
    i = q["seed"]
    page = Image.new("RGB", (1990, 1580), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 55, 49, "L I N D E N       /       大 枝 保 持 原 位", 23, GREEN, True)
    write(d, 52, 110, "让桥绕过粗枝", 51, INK, True)
    write(
        d,
        1930,
        116,
        f"{i:03}   —   {i + 128:03}      /      同一对门和同一组支点候选规则",
        25,
        MUTED,
        False,
        "rm",
    )
    for j, key in enumerate(["entry", "exit"]):
        x = 53 + j * 955
        write(d, x, 199, "原通道" if j == 0 else "换一条曲线", 29, INK, True)
        z = q["original"] if j == 0 else q["ranking"][-1]
        step = z["routes"][0]["steps"]
        write(
            d,
            x + 922,
            198,
            "被老枝挡住" if not step else f"走到对面共 {step} 步",
            25,
            ACCENT if not step else GREEN,
            True,
            "rm",
        )
        frame(page, OUT / f"{i:03}-{key}-structure.webp", (x, 235), (924, 604))
        frame(page, OUT / f"{i:03}-{key}-eye.webp", (x, 857), (924, 616))
    write(
        d,
        54,
        1527,
        "上面两张从同一位置俯看，收起了树叶。下面两张回到桥上，在距同一端 68 格的地方沿着各自的路看过去。",
        24,
        MUTED,
    )
    page.save(OUT / f"around{i:03}.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    all_views = json.loads((OUT / "views.json").read_text())[1:]
    result = []
    for row in all_views:
        if row["eyes"]["reached"]:
            continue
        action = run(row["seed"])
        result.append(action)
        if "installed" in action:
            plate(action)
        (OUT / "bypass.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
