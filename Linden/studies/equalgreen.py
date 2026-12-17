"""Control for the loss of foliage when a bridge shades a seedling."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy

import numpy as np
from PIL import Image, ImageDraw

from linden.crown.grain import bark
from linden.crown.light import Gaps, Sun
from linden.crown.petiole import foliage, swatches
from linden.crown.seasons import Season
from linden.volume import BUILD
from linden.world import World

from .lightgap import LEVEL, ORIGIN, OUT, contact, site
from .plates import GREEN, INK, MUTED, PAPER, frame, write

RAW = BUILD / "foliage"


def continue_to(seed, mode, side, want):
    # The same seedling grows for additional seasons. Compare only candidates
    # around the first crossing of the target number of productive shoots.
    _, terrain, o = site(side)
    sun = Sun(o if mode == "both" else None, pitch=4)
    b = None if mode == "raw" else terrain
    s = Season(seed, ground=float(ORIGIN[2]), sun=sun, gaps=Gaps(b)).start(ORIGIN)
    s.run(LEVEL)
    best = None
    for extra in range(8):
        # Season.step appends by replacing arrays. The log is the only
        # growing list shared by shallow copies. Sun/Gaps are season caches.
        trial = copy(s)
        trial.log = s.log.copy()
        r = trial.ramify(3)
        got = int(r.fresh.sum())
        error = abs(got - want)
        if best is None or error < best[0]:
            best = error, r
        if got >= want:
            break
        s.step()
    return best[1], b


def render(r, b, scale, wood):
    w = World(1536)
    w.add(swatches("linden"))
    foliage(r, scale=scale, block=b).draw(w)
    wood.draw(w)
    count = sum(np.count_nonzero(a >= 170) for a in w.tiles.values())
    return w, int(count)


def diagnose(w, r, side, mode, scale, fol, target):
    t = r.tree
    hits, wood = contact(w, site(side)[0])
    buds = t.xyz[t.tips[r.fresh], 0]
    comp = w.pieces()
    leaf = np.zeros(w.size, dtype=np.int64)
    for key, a in w.tiles.items():
        i = key[0] * 32
        leaf[i : i + 32] += np.count_nonzero(a >= 170, axis=(1, 2))
    return dict(
        seed=t.seed,
        mode=mode,
        side=side,
        years=len(r.log),
        scale=round(float(scale), 8),
        live=len(buds),
        leaf=fol,
        target=target,
        err=round(fol / target - 1, 6),
        offset=round(float(-side * (buds.mean() - ORIGIN[0])), 4),
        mass_offset=round(float(-side * (np.average(np.arange(w.size), weights=leaf) - ORIGIN[0])), 4),
        hits=hits,
        wood_hits=wood,
        loose=int(comp[1:, 0].sum()),
        height=r.brief()["height"],
    )


def calibrate(r, b, target):
    wood = bark(r.tree, block=b)
    lo, hi = 0.55, 1.85
    u = 1.0
    best = None
    for i in range(12):
        w, fol = render(r, b, u, wood)
        err = abs(fol / target - 1.0)
        if best is None or err < best[0]:
            best = err, w, fol, u
        if err < 0.002:
            break
        if fol < target:
            lo = u
        else:
            hi = u
        attempt = u * (target / max(fol, 1)) ** 0.43
        u = attempt if lo < attempt < hi else (lo + hi) * 0.5
    return best[1:]


def measure(seed):
    r, block = continue_to(seed, "raw", 1, 0)
    w, fol = render(r, block, 1.0, bark(r.tree))
    n = int(r.fresh.sum())
    rows = [diagnose(w, r, s, "raw", 1.0, fol, fol) for s in (-1, 1)]
    del w
    for side in (-1, 1):
        for mode in ("space", "both"):
            r, b = continue_to(seed, mode, side, n)
            w, count, scale = calibrate(r, b, fol)
            rows.append(diagnose(w, r, side, mode, scale, count, fol))
            del w
    (RAW / f"{seed}.json").write_text(json.dumps(rows))
    return rows


def photo(item):
    row, n = item
    seed, mode, side = [row[k] for k in ("seed", "mode", "side")]
    r, b = continue_to(seed, mode, side, n)
    w, _ = render(r, b, row["scale"], bark(r.tree, block=b))
    for k, t in site(side)[0].tiles.items():
        if k in w.tiles:
            np.copyto(w.tiles[k], t, where=t != 0)
        else:
            w.tiles[k] = t
    w.image(4, 10, size=(938, 938), frame=(*ORIGIN[:2], 359, 856), spp=12, mode="sun").save(
        OUT / f"equal-{seed}-{side}-{mode}.webp", quality=95
    )


def poster(seed, data):
    page = Image.new("RGB", (2292, 2048), PAPER)
    d = ImageDraw.Draw(page)
    write(d, 62, 52, "L I N D E N       /       固 定 叶 量", 26, GREEN, True)
    write(d, 59, 126, "阴影换到另一边，让树再多长几年", 52, INK, True)
    write(d, 2232, 130, f"种子 {seed:03d}    ·    同一视角与尺度", 26, MUTED, anchor="rm")
    for j, (mode, title) in enumerate(
        zip(("raw", "space", "both"), ("先长树再放桥", "只摸边界", "同时追光和避障"))
    ):
        x = 55 + 732 * j
        write(d, x, 219, title, 31, GREEN, True)
        for i, side in enumerate([-1, 1]):
            y = 265 + i * 842
            row = next(r for r in data if (r["seed"], r["mode"], r["side"]) == (seed, mode, side))
            frame(page, OUT / f"equal-{seed}-{side}-{mode}.webp", (x, y), (718, 718))
            dx = -row["mass_offset"] * side
            write(d, x, y + 755, f"叶量 {row['leaf']:,} 格", 25, INK)
            write(
                d,
                x + 712,
                y + 755,
                f"叶心{'向右' if dx > 0 else '向左'} {abs(dx):.0f} 格",
                25,
                INK,
                anchor="rm",
            )
            write(d, x, y + 797, f"{row['years']} 个生长季，叶簇尺寸乘 {row['scale']:.3f}", 24, MUTED)
    write(
        d,
        59,
        1991,
        "按实际占用的叶片体素配平。先长到相近的活跃梢数，再微调叶簇大小。叶心取所有叶片体素的几何中心。",
        24,
        MUTED,
    )
    page.save(OUT / f"equal-{seed:03d}.jpg", quality=95, subsampling=0)


def main(workers, n, photos, resume):
    RAW.mkdir(parents=True, exist_ok=True)
    tasks = range(1, n + 1)
    with ProcessPoolExecutor(workers) as pool:
        for rows in pool.map(measure, [i for i in tasks if not resume or not (RAW / f"{i}.json").exists()]):
            for r in rows:
                if r["mode"] != "raw" and (r["hits"] or r["loose"] or abs(r["err"]) > 0.005):
                    print(r)
    data = [r for i in tasks for r in json.loads((RAW / f"{i}.json").read_text())]
    (OUT / "equal.json").write_text(json.dumps(data, separators=(",", ":")))
    if photos:
        thumbs = [
            (r, next(q["live"] for q in data if q["mode"] == "raw" and q["seed"] == r["seed"]))
            for r in data
            if r["seed"] in photos
        ]
        with ProcessPoolExecutor(min(workers, 4)) as pool:
            list(pool.map(photo, thumbs))
        for i in photos:
            poster(i, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--photos", type=int, nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    main(**vars(ap.parse_args()))
