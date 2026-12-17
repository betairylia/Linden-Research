"""Change only the search over the joint set of houses and roots."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import argparse
import json

from .bearings import OUT, breeze
from linden.volume import BUILD
from linden.habits import grow
from linden.fig import Grove
from linden.lantern import lantern, scene
from linden.cambium import fibers
from linden.coupled import Market
from linden.foliage import swatches


def evaluate(i, side, market, house, w, first, views):
    g = market.g
    choices = list(market.alternatives(w, house, side))
    label = "left" if side < 0 else "right"
    if choices[0].place.loc.tolist() != first["loc"]:
        raise ValueError(f"Could not reproduce first pose for {i}")
    record = dict(candidates=len(choices), initial=choices[0].record())
    failure = []
    for index, r in sorted(enumerate(choices), key=lambda t: t[1].score):
        try:
            model = scene(g, house, r.place, r.roots, w)
        except ValueError as e:
            failure.append(str(e))
            continue
        data = r.record()
        wind = [g.limbs.frame.loaded(breeze(g, house, r.place, sign)) for sign in (-1, 1)]
        data["wind"] = [round(g.props.support(u, r.roots).energy, 6) for u in wind]
        record.update(final=data, index=index)
        if i <= views:
            pal = swatches("banyan", house.theme)
            model.image(pal, 548, 9, 12, 8, frame=(192, 192, 164, 430), mode="portrait").save(
                OUT / f"joint{i:03}-{label}.webp", quality=93
            )
        break
    record.update(rejected=failure)
    return record


def one(job):
    ref, views = job
    i = ref["seed"]
    g = Grove(grow(i, "banyan"))
    h = lantern(i)
    w = fibers(g.tree, root_scale=0.79)
    market = Market(g)
    both = dict(seed=i)
    for side, k in [(-1, "left"), (1, "right")]:
        both[k] = evaluate(i, side, market, h, w, ref[k], views)
    (BUILD / "repose" / f"{i:03}.json").write_text(json.dumps(both))
    return both


def run(workers, views, count):
    (BUILD / "repose").mkdir(exist_ok=True)
    good = [r for r in json.loads((OUT / "results.json").read_text()) if "left" in r]
    with ProcessPoolExecutor(workers) as p:
        rows = list(p.map(one, [(r, views) for r in good[:count]]))
    (OUT / "joint.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--views", type=int, default=38)
    ap.add_argument("--count", type=int, default=256)
    run(**vars(ap.parse_args()))
