"""Compare an evenly lit railing with one that makes way for the doorway."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from linden.lookout import gazes, guide
from linden.palette import palette
from linden.twins import pair
from linden.volume import BUILD
from linden.world import eye

from .bridges import OUT, TMP

SIZE = (182, 116)
N = 9


def positions(site, street):
    return [(gazes(street, i, 9), d.at(1, 0, 13.0)) for i, d in enumerate(site.mouths)]


def mark(site, w, tags):
    """Label each entry from both jambs up to the cornice, leaving paint intact."""
    result = []
    for i, d in enumerate(site.mouths):
        lo = np.rint(d.center).astype(int) - [27, 27, -1]
        codes = w.patch(lo, (55, 55, 30))
        x, y, z = np.ogrid[:55, :55, :30]
        u, v = x + lo[0] - d.center[0], y + lo[1] - d.center[1]
        a, b = d.out
        gate = (abs(v * a - u * b) <= 17.0) & (abs(u * a + v * b - 1) <= 8.0)
        part = gate & ((codes >> 8) == tags[i])
        cursor = w.banks[tags[i]].copy()
        cursor[0, 2] = 99
        tag = w.add(cursor)
        result.append(tag)
        w.stamp(np.where(part, codes & 255, 0).astype("u1"), lo, tag)
    return result


def record(w, angles, keys):
    with TemporaryDirectory(dir=BUILD) as d:
        disk = Path(d)
        cache = disk / "model.lnd"
        w.native_file(cache)
        result = []
        for name in keys:
            dest = disk / (name + ".rgb")
            w.track(dest, angles, size=SIZE, spp=3 if name == "night" else 1, mode=name, cache=cache)
            result.append(np.fromfile(dest, np.uint8).reshape(2, -1, SIZE[1], SIZE[0], 3))
        return result


def capture(site, street, method, best):
    w, tags, check = site.install(method, best)
    doors = mark(site, w, tags)
    walk = positions(site, street)
    sky = [eye(origin, goal, 56.0) for eyes, goal in walk for origin in eyes]
    ids, render = record(w, sky, ["identity", "night"])
    alone = w.copy()
    for tile in alone.tiles.values():
        tag = tile >> 8
        tile[(tag != doors[0]) & (tag != doors[1])] = 0
    (before,) = record(alone, sky, ["identity"])
    target = before[..., 1] == np.asarray(doors)[:, None, None, None]
    seen = (before == ids).all(-1) & target
    bank = w.add(palette("juniper"))
    lamps = (ids[..., 1] == bank) & (ids[..., 0] >= 128) & (ids[..., 0] <= 132)
    # Identical foot-level shots. Compare common planks, not extra paving
    # which appears when a lamp is moved, and never use the bright lamp itself.
    after = []
    for goal in [0, 1]:
        for d in np.linspace(35, street.length - 35, N):
            s = d if goal else street.length - d
            after.append(eye(street.at(s, 0, 16.5), street.at(s + (15 if goal else -15)), 55.0))
    support, walkway = record(w, after, ["identity", "night"])
    deck = (support[..., 1] == bank) & (support[..., 0] >= 53) & (support[..., 0] <= 57)
    lum = walkway.astype("f") @ np.array([0.22, 0.70, 0.08], dtype="f")
    score = dict(
        clear=check["reached"],
        mass=round(float(method.mass), 4),
        sag=round(float(best.peaks.max()), 5),
        target=target.sum((-1, -2)).tolist(),
        seen=seen.sum((-1, -2)).tolist(),
        watt=round(float((render[..., 0] > 214)[lamps].mean()), 5) if lamps.any() else 0,
        lamps=lamps.sum((-1, -2)).tolist(),
        pixels=int(np.prod(lamps.shape)),
    )
    return score, deck, lum, w


def run_one(i, photos):
    a = pair(i)
    t, _ = a.road()
    s, _ = guide(a, t, light=1.6)
    fixtures = positions(s, t)
    data = {"seed": i}
    rows = []
    # Hold even the locations and volume budget of the two extra pillars.
    baseline = s.design(t).search(2).sites
    for name, walkers in [("tall", ()), ("low", fixtures)]:
        model = s.design(t, fixtures=dict(walkers=walkers))
        best = model.trial(baseline)
        score, mask, lum, w = capture(s, t, model, best)
        data[name] = score
        rows.append((mask, lum))
        if photos:
            prefix = OUT / f"lights{i:03}-{name}"
            cache = TMP / f"lights{i:03}-{name}.lnd"
            w.native_file(cache)
            for j, (v, goal) in enumerate(fixtures):
                for k, o in enumerate(v[2::2]):
                    w.look(o, goal + [0, 0, 10], 61, size=(860, 540), spp=16, mode="night", cache=cache).save(
                        str(prefix) + f"-{j}-{k}.webp", quality=95
                    )
            w.image(10, 14, size=(1800, 970), spp=12, mode="blue", cache=cache).save(
                str(prefix) + ".webp", quality=95
            )
        del w
    common = rows[0][0] & rows[1][0]
    data["overlap"] = int(common.sum())
    for name, (_, a) in zip(["tall", "low"], rows):
        y = a[common]
        data[name]["deck"] = np.percentile(y, [5, 25, 50, 75, 95]).round(3).tolist()
        data[name]["mean"] = round(float(y.mean()), 3)
    (TMP / f"light{i:03}.json").write_text(json.dumps(data))
    print(
        i, data["tall"]["clear"], data["low"]["clear"], data["tall"]["deck"], data["low"]["deck"], flush=True
    )
    return data


def run(workers, count, photo, resume):
    TMP.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if photo is not None:
        run_one(photo, True)
        return
    jobs = [i for i in range(1, 1 + count) if not resume or not (TMP / f"light{i:03}.json").exists()]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(run_one, jobs, [False] * len(jobs)))
    data = [json.loads((TMP / f"light{i:03}.json").read_text()) for i in range(1, 1 + count)]
    (OUT / "lighting.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--photo", type=int)
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
