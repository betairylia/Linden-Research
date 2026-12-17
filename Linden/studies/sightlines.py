"""Look for the next landmark along an actual shortest walk.

Each sampled stance yields two 62 degree photographs. One faces forward
along the route and the other looks at the feature on top of the landmark.
A background identity comparison at the exact same pixel tells whether
the trees introduced an obstruction after building the streets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from linden.city.commission import FORMS
from linden.city.walkway import REQUIRED, tour
from linden.ink import Pens
from linden.volume import BUILD
from linden.world import World, eye

from .festival import at_height
from .pageant import write
from .vespers import OUT
from .visibility import capture

SIZE = (224, 126)
SHOTS = (840, 473)


def tag(town):
    """Mark only the original strokes of the petals, wheel, dials and globe.

    An item later painted over by a different material is no longer part
    of the sign. Use the same visible surface and a duplicate palette
    with an unused air entry so ray tracing can recover that subset.
    """
    w = town.stage
    result = {}
    for work in town.works:
        name = work.facts["kind"]
        source = work.bank
        if name == "Mint":
            p = work.wind().wheel().finish()
        else:
            mask = Pens()
            FORMS[name](town.streets[work.district], rise=work.rise, sign=mask)
            p = mask.finish()
            p.low += work.center
        ink = p.read(w)
        inside = (p.a != 0) & (source * 256 + p.a.astype("u2") == ink)
        if inside.sum() < 100:
            raise ValueError("Missing feature")
        art = w.banks[source].copy()
        art[0, 2] = 231
        bank = w.add(art)
        ink[inside] = bank * 256 + p.a[inside].astype("u2")
        w.stamp(ink, p.low, None, "overwrite")
        focus = p.low + np.argwhere(inside).mean(axis=0) + 0.5
        result[source] = dict(label=bank, focus=focus, volume=int(inside.sum()))
    return result


def pairs(town, graph, routes, order, labels, *, interval=36):
    by_kind = {w.facts["kind"]: w for w in town.works}
    shots = []
    samples = []
    for a, b in zip(order, order[1:]):
        target = by_kind[REQUIRED[b]]
        focus = labels[target.bank]["focus"]
        at = graph.points[routes[a, b]].astype(float) + [0.5, 0.5, 16.25]
        for s in range(0, len(at) - 1, interval):
            pos = at[s]
            lead = at[min(len(at) - 1, s + 34)] - at[max(0, s - 4)]
            if np.linalg.norm(lead[:2]) < 1.0:
                lead = at[s + 1] - pos
            look = lead.copy()
            # Raise the eye a little above the grade. Leave the pitch
            # identical for every forward shot, regardless of the target.
            look[2] = 0.164 * np.linalg.norm(lead[:2]) + 0.64 * lead[2]
            shots.extend([eye(pos, pos + look, 62), eye(pos, focus, 62)])
            samples.append(
                dict(
                    source=a,
                    goal=b,
                    bank=target.bank,
                    s=s,
                    steps=len(at) - 1,
                    eye=pos,
                    focus=focus,
                    distance=float(np.linalg.norm(pos - focus)),
                )
            )
    return shots, samples


def counts(base, ref, samples, labels):
    signs = np.zeros(256, bool)
    restore = np.arange(256, dtype="u1")
    for source, info in labels.items():
        signs[info["label"]] = True
        restore[info["label"]] = source
    trim = signs[base[:, :, :, 1]]
    base[:, :, :, 1] = restore[base[:, :, :, 1]]
    match = (base == ref).all(axis=3) & (base[:, :, :, 0] != 0)
    for j, r in enumerate(samples):
        for k, name in enumerate(["along", "turn"]):
            i = 2 * j + k
            mask = (base[i, :, :, 1] == r["bank"]) & (base[i, :, :, 0] != 0)
            visible = mask & match[i]
            r[name] = [int(visible.sum()), int(mask.sum())]
            r[name + "_sign"] = [int((visible & trim[i]).sum()), int((mask & trim[i]).sum())]
        r["retained"] = int(match[2 * j].sum())


def table(samples, order, threshold=56):
    summary = []
    for b in order[1:]:
        data = [r for r in samples if r["goal"] == b]
        row = dict(goal=b, kind=REQUIRED[b], steps=data[0]["steps"], total=len(data))
        for name in ["along", "turn", "along_sign", "turn_sign"]:
            for col, suffix in enumerate(["", "_bare"]):
                ok = [r["s"] for r in data if r[name][col] >= threshold]
                row[name + suffix] = dict(
                    count=len(ok), first=ok[0] if ok else None, last=ok[-1] if ok else None
                )
        summary.append(row)
    return summary


def inspect(cache, frames, samples, path, order):
    choice = []
    for b in order[1:]:
        ok = [i for i, r in enumerate(samples) if r["goal"] == b]
        ahead = [i for i in ok if samples[i]["along_sign"][0] >= 56]
        j = ahead[0] if ahead else max(ok, key=lambda i: samples[i]["turn_sign"][0])
        winner = max(ok, key=lambda i: samples[i]["along_sign"][0])
        choice.extend([2 * j, 2 * j + 1, 2 * winner])
    with TemporaryDirectory(dir=BUILD) as tmp:
        dest = Path(tmp) / "shots.rgb"
        World(4096).track(dest, [frames[i] for i in choice], size=SHOTS, spp=5, mode="sun", cache=cache)
        with dest.open("rb") as f:
            for j, i in enumerate(choice):
                photo = Image.frombytes("RGB", SHOTS, f.read(3 * SHOTS[0] * SHOTS[1]))
                photo.save(path / f"walk-{j:02}.jpg", quality=95, subsampling=0)
    return choice


def prepare(town, table, graph, seed):
    # Save the exact ordered footsteps for the browser edition.
    np.savez(BUILD / f"feet-{seed}.npz", p=graph.points.astype("u2"), next=graph.steps)
    places = []
    gates = []
    for i, site in enumerate(town.streets):
        prime = town.worker(i)
        for k in site.stalls:
            places.append(
                dict(
                    district=i,
                    item=k.item,
                    trade=k.business,
                    main=k is prime,
                    stand=k.stand,
                    socket=k.socket,
                    look=k.look,
                    idx=int(graph.at(k.stand)[0]),
                    level=max(0, -k.number),
                )
            )
        gates.append([int(k) for k in graph.at(site.gates)])
    write(
        BUILD / f"marks-{seed}.json",
        dict(
            graph=table,
            places=places,
            gates=gates,
            buildings=town.map.graph.uses,
            sites=town.map.sites,
            edges=town.map.graph.edges,
            doors={f"{i}-{j}": int(k) for (i, j), k in town.map.gates.items()},
            streets=[s.points[::6] for s in town.map.road],
            banks=len(town.stage.banks),
        ),
    )


def survey(seed, series="promenade", photo=True):
    album = OUT / series / f"{seed:03}"
    cache = BUILD / f"{series}-{seed}.lnd"
    record = json.loads((album / "record.json").read_text())
    town = at_height(seed, rise=514, monuments=True)
    graph, routes, walk = tour(town)
    for field in ["distances", "places", "edges", "stances", "items"]:
        if walk[field] != record["walk"][field]:
            raise ValueError(f"Changed journey {field}")
    order = walk["best"]["route"]
    prepare(town, walk, graph, seed)
    labels = tag(town)
    frames, samples = pairs(town, graph, routes, order, labels)
    print(seed, len(samples), "poses", flush=True)
    with TemporaryDirectory(dir=BUILD) as tmp:
        base = Path(tmp) / "town.lnd"
        town.stage.native_file(base)
        first = capture(base, frames, size=SIZE)
    del town, graph, routes
    seen = capture(cache, frames, size=SIZE)
    counts(first, seen, samples, labels)
    stats = table(samples, order)
    print(
        seed,
        [(r["kind"], r["total"], r["along_sign"]["count"], r["turn_sign"]["count"]) for r in stats],
        flush=True,
    )
    data = dict(
        size=SIZE, threshold=56, signs=labels, order=order, summary=stats, interval=36, samples=samples
    )
    write(album / "journey.json", data)
    if photo:
        data["chosen"] = inspect(cache, frames, samples, album, order)
        write(album / "journey.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ids", type=int, nargs="+")
    p.add_argument("--skip", action="store_true")
    p.add_argument("--series", default="promenade")
    args = p.parse_args()
    for i in args.ids:
        survey(i, args.series, not args.skip)
