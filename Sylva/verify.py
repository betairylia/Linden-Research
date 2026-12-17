"""Repeat all checks from disk. Also produce raw route, topology and paired results."""

import base64
import csv
import gzip
from hashlib import sha256
import json
from statistics import mean

import numpy as np
from scipy.ndimage import label
from PIL import Image, ImageDraw

from run import ROOT, OUT, PREVIEW, Kit, MODELS, CASES, PROGRAMS, make_site, walk, vox, dumps
from planners.growth_bench import graph_key, inspect_layout


def plan_image(a, r, kit):
    """Look down on the occupied floor band. Show only the surface of that 16-voxel slice."""
    cut = a[:, :, 94:110]
    height = 15 - cut[:, :, ::-1].astype(bool).argmax(axis=2)
    top = np.take_along_axis(cut, height[:, :, None], axis=2)[:, :, 0]
    rgb = kit.palette[top, :3].astype(float)
    rgb *= np.where(height[:, :, None] == 0, 0.95, 1.03)
    rgb[top == 0] = [238, 234, 214]
    # Desaturate stems and stone so furniture and the traveled path read clearly.
    old = (top > 0) & (top <= 32)
    rgb[old] = rgb[old] * 0.42 + np.array([238, 234, 214]) * 0.58
    im = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8").transpose(1, 0, 2)[::-1]).resize(
        (1024, 1024), Image.Resampling.NEAREST
    )
    draw = ImageDraw.Draw(im)
    path = next((q for q in r["workflow"] if q["src"] == "forge" and q["dst"] == "anvil"), r["workflow"][0])
    coords = [(4 * x + 2, 4 * (255 - y) + 2) for x, y in path["points"]]
    draw.line(coords, fill="#fffbe6", width=14, joint="curve")
    draw.line(coords, fill="#047b81", width=8, joint="curve")
    for x, y in (coords[0], coords[-1]):
        draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill="#036162", outline="#fff9e9", width=4)
    im.save(PREVIEW / (r["id"] + "-plan.png"))


def check(r, kit):
    name = r["id"]
    f = OUT / (name + ".vox")
    model = vox.read_vox(f)
    a = model.models[0].voxels
    assert a.shape == (256,) * 3 and len(model.models) == 1
    assert label(a != 0)[1] == 1 and np.count_nonzero(a) == r["count"]
    assert np.array_equal(model.palette[1:], kit.palette[1:])
    code = f.with_suffix(".js").read_text(encoding="ascii").split('"')[1]
    assert gzip.decompress(base64.b64decode(code)) == a.tobytes()
    assert not a[121:136, 24:39, 14:92].any() and a[121:136, 24:39, 92:95].all()
    # Cargo clearance includes a standing avatar riding in the center of the pallet.
    assert not a[124:132, 27:35, 95:109].any()
    assert a[124:132, 20:24, 16].all() and not a[124:132, 20:24, 17:31].any()
    site = make_site("tree" if r["site"] == "co" else r["site"], r["seed"], r["site"] == "co")
    program = PROGRAMS[r["job"]]
    layout = MODELS[r["method"]].plan(site, program, r["seed"])
    assert not inspect_layout(site, program, layout)["error"]
    for p, q in zip(layout.pods, r["layout"]["pods"], strict=True):
        assert np.allclose([p.x, p.y, p.r], [q["x"], q["y"], q["r"]]) and list(p.tasks) == q["tasks"]
    for name_ in program.tasks:
        pl = r["places"][name_]
        source = np.rot90(kit.pieces[name_], pl["turn"])
        xs, ys, z = pl["pos"]
        x, y = xs - source.shape[0] // 2, ys - source.shape[1] // 2
        frame = a[x : x + source.shape[0], y : y + source.shape[1], z : z + source.shape[2]]
        assert (frame[source != 0] == source[source != 0]).all()
    walk2 = walk(a, site, r["places"], program)
    assert (
        walk2["passed"] and walk2["entry"] == r["entry"] and dumps(walk2["workflow"]) == dumps(r["workflow"])
    )
    with Image.open(PREVIEW / (name + ".png")) as im:
        im.verify()
    plan_image(a, r, kit)
    metrics = dict(
        id=name,
        method=r["method"],
        site=r["site"],
        job=r["job"],
        seed=r["seed"],
        pods=len(layout.pods),
        edges=len(layout.edges),
        topology=graph_key(layout.edges, len(layout.pods)),
        route_span=r["span"],
        max_entry=max(r["entry"].values()),
        removed=r["removed"],
        voxels=r["count"],
        workflow=" / ".join(f"{w['src']}>{w['dst']} {w['steps']}" for w in r["workflow"]),
        sha256=sha256(f.read_bytes()).hexdigest(),
        volume_sha256=sha256(a.tobytes()).hexdigest(),
    )
    return metrics


def negative(r):
    site = make_site("tree", 1)
    a = vox.read_vox(OUT / (r["id"] + ".vox")).models[0].voxels
    # Seal all doors to the public entrance by isolating the lift.
    a[114:143, 17:46, 95:111] = 34
    a[119:138, 22:41, 95:111] = 0
    assert not walk(a, site, r["places"], PROGRAMS["smith"])["passed"]


def sheet(path, rows):
    with open(ROOT / path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def paired(rows):
    pairs = []
    for m in MODELS:
        for seed in range(1, 7):
            pair = dict(method=m, seed=seed)
            for j in ("smith", "rush"):
                r = rows[f"{m}-tree-{j}-{seed}"]
                pair[j] = next(
                    w["steps"] for w in r["workflow"] if w["src"] == "forge" and w["dst"] == "anvil"
                )
                pair[j + "_together"] = int(r["places"]["forge"]["pod"] == r["places"]["anvil"]["pod"])
            pair["saved"] = pair["smith"] - pair["rush"]
            pairs.append(pair)
        print(
            m,
            {k: round(mean(x[k] for x in pairs if x["method"] == m), 2) for k in ("smith", "rush", "saved")},
        )
    sheet("paired.csv", pairs)


if __name__ == "__main__":
    kit = Kit.load(ROOT / "art" / "kit")
    rows = {f.stem: json.loads(f.read_text(encoding="utf8")) for f in sorted(OUT.glob("*.json"))}
    assert set(rows) == {f"{m}-{s}-{j}-{n}" for m in MODELS for s, j in CASES for n in range(1, 7)}
    assert (OUT / "index.js").read_text(encoding="utf8") == (
        "window.PALETTE="
        + dumps(kit.palette.tolist())
        + ";\nwindow.SCENES="
        + dumps(list(rows.values()))
        + ";"
    )
    results = []
    for r in rows.values():
        try:
            results.append(check(r, kit))
        except Exception:
            print("Failure in", r["id"])
            raise
    negative(rows["search-tree-smith-1"])
    sheet("results.csv", results)
    paired(rows)
    print(len({x["volume_sha256"] for x in results}), "different voxel grids")
    print(
        "Verified",
        len(results),
        "VOX and browser volumes, mandatory assets, lift and workflow. Blocked exit rejected.",
    )
