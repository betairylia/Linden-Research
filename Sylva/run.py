"""Generate the eight-case matrix; read back and test each file separately."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
from PIL import Image
from scipy.ndimage import label

from atelier import Kit, ROOT, World
import vox
from environment import make_site
from habitat import landscape, supports
from planners import growth, search, relax
from routes import connect, walk
from schema import PROGRAMS
from village import assemble

MODELS = {"growth": growth, "search": search, "relax": relax}
CASES = [
    ("tree", "smith"),
    ("tree", "inn"),
    ("tree", "post"),
    ("co", "smith"),
    ("cliff", "smith"),
    ("flower", "smith"),
    ("cave", "smith"),
    ("tree", "rush"),
]
OUT = ROOT / "out"
BUILD = ROOT / "build"
PREVIEW = ROOT / "preview"
EXE = BUILD / ("render.exe" if sys.platform == "win32" else "render")


def dumps(data):
    return json.dumps(
        data, ensure_ascii=False, default=lambda x: np.asarray(x).tolist(), separators=(",", ":")
    )


def render(stem, size, samples, yaw=23, pitch=22, tag=""):
    target = PREVIEW / (stem + tag + ".png")
    raw = BUILD / (target.stem + ".rgb")
    subprocess.run(
        [EXE, OUT / (stem + ".vox"), raw, *map(str, [size, size, yaw, pitch, samples])], check=True
    )
    image = Image.frombytes("RGB", (size, size), raw.read_bytes())
    image.save(target, compress_level=2)
    raw.unlink()


def build(key):
    method, kind, job, seed, size, samples = key
    name = f"{method}-{kind}-{job}-{seed}"
    try:
        t = perf_counter()
        kit = Kit.load(ROOT / "art" / "kit")
        site = make_site("tree" if kind == "co" else kind, seed, kind == "co")
        program = PROGRAMS[job]
        plan = MODELS[method].plan(site, program, seed)
        lines = connect(site, plan)
        world = World(kit)
        landscape(world, site)
        branches = supports(world, site, plan)
        places, shoots = assemble(world, site, program, plan, lines)
        # Count the tiny disconnected residue of rasterization before export.
        a = world.a
        labels, n = label(a != 0)
        counts = np.bincount(labels.ravel())
        keep = counts[1:].argmax() + 1
        loose = int(counts[1:].sum() - counts[keep])
        largest_lost = int(max((c for i, c in enumerate(counts) if i not in (0, keep)), default=0))
        a[labels != keep] = 0
        del labels
        gen = perf_counter() - t
        path = OUT / (name + ".vox")
        vox.write_vox(path, vox.VoxScene([vox.VoxModel(a, name)], kit.palette))
        read = vox.read_vox(path)
        b = read.models[0].voxels
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(read.palette[1:], kit.palette[1:])
        if b.max() >= 200:
            raise ValueError("unresolved swatch")
        for task in program.tasks:
            item = places[task]
            src = np.rot90(kit.pieces[task], item["turn"])
            lo = np.array(item["pos"]) - [src.shape[0] // 2, src.shape[1] // 2, 0]
            view = b[tuple(slice(i, i + n) for i, n in zip(lo, src.shape))]
            np.testing.assert_array_equal(view[src != 0], src[src != 0], err_msg=task)
        results = walk(b, site, places, program)
        route_lengths = [sum(np.linalg.norm(np.diff(r["points"], axis=0), axis=1)) for r in lines]
        record = dict(
            id=name,
            method=method,
            site=kind,
            job=job,
            seed=seed,
            program=asdict(program),
            layout=asdict(plan),
            routes=lines,
            stems=[s[:3] for s in site.stems],
            branches=branches,
            places=places,
            shoots=shoots,
            seconds=round(gen, 3),
            removed=loose,
            largest_lost=largest_lost,
            count=int(np.count_nonzero(a)),
            span=round(sum(route_lengths), 2),
            shaft=bool(not b[121:136, 24:39, 14:92].any() and b[121:136, 24:39, 92:95].all()),
            **results,
        )
        (OUT / (name + ".json")).write_text(dumps(record), encoding="utf8")
        encoded = base64.b64encode(gzip.compress(b.tobytes(), compresslevel=2, mtime=0)).decode()
        (OUT / (name + ".js")).write_text('window.SYLVA_DATA="' + encoded + '";', encoding="ascii")
        if size:
            render(name, size, samples)
        print(name, results["entry"], "trim", loose, largest_lost, "%.2fs" % (perf_counter() - t), flush=True)
        return record
    except Exception as exc:
        print(name, traceback.format_exc(), flush=True)
        return dict(id=name, error=str(exc))


def index():
    rows = [json.loads(f.read_text(encoding="utf8")) for f in sorted(OUT.glob("*.json"))]
    palette = Kit.load(ROOT / "art" / "kit").palette.tolist()
    (OUT / "index.js").write_text(
        "window.PALETTE=" + dumps(palette) + ";\nwindow.SCENES=" + dumps(rows) + ";", encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--cases", nargs="+", type=int, default=list(range(len(CASES))))
    ap.add_argument("--size", type=int, default=720)
    ap.add_argument("--samples", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--index", action="store_true")
    args = ap.parse_args()
    for folder in (OUT, BUILD, PREVIEW):
        folder.mkdir(exist_ok=True)
    if not args.index:
        if not EXE.exists() or EXE.stat().st_mtime < (ROOT / "render.rs").stat().st_mtime:
            subprocess.run(["rustc", "--edition=2021", "-O", ROOT / "render.rs", "-o", EXE], check=True)
        keys = [
            (method, *CASES[k], seed, args.size, args.samples)
            for seed in args.seeds
            for k in args.cases
            for method in args.methods
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(build, keys))
        print(
            len(results),
            "attempts,",
            sum("error" in r for r in results),
            "errors,",
            sum(bool(r.get("passed")) for r in results),
            "walkable",
        )
        (BUILD / "last-run.json").write_text(dumps(results), encoding="utf8")
        if any("error" in row for row in results):
            raise SystemExit("Build errors, index not refreshed. See build/last-run.json.")
    index()
