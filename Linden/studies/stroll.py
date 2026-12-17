"""Build the double-click browser edition from the six audited LND2 scenes."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import struct
import subprocess
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from .footpack import BUILD, SEEDS
from .footpack import pack as pack_feet

ROOT = BUILD.parent
TRAILS = BUILD / "trails"
PLAY = ROOT / "Nightfall.html"


def prepare(seed):
    """Detail is needed above the paths, including several decks at one x,y."""
    pack_feet(seed)
    points = np.indices((32,) * 3).reshape(3, -1).T * 128 + 64
    with np.load(BUILD / f"feet-{seed}.npz") as data:
        feet = data["p"][::20].astype(float) + [0.5, 0.5, 16]
    d = cKDTree(feet).query(points)[0]
    # Subtract a safety margin in the viewer when selecting the level at runtime.
    np.searchsorted([233, 448, 950], d).astype("u1").tofile(TRAILS / f"mesh-{seed}.levels")


def compact(a):
    return json.dumps(a, ensure_ascii=False, separators=(",", ":"))


def key_for(k, level):
    x, y = k // 1024, k // 32 % 32
    if level == 3:
        return "sky"
    side = [3, 5, 10][level]
    return f"{level}-{x // side}-{y // side}"


def encode(data, level):
    """Eight compressible planes from the two u32 words per quad."""
    low, high = np.ascontiguousarray(data).view("<u4").reshape(-1, 2).T
    x, y, z = [((low >> shift) & 127).astype("u1") for shift in (0, 7, 14)]
    face = ((low >> 21) & 7).astype("u1")
    # The baker visits rows in face coordinates, regardless of world axis.
    # Store the position increments in this frame, wrapping at the tile side.
    u = np.where(face < 2, y, np.where(face < 4, z, x))
    v = np.where(face < 2, z, np.where(face < 4, x, y))
    t = np.where(face < 2, x, np.where(face < 4, y, z))
    planes = np.empty((8, len(low)), dtype="u1")
    for plane, coord in zip(planes[:3], (u, v, t)):
        plane[0] = coord[0]
        np.subtract(coord[1:], coord[:-1], out=plane[1:])
        plane &= (128 >> level) - 1
    planes[3] = face | (((high >> 15) & 15) << 3)
    planes[4] = (low >> 24) & 127
    planes[5] = high & 127
    planes[6] = high >> 7
    planes[7] = (high >> 27) | ((low >> 31) << 5)
    # Occupancy of exposed cells suffices for exact per-corner AO in JS.
    return gzip.compress(planes.tobytes(), compresslevel=5, mtime=0)


def emit(path, group):
    name, entries = group
    data = np.concatenate([q for _, q in sorted(entries, key=lambda e: e[0])]).reshape(-1, 8)
    (level,) = {head[1] for head, _ in entries}
    blob = encode(data, level)
    (path / f"{name}.bin").write_bytes(blob)
    return name, len(blob), [row for row, _ in sorted(entries, key=lambda e: e[0])]


def pack(seed):
    path = TRAILS / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    with (BUILD / f"promenade-{seed}.lnd").open("rb") as f:
        magic, world, banks, _ = struct.unpack("<4sIII", f.read(16))
        assert magic == b"LND2" and world == 4096 and banks <= 16
        pal = base64.b64encode(f.read(1024 * banks)).decode()
    drive = json.loads((BUILD / "rotors" / f"{seed}.json").read_text(encoding="utf8"))
    streams = defaultdict(list)
    with (TRAILS / f"mesh-{seed}.raw").open("rb") as f:
        while hdr := f.read(16):
            k, lv, body, n = struct.unpack("<4I", hdr)
            q = np.fromfile(f, dtype="u1", count=n * 8).reshape(n, 8)
            streams[key_for(k, lv)].append(((k, lv, body, n), q))
    with ThreadPoolExecutor(4) as pool:
        groups = list(pool.map(lambda group: emit(path, group), sorted(streams.items())))
    keys = {tuple(v[:3]) for _, _, items in groups for v in items}
    assert all((k, 3, m) in keys for k, l, m in keys)
    scene = dict(seed=seed, palette=pal, drive=drive, groups=groups)
    (path / "index.js").write_text("document.currentScript.scene=" + compact(scene) + ";\n", encoding="utf8")
    print(seed, len(groups), "packets", round(sum(q for _, q, _ in groups) / 2**20, 2), "MiB", flush=True)


def archive():
    out = ROOT / "Nightfall.zip"
    files = [PLAY, *sorted((ROOT / "stroll").glob("*.js")), *sorted((ROOT / "stroll").glob("*.css"))]
    for seed in SEEDS:
        path = TRAILS / str(seed)
        index = path / "index.js"
        scene = json.loads(index.read_text(encoding="utf8").split("=", 1)[1].strip().removesuffix(";"))
        files.extend([index, TRAILS / f"feet-{seed}.js"])
        files.extend(path / (k + ".js") for k, _, _ in scene["groups"])
        files.append(ROOT / "plates" / "city" / "promenade" / f"{seed:03}" / "0.jpg")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT))
        doc = ROOT / "stroll" / "README.md"
        if doc.is_file():
            z.write(doc, "README.md")
    print(out, out.stat().st_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*", type=int)
    parser.add_argument("--pack", action="store_true", help="reuse existing surface caches")
    parser.add_argument("--archive", action="store_true", help="zip the built browser edition")
    args = parser.parse_args()
    if args.archive:
        return archive()
    ids = args.ids or SEEDS
    if not args.pack:
        proc = BUILD / "bake.exe"
        subprocess.run(["rustc", "--edition=2021", "-O", ROOT / "stroll" / "mesh.rs", "-o", proc], check=True)
    for seed in ids:
        if not args.pack:
            prepare(seed)
            subprocess.run([proc, str(seed)], cwd=ROOT, check=True)
        pack(seed)
        from .offline import wrap

        wrap(seed)


if __name__ == "__main__":
    main()
