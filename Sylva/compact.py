"""Build a static Sylva distribution from the original run.py / verify.py outputs.

Usage: python compact.py SOURCE DESTINATION
Use a separate destination. Requires Python 3.11+, NumPy, Pillow with WebP.
Copy the unchanged README, results, artwork and source alongside the output.
The two HTML files next to this script are the web templates.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image

TEMPLATES = Path(__file__).resolve().parent


def volume(out, stem):
    """Read original orbit data in NumPy C order."""
    wrapper = (out / (stem + ".js")).read_text("ascii")
    prefix = 'window.SYLVA_DATA="'
    if not wrapper.startswith(prefix) or not wrapper.endswith('";'):
        raise ValueError(f"{stem}: source needs the original viewer payload")
    raw = gzip.decompress(base64.b64decode(wrapper[len(prefix):-2], validate=True))
    a = np.frombuffer(raw, np.uint8)
    if a.size != 256**3 or a.max() == 255:
        raise ValueError(f"{stem}: expected a 256³ volume, color 255 reserved for erasures")
    return a


def encode(a):
    """Two planes (color and length) plus uint32 exceptions for runs >= 255."""
    starts = np.insert(np.flatnonzero(a[1:] != a[:-1]) + 1, 0, 0)
    sizes = np.diff(np.append(starts, a.size))
    return b"".join([
        struct.pack("<I", len(starts)),
        a[starts].tobytes(),
        np.minimum(sizes, 255).astype("u1").tobytes(),
        sizes[sizes >= 255].astype("<u4").tobytes(),
    ])


def package(src, dest, stem, reference, base):
    a = base if stem == reference else volume(src, stem)
    # Keep the exact MagicaVoxel header and scene graph. Only XYZI entries
    # are reconstructed in the browser, so names and palette survive intact.
    original = (src / (stem + ".vox")).read_bytes()
    size = struct.unpack_from("<I", original, 56)[0]
    if original[44:48] != b"XYZI" or size != np.count_nonzero(a):
        raise ValueError(f"{stem}: inconsistent scene or voxel count")
    metadata = original[:60] + original[60 + 4 * size:]
    if a is base:
        parent = ""
        delta = a
    else:
        parent = reference
        # Omit matching spans, including the natural scenery shared by
        # models of the same seed. The change to air has a separate opcode.
        delta = np.where(a == base, 0, np.where(a == 0, 255, a))
    raw = encode(delta) + metadata
    data = base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")
    wrapper = 'document.currentScript.scene=["' + parent + '","' + data + '"];'
    (dest / (stem + ".js")).write_text(wrapper, encoding="ascii")
    shutil.copyfile(src / (stem + ".json"), dest / (stem + ".json"))


def group(source, output, reference, ids):
    base = volume(source, reference)
    for stem in ids:
        package(source, output, stem, reference, base)


def preview(path, folder):
    with Image.open(path) as image:
        # Preserve every pixel on route diagrams, especially text and fine paths.
        image.save(folder / (path.stem + ".webp"), quality=90, method=6,
                   lossless=path.stem.endswith("-plan"))


def build(source, dest, workers):
    out, art = dest / "out", dest / "preview"
    if dest == source:
        raise ValueError("Choose a separate output directory")
    out.mkdir(exist_ok=True, parents=True)
    art.mkdir(exist_ok=True)
    groups = {}
    for layout in sorted((source / "out").glob("*.json")):
        row = json.loads(layout.read_text("utf8"))
        site = "tree" if row["site"] == "co" else row["site"]
        reference = f"growth-{site}-smith-{row['seed']}"
        groups.setdefault(reference, []).append(row["id"])
    if sum(map(len, groups.values())) != 144 or len(groups) != 24:
        raise ValueError("The complete 144-scene matrix is required")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(group, source / "out", out, ref, ids) for ref, ids in groups.items()]
        jobs.extend(pool.submit(preview, image, art) for image in (source / "preview").glob("*.png"))
        for job in jobs:
            job.result()
    shutil.copyfile(source / "out/index.js", out / "index.js")
    for filename in ["compact.py", "compact.js", "index.html", "orbit.html"]:
        if dest != TEMPLATES:
            shutil.copyfile(TEMPLATES / filename, dest / filename)
    print("144 scenes published in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build(args.source.resolve(), args.destination.resolve(), args.workers)
