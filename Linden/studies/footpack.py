"""Pack the existing walk audit for stroll. Run python -m studies.footpack [seed ...]."""

import argparse
import base64
import gzip
import json
import struct
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parents[1] / "build"
SEEDS = (2, 6, 8, 12, 42, 211)


def pack(seed):
    marks = json.loads((BUILD / f"marks-{seed}.json").read_text(encoding="utf-8"))
    with np.load(BUILD / f"feet-{seed}.npz") as data:
        points, steps = data["p"], data["next"]
    n = len(points)
    if marks["graph"]["seed"] != seed or n != marks["graph"]["stances"]:
        raise ValueError("Mismatched city and walking data")
    for mark in marks["places"]:
        if points[mark["idx"]].tolist() != mark["stand"]:
            raise ValueError(f"Wrong landing for {mark['item']}")
    # Points are in x, y, z order. Successive differences compress well even
    # when one column has several decks. Unsigned deltas wrap modulo 65536.
    planes = np.empty((5, n), dtype="<u2")
    planes[:3, 0] = points[0]
    np.subtract(points[1:].T, points[:-1].T, out=planes[:3, 1:])
    # Store only east and north. Backlinks are the exact inverse, including
    # the missing links where a step would have insufficient headroom.
    for axis in (0, 1):
        back, ahead = steps[:, 2 * axis : 2 * axis + 2].T
        src = np.flatnonzero(ahead >= 0)
        dst = ahead[src]
        if np.count_nonzero(back >= 0) != len(src) or not np.array_equal(back[dst], src):
            raise ValueError("Asymmetric footpaths")
        delta = dst - src
        if np.any((delta < 1) | (delta > 65535)):
            raise ValueError("Neighbour offset does not fit 16 bits")
        planes[3 + axis].fill(0)
        planes[3 + axis, src] = delta

    text = json.dumps(marks, separators=(",", ":"), ensure_ascii=False).encode()
    raw = struct.pack("<I", n) + planes.tobytes() + text
    blob = gzip.compress(raw, compresslevel=6, mtime=0)
    # A classic script can load from a local file. Keep the data on its own
    # script element so overlapping city loads need no shared callback.
    out = BUILD / "trails" / f"feet-{seed}.js"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b'document.currentScript.footpack="' + base64.b64encode(blob) + b'";\n')
    print(f"{seed:03}: {n:,} stances, {out.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="*", default=SEEDS)
    for number in parser.parse_args().seeds:
        pack(number)
