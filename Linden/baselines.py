"""Re-render all sixty archived cottages with the exact same clay material."""

import argparse
import json
from pathlib import Path

import numpy as np

from linden.vox import read_volume
from linden.measure import diversity, projections
from linden.volume import Canvas, N, ROOT


def baseline(directory, output):
    output.mkdir(exist_ok=True, parents=True)
    studies = sorted((directory / "approaches").glob("[0-9][0-9]-*"))
    assert len(studies) == 10
    rows = {}
    for folder in studies:
        masks = []
        sizes = []
        for k in range(1, 7):
            source = folder / f"out/reference/flat/cottage/seed{k}/house.vox"
            a, palette, _ = read_volume(source)
            sizes.append(a.shape)
            masks.append(projections(a))
            vol = Canvas()
            first = (N - np.array(a.shape)) // 2
            off = tuple(slice(int(l), int(l + s)) for l, s in zip(first, a.shape))
            vol.a[off] = a
            im = vol.image(palette, 360, 26, 21, 16, clay=True)
            im.save(output / f"{folder.name[:2]}-{k}.webp", quality=91)
        rows[folder.name] = dict(shapes=sizes, gaps=diversity(masks))
        print(folder.name, round(float(np.median(rows[folder.name]["gaps"])), 3), flush=True)
    (output / "measure.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("house_gen", type=Path, help="Root of the original house-gen archive")
    ap.add_argument("--output", type=Path, default=ROOT / "plates" / "archive")
    args = ap.parse_args()
    baseline(args.house_gen, args.output)
