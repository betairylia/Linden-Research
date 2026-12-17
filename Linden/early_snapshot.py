"""Snapshot driver for the initial compact search ranges, before widening."""
import numpy as np
from linden.assemble import generate, Study
from linden.measure import projections, diversity, crop
from linden.palette import palette
from linden.volume import ROOT
import json
import sys
import subprocess

if subprocess.check_output(["git", "diff", "9dbb4d4", "--name-only", "--", "linden/"], cwd=ROOT).strip():
    raise SystemExit("Snapshot requires the generator at 9dbb4d4. See studies.morphology for today's study.")
path = ROOT / "build" / "first"
path.mkdir(exist_ok=True, parents=True)
m = sys.argv[1]
rows = []
masks = []
for k in range(1, 25):
    b = generate(m, k, "knoll", Study(surroundings=False))
    ar = b.canvas.a
    view = projections(ar)
    masks.append(view)
    row = dict(
        seed=k, dimensions=list(crop(ar).shape), total=int(np.count_nonzero(ar)), strokes=len(b.plan.strokes)
    )
    if k <= 6:
        b.canvas.image(palette(b.plan.theme), 360, 26, 21, 16, clay=True).save(
            path / f"{m}-{k}.webp", quality=91
        )
    rows.append(row)
    del b, ar
    print(m, k, flush=True)
np.savez_compressed(path / f"{m}.npz", views=masks)
(path / f"{m}.json").write_text(
    json.dumps(
        dict(version="9dbb4d4", methods=m, rows=rows, pairs=diversity(masks), first6=diversity(masks[:6])),
        indent=2,
    )
)
