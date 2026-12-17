"""Matched cameras and voxels, including side and rear views withheld during growth.

python -m studies.canopies --ids 8 2 6 42 12 211 --resume
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from linden.city.canopy import MAY, cultivate
from linden.volume import BUILD

from .festival import at_height
from .ports import serialize
from .vespers import OUT
from .visibility import cameras, capture, compare, ratio

SAVE = OUT / "leaves"
MODES = ("round", "open", "arch", "arcade")
VANTAGE = (0, 7)


def observe(w, temp, seed, mode, *, draw=True):
    prefix = f"{seed:03}-{mode}"
    cache = temp / "tree.lnd"
    w.native_file(cache)
    views = cameras()
    seen = capture(cache, views)
    if draw:
        dest = temp / "color.rgb"
        size = (1572, 1048)
        w.track(dest, [views[k] for k in VANTAGE], spp=3, mode="sun", size=size, cache=cache)
        with dest.open("rb") as src:
            for k in VANTAGE:
                photo = Image.frombytes("RGB", size, src.read(3 * size[0] * size[1]))
                photo.save(SAVE / f"{prefix}-{k}.jpg", quality=94, subsampling=0)
    return seen


def trial(town, temp, base, mode):
    seed = town.map.seed
    forest = cultivate(town, MAY, mode=mode, braces=False, reserve=0.39 if mode == "arcade" else 0.25)
    result = forest.record()
    w, contacts = forest.draw()
    result["contact"] = contacts
    a = w.audit(find_pieces=True)
    result["audit"] = a
    if a["outside"]:
        result["fragments"] = w.stage.pieces()[1:16].tolist()
    print(seed, mode, "junctions", contacts, "detached", a["outside"], flush=True)
    new = observe(w.stage, temp, seed, mode)
    data = compare(base, new)
    result["seen"] = data
    print(seed, mode, result["canopy"], ratio(data, "all").round(3), flush=True)
    return result


def run(ids, modes, *, resume):
    SAVE.mkdir(exist_ok=True, parents=True)
    path = SAVE / "samples.json"
    old = json.loads(path.read_text()) if path.exists() and resume else []
    records = {(a["seed"], a["kind"]): a for a in old}
    for seed in ids:
        needed = [mode for mode in modes if (seed, mode) not in records]
        if not needed:
            continue
        print("town", seed, needed, flush=True)
        town = at_height(seed)
        with TemporaryDirectory(dir=BUILD) as tmp:
            root = Path(tmp)
            base = observe(town.stage, root, seed, "bare")
            for mode in needed:
                records[seed, mode] = trial(town, root, base, mode)
                results = [records[k] for k in sorted(records)]
                path.write_text(json.dumps(results, default=serialize))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--ids", nargs="+", type=int, default=[8, 2, 6, 42, 12, 211])
    cli.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    cli.add_argument("--resume", action="store_true")
    opt = cli.parse_args()
    run(opt.ids, opt.modes, resume=opt.resume)
