"""Measure the fraction of existing street pixels seen through the canopy.

Each pair of exact orthographic rays has the same origin and direction.
Water, rocks and tree material use banks outside the original town.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from linden.city.aperture import VIEWS
from linden.volume import BUILD
from linden.world import World

HELD = ((12.0, 20.0), (-40.0, 26.0), (42.0, 21.0), (92.0, 23.0), (177.0, 18.0))
ALL = VIEWS + HELD


def cameras(z=872.0, span=2920.0, views=ALL):
    return [[yaw, pitch, 2048.0, 2048.0, z, span] for yaw, pitch in views]


def capture(cache, frames, size=(1440, 960)):
    w, h = size
    with TemporaryDirectory(dir=BUILD) as path:
        dest = Path(path) / "samples.bin"
        World(4096).track(dest, frames, size=size, spp=1, mode="identity", cache=cache)
        return np.fromfile(dest, dtype="u1").reshape((len(frames), h, w, 3))[..., :2].copy()


def compare(a, b, views=ALL):
    same = (a == b).all(axis=3)
    rows = []
    for k, (i, j) in enumerate(views):
        ids = a[k, :, :, 0]
        visible = same[k]

        def pair(mask):
            return [int((mask & visible).sum()), int(mask.sum())]

        rows.append(
            dict(
                yaw=i,
                pitch=j,
                trained=(i, j) in VIEWS,
                all=pair(ids != 0),
                roof=pair(((1 <= ids) & (ids <= 9)) | ((71 <= ids) & (ids < 91))),
                glass=pair(((91 <= ids) & (ids <= 100)) | ((128 <= ids) & (ids < 133))),
                crown=int(((b[k, :, :, 0] >= 170) & (b[k, :, :, 0] < 190)).sum()),
            )
        )
    return rows


def ratio(report, key, selected=slice(None)):
    x = np.array([r[key] for r in report[selected]])
    return x[:, 0] / np.maximum(1, x[:, 1])


def sample(cache, base):
    world = capture(cache, cameras())
    return compare(base, world)
