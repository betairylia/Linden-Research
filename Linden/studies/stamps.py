"""Stress a rigid socket at many orientations and fractional-cell offsets."""

import argparse
import json
from collections import Counter

import numpy as np
from scipy import ndimage as nd

from linden.fixtures import ART, asset, instance, stamp
from .footing import OUT


def measure(t):
    a = asset(t["role"])
    sl, mask, i, j = instance(t["socket"], t["look"], a.shape)
    target = np.zeros((*mask.shape, a.shape[2]), np.uint8)
    target[mask] = a[i, j]
    loose = nd.label(target)[1] - 1
    _, _, contents = stamp(t)
    filled = np.zeros_like(target)
    filled[mask] = contents
    return dict(
        split=loose > 0,
        islands=loose,
        replaced=int(np.count_nonzero((target != 0) & (filled != target))),
        new=int(np.count_nonzero((target == 0) & (filled != 0))),
        remaining=nd.label(filled)[1] - 1,
    )


def study(n=1024):
    rng = np.random.default_rng(580)
    report = {}
    for name in ART:
        angles = (rng.random(n) + np.arange(n)) * np.pi * 2 / n
        sums = Counter()
        high = 0
        for t, offset in zip(angles, rng.random((n, 2))):
            r = dict(
                socket=[192 + float(offset[0]), 192 + float(offset[1]), 77],
                look=[np.cos(t), np.sin(t)],
                role=name,
            )
            s = measure(r)
            high = max(high, s["new"])
            sums.update(s)
        report[name] = dict(total=n, peak=high, **sums)
        print(name, report[name], flush=True)
    (OUT / "rigid.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1024)
    study(ap.parse_args().count)
