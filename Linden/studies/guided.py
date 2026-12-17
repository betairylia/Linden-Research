"""Same 68 requests with early attractors and a fixed-scaffold search."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from linden.topiary import run, similarity
from linden.grammar import outline
from linden.palette import palette
from linden.volume import ROOT
from .conditional import WORDS

OUT = ROOT / "plates" / "attractors"


def trial(spec):
    char, seed = spec
    start, last, tree, stats = run(char, seed)
    for name, w in [("start", start), ("best", last)]:
        front = ((w.a >= 170) & (w.a < 180)).any(axis=1)
        stats[name + "_front"] = similarity(front, outline())
        if seed < 48:
            for view, pitch in (("side", 5), ("plan", 90)):
                f = OUT / f"{seed}-{char}-{name}-{view}.webp"
                w.image(palette("lagoon"), 396, 0, pitch, 8, frame=(192, 192, 181, 396)).save(f, quality=93)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [(c, 31 + i + 101 * j) for j in range(4) for i, c in enumerate("".join(WORDS))]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(trial, cases))
    (OUT / "scores.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
