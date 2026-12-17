"""Paired search and observation ablations on two strings of real 3-D trees."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
import argparse, json
import numpy as np

from linden.grammar import compile_grammar, infer, evaluate, outline
from linden.volume import ROOT
from linden.topiary import glyph, similarity

WORDS = ("TINKALUNE", "SIGGRAPH")
TRIALS = {
    # Same number of grammar proposals. Only the first five see identical scores.
    "draw": ("sample", 0.8, 0.93, 0.31),
    "greedy": ("climb", 0.8, 0.93, 0.31),
    "uniform": ("tips", 0.8, 0.93, 0.31),
    "weighted": ("mh", 0.8, 0.93, 0.31),
    "cool": ("cool", 0.8, 0.93, 0.31),
    "top": ("cool", 0.8, 0.0, 0.0),
    "branches": ("cool", 0.8, 0.93, 0.0),
    "crown": ("cool", 0.8, 0.0, 0.31),
}


@lru_cache(None)
def targets(char):
    return glyph(char), outline()


def describe(model, goal, front):
    canvas = model.paint()
    result = evaluate(canvas, goal)
    elevation = ((canvas.a >= 170) & (canvas.a < 180)).any(axis=1)
    result.update(model.measure(), side=round(similarity(elevation, front), 6))
    return result


def trial(char, seed, label, steps):
    method, t, wood, habit = TRIALS[label]
    target, front = targets(char)
    d, stat = infer(target, seed, steps, t, method, wood, habit, front)
    trace = np.asarray(stat.pop("trace"))
    strides = np.unique(np.rint(np.linspace(0, len(trace) - 1, 13)).astype(int))
    tag = sha256(
        d["start"].tree.xyz.tobytes() + d["start"].slots.tobytes() + d["start"].sizes.tobytes()
    ).hexdigest()[:12]
    common = dict(
        character=char, label=label, initial=tag, trace=np.round(trace[strides], 3).tolist(), **stat
    )
    if label == "cool":
        common["start"] = describe(d["start"], target, front)
    return dict(**common, model=describe(d["best"], target, front))


def overview(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["seed"], []).append(r)
    assert all(len(g) == len(TRIALS) and len({r["initial"] for r in g}) == 1 for g in groups.values())
    for group in groups.values():
        assert len({r["trace"][0][1] for r in group if r["label"] in list(TRIALS)[:5]}) == 1
    data = {}
    for label in ["prior", *TRIALS]:
        series = (
            [r["start"] for r in rows if "start" in r]
            if label == "prior"
            else [r["model"] for r in rows if r["label"] == label]
        )
        data[label] = {}
        for key in ("foliage", "whole", "side", "nodes", "leafy"):
            values = [r[key] for r in series]
            data[label][key] = dict(
                mean=round(np.mean(values), 6),
                median=round(np.median(values), 6),
                p10=round(np.percentile(values, 10), 6),
                minimum=round(min(values), 6),
            )
    paired = {}
    for a, b in [
        ("weighted", "uniform"),
        ("cool", "weighted"),
        ("cool", "greedy"),
        ("branches", "top"),
        ("cool", "branches"),
        ("cool", "crown"),
    ]:
        delta = {}
        for key in ("foliage", "whole", "side"):
            values = {k: [r["model"][key] for r in rows if r["label"] == k] for k in (a, b)}
            diff = np.subtract(values[a], values[b])
            rng = np.random.default_rng(307)
            # Resample paired trials, not observational pixels.
            boot = rng.choice(diff, (8192, len(diff))).mean(axis=1)
            delta[key] = dict(
                wins=int((diff > 0).sum()),
                ties=int((diff == 0).sum()),
                mean=round(diff.mean(), 6),
                interval=np.quantile(boot, [0.025, 0.975]).round(6).tolist(),
            )
        paired[a + "-" + b] = delta
    return dict(subjects=len(groups), methods=data, paired=paired)


def run(repeats=4, steps=48000, workers=7):
    compile_grammar()
    catalog = ROOT / "plates" / "conditional"
    catalog.mkdir(exist_ok=True, parents=True)
    jobs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block in range(repeats):
            for i, c in enumerate("".join(WORDS)):
                for label in TRIALS:
                    jobs.append(pool.submit(trial, c, 31 + i + 101 * block, label, steps))
        rows = []
        for i, f in enumerate(as_completed(jobs), 1):
            r = f.result()
            rows.append(r)
            if i % 12 == 0:
                print(i, len(jobs), r["character"], r["label"], r["model"]["whole"], flush=True)
    rows.sort(key=lambda r: (r["seed"], r["label"]))
    (catalog / "results.json").write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    summary = overview(rows)
    (catalog / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--steps", type=int, default=48000)
    ap.add_argument("--repeats", type=int, default=4)
    run(**vars(ap.parse_args()))
