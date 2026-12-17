"""Unseen harbours, a loaded pier and eight horizontal pulls on the crown."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.crown.scaffold import hanging
from linden.palette import palette
from linden.port.harbor import Harbor
from linden.port.strain import response
from linden.volume import BUILD
from linden.world import World

from .concourse import OUT
from .ports import problems, serialize
from .windward import cases, order

RAW = BUILD / "weather"


def pulls(host):
    """Each leaf cluster receives a share of the force. Preserve its moment."""
    h = host.fresh
    t = h.report.tree
    tips = t.tips
    target = h.anchor[tips]
    lever = t.xyz[tips] - host.net.xyz[target]
    intensity = h.report.signal / h.report.signal.sum()
    amount = host.garden.scene.weight.sum() * 0.1
    axes = np.zeros((2, host.net.n, 6))
    for i in range(2):
        forces = np.zeros_like(lever)
        forces[:, i] = intensity * amount
        np.add.at(axes[i, :, :3], target, forces)
        np.add.at(axes[i, :, 3:], target, np.cross(lever, forces))
    return axes


def load_cases(host):
    t = host.garden.scene
    r = host.design.radius
    net = host.net
    n = host.heads[-1]
    baseline = host.external + net.weight(r)
    cargo = np.zeros_like(baseline)
    hanging(cargo, net.xyz, [n], [t.pivot[0] + 24, t.pivot[1] - 19], [0.25 * t.weight.sum()])
    x, y = pulls(host)
    forces = [baseline, baseline + cargo]
    for a in np.arange(8) * np.pi / 4:
        forces.append(baseline + cargo + x * np.cos(a) + y * np.sin(a))
    rows = []
    for f in forces:
        state = net.evaluate(r, host.demand, f)
        stress = net.stress(r, state)
        balance = f[:, :3].sum(0) + state.reaction[net.roots, :3].sum(0)
        if np.max(np.abs(balance)) > 1e-5:
            raise ValueError(f"forces unbalanced at roots {balance}")
        rows.append(
            [
                float(stress.max()),
                float(np.linalg.norm(state.u[host.heads, :3], axis=1).max()),
                int(stress.argmax()),
            ]
        )
    return rows


def connection(host):
    """A direct support path to the trunk, with ground, water, canopy and lift removed."""
    t = host.garden.scene
    w = World(t.route.space)
    b = w.add(palette(t.route.theme))
    host.frame.ink(host.design.radius, roots=False).draw(w, b)
    parts = w.pieces()
    host.attach(w)
    t.hall.install(w, t.pivot)
    t.dock.install(w)
    assembly = w.pieces()
    return dict(
        onlyWood=int(parts[0, 0]),
        woodLoose=int(parts[1:, 0].sum()),
        structure=int(assembly[0, 0]),
        loose=int(assembly[1:, 0].sum()),
    )


def inspect(seed):
    models, modified = cases(seed)
    table = {k: response(h) for k, h in models.items() if h is not None}
    choice = order(table)[0]
    raw = models["original"]
    m = models[choice]
    row = dict(
        seed=seed,
        choice=choice,
        turns=len(modified["turns"]),
        original=load_cases(raw),
        selected=load_cases(m),
        start=connection(raw),
        end=connection(m),
        wood=[table["original"]["wood"], table[choice]["wood"]],
    )
    try:
        scene = Harbor.onshore(m, seed)
        audit = scene.audit(rotations=12)
        parts = scene.display().pieces()
        audit["loose"] = int(parts[1:, 0].sum())
        row.update(issues=problems(audit), steps=len(audit["steps"]), overlap=scene.footprint)
    except (ValueError, IndexError, RuntimeError) as e:
        row.update(issues=["assembly"], error=str(e))
    return row


def job(seed):
    try:
        row = inspect(seed)
    except (ValueError, IndexError, RuntimeError) as e:
        row = dict(seed=seed, error=str(e), issues=["evaluation"])
    (RAW / f"{seed}.json").write_text(json.dumps(row, default=serialize))
    return seed, row.get("error", ""), row.get("choice"), row["issues"]


def main(n, workers, resume):
    RAW.mkdir(exist_ok=True)
    seeds = range(97, 97 + n)
    run = [i for i in seeds if not resume or not (RAW / f"{i}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        for s in pool.map(job, run):
            print(*s, flush=True)
    rows = [json.loads((RAW / f"{i}.json").read_text()) for i in seeds]
    (OUT / "weather.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    main(**vars(parser.parse_args()))
