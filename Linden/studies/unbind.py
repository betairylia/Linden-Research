"""Keep the shapes coincident but release the terminal ties of the arches."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from linden.crown.arch import experiment, house, solve
from linden.crown.flow import Network
from linden.crown.scaffold import hanging

from .arches import OUT, RAW


def release(frame, role):
    ends = [s.edges[-1] for s in frame.strands if s.role in role]
    p = frame.xyz
    links = np.array(frame.links, int)
    q = np.vstack([p, p[links[ends, 1]]])
    links[ends, 1] = len(p) + np.arange(len(ends))
    return Network(q, links, frame.roots)


def trial(seed):
    a = experiment(seed)
    frame, _, arms, net, req, forces, _, _, _ = a
    g = solve(a)
    seat = house()
    rows = []
    for mode, network in [
        ("loose", release(frame, {"knee", "arch", "graft"})),
        ("arms", release(frame, {"arch", "graft"})),
        ("joined", net),
    ]:
        for j, at in enumerate(arms):
            r = g[j, "mixed"][0]
            f = network.weight(r)
            f[: len(forces)] += forces
            hanging(f, network.xyz, [at], [net.xyz[at, :2] + seat.mass.center], [seat.mass.weight])
            demand = np.pad(req, (0, len(network.xyz) - len(req)))
            state = network.evaluate(r, demand, f)
            rows.append(
                dict(
                    seed=seed,
                    side=2 * j - 1,
                    mode=mode,
                    water=state.hydro,
                    energy=state.strain,
                    sag=float(-state.u[at, 2]),
                    peak=float(network.stress(r, state).max()),
                    otherRoot=float(state.reaction[net.roots[1 - j], 2] / -f[:, 2].sum()),
                    waterSplit=float(state.supply[net.roots[1 - j]] / req.sum()),
                    volume=network.wood(r),
                )
            )
    (RAW / f"released-{seed}.json").write_text(json.dumps(rows))
    return rows


def main(workers, n):
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as p:
        data = [q for group in p.map(trial, range(1, n + 1)) for q in group]
    (OUT / "grafts.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n", type=int, default=64)
    main(**vars(ap.parse_args()))
