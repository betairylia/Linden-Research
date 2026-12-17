"""Apply the same peak-stress rule to the whole graft experiment."""

import json

import numpy as np

from linden.crown.arch import draw, experiment, house, solve
from linden.crown.scaffold import hanging

from .arches import OUT


def fix(seed, side, limit):
    a = experiment(seed)
    frame, _, arms, net, demand, forces, _, lo, hi = a
    options = solve(a)
    j = (1 + side) // 2
    key = (j, "mixed")
    r, s, row = options[key]
    seat = house()
    loads = forces.copy()
    i = arms[j]
    hanging(loads, net.xyz, [i], [net.xyz[i, :2] + seat.mass.center], [seat.mass.weight])
    result = net.relieve(r, demand, loads, limit * (1.0 - 1.0e-5), low=lo, high=hi)
    k = row["worst_edge"]
    path = next(p for p in frame.strands if k in p.edges)
    state = result.state
    stats = dict(
        seed=seed,
        side=side,
        segment=path.role,
        index=int(k),
        limit=limit,
        peak=result.log,
        old=float(r[k]),
        new=float(result.radius[k]),
        water=state.hydro / s.hydro,
        energy=state.strain / s.strain,
        volume=net.wood(result.radius) / net.wood(r),
        sag=float(state.u[i, 2] / s.u[i, 2]),
    )
    # The linear solver responds to a tenth of a voxel. Count actual changes
    # in the central half of the fitted segment after rasterization.
    p, q = net.xyz[net.links[k]]
    center = (p + q) * 0.5
    axis = (q - p) / net.length[k]
    side_length = round(3.0 * max(r[k], result.radius[k]))
    ij = np.indices([side_length] * 3).reshape(3, -1).T + np.rint(center).astype(int) - side_length // 2
    v = ij - center
    h = v @ axis
    inside = (abs(h) <= net.length[k] * 0.25) & (np.linalg.norm(v - h[:, None] * axis, axis=1) < 1.42 * r[k])
    before = draw(a, options, *key, bare=True).sample(ij[inside]) > 0
    options[key] = result.radius, state, row
    after = draw(a, options, *key, bare=True).sample(ij[inside]) > 0
    stats["solid"] = [int(before.sum()), int(after.sum())]
    stats["different"] = int((before != after).sum())
    w = draw(a, options, *key, check=stats)
    stats["loose"] = int(w.pieces()[1:, 0].sum())
    return stats


def main():
    data = json.loads((OUT / "grafts.json").read_text())
    baseline = {(r["seed"], r["side"]): r["peak"] for r in data if r["mode"] == "arms"}
    out = []
    for r in data:
        key = r["seed"], r["side"]
        if r["mode"] == "joined" and r["peak"] > baseline[key] * (1.0 + 1.0e-6):
            out.append(fix(*key, baseline[key]))
    print(out)
    (OUT / "relief.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
