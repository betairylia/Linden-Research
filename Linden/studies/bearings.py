"""Paired trials on a fixed tree and a fixed lodge. All candidate pairs cost the same."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np

from linden.lantern import experiment, pressures, scene
from linden.volume import BUILD, ROOT, norm
from linden.foliage import swatches


OUT = ROOT / "plates" / "fig"
METHODS = ("bare", "natural", "near", "work", "balanced")


def breeze(g, h, seat, sign):
    """An off-axis force at cabin height. This condition was not used in selection."""
    level = seat.loc[2] + h.mass.height - 96.0
    load = pressures(g, seat)
    wind = sign * np.c_[seat.weights.loads * 0.15, seat.weights.loads * 0.12, seat.weights.loads * 0.0]
    lever = np.c_[seat.weights.centers, np.full(len(wind), level)] - g.tree.xyz[seat.joints]
    ids = g.limbs.at[seat.joints]
    np.add.at(load[:, :3], ids, wind)
    np.add.at(load[:, 3:], ids, np.cross(lever, wind))
    return load + g.own


def solve(g, h, seat):
    pairs = g.choices(2, 37.0)
    if len(pairs) < 2:
        raise ValueError("Not enough rooted alternatives")
    load = pressures(g, seat)
    attached = g.own + load
    net = g.limbs.frame
    free = net.loaded(attached)
    total = float(-attached[:, 2].sum())
    forces = g.props
    release, reactions = forces.screen(free, pairs)
    saved = forces.release(g.free, pairs)
    heads = np.array([s.head[:2] for s in g.sites])
    to_house = norm(heads - seat.weights.center)
    cost = to_house[np.array(pairs)].sum(1)
    energy = free.energy - release
    # Also count the main bole. Penalize a pull on any support separately
    # from the compliance. Infeasible poses remain in the results.
    vertical = reactions[:, :, 2]
    pull = np.maximum(0, -np.c_[total - vertical.sum(1), vertical]).sum(1) / total
    feasible = pull < 1.0e-6
    safe = int(np.argmin(np.log(np.maximum(1e-8, energy)) + 12.0 * pull))
    if feasible.any():
        safe = int(np.argmin(np.where(feasible, energy, np.inf)))
    which = dict(
        bare=(),
        natural=pairs[saved.argmax()],
        near=pairs[cost.argmin()],
        work=pairs[energy.argmin()],
        balanced=pairs[safe],
    )
    row = dict(
        loc=seat.loc.tolist(),
        joints=seat.joints.tolist(),
        arms=seat.arms.round(1).tolist(),
        center=seat.weights.center.round(1).tolist(),
        total=total,
        options=len(pairs),
        positive=int(feasible.sum()),
        random_mean=round(float(energy.mean()), 6),
    )
    winds = [net.loaded(breeze(g, h, seat, s)) for s in (-1, 1)]
    for tag, choice in which.items():
        out = forces.support(free, choice)
        others = g.nodes[list(choice)]
        balance = out.moment_error(net.xyz, others, attached)
        if np.max(abs(balance)) > 1.0e-4:
            raise ArithmeticError(f"reactions {balance}")
        if choice:
            j = pairs.index(choice)
            np.testing.assert_allclose(energy[j], out.energy, atol=1.0e-8)
            np.testing.assert_allclose(reactions[j], out.forces[1:], atol=1.0e-7)
        # Work attributable to moving all five load points under the
        # combined load. This includes rotations of their attachment points.
        fall = float(np.sum(out.u * load) / seat.weights.weight)
        vertical = out.forces[:, 2]
        row[tag] = dict(
            roots=choice,
            energy=round(float(out.energy), 7),
            pull=round(float(np.maximum(-vertical, 0).sum() / total), 6),
            down=round(fall, 5),
            reactions=vertical.round(3).tolist(),
            rotation=round(float(norm(out.u[:, 3:]).max()), 6),
            error=round(float(np.max(abs(balance))), 10),
            wind=[round(float(forces.support(b, choice).energy), 6) for b in winds],
        )
    return row


def one(item):
    seed, views = item
    try:
        g, h, w, seats = experiment(seed)
        data = dict(
            seed=seed,
            mass=h.mass.weight,
            own=float(-g.own[:, 2].sum()),
            sites=len(g.sites),
            tree_nodes=len(g.limbs.xyz),
            contacts=[s.foot.round(2).tolist() for s in g.sites],
            left=solve(g, h, seats[0]),
            right=solve(g, h, seats[1]),
        )
        for j, pose in enumerate(seats):
            side = ("left", "right")[j]
            try:
                result = scene(g, h, pose, data[side]["balanced"]["roots"], w)
                data[side]["fitted"] = True
                if seed <= views:
                    p = swatches("banyan", h.theme)
                    result.image(p, 532, 8, 12, 8, frame=(192, 192, 159, 424), mode="portrait").save(
                        OUT / f"fig{seed:03}-{side}.webp", quality=92
                    )
                del result
            except ValueError as ex:
                data[side]["fit_error"] = str(ex)
    except ValueError as ex:
        data = dict(seed=seed, error=str(ex))
    (BUILD / "bearings" / f"{seed:03}.json").write_text(json.dumps(data))
    return data


def run(count, workers, views, first=1):
    (BUILD / "bearings").mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as p:
        data = list(p.map(one, [(i, views) for i in range(first, count + first)]))
    (OUT / "results.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--count", type=int, default=256)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--views", type=int, default=24)
    run(**vars(ap.parse_args()))
