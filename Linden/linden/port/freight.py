"""Two unscaled freight loads. Keep the aisle open and compare where to put them."""

from itertools import combinations

import numpy as np

from ..balance import DENSITY
from ..crown.influence import Influence
from ..crown.scaffold import hanging
from ..ferry import WALKABLE
from ..fixtures import asset
from ..ink import Patch
from ..palette import palette
from ..passage import walk


def package(x, y):
    # Both decorated fronts face the middle. Include the uneven upper crate.
    a = np.rot90(asset("Crates"), k=-1 if x > 0 else 1)
    p = Patch(np.array([x - 7, y - 10, 1]), a)
    mass = DENSITY[a]
    center = (
        p.low
        + np.array(
            [
                np.arange(v) @ mass.sum(axis=tuple(k for k in range(3) if k != i))
                for i, v in enumerate(a.shape)
            ]
        )
        / mass.sum()
    )
    return p, center


def options():
    positions = [(x, y) for x in (-18, 18) for y in range(-84, -51)]
    return np.array([(a, b) for a, b in combinations(positions, 2) if a[0] != b[0] or abs(a[1] - b[1]) >= 22])


def choices(host, pulls, *, chart=None):
    t = host.garden.scene
    where = host.heads[-1]
    service = host.external + host.net.weight(host.design.radius)
    mass = 0.25 * t.weight.sum()
    fixed = service.copy()
    hanging(fixed, host.net.xyz, [where], [t.pivot[:2]], [mass])
    x, y = np.zeros((2, *fixed.shape))
    x[where, 4] = mass
    y[where, 3] = -mass
    wind = pulls(host)
    solver = Influence(host.net, host.design.radius, host.demand, [fixed, x, y, *wind])

    pair = options()
    pair_centers = pair.astype(float).copy()
    for side in (-18, 18):
        correction = package(side, 0)[1][:2] - [side, 0]
        pair_centers[pair[:, :, 0] == side] += correction
    # 1,221 ways of packing collapse onto far fewer equivalent force cases.
    center = pair_centers.mean(axis=1)
    distinct, labels = np.unique(np.round(center, 8), axis=0, return_inverse=True)
    angles = np.linspace(0, 2 * np.pi, 9)[:-1]
    model = np.ones((len(distinct), 9, 5))
    model[:, :, 1:3] = distinct[:, None, :]
    model[:, 0, 3:] = 0.0
    model[:, 1:, 3:] = np.c_[np.cos(angles), np.sin(angles)]
    profile = solver.profile(model)
    peaks = profile.max(axis=-1)
    if chart is not None:
        chart.update(locations=pair, position=labels, effective=distinct, stress=profile, peak=peaks)
    score = peaks.max(axis=1)[labels]
    single = peaks[:, 0][labels]
    haul = -pair[:, :, 1].sum(axis=1)

    def find(a, b):
        return np.flatnonzero(np.all(pair == [a, b], axis=(1, 2)))[0]

    pick = {
        "side": find([18, -81], [18, -57]),
        "across": find([-18, -81], [18, -57]),
        "near": find([-18, -56], [18, -56]),
        "best": np.lexsort((haul, single, score))[0],
    }
    rows = {}
    for key, i in pick.items():
        j = labels[i]
        point = center[i]
        fresh = service.copy()
        hanging(fresh, host.net.xyz, [where], [t.pivot[:2] + point], [mass])
        pos = int(np.argmax(peaks[j]))
        fresh += np.einsum("i,ijk->jk", model[j, pos, 3:], wind)
        r = host.design.radius
        state = host.net.evaluate(r, host.demand, fresh)
        stress = host.net.stress(r, state)
        if not np.isclose(score[i], stress.max(), rtol=1e-7):
            raise ValueError("Superposition mismatch")
        rows[key] = dict(
            positions=pair[i],
            center=point,
            calm=single[i],
            peak=score[i],
            case=pos,
            edge=int(stress.argmax()),
        )
    return dict(candidates=len(pair), centers=len(distinct), loads=rows, mass=mass)


def place(stage, terminal, pair):
    stands = []
    o = terminal.pivot
    bank = stage.add(palette(terminal.route.theme))
    for x, y in pair:
        p, _ = package(x, y)
        a = p.low + o
        if np.any(stage.patch(a - [0, 0, 1], (*p.a.shape[:2], 1)) == 0):
            raise ValueError("Partial footing")
        if np.any(stage.patch(a, p.a.shape)):
            raise ValueError("Cargo intersects equipment")
        stage.stamp(p.a, a, bank, mode="strict")
        stands.append(o + [int(np.sign(x)) * 5, y, 0])
    return stands


def survey(w, t, pair):
    stands = place(w, t, pair)
    goals = t.layout()
    result = []
    for first in ["upper", "desk"]:
        tree = walk(w, goals[first], materials=WALKABLE)
        distances = []
        for pos in [*stands, goals["gate"], goals["board"], goals["upper"], goals["desk"]]:
            i, d = tree.nearest(pos)
            distances.append(len(tree.path(i)) - 1 if d == 0 else None)
        result.append(distances)
    return result
