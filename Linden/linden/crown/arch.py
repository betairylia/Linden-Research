"""A paired graft experiment. Put the same small building on either arm."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..ink import Pens
from ..lantern import lantern
from ..palette import palette
from ..world import World
from .light import Sun
from .petiole import swatches
from .relief import Relief, box
from .scaffold import Scaffold, hanging
from .seasons import KINDS

BASE = np.array([640, 640, 20])


def shape(seed):
    rng = np.random.default_rng([seed, 3107])
    n = Scaffold(seed, pitch=16.0)
    ends = []
    trunks = []
    for sign in (-1, 1):

        def point(x, y, z, spread=(11, 16, 12)):
            return BASE + np.rint(np.array([sign * x, y, z]) + rng.normal(0.0, 1.0, 3) * spread).astype(int)

        i = n.node(point(81, 17, 0, (6, 11, 0)), foot=True)
        a = n.node(point(107, 14, 213))
        b = n.node(point(62, 29, 298))
        arm = n.node(point(213, -69, 238))
        leader = n.join(i, a, up=[sign * 0.28, 0.0, 1.0], arrive=[-sign * 0.16, 0.13, 1.0], role="foot")
        rising = n.join(a, b, up=[-sign * 0.25, 0.28, 1.0], arrive=[sign * 0.12, 0.06, 1.0], role="leader")
        at = leader.joint(rng.uniform(0.44, 0.61))
        # Countercurves train the tip upwards beneath a bearing.
        beam = n.join(
            at,
            arm,
            up=[sign * 0.75, -0.26, 0.82],
            arrive=[sign * 0.14, -0.23, 1.0],
            bend=[0.0, -13.0, -14.0],
            role="arm",
        )
        # A returning branch forms a loop on each side.
        n.join(
            a,
            beam.joint(0.74),
            up=[sign * 0.43, -0.22, -0.15],
            arrive=[sign * 0.14, -0.33, -0.45],
            variance=0.054,
            bend=[0.0, 5.0, -5.0],
            role="knee",
        )
        n.bud(b, [sign * 0.08, 0.09, 1.0])
        n.bud(rising.joint(0.49), [sign * 0.89, 0.46, 0.52])
        n.bud(leader.joint(0.91), [sign * 0.71, 0.57, 0.45])
        n.bud(leader.joint(0.68), [sign * 0.57, 1.0, 0.26])
        trunks.append((leader, rising))
        ends.append(arm)
    # Two fused arches transfer load across the span.
    left, right = trunks
    cross = n.join(
        left[0].joint(0.63),
        right[1].joint(0.24),
        [0.46, -0.18, 1.0],
        [1.0, 0.18, 0.02],
        variance=0.054,
        bend=[-9.0, -23.0, 27.0],
        role="arch",
    )
    back = n.join(
        right[0].joint(0.56),
        left[1].joint(0.49),
        [-0.73, 0.26, 1.0],
        [-1.0, -0.19, 0.01],
        variance=0.054,
        bend=[14.0, 31.0, 40.0],
        role="arch",
    )
    n.join(
        cross.joint(0.55),
        back.joint(0.43),
        [0.21, 1.0, 0.77],
        [-0.86, 0.44, 0.52],
        variance=0.046,
        role="graft",
    )
    n.bud(cross.joint(0.46), [-0.19, 0.012, 1.0])
    n.bud(back.joint(0.38), [0.51, 0.036, 1.0])
    return n, np.array(ends)


@lru_cache(maxsize=1)
def house():
    return lantern(7, clean_foliage=True)


def perch(at):
    p = Pens()
    for z, rad, ink in [
        (1, 12, 43),
        (6, 16, 44),
        (11, 21, 45),
        (15, 26, 52),
        (19, 33, 53),
        (21, 40, 73),
        (23, 41, 75),
        (25, 39, 103),
        (27, 38, 54),
    ]:
        p.oval(at + [0, 0, z], (rad, rad, max(2.5, 6 - z * 0.12)), ink)
    for t in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        d = np.array([np.cos(t), np.sin(t), 0.0])
        p.tube(at + np.array([d * 9, d * 18 + [0, 0, 8], d * 34 + [0, 0, 18]]), [2.8, 3.0, 1.71], 104)
        p.oval(at + d * 36 + [0, 0, 20], 3.1, 105)
    return p


def experiment(seed):
    frame, arms = shape(seed)
    centers = frame.xyz[arms]
    cells = [box(c + [-53, -63, 7], c + [53, 56, 163], 4) for c in centers]
    # Both possible buildings get a clearance reservation in the shared tree.
    frame.block = Relief.cells(np.vstack(cells), 4)
    kind = "coast"
    style = replace(
        KINDS[kind],
        control=1.09,
        leader=1,
        ratio=0.066,
        wind=(0.017, 0.022),
        lift=0.075,
        step=8.8,
        scale=0.87,
        side=0.61,
    )
    canopy = frame.awaken(11, fine=3, kind=kind, style=style, sun=Sun(np.vstack(cells) * 4 + 2, pitch=4))
    req, forces = canopy.transfer()
    network = frame.network()
    # Same starting section and material budget in every comparison.
    radius = np.full(len(network.links), 18.0)
    floor = np.full(len(radius), 5.0)
    ceiling = np.full(len(radius), 49.0)
    for s in frame.strands:
        if s.role == "foot":
            floor[s.edges] = 13.0
        elif s.role == "arm":
            ceiling[s.edges[-1]] = 13.0
            radius[s.edges[-1]] = 13.0
    hanging(forces, network.xyz, arms, centers, [8.0, 8.0])
    return frame, canopy, arms, network, req, forces, radius, floor, ceiling


def solve(inputs):
    frame, canopy, arms, net, req, forces, radius, low, high = inputs
    seat = house()
    options = {}
    neutral = net.thicken(radius, req, forces, share=0.0, low=low, high=high, iterations=23)
    for branch, arm in enumerate(arms):
        loads = forces.copy()
        c = net.xyz[arm, :2] + seat.mass.center
        hanging(loads, net.xyz, [arm], [c], [seat.mass.weight])
        predictor = loads + net.weight(radius)
        mixed = net.thicken(radius, req, predictor, share=0.64, low=low, high=high, iterations=23)
        stiff = net.thicken(radius, req, predictor, share=1.0, low=low, high=high, iterations=23)
        for role, r in [
            ("equal", radius),
            ("water", neutral.radius),
            ("mixed", mixed.radius),
            ("weight", stiff.radius),
        ]:
            state = net.evaluate(r, req, loads + net.weight(r))
            stress = net.stress(r, state)
            quanta = np.array(
                [np.pi * (r[s.edges] ** 2) @ net.length[s.edges] for s in frame.strands if s.role == "arm"]
            )
            record = dict(
                seed=int(frame.seed),
                side=-1 + branch * 2,
                method=role,
                water=state.hydro,
                elastic=state.strain,
                sag=float(-state.u[arm, 2]),
                worst=float((-state.u[arms, 2]).max()),
                stress=float(stress.max()),
                worst_edge=int(np.argmax(stress)),
                self_weight=float(-net.weight(r)[:, 2].sum()),
                roots=state.reaction[net.roots, 2].tolist(),
                residual=float(np.max(abs(state.reaction[net.free]))),
                volume=net.wood(r),
                flow=state.supply[net.roots].tolist(),
                arms=quanta.tolist(),
                load=seat.mass.weight,
                crown=float(-forces[:, 2].sum() - 16.0),
            )
            options[branch, role] = (r, state, record)
    return options


def draw(inputs, options, side, method, *, bare=False, household=True, tint=False, greens=None, check=None):
    frame, canopy, arms, net, req, forces, radius, low, high = inputs
    w = World(1280)
    t = swatches("coast")
    b = w.add(t)
    if not bare:
        leaf, wood = canopy.draw(scale=1.08, tassels=0.117) if greens is None else greens
        leaf.draw(w, b)
        wood.draw(w, b)
    r = options[side, method][0]
    if tint:
        cols = "253650 30537c 4377a3 6a9fb7 aacfd0 ebe9c7 ffc571 f38e40 dd522f af2a33 6b1527"
        t[80:91, :3] = [list(bytes.fromhex(c)) for c in cols.split()]
        index = w.add(t)
        value = np.interp((r / radius), [0.27, 1.0, 2.45], [80, 85, 90])
        frame.ink(r, tint=value).draw(w, index)
    else:
        frame.ink(r).draw(w, b)
    if check is not None:
        c = net.xyz[arms[side]].astype(int)
        keep = w.patch(c + [-46, -56, 29], (93, 103, 121))
        check["guard"] = int(np.count_nonzero(keep))
    col = w.add(palette("lagoon"))
    for c in net.xyz[arms]:
        perch(c).draw(w, col)
    if household:
        q = house()
        p = net.xyz[arms[side]].astype(int) + np.array([0, 0, 29])
        w.stamp(q.part, p + q.low, w.add(palette(q.theme)))
    return w
