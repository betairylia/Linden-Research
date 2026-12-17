"""Counterfactual growth under the same timber, fixtures and crown demand."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from math import tau

import numpy as np

from ..crown.flow import allocate
from ..crown.scaffold import Shoots, hanging
from ..volume import norm, unit
from .grove import bounds


def clone(frame):
    other = copy(frame)
    other.positions = list(frame.positions)
    other.links = list(frame.links)
    other.strands = list(frame.strands)
    return other


def response(host):
    net = host.net
    r = host.design.radius
    on = host.response
    stress = net.stress(r, on)
    j = int(stress.argmax())
    k = next(s.role for s in host.frame.strands if j in s.edges)
    return dict(
        wood=net.wood(r),
        stress=float(stress[j]),
        edge=j,
        kind=k,
        radius=float(r[j]),
        heads=np.round(-on.u[host.heads, 2], 6).tolist(),
        work=on.strain,
        water=on.hydro,
        weights=host.garden.scene.weight.tolist(),
    )


def replant(host, frame):
    """Move shoots together with their insertion, preserving every internode.

    This is a controlled free-space study. Light and topology were fixed at
    their original values. A growth replay would also change those variables.
    """
    old = host.frame.xyz
    shift = frame.xyz[: len(old)] - old
    f = host.fresh
    report = f.report
    if np.any(shift):
        t = report.tree
        delta = shift[f.anchor].copy()
        delta[0] = 0.0
        report = replace(report, tree=replace(t, xyz=t.xyz + delta))
    return Shoots(frame, report, f.ground)


def grow(host, frame, *, socket=False, slack=0.015):
    """Always project to the original volume, including new paths."""
    f = replant(host, frame)
    net = frame.network()
    start, lo, hi = bounds(frame, net, host.garden.limit)
    if socket:
        # The structural model previously assigned all bearings the same
        # skin reserve as irregular branches. Each has a known round collar.
        # Allow the final section to fill it. Exact raster tests follow.
        for s in frame.strands:
            if s.nodes[-1] in host.heads:
                hi[s.edges[-1]] = 17.0
    volume = host.net.length @ (host.design.radius**2)
    if not net.length @ (lo**2) <= volume <= net.length @ (hi**2):
        raise ValueError("Volume outside admissible sections")
    n0 = len(host.design.radius)
    start[:n0] = host.design.radius
    start = np.sqrt(allocate(start**2, net.length, volume, lo**2, hi**2))
    start = np.clip(start, lo, hi)
    demand, external = f.transfer()
    scene = host.garden.scene
    hanging(external, net.xyz, host.heads, scene.centers, scene.weight)
    g = net.thicken(
        start,
        demand,
        external + net.weight(start),
        share=0.71,
        low=lo,
        high=hi,
        iterations=17,
        reference=host.design.baseline,
    )
    r = net.relieve(g.radius, demand, external, 0.76, low=lo, high=hi, tries=8, slack=slack)
    return replace(
        host,
        net=net,
        frame=frame,
        fresh=f,
        design=replace(r, baseline=host.design.baseline),
        response=r.state,
        external=external,
        demand=demand,
        initial=start,
    )


def turns(host, *, threshold=18.0):
    """Bend a cramped free shoot to the nearest open point in a hemisphere.

    Do not move any joint with another trained branch or a building. The
    fit is performed against the same distance field as the original trunk.
    """
    frame = clone(host.frame)
    degree = np.bincount(host.net.links.ravel())
    steps = []
    for strand in frame.strands:
        if strand.role not in {"twig", "spray"} or degree[strand.nodes[-1]] != 1:
            continue
        nodes = strand.nodes
        locks = np.flatnonzero(degree[nodes[:-1]] != 2)
        nodes = nodes[max(locks[-1] if len(locks) else 0, len(nodes) - 8) :]
        path = frame.xyz[nodes]
        before = host.garden.limit.sample(path)
        if min(before[-3:]) >= threshold or len(nodes) < 3:
            continue
        # Concentric rings of candidate terminal offsets. The bend fades
        # before reaching the first joint that may already carry a structure.
        a = np.arange(36) * tau / 36.0
        phase = np.array([-0.34, 0.0, 0.4, 0.96])
        d = np.c_[np.tile(np.c_[np.cos(a), np.sin(a)], (len(phase), 1)), np.repeat(phase, 36)]
        offsets = (unit(d)[None] * np.arange(4.0, 75.0, 4.0)[:, None, None]).reshape(-1, 3)
        amount = np.linspace(0.0, 1.0, len(nodes))
        amount = amount**1.51 * (2.0 - amount)
        trial = path[None] + offsets[:, None, :] * amount[None, :, None]
        space = host.garden.limit.sample(trial.reshape(-1, 3)).reshape(len(trial), -1)
        distance = norm(np.diff(trial, axis=1))
        extent = distance.sum(1)
        direction = unit(np.diff(trial, axis=1))
        kink = norm(np.diff(direction, axis=1)).max(1)
        required = np.linspace(0.0, 1.0, len(nodes))
        gap = np.maximum(0.0, threshold * (1.0 + 0.72 * required) - space)
        score = (
            norm(offsets) * 0.75
            + gap.max(1) * 9
            + gap.sum(1) * 1.06
            + 28.0 * kink
            + 0.17 * extent
            + 23.0 * np.maximum(0.0, 5.0 - distance.min(1))
        )
        keep = int(score.argmin())
        if min(space[keep, -3:]) <= min(before[-3:]):
            continue
        for node, point in zip(nodes, trial[keep]):
            frame.positions[node] = point
        steps.append(
            dict(
                node=int(nodes[-1]),
                delta=offsets[keep].round(3).tolist(),
                gap0=float(min(before[-3:])),
                gap1=float(min(space[keep, -3:])),
            )
        )
    return frame, steps


def proposals(host, *, max_count=6):
    """Join the most stressed end to a different branch below it."""
    net = host.net
    stress = net.stress(host.design.radius, host.response)
    j = int(stress.argmax())
    path = next(s for s in host.frame.strands if j in s.edges)
    head = int(net.links[j, 1])
    p = net.xyz[head]
    # Pick a range of distinct anchor directions. Closely parallel braces
    # contribute little lateral restraint at the supporting joint.
    d = net.xyz - p
    length = norm(d)
    free = host.garden.limit.sample(net.xyz)
    can = (length >= 57.0) & (length <= 248.0) & (d[:, 2] < -46.0) & (free > 15.0)
    can[path.nodes] = False
    can[host.heads] = False
    good = np.flatnonzero(can)
    if not len(good):
        return
    incoming = unit(p - net.xyz[net.links[j, 0]])
    leverage = norm(np.cross(unit(d[good]), incoming))
    score = 0.23 * length[good] - 33.0 * leverage - np.minimum(49.0, free[good]) * 0.55
    for _ in range(max_count):
        k = int(score.argmin())
        if score[k] > 220.0:
            break
        src = int(good[k])
        score += 950.0 * np.exp(-((norm(net.xyz[good] - net.xyz[src]) / 32.0) ** 2))
        frame = clone(host.frame)
        v = unit(-d[src])
        s = frame.join(
            src,
            head,
            up=v + [0.0, 0.0, 0.23],
            arrive=v + [0.03, 0.0, 0.31],
            bend=[0.0, 0.0, -6.0],
            variance=0.045,
            gap=18.0,
            role="stay",
        )
        yield frame, (src, head), s.edges


def graft(host, *, socket=False):
    group = []
    for frame, anchors, edges in proposals(host):
        candidate = grow(host, frame, socket=socket)
        option = response(candidate)
        peak = option["stress"]
        fluid = option["water"] / host.response.hydro
        work = option["work"] / host.response.strain
        value = peak + 0.24 * work + 0.36 * fluid
        record = dict(anchors=list(anchors), added=len(edges), stress=peak, work=work, water=fluid)
        group.append((value, candidate, record))
    group.sort(key=lambda x: x[0])
    return (group[0][1] if group else None), [r[2] for r in group]
