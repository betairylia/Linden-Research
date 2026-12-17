"""Check each independent gas cell and find a suspension with positive tension.

The mass of the envelope, decorations and flag belongs to the cell. The deck
takes the remaining rigging. Lines are ideal straight massless ties between
two rigid bodies. All forces are dimensionless and vertical before tension.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import nnls

from .courier import weight
from .shrouds import Stay
from .volume import C, unit


def resultant(patch, gas):
    cloth, p = weight(patch.a)
    normal = gas.magnitude - cloth
    if normal <= 0:
        raise ValueError("An envelope cannot carry its own shell")
    center = (gas.center * gas.magnitude - (patch.low + p) * cloth) / normal
    return normal, center


def check(cell, *, snap=False):
    """Solve for nonnegative line tensions, scaling moments by the cell radius."""
    pull, center = resultant(cell.shell, cell.gas)
    foot = np.stack([p.foot for p in cell.lines])
    loop = np.stack([p.loop for p in cell.lines]) + [0.0, 0.0, cell.place[2]]
    if snap:
        foot = np.rint(foot)
        loop = np.rint(loop)
    directions = unit(loop - foot)
    arm = np.cross(loop - center, directions) / cell.radius
    a = np.c_[directions, arm].T
    v = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    t, error = nnls(a, v, maxiter=180)
    if snap:
        return float(error)
    # In a statically indefinite bundle prefer a solution which uses all lines.
    # Preserve the residual of the constrained solve and distribute force in
    # the nullspace. Use the closest solution to equal vertical load.
    target = 1.0 / (len(t) * directions[:, 2])
    shift = np.linalg.lstsq(a, v - a @ target, rcond=1.0e-8)[0]
    fair = target + shift
    if np.all(fair > 0) and np.linalg.norm(a @ fair - v) < error + 1e-7:
        t = fair
    else:
        # With a small asymmetric hull the least-squares representative may
        # have slack. Try prescribed tension floors until the residual agrees.
        for minimum in [0.52, 0.34, 0.2, 0.12, 0.06, 0.03, 0.01]:
            floor = minimum * target
            proposed, slack = nnls(a, v - a @ floor, maxiter=180)
            if slack <= error + 1e-7:
                t = proposed + floor
                break
    mismatch = a @ t - v
    return dict(
        net=round(float(pull), 5),
        center=center.round(4).tolist(),
        tensions=(t * pull).round(5).tolist(),
        force=float(np.linalg.norm(mismatch[:3])),
        torque=float(np.linalg.norm(mismatch[3:])),
        residual=float(np.linalg.norm(mismatch)),
        share=float(np.min(t * directions[:, 2])),
        bracket=float(max(abs(p.x + C - p.foot[0]) for p in cell.lines)),
    )


def size_lines(cell):
    """Cable cross sections grow with tension, with a minimum visible gauge."""
    measured = check(cell)
    if measured["residual"] > 1.0e-5 or measured["share"] <= 0.0:
        raise ValueError("Could not balance every line on the cell")
    cell.lines = [
        replace(line, cable=max(1.12, float(np.sqrt(t / 24.0))))
        for line, t in zip(cell.lines, measured["tensions"])
    ]


def meet(bag, origin, foot, pole):
    """First surface intersection on the line from a bracket to the common pole."""
    u = np.linspace(0.0, 1.0, 265)
    points = foot - origin + u[:, None] * (pole - foot)
    if bag.cut.long:
        x, y, z = points.T
    else:
        y, z, x = points.T
    theta = np.arctan2(z, y)
    # Signed radial margin is positive on the inside.
    breadth = bag.r * bag.cut.width(x / bag.length) * bag.cut.ripple(theta)
    gap = breadth - np.hypot(y, z)
    if np.max(gap) < 3.5:
        return None
    i = np.argmax(gap > 0)
    if not i:
        return None
    cross = u[i - 1] + (u[i] - u[i - 1]) * (-gap[i - 1]) / (gap[i] - gap[i - 1])
    return foot + (pole - foot) * cross


def reach(k, bag, base, side, x, pole, height, cable):
    """Slide the lower fittings outboard until the entire line clears the roof."""
    root = np.clip(x - C, -117.0, 117.0)
    foot0 = k.at(root, side, -2.0, 6.8)
    foot0[0] = x
    foot0[1] = C + side * max(45.0, abs(foot0[1] - C))
    for out in (0.0, 5.0, 11.0, 18.0, 26.0, 34.0):
        foot = foot0 + [0.0, side * out, 0.0]
        end = meet(bag, base, foot, pole)
        if end is None:
            continue
        line = Stay(root, side, foot, end - [0.0, 0.0, base[2]], cable)
        if line.limit(height) > base[2]:
            continue
        return line
    return None


def bridle(k, bag, station, kind, height, dz, shell, gas, at):
    """The four/eight force lines meet on the net vertical through the cell.

    The pivot is virtual. The ropes end on the skin and only the directions
    continue to the pivot. The projected lift must lie within the brackets.
    """
    _, center = resultant(shell, gas)
    if kind == "twin":
        xx = center[0] + np.array([-29.0, 29.0])
    elif kind == "trio":
        xx = center[0] + np.array([-21.0, 21.0]) if station != 1 else np.array([C - 33.0, C + 33.0])
    else:
        xx = np.array([C - 103.0, C - 46.0, C + 46.0, C + 107.0])
    if not xx[0] < center[0] < xx[-1]:
        raise ValueError("Unsupported vertical")
    cable = 1.28 if kind == "trio" else 1.47
    order = [1.55, 1.05, 0.75, 0.44, 0.18, 0.0, 2.2, 3.0, 4.5, 7.0, 12.0]
    anchors = list(product(xx, (-1, 1)))
    for extra in (0.0, 8.0, 18.0, 31.0, 48.0, 72.0, 98.0):
        at3 = np.array([*at, dz + extra])
        for scale in order:
            mark = np.r_[center[:2], at3[2] + scale * bag.r]
            group = []
            for x, side in anchors:
                choice = reach(k, bag, at3, side, x, mark, height, cable)
                if choice is None:
                    break
                group.append(choice)
            if len(group) == len(anchors):
                return group, int(dz + extra)
    raise ValueError("Could not find a common lift line")
