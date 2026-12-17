"""Move a union between two trees without dragging a crown through a tower."""

from dataclasses import replace

import numpy as np

from ..crown.scaffold import Shoots
from ..volume import norm, unit
from .strain import grow


def divert(old, host, *, fraction=0.31):
    """Restore branch positions gradually, keeping each internode length.

    At the shifted bud use the new insertion. Recursively project each
    child back towards its previous point on a sphere about its parent.
    A cap on the correction prevents right angles near the insertion.
    """
    report = old.fresh.report
    t = report.tree
    p = t.parent
    axis = old.fresh.anchor
    xyz = t.xyz.astype(float).copy()
    n = len(old.frame.germs) + 1
    move = host.frame.xyz[: len(old.frame.positions)] - old.frame.xyz
    xyz[1:n] += move[axis[1:n]]
    live = norm(move[axis]) > 1e-6
    depth = np.zeros(len(xyz), int)
    for j in np.flatnonzero(live & (p > 0)):
        depth[j] = depth[p[j]] + 1
    for k in range(1, depth.max() + 1):
        at = np.flatnonzero(depth == k)
        a = p[at]
        step = t.xyz[at] - t.xyz[a]
        length = norm(step)[:, None]
        shift = xyz[a] - t.xyz[a]
        alpha = np.minimum(0.46, fraction * length / np.maximum(1e-8, norm(shift)[:, None]))
        xyz[at] = xyz[a] + length * unit(step - alpha * shift)
    rep = replace(report, tree=replace(t, xyz=xyz))
    if not np.allclose(rep.tree.lengths()[p > 0], t.lengths()[p > 0], atol=1e-4):
        raise ValueError("A retained internode changed length")
    return Shoots(host.frame, rep, old.fresh.ground)


def change(old, host, mode, *, socket=True):
    if mode == "divert":
        fresh = divert(old, host)
    elif mode == "replay":
        fresh = host.garden.awaken(host.frame, host.habit)
    else:
        raise ValueError(mode)
    # Recalculate sap and gravity including the new moment arms.
    return grow(replace(host, fresh=fresh), host.frame, socket=socket)
