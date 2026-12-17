"""Re-check rigid sockets once actual living bark and wall details are known."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from .fixtures import instance
from .operate import FLOOR
from .volume import N


def refine(b, records, limit=15):
    """Move the entire station and its standing point together, at most 15 cells.

    The first pass can underestimate a newly thickened branch. Keep all motions
    local, do not shrink a prefab, alter walls or change the graph connections.
    Self-overlap of the original reservations is also forbidden.
    """
    z = b.plan.z
    a = b.canvas.a
    floor = np.isin(a[:, :, z], FLOOR) & b.core[:, :, z]
    air = a[:, :, z + 1 : z + 31] != 0
    standing = (~floor) | air[:, :, :18].any(axis=2)
    anchors = records["anchors"]
    adjustments = records["adjustments"] = []
    reservations = np.zeros((N, N), np.int16)
    circles = np.zeros_like(reservations)
    x, y = np.ogrid[-3:4, -3:4]
    footprint = np.column_stack(np.nonzero(x * x + y * y <= 9)) - 3

    def place(points):
        return tuple(points.T)

    def envelope(node):
        sl, mask, _, _ = instance(node["socket"], node["look"], node["size"])
        return np.column_stack(mask.nonzero()) + [sl[0].start, sl[1].start]

    for node in anchors:
        circles[place(footprint + node["stand"][:2])] += 1
        if node["role"] != "Entrance":
            reservations[place(envelope(node))] += 1
    candidates = np.array(
        [
            (i, j)
            for i in range(-limit, limit + 1)
            for j in range(-limit, limit + 1)
            if i * i + j * j <= limit * limit
        ]
    )
    motions = candidates[np.argsort(np.sum(candidates * candidates, axis=1), kind="stable")]
    for node in anchors[1:]:
        pad = footprint + node["stand"][:2]
        slot = envelope(node)
        circles[place(pad)] -= 1
        reservations[place(slot)] -= 1
        depth = node["size"][2]
        conflict = (~floor) | air[:, :, :depth].any(2) | (reservations > 0) | (circles > 0)
        stand = standing | (reservations > 0)

        def possible(points, forbidden):
            return np.min(points) >= 1 and np.max(points) < N - 1 and not forbidden[place(points)].any()

        motion = np.zeros(2, int)
        if not (possible(pad, stand) and possible(slot, conflict)):
            # A distance map lets us skip many definitely obstructed trials.
            free = nd.distance_transform_edt(~stand)
            for d in motions[1:]:
                q = node["stand"][:2] + d
                if not (np.all(q >= 4) and np.all(q < N - 4) and free[tuple(q)] > 3):
                    continue
                if possible(slot + d, conflict):
                    motion = d
                    adjustments.append(dict(id=node["id"], delta=d.tolist(), initial=node["stand"].copy()))
                    node["stand"][:2] = q.tolist()
                    node["socket"][:2] = (np.asarray(node["socket"][:2]) + d).round(4).tolist()
                    break
        circles[place(pad + motion)] += 1
        reservations[place(slot + motion)] += 1
