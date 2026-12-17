"""Place gravel from unsafe reaches of the channel below the keel."""

import numpy as np
from scipy import ndimage as nd


def bars(a, i, j, t, depth):
    """Control selecting only the first solid interval above the bed."""
    top = np.argmin(a[i, j] != 0, axis=1)
    take = (top > t - depth) & (top < t + 27)
    hit = np.arange(a.shape[-1])[None, :] < top[take, None]
    hit[:, : t - depth] = False
    cells, z = np.nonzero(hit)
    return (i[take][cells], j[take][cells], z)


def clasts(a, log, fairway, t, depth):
    """All landed fragments that could reach the boat, including spans.

    Follow contacts upwards. If a second rock rests on the first we
    disperse that one too, even if it only protrudes into open water.
    """
    index, group = log.T
    xyz = np.unravel_index(index, a.shape)
    i, j, z = xyz
    chosen = np.zeros(len(group) + 1, bool)
    chosen[group[fairway[i, j] & (z >= t - depth)]] = True
    if chosen.any():
        order = np.argsort(index)
        flat = index[order]
        over = np.searchsorted(flat, index + 1)
        over = np.minimum(over, len(order) - 1)
        pairs = (flat[over] == index + 1) & (z < a.shape[2] - 1)
        low = group[pairs]
        high = group[order[over[pairs]]]
        while (extra := ~chosen[high] & chosen[low]).any():
            chosen[high[extra]] = True
    return tuple(c[chosen[group]] for c in xyz)


def dredge(g, p, q, log=None, *, depth=12):
    """Disperse rockfall as sediment in the channel, before the tide comes in.

    A log selects whole loose rocks. Omitting it reproduces the bars-only
    control. Material in the original standing arch is ineligible with a log.
    """
    t = g.sea - g.base
    if t < depth + 1:
        raise ValueError("Insufficient depth below the keel")
    _, v = g.plane()
    fairway = (q[:, :, 8] < np.minimum(q[:, :, 9] * 0.77, 23.5)) & (np.abs(v) < 218.0) & (q[:, :, 11] > 0.93)
    i, j = np.nonzero(fairway)
    source = bars(p.a, i, j, t, depth) if log is None else clasts(p.a, log, fairway, t, depth)
    if not len(source[0]):
        return 0
    grains = p.a[source]
    if not grains.all():
        raise ValueError("Only solid gravel may move")
    # A cheap approximation of a stable slope. Each higher unit of a pile
    # must beat a wider ring of lower, more distant destinations.
    # Choose destinations in the bed as it will look after removal.
    raw = p.a[:, :, : t - depth].copy()
    under = source[2] < t - depth
    raw[tuple(k[under] for k in source)] = 0
    held = raw[i, j] != 0
    free = ~np.maximum.accumulate(held[:, ::-1], axis=1)[:, ::-1]
    indices, h = np.nonzero(free)
    if len(grains) > len(h):
        raise ValueError("No nearby bed for the sediment")
    basin = np.ones(g.shape, dtype=bool)
    basin[source[:2]] = False
    distance = nd.distance_transform_edt(basin)
    cost = distance[i[indices], j[indices]] + h * 2.33
    order = np.argsort(cost, kind="stable")[: len(grains)]
    dest = (i[indices[order]], j[indices[order]], h[order])
    p.a[source] = 0
    p.a[dest] = grains
    return len(grains)
