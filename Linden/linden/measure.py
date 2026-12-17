"""Projection diversity and the spaces left behind, independent of generators."""

from __future__ import annotations
import itertools
import numpy as np
from PIL import Image
from scipy import ndimage as nd


def crop(a):
    occupied = nd.find_objects(a > 0, max_label=1)
    if not occupied or occupied[0] is None:
        raise ValueError("empty volume")
    return a[occupied[0]]


def projections(a, res=112):
    """Common scale on three axes. Nothing depends on color or world position."""
    vol = crop(a)
    extent = np.array(vol.shape)
    size = np.maximum(1, np.rint(extent * res / extent.max()).astype(int))
    views = []
    for missing in range(3):
        # Along X, along Y, above. First array dimension is the horizontal axis.
        src = np.any(vol, axis=missing)
        u, v = np.delete(size, missing)
        small = (
            np.asarray(Image.fromarray(src.astype(np.uint8) * 255).resize((v, u), Image.Resampling.BOX))
            >= 128
        )
        view = np.zeros((res, res), bool)
        x = (res - u) // 2
        y = (res - v) // 2 if missing == 2 else 0
        view[x : x + u, y : y + v] = small
        views.append(view)
    return np.stack(views)


def symmetries(views):
    """Eight consistent horizontal rigid transforms of the three projections."""
    a, b, c = views
    for swap in (False, True):
        left, front, top = (b, a, c.T) if swap else (a, b, c)
        for u, v in itertools.product((-1, 1), repeat=2):
            yield np.stack((left[::v], front[::u], top[::u, ::v]))


def gap(a, b):
    steps = []
    for other in symmetries(b):
        x = np.count_nonzero(other & a, axis=(1, 2))
        y = np.count_nonzero(other | a, axis=(1, 2))
        steps.append(1.0 - np.mean(x / np.maximum(1, y)))
    return min(steps)


def diversity(views):
    return [float(gap(a, b)) for a, b in itertools.combinations(views, 2)]


def spaces(b, erosion=6):
    """Measure residual floor space, not graph nodes or claims of playability.

    At each real floor sample the free column over a solid floor. A disk erosion
    removes door-width pinches. Areas after dilation are descriptive, not room
    count. No navigation or structural simulation is inferred from them.
    """
    from .design import H

    layer = []
    p = b.plan
    for h in range(p.z, p.z + H * 7, H):
        if h + 18 >= b.canvas.a.shape[2]:
            break
        occupied = b.core[:, :, h + 1 : h + 19].all(axis=2)
        headroom = ~b.canvas.a[:, :, h + 1 : h + 19].any(axis=2)
        valid = occupied & headroom & (b.canvas.a[:, :, h] > 0)
        if not valid.any():
            continue
        distance = nd.distance_transform_edt(valid)
        labels, n = nd.label(distance >= erosion)
        areas = np.bincount(labels.ravel())[1:]
        sizes = []
        if n:
            nearest = nd.distance_transform_edt(labels == 0, return_indices=True, return_distances=False)
            owner = labels[tuple(nearest)] * valid
            sizes = np.bincount(owner.ravel())[1:][areas >= 18].tolist()
        layer.append(
            {
                "z": int(h),
                "free": int(valid.sum()),
                "open": nd.label(valid)[1],
                "lobes": sorted(sizes, reverse=True),
                "max_diameter": round(float(2 * distance.max()), 2),
            }
        )
    return layer
