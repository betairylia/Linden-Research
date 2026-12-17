"""Sample an arbitrary ruled or curved surface in an XYZ patch."""

from __future__ import annotations

import ctypes as ct

import numpy as np
from numpy.ctypeslib import ndpointer

from .ink import Patch
from .palette import palette
from .volume import _native

_cloth = _native.cloth
_cloth.restype = None
_cloth.argtypes = [
    ndpointer(np.uint8, 3, flags=("C_CONTIGUOUS", "WRITEABLE")),
    *([ct.c_size_t] * 3),
    ndpointer(np.float32, 3, flags="C_CONTIGUOUS"),
    ndpointer(np.uint8, 2, flags="C_CONTIGUOUS"),
    ct.c_size_t,
    ct.c_size_t,
    ct.c_float,
]


CLOTHS = {
    "honey": "732140 a82441 df3542 fa6934 f5a432 ffd362 ffe6ab fff5d7",
    "peony": "591438 841942 cc1651 e52e5a f46663 ffa876 ffdcbc fff7d6",
    "cobalt": "142544 183464 225795 3389ab 57b9b2 a7dec8 ffecca fffcdf",
    "violet": "2b173e 402050 6a377b 965692 d17790 fca987 ffe4b7 fff1ce",
}


def silk(theme="lagoon", dye="honey"):
    table = palette(theme)
    for at, colors in [(120, CLOTHS[dye]), (133, "102438 13354b 175269 218794 63bfbc b2ddd7 ffcb58")]:
        for j, value in enumerate(colors.split(), at):
            table[j] = [*bytes.fromhex(value), 255]
    return table


def fabric(points, ink, r=0.92, *, target=None):
    p = np.asarray(points, dtype=np.float32)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or min(p.shape) < 2
        or not np.isfinite(p).all()
        or not np.isfinite(r)
        or r <= 0
    ):
        raise ValueError("Expected a finite two-dimensional surface in space")
    tint = np.ascontiguousarray(np.broadcast_to(np.asarray(ink, np.uint8), p.shape[:2]))
    if target is None:
        low = np.floor(p.min(axis=(0, 1)) - r).astype(int)
        high = np.ceil(p.max(axis=(0, 1)) + r).astype(int) + 1
        target = Patch.blank(low, high)
    if target.a.ndim != 3 or min(target.a.shape) < 1:
        raise ValueError("Empty output")
    local = np.ascontiguousarray(p - target.low, dtype=np.float32)
    _cloth(target.a, *target.a.shape, local, tint, *tint.shape, float(r))
    return target


def stretch(w, points, ink, r=0.92):
    return fabric(points, ink, r, target=Patch(np.zeros(3, int), w.a))
