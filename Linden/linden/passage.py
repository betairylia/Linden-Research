"""Audit reachable positions on *finished* stairs, terraces and interior floors.

A standing point is the highest occupied sample beneath the disk. Every other
sample on that footprint must be supported within 'drop' of that height. The
BFS takes side-adjacent steps, checking vertical head clearance on both sides.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass

import numpy as np
from numpy.ctypeslib import ndpointer

from .volume import N, _bytes, _native, norm

_trace = _native.footsteps
_trace.restype = ct.c_size_t
_trace.argtypes = [
    _bytes,
    ct.c_size_t,
    ndpointer(np.uint8, 1, (256,), "C_CONTIGUOUS"),
    *([ct.c_size_t] * 5),
    ndpointer(np.uint64, 2, flags=("C_CONTIGUOUS", "WRITEABLE")),
    ct.c_size_t,
]


_street = _native.streets
_street.restype = ct.c_size_t
_street.argtypes = [ndpointer(np.uintp, 1, flags="C_CONTIGUOUS"), *_trace.argtypes[1:]]


@dataclass
class Reach:
    xyz: np.ndarray
    parent: np.ndarray

    def nearest(self, target):
        if not len(self.xyz):
            return None, float("inf")
        d = norm(self.xyz - np.asarray(target))
        i = d.argmin()
        return int(i), float(d[i])

    def path(self, i):
        if i is None:
            return np.empty((0, 3), int)
        ids = [i]
        while i != 0:
            i = int(self.parent[i])
            ids.append(i)
        return self.xyz[ids[::-1]]


def walk(canvas, start, *, radius=3, height=18, step=2, drop=5, materials=None):
    """Use a named material set for the floor where reaching through scenery is invalid."""
    if not (0 < radius < 48 and 0 <= step < height < N and 0 <= drop < N):
        raise ValueError("invalid agent")
    permit = np.ones(256, dtype=np.uint8)
    if materials is not None:
        permit[:] = 0
        permit[list(materials)] = 1
    permit[0] = 0
    from .world import World

    if isinstance(canvas, World):
        n = canvas.size
        source, keep = canvas.addresses()
        flood = _street
    else:
        n, source, flood = N, canvas.a, _trace
    first = int(np.ravel_multi_index(tuple(np.rint(start).astype(int)), (n,) * 3))
    capacity = 1 << 18
    while True:
        data = np.empty((capacity, 2), np.uint64)
        count = flood(source, n, permit, first, radius, height, step, drop, data, capacity)
        if count <= capacity:
            break
        if capacity >= 1 << 24:
            raise OverflowError("footstep queue full")
        capacity *= 2
    xyz = np.array(np.unravel_index(data[:count, 0], (n,) * 3)).T
    return Reach(xyz, data[:count, 1].copy())


def porch_test(b, *, radius=3, height=18, step=2, drop=5, records=False):
    # The flowers' walls, vegetation and stones outside the gate are ineligible.
    floors = [*range(31, 60), 104, 105]
    dock = b.details["dock"][:3]
    go = walk(b.canvas, dock, radius=radius, height=height, step=step, drop=drop, materials=floors)
    tests = []
    for gate, head in zip(b.details["gates"], b.details["heads"]):
        target = np.r_[np.array(gate[:2]) + np.array(gate[2:]) * 8.0, head["deck"]]
        i, d = go.nearest(target)
        path = go.path(i)
        entry = dict(
            id=head["bell"],
            target=target.round(2).tolist(),
            reached=bool(d <= 4.0),
            nearest=path[-1].tolist() if len(path) else None,
            steps=max(0, len(path) - 1),
            error=round(d, 2) if len(path) else None,
        )
        if records:
            entry["path"] = path.tolist()
        tests.append(entry)
    return dict(n=len(go.xyz), gates=tests)
