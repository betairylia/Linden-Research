"""Draw free world-space curves within a tight rectangular working volume."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass

import numpy as np
from numpy.ctypeslib import ndpointer

from .volume import Canvas, _native

_draw = _native.paint_box
_draw.argtypes = [
    ndpointer(dtype=np.uint8, ndim=3, flags=("C_CONTIGUOUS", "WRITEABLE")),
    *([ct.c_size_t] * 3),
    ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ct.c_size_t,
]
_draw.restype = None
_mask = _native.brush_tiles
_mask.argtypes = [
    ndpointer(np.uint8, ndim=3, flags=("C_CONTIGUOUS", "WRITEABLE")),
    ct.c_size_t,
    ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ct.c_size_t,
]
_mask.restype = None
_pages = _native.paint_world
_pages.argtypes = [
    ndpointer(np.uintp, ndim=1, flags="C_CONTIGUOUS"),
    ct.c_size_t,
    ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ct.c_size_t,
    ct.c_uint16,
]
_pages.restype = None


@dataclass
class Patch:
    low: np.ndarray
    a: np.ndarray

    @property
    def stop(self):
        return self.low + np.array(self.a.shape)

    @classmethod
    def blank(cls, low, stop):
        low = np.asarray(low, int)
        return cls(low, np.zeros(np.asarray(stop, int) - low, np.uint8))

    def paint(self, where, ink):
        """Paint at integer world coordinates."""
        self.a[tuple((np.asarray(where, dtype=int) - self.low).T)] = ink

    def place(self, world, bank=0, mode="paint"):
        return world.stamp(self.a, self.low, bank, mode)

    def read(self, world):
        return world.patch(self.low, self.a.shape)


class Pens:
    """Defer a batch of lines and ovals until an extent is known."""

    oval = Canvas.oval
    scatter = Canvas.scatter
    tube = Canvas.tube
    line = Canvas.line

    def __init__(self):
        self.paths = []

    def stamps(self, rows):
        commands = np.ascontiguousarray(rows, dtype=np.float32).reshape(-1, 7)
        if len(commands):
            self.paths.append(commands)

    def finish(self, padding=0):
        if not self.paths:
            raise ValueError("Empty set of brush strokes")
        lines = np.concatenate(self.paths)
        r = np.maximum(0.51, lines[:, 3:6])
        lo = np.floor((lines[:, :3] - r).min(0)).astype(int) - padding
        hi = np.ceil((lines[:, :3] + r).max(0)).astype(int) + 1 + padding
        patch = Patch.blank(lo, hi)
        self.add_to(patch, lines)
        return patch

    def draw(self, world, bank=0, offset=(0, 0, 0), *, clip=False):
        """Rasterize directly into occupied pages of a sparse volume."""
        from .world import TILE

        if not 0 <= bank < len(world.banks):
            raise ValueError("Unknown palette")
        if not self.paths:
            return
        b = np.ascontiguousarray(np.concatenate(self.paths), np.float32)
        b[:, :3] += offset
        if not np.isfinite(b).all() or abs(b[:, 6]).max() > 255:
            raise ValueError("Invalid stroke")
        if not clip:
            r = np.maximum(b[:, 3:6], 0.51)
            lo = (b[:, :3] - r).min(0)
            hi = (b[:, :3] + r).max(0)
            if lo.min() <= -1 or hi.max() >= world.size:
                raise IndexError(f"Outside drawing region {lo} .. {hi}")
        mask = np.zeros((world.size // TILE,) * 3, np.uint8)
        _mask(mask, world.size, b, len(b))
        for i in zip(*np.nonzero(mask)):
            if i not in world.tiles:
                world.tiles[tuple(map(int, i))] = np.zeros((TILE,) * 3, np.uint16)
            elif not world.tiles[i].flags.writeable:
                raise ValueError("Read-only tile")
        table, keep = world.addresses()
        _pages(table, world.size, b, len(b), bank)

    def add_to(self, patch, lines=None):
        if lines is None:
            if not self.paths:
                return
            lines = np.concatenate(self.paths)
        if patch.a.dtype != np.uint8 or patch.a.ndim != 3 or min(patch.a.shape) <= 0:
            raise TypeError("Empty or incompatible working volume")
        lines[:, :3] -= patch.low
        _draw(patch.a, *patch.a.shape, lines, len(lines))
