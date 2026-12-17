"""Instances of rigid voxel models travel continuously between grid points."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ink import Patch
from .world import World


def rotation(axis, theta):
    """World axes for each row-vector rotation about x, y or z in radians."""
    if axis not in (0, 1, 2):
        raise ValueError("Need an axis")
    theta = np.atleast_1d(theta)
    co, si = np.cos(theta), np.sin(theta)
    rot = np.zeros((len(theta), 3, 3))
    a, b = (axis + 1) % 3, (axis + 2) % 3
    rot[:, axis, axis] = 1.0
    rot[:, a, a] = rot[:, b, b] = co
    rot[:, a, b] = si
    rot[:, b, a] = -si
    return rot


@dataclass
class Body:
    model: World
    low: np.ndarray

    @classmethod
    def make(cls, stage, parts, palette):
        if isinstance(parts, Patch):
            parts = [parts]
        low = np.min([p.low for p in parts], 0)
        stop = np.max([p.stop for p in parts], 0)
        size = int((max(stop - low) + 31) // 32) * 32
        w = World(size)
        w.add(palette)
        stage.add(palette)
        for p in parts:
            w.stamp(p.a, p.low - low)
        if not w.tiles:
            raise ValueError("Empty actor")
        return cls(w, low)

    def path(self, offsets, turn=None, *, pivot=(0.0, 0.0, 0.0), pitch=1.0):
        """Pivot denotes a voxel index, i.e. rotation about the sample center."""
        offset = np.atleast_2d(np.asarray(offsets, float))
        if turn is None:
            turn = np.eye(3)[None]
        rot = np.asarray(turn, float).reshape(-1, 3, 3)
        n = max(len(rot), len(offset))
        base = np.array(pivot, float) + 0.5
        out = np.empty((n, 4, 3))
        out[:, 0, :] = (self.low - base) @ rot * pitch + base + offset
        out[:, 1:] = rot * pitch
        return self.model, out
