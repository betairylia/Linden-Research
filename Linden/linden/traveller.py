"""A walking pose kept inside the same disc and height as the path probe."""

from functools import lru_cache

import numpy as np

from .fixtures import visitor
from .volume import N, norm


@lru_cache(maxsize=36)
def figure(phase):
    a = visitor()
    # Bright cap and short travelling cape. Face points to local -y.
    a[:, :, 13:][a[:, :, 13:] == 53] = 43
    for i, v in [(75, 114), (74, 113), (77, 115), (84, 76), (76, 78)]:
        a[a == i] = v
    a[2:5, 5, 6:12] = 75
    a[3, 5, 10:11] = 106
    a[1:6, 2:5, 9:11] = 77
    a[2:5, 1:2, 9:11] = 78
    a[1:6, 2:5, 15] = 114
    a[2:5, 2:5, 16] = 115
    a[3:5, 2:4, 17] = 106
    a[2:5, 1, 11] = 76
    # A planted and a swinging foot. The opposite sleeve swings forwards.
    a[:, :, :4] = 0
    for x, side in [(1, -1), (4, 1)]:
        t = phase * side
        reach = round(1.32 * np.sin(t))
        rise = int(np.cos(t) * side > 0.41 and abs(phase) > 1e-6)
        a[x : x + 2, 2:5, 3:5] = 43
        a[x : x + 2, 2 + reach : 5 + reach, 1 + rise : 4] = 45
        a[x : x + 2, max(1, 1 + reach) : 4 + reach, rise : rise + 2] = 43
        x = 3 + side * 3
        a[x, 3, 6:10] = 0
        a[x, 3, 5:6] = 0
        a[x, 3, 7:10] = 76
        a[x, 3, 6] = 117
        x = 3 + side * 2
        a[x, 2 - reach : 4 - reach, 6:9] = 76
        a[x, 2 - reach : 4 - reach, 5:6] = 117
    i, j = np.ogrid[-3:4, -3:4]
    a[np.hypot(i, j) > 3] = 0
    return a


def costume(position, facing, step=None):
    direction = np.asarray(facing, dtype=float)[:2]
    if norm(direction) < 1.0e-6:
        direction = np.array([0.0, 1.0])
    u, v = direction / norm(direction)
    phase = (step % 12) * np.pi / 6 if step is not None else 0.0
    a = figure(phase)
    i, j = np.ogrid[-3:4, -3:4]
    local_x = np.rint(-v * i + u * j).astype(int)
    local_y = np.rint(-u * i - v * j).astype(int)
    avatar = a[np.clip(local_x + 3, 0, 6), np.clip(local_y + 3, 0, 6)]
    avatar[i * i + j * j > 9] = 0
    dx, dy, dz = avatar.nonzero()
    x, y, z = np.rint(position).astype(int)
    return np.c_[dx - 3 + x, dy - 3 + y, dz + 1 + z], avatar[dx, dy, dz]


def walker(position, facing, step=None):
    points, paint = costume(position, facing, step)
    return np.ravel_multi_index(tuple(points.T), (N,) * 3), paint
