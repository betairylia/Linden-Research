"""Pick a readable catalog view. All audit contact sheets use fixed cameras.

This scores projected, visible samples. The beauty pass still traces the
original voxels at full resolution and can orbit continuously around them.
"""

from __future__ import annotations

import numpy as np


def scores(b, yaws, pitches):
    # Take the same sublattice in all views; keep the door and window samples.
    a = b.canvas.a[1::3, 1::3, 1::3]
    i, j, k = a.nonzero()
    material = a[i, j, k].astype(int)
    x, y, z = i - 64.0, j - 64.0, k - 64.0
    value = np.full(256, 0.29)
    value[1:21] = 0.92
    value[21:40] = 1.52
    value[41:71] = 1.16
    value[71:91] = 1.12
    value[91:101] = 1.79
    value[101:111] = 1.62
    value[111:120] = 11.7
    value[128:133] = 7.5
    value[190:200] = 0.015
    value[200:210] = 0.42
    value[220:233] = 5.36
    value[235:] = 0.54
    # Reward a view that includes the smaller flowers as well as the largest.
    groups = np.zeros_like(i)
    if b.details.get("heads"):
        d = b.details["heads"]
        for h in d:
            u, v = h["center"]
            zone = np.hypot(i * 3.0 + 1.0 - u, j * 3.0 + 1.0 - v) < h["radius"] + 7.0
            zone &= (k * 3.0 >= h["deck"] - 2) & (k * 3.0 < h["eave"] + 9)
            groups[zone] = h["bell"] + 1
    score = []
    # Ties in the Z buffer use the same stable source index in all views.
    row = np.arange(len(i))
    for yaw in yaws:
        rad = np.radians(yaw)
        l = x * np.cos(rad) + y * np.sin(rad)
        rear = -x * np.sin(rad) + y * np.cos(rad)
        u = np.floor(128 + l * 0.91).astype(int)
        for pitch in pitches:
            angle = np.radians(pitch)
            h = rear * np.sin(angle) + z * np.cos(angle)
            d = rear * np.cos(angle) - z * np.sin(angle)
            v = np.floor(128 + h * 0.91).astype(int)
            order = np.rint((d + 176.0) * 64).astype(int) * len(i) + row
            closest = np.full(65536, np.iinfo(np.int64).max, np.int64)
            np.minimum.at(closest, u * 256 + v, order)
            visible = order == closest[u * 256 + v]
            weight = value[material[visible]]
            pixels = np.bincount(groups[visible], weights=weight)
            priority = weight.sum() + 0.57 * np.sum(np.sqrt(pixels[1:])) ** 2
            size = max(np.ptp(l), np.ptp(h))
            quality = priority / (size + 11.0) ** 1.77
            score.append((float(quality), int(yaw), int(pitch)))
    return sorted(score, reverse=True)


def view(b, yaws=range(-59, 72, 6), pitches=(15, 19, 24)):
    return scores(b, yaws, pitches)[0][1:]
