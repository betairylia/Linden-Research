"""Guide new shoots with the depths of real doors, gables and streets.

No branch is removed or hidden after drawing. The map distinguishes a shoot
in front of a roof from a shoot growing in the open space *behind* it.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

from ..crown.light import Sun

VIEWS = ((1.0, 16.0), (-27.0, 15.0), (20.0, 28.0))


def projection(yaw, pitch):
    a, b = np.deg2rad([yaw, pitch])
    direction = np.array([-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), -np.sin(b)])
    right = np.array([np.cos(a), np.sin(a), 0.0])
    return np.stack([right, np.cross(right, direction), direction], axis=1)


class Window:
    def __init__(self, xyz, camera, *, pitch=10.0, halo=21.0):
        self.basis = projection(*camera)
        pos = xyz @ self.basis
        self.pitch = pitch
        uv = np.floor(pos[:, :2] / pitch).astype(int)
        self.low = uv.min(0) - 16
        shape = uv.max(0) - self.low + 17
        far = np.full(shape, -1e5, dtype=np.float32)
        np.maximum.at(far, tuple((uv - self.low).T), pos[:, 2])
        # Projection samples have finite width. Protect a soft band beyond
        # each silhouette to allow the future expansion of leaf sprays.
        self.far = nd.maximum_filter(far, size=2 * round(halo / pitch) + 3)
        shadow = nd.maximum_filter(far, size=3) > -1e4
        self.weight = nd.gaussian_filter(shadow.astype("f"), 1.96)
        self.weight = nd.maximum_filter(self.weight, size=3)

    def cost(self, p):
        q = p @ self.basis
        uv = (q[:, :2] / self.pitch - self.low).astype(np.int32)
        np.clip(uv, 0, np.array(self.far.shape) - 1, out=uv)
        ij = tuple(uv.T)
        return self.weight[ij] * np.clip((self.far[ij] - q[:, 2] + 11.0) / 64.0, 0, 1)


class StreetLight(Sun):
    """Reduce available vigour near the views we want to keep clear."""

    def __init__(self, xyz, *, pitch=8, views=VIEWS, power=3.6, relocate=True):
        super().__init__(xyz, pitch=pitch)
        self.windows = [Window(xyz, v) for v in views]
        self.power = power
        self.relocate = relocate

    def risk(self, p):
        costs = np.stack([v.cost(p) for v in self.windows])
        if len(costs) == 1:
            return costs[0]
        return np.maximum(costs[0], 0.73 * costs.mean(0) + 0.35 * costs.max(0))

    def sample(self, p):
        sky = super().sample(p)
        return sky * np.exp(-self.power * self.risk(p))


WALKS = VIEWS + ((154.0, 19.0), (-132.0, 23.0), (70.0, 18.0), (-68.0, 31.0))


class Daylight(StreetLight):
    """Keep a little vigour for shoots near a protected sightline.

    Check views from all around the city. Give the principal street priority
    over occasional glimpses from one of the other approaches.
    """

    def __init__(self, xyz, *, pitch=8, views=WALKS, power=4.4, reserve=0.25):
        super().__init__(xyz, pitch=pitch, views=views, power=power, relocate=False)
        self.reserve = reserve

    def risk(self, p):
        q = np.stack([v.cost(p) for v in self.windows])
        near = 0.68 * q[0] + 0.32 * q[:3].mean(0)
        return np.maximum(near, 0.44 * q.max(0) + 0.51 * q.mean(0))

    def sample(self, p):
        direct = Sun.sample(self, p)
        return direct * (self.reserve + (1.0 - self.reserve) * np.exp(-self.power * self.risk(p)))


def probe(frame, xyz, radius=135.0):
    """Score many loose crown envelopes before choosing buds to feed."""
    directions = np.arange(47.0)
    angle = directions * 2.39996
    z = (directions + 0.5) * 2 / len(angle) - 1
    radius1 = np.sqrt(1 - z * z)
    dirs = np.c_[radius1 * np.cos(angle), radius1 * np.sin(angle), z * 0.79]
    dirs *= np.sqrt(0.14 + 0.86 * (directions * 1.81521 % 1))[:, None]
    loc = xyz[:, None, :] + radius * dirs
    cost = frame.block.sun.risk(loc.reshape(-1, 3)).reshape(len(xyz), -1)
    return 0.76 * cost.mean(1) + 0.24 * frame.block.sun.risk(xyz)
