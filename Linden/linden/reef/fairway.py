"""Shape the cross-section of a coastal tunnel from a boat's swept hull and rig."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from .skiff import Passage, boat
from .strata import ease


@dataclass(frozen=True)
class Envelope:
    """Required half width and rise, indexed by distance along the channel."""

    start: int
    span: np.ndarray
    rise: np.ndarray

    @classmethod
    def fit(cls, g, mast, *, voyage=None, extra=1.0):
        # The curve is sampled by increasing v. Fit the top of an ellipse
        # over the projection of every swept voxel. Preserve the bow and the
        # keel, but let the ellipse narrow around the mast at the crown.
        voyage = Passage.follow(g) if voyage is None else voyage
        xyz, turn = voyage.pose()
        p = boat(mast)
        corners = np.argwhere(p.a) + p.low
        radius = np.max(np.linalg.norm(corners, axis=1))
        shift = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        rotation = np.abs(np.diff(voyage.angles, axis=0)).sum(axis=1)
        margin = 1.732 + float(extra) + (shift + radius * rotation).max() * 0.5
        start = -g.r
        n = 2 * g.r + 1
        width = np.zeros(n, dtype=float)
        travel = []
        for i in range(0, len(xyz), 48):
            points = corners @ turn[i : i + 48] + xyz[i : i + 48, None, :]
            q = points.reshape(-1, 3)
            u, v = g.uv(q).T
            k = np.rint(v).astype(np.int32) - start
            if k.max() >= n or k.min() < 0:
                raise ValueError("Vessel leaves the chart")
            d = np.abs(u - g.path(v)) + margin * 1.084
            h = np.maximum(0.0, q[:, 2] - g.sea + margin - 4.0)
            travel.append((k, d, h))
            np.maximum.at(width, k, d)
        size = 2 * int(np.ceil(margin)) + 1
        w = np.maximum(1.62 * nd.maximum_filter1d(width, size), g.gap * 0.93)
        rise = np.zeros_like(width)
        for k, d, h in travel:
            arch = h / np.sqrt(np.maximum(0.01, 0.96 - (d / w[k]) ** 2))
            np.maximum.at(rise, k, arch)
        return cls(start, w, nd.maximum_filter1d(rise, size))

    def apply(self, g, q):
        """Preserve geology outside the headland. Raise the cap above the passage."""
        _, v = g.plane()
        k = np.clip(np.rint(v).astype(int) - self.start, 0, len(self.span) - 1)
        d = q[:, :, 8]
        a = self.span[k]
        zone = ease((a + 37.0 - d) / 28.0) * ease((self.rise[k] + 3.0) / 12.0)
        hold = np.maximum(q[:, :, 9], a)
        h = np.maximum(q[:, :, 10], self.rise[k])
        q[:, :, 9] += zone * (hold - q[:, :, 9])
        q[:, :, 10] += zone * (h - q[:, :, 10])
        q[:, :, 11] = np.maximum(q[:, :, 11], zone)
        # Push the upper surface up as well, retaining a rocky arch
        # in preference to daylighting the channel through the island.
        shoulder = ease((hold + 38.0 - d) / 51.0) * zone * (1.0 - q[:, :, 2])
        wanted = h + g.setting.tide + 24.0 - 0.29 * d
        q[:, :, 0] += shoulder * np.maximum(0.0, wanted - q[:, :, 0])
