"""Sample the continuous outlines once. The same mask is used to build the actual trunks."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt

X, Y = np.ogrid[:256, :256]


@dataclass
class Site:
    kind: str
    seed: int
    co: bool
    z: int
    lift: tuple
    anchors: list
    stems: list
    mask: np.ndarray
    field: np.ndarray

    def clear(self, x, y):
        if min(x, y) < 0 or max(x, y) > 255:
            return 0.0
        return float(self.field[round(x), round(y)])


def make_site(kind, seed, co=False):
    rng = np.random.default_rng([seed, 912])
    x, y = rng.integers([108, 128], [147, 158])
    side = rng.choice([-1, 1])
    if kind == "tree":
        bases = [(x, y, rng.integers(17, 26)), (x + side * 73, y - 43, 10), (x - side * 67, y + 40, 11)]
    elif kind == "cliff":
        bases = [(49, 216, 42), (136, 235, 44), (210, 201, 37), (26, 137, 25)]
    elif kind == "flower":
        bases = [(x, y, 11), (x - side * 86, 154, 7), (x + side * 62, 204, 8)]
    elif kind == "cave":
        bases = [
            (35, 156, 26),
            (60, 212, 32),
            (133, 231, 46),
            (215, 192, 30),
            (228, 84, 16),
            (x + 15, 122, 12),
        ]
    else:
        raise ValueError(kind)
    stems = []
    mask = np.zeros((256, 256), bool)
    for i, (cx, cy, r) in enumerate(bases):
        phase = rng.uniform(-np.pi, np.pi)
        a = np.arctan2(Y - cy, X - cx)
        rr = r * (
            1
            + 0.09 * np.sin(5 * a + phase)
            + 0.047 * np.cos(9 * a)
            + 0.025 * np.sin(18 * a + phase)
            + 0.33 * np.exp(12 * (np.cos(a - phase) - 1))
        )
        section = np.hypot(X - cx, Y - cy) <= rr
        stems.append((int(cx), int(cy), int(r), section))
        mask |= section
    bounds = mask.copy()
    bounds[[0, -1], :] = True
    bounds[:, [0, -1]] = True
    field = distance_transform_edt(~bounds)
    anchors = []
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False) + rng.uniform(0, 0.5):
        t = rng.uniform(57, 101)
        u, v = x + t * np.cos(a), y + t * np.sin(a)
        if 24 < u < 232 and 48 < v < 232 and field[round(u), round(v)] > 21:
            anchors.append((float(u), float(v)))
    return Site(kind, seed, co, 94, (128, 31), anchors, stems, mask, field)
