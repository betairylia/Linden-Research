"""A leaf fan on each well-lit shoot, with optional hanging racemes."""

from __future__ import annotations

from math import tau

import numpy as np

from ..ink import Pens
from ..palette import palette
from ..volume import unit

FRONDS = {
    "linden": "0c2f32 0f4037 18553a 276b3c 3c8346 539b47 79b94c a9cf60 caea7b e9f297",
    "acacia": "0e3433 174437 23543c 3d6438 5d803a 7b963e 98b346 bbc650 d4dc76 f8eb8c",
    "coast": "0a2533 0c373e 0e4a42 0c6044 177a45 389448 62ad4e 93c359 badd77 e8f693",
    "cherry": "54213b 7b2543 9f3457 ce4266 eb6683 f68b9e ffa8b3 ffc7bd ffddd2 fff3e5",
    "cypress": "0d2531 11353a 164944 135a4d 186e55 2c835d 4b9d62 70b472 9bce8d cee6a4",
    "jacaranda": "25284d 363870 434798 544fb6 7668d5 9085ea b29ffb cab8ff e4d4ff f9f1ff",
    "gold": "643324 814a2d a26127 ce7924 e99925 f8b735 ffd549 ffe675 fff595 fff8c8",
    "rose": "451b32 65243c 873048 b5394b d84057 ef5a62 ff7c72 ff988d ffb897 ffd8b6",
    "spring": "06363b 07413f 075949 12734a 29954f 44ac50 64bf55 94d25e b8e677 e6f795",
    "teal": "062738 083543 094551 075a5d 097161 0e8f6a 34ac72 63c57c 94df89 caf598",
}


def swatches(kind, theme="lagoon"):
    p = palette(theme)
    for i, c in enumerate(FRONDS[kind].split()):
        p[170 + i] = [*bytes.fromhex(c), 255]
    return p


def crests(report, rng):
    """A short terminal extension points the spray. Color shifts by crown and height."""
    t = report.tree
    idx = t.tips[report.fresh]
    light = report.light[report.fresh]
    p = t.xyz[idx]
    d = unit(p - t.xyz[t.parent[idx]])
    lift = (p[:, 2] - np.min(t.xyz[:, 2])) / max(1.0, np.ptp(t.xyz[:, 2]))
    rel = p - t.xyz[0]
    low = np.sin(rel[:, 0] * 0.035 + rel[:, 2] * 0.019 + rng.uniform(0, tau))
    low += 0.6 * np.cos(rel[:, 1] * 0.057 - rel[:, 2] * 0.027 + rng.uniform(0, tau))
    tone = 170.45 + 2.06 * light + 2.49 * lift + 0.742 * low + rng.normal(0, 0.56, len(p))
    return p, d, light, tone


def lamina(pen, rng, p, d, light, tone, scale, habit):
    """Overlap the lobes at their bases while teasing apart the extremities."""
    n = len(p)
    if not n:
        return
    width, depth, reach, tilt = {
        "cherry": (1.14, 0.72, 1.14, 0.046),
        "acacia": (1.32, 0.43, 1.39, -0.086),
        "cypress": (0.78, 1.48, 0.93, 0.72),
        "coast": (1.13, 0.57, 1.23, -0.069),
        "linden": (1.06, 0.79, 1.05, 0.052),
    }[habit]
    live = rng.uniform(0.63, 1.17, n) * (0.69 + 0.35 * light)
    size = scale * 10.9 * live
    # Central blade also connects the periphery to the shoot.
    r = np.maximum(1.72, size * 0.85)
    a = np.maximum(1.27, np.c_[r * width, r * width, r * depth])
    order = np.argsort(p[:, 2], kind="stable")
    pen.scatter(p[order], a[order], np.clip(np.floor(tone[order]), 170, 179))
    num = 7
    phase = rng.uniform(0, tau, (n, 1)) + np.arange(num) * 2.39996
    angle = phase + rng.uniform(-0.21, 0.21, phase.shape)
    arc = rng.uniform(-0.45, 0.64, phase.shape) * depth + tilt
    extent = np.stack([np.cos(angle) * reach, np.sin(angle) * reach, arc], axis=-1)
    extent += d[:, None, :] * 0.51
    span = size[:, None] * rng.uniform(0.86, 1.43, phase.shape)
    base = np.repeat(p, num, axis=0)
    delta = (extent * span[:, :, None]).reshape(-1, 3)
    end = base + delta
    r = (rng.uniform(0.43, 0.81, phase.shape) * size[:, None]).ravel()
    gauge = np.maximum(1.54, np.c_[r * width, r * width, r * depth])
    hue = tone[:, None] + rng.uniform(-0.67, 1.13, phase.shape)
    hue = hue.ravel() + 0.59 * np.clip(delta[:, 2] / 5, -1, 1)
    samples = ((0.41, 0.93), (0.74, 1.0), (1.0, 0.82))
    if habit == "cypress":
        # A cypress scale is much thinner across than along its shoot.
        # Its lobes need intermediate samples to overlap on oblique axes.
        samples = ((0.22, 0.9), (0.41, 0.93), (0.57, 0.98), (0.74, 1.0), (0.87, 0.94), (1.0, 0.82))
    for x, gain in samples:
        q = base + delta * x
        pen.scatter(q, gauge * gain, np.clip(np.floor(hue + 0.56 * x), 170, 179))
    # Small outgrowths on the outside, brightest on new tips.
    for i in range(4):
        v = unit(rng.normal(size=end.shape) + 0.49 * unit(delta) + np.r_[0, 0, 0.33])
        m = rng.uniform(0.41, 0.86, (len(v), 1))
        bud = end + v * gauge * rng.uniform(0.66, 1.05, (len(v), 1))
        out = np.maximum(1.32, gauge * m)
        val = hue + rng.uniform(0.07, 1.27, len(v)) + 0.67 * v[:, 2]
        pen.scatter(bud, out, np.clip(np.floor(val), 170, 179))


def chains(pen, rng, p, d, light, tone, scale, rate, clearance):
    """A flower tassel hangs from a small pendant branch bearing several florets."""
    live = rng.random(len(p)) < rate * (0.1 + 0.65 * light) * np.clip(1 - d[:, 2], 0.0, 1.0)
    p, tone = p[live], tone[live]
    # A raceme can only hang in the air column beneath its own shoot.
    # Probe the cone occupied by the swaying stem and its lateral flowers.
    if len(p):
        z = np.linspace(0, 185 * scale, 48)
        q = p[:, None, :] - z[None, :, None] * np.array([0, 0, 1])
        space = clearance(q.reshape(-1, 3)).reshape(len(p), -1)
        blocked = space < (scale * 22.0 + z * 0.23 + 5.0)
        room = np.where(blocked.any(1), z[np.argmax(blocked, axis=1)], z[-1])
        keep = room > scale * 66
        p, tone, room = p[keep], tone[keep], room[keep]
    if not len(p):
        return
    # Long, slightly slanted stems cluster on the lower side of the crown.
    height = np.minimum(room - 43 * scale, scale * rng.uniform(47, 136, len(p)))
    wind = rng.uniform(0.038, 0.153, len(p))
    phi = rng.uniform(0, tau, len(p))
    t = np.linspace(0, 1, max(68, int(height.max() * 1.6)))[None, :]
    x = height[:, None] * t
    turn = phi[:, None] + 6.4 * t
    dx = x * wind[:, None] + scale * np.sin(turn) * 3.15 * t
    dy = x * 0.036 + scale * np.cos(turn * 1.49) * 3.17 * t
    q = p[:, None, :] + np.stack([dx, dy, -x], axis=-1)
    stem = np.clip((2.3 - 1.3 * t) * scale, 1.09, 2.74)
    pen.scatter(q.reshape(-1, 3), np.tile(stem, (len(p), 1)).ravel(), 171)
    for i in range(len(p)):
        leaf = int(rng.integers(6, 14))
        s = rng.uniform(0, 0.53, leaf)
        a = q[i, (s * (q.shape[1] - 1)).astype(int)]
        u = np.arange(leaf) * 2.39996 + phi[i]
        v = np.c_[np.cos(u), np.sin(u), -rng.uniform(0.63, 1.44, leaf)] * scale
        pen.scatter(
            a + 2.66 * v, np.maximum(1.38, scale * np.array([[3.4, 3.4, 5.1]])), np.clip(tone[i], 170, 177)
        )
        for j in range(int(rng.integers(2, 5))):
            s = rng.uniform(0.32, 0.74) if j else 1.0
            span = scale * rng.uniform(17, 42)
            k = np.linspace(0, 1, round(span * 1.4))
            off = 0.31 * np.sin(k * 4.3 + phi[i]) + 0.13
            v = np.c_[off, np.cos(phi[i] + j * 2.4) * np.exp(-3.4 * k) * 1.64, -np.ones_like(k)]
            pos = q[i, round(s * (q.shape[1] - 1))] + span * np.cumsum(v, axis=0) / len(k)
            size = (1.0 - k**1.3) * rng.uniform(3.0, 5.8) * scale
            ink = np.clip(181 + 4 * k + rng.normal(0, 0.53, len(k)), 180, 187).astype(int)
            pen.scatter(pos, size + 1.1, ink)
            phi2 = np.arange(len(pos)) * 2.39996
            tuft = pos + size[:, None] * 0.94 * np.c_[np.cos(phi2), np.sin(phi2), -np.ones_like(k) * 0.46]
            pen.scatter(tuft, np.maximum(1.25, size * 0.71), ink + 1)


def foliage(report, *, scale=1.0, tassels=0.0, ground=None, block=None):
    t = report.tree
    p = Pens()
    rng = np.random.default_rng([t.seed, 2818])
    args = crests(report, rng)
    if not len(args[0]):
        return p
    h = t.xyz[0, 2] if ground is None else ground

    def clearance(q):
        z = q[:, 2] - h
        return z if block is None else np.minimum(z, block.sample(q))

    free = clearance(args[0])
    use = free > 8.0
    group = tuple(q[use] for q in args)
    local = np.minimum(scale, np.maximum(0, free[use] - 5.0) / 53)
    lamina(p, rng, *group, local, t.habit)
    if tassels:
        chains(p, rng, *args, scale, tassels, clearance)
    return p
