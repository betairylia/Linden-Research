"""A conditional crown experiment after Talton et al., Fig. 8.

The target is seen only by the attractor sampler and the acceptance test. No mask
is applied to wood or leaves. A candidate is an entire connected terminal spray.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau
import numpy as np
from scipy import ndimage as nd

from .arbor import colonize, lignify
from .volume import X, Y, N, C, unit, polar, Canvas


# The glyphs are strokes on a 100 by 100 writing surface, with Y up.
def glyph(char):
    def arc(a, b, r):
        return (np.array([50, 50]) + polar(np.linspace(a, b, 39)) * r).tolist()

    lines = {
        "T": [[(9, 90), (91, 90)], [(50, 90), (50, 10)]],
        "I": [[(24, 90), (76, 90)], [(50, 90), (50, 10)], [(24, 10), (76, 10)]],
        "N": [[(15, 10), (15, 90), (85, 10), (85, 90)]],
        "K": [[(19, 10), (19, 90)], [(21, 44), (79, 90)], [(42, 60), (82, 10)]],
        "A": [[(11, 10), (49, 90), (54, 90), (90, 10)], [(29, 37), (74, 37)]],
        "L": [[(24, 90), (24, 10), (86, 10)]],
        "U": [
            [(15, 90), (15, 35)]
            + (np.array([50, 35]) + polar(np.linspace(pi, 2 * pi, 24)) * 35).tolist()
            + [(85, 90)]
        ],
        "E": [[(84, 90), (18, 90), (18, 10), (84, 10)], [(18, 50), (74, 50)]],
        "S": [
            [
                (82, 81),
                (70, 88),
                (50, 92),
                (29, 89),
                (18, 80),
                (18, 67),
                (29, 57),
                (51, 50),
                (71, 44),
                (83, 34),
                (83, 22),
                (73, 13),
                (51, 8),
                (32, 11),
                (16, 20),
            ]
        ],
        "G": [arc(0.217 * pi, 1.88 * pi, 41) + [(89, 47), (58, 47)]],
        "R": [
            [(19, 10), (19, 90), (57, 90), (73, 87), (83, 78), (83, 66), (73, 55), (56, 50), (19, 50)],
            [(50, 50), (84, 10)],
        ],
        "P": [[(20, 10), (20, 90), (57, 90), (73, 87), (83, 78), (83, 64), (73, 53), (56, 48), (20, 48)]],
        "H": [[(16, 10), (16, 90)], [(84, 10), (84, 90)], [(16, 50), (84, 50)]],
    }
    dist = np.full((N, N), np.inf, "f")
    for stroke in lines[char]:
        pts = (np.asarray(stroke, "f") - 50) * 2.91 + C
        for a, b in zip(pts, pts[1:]):
            u, v = b - a
            if u * u + v * v < 1e-5:
                continue
            t = np.clip(((X - a[0]) * u + (Y - a[1]) * v) / (u * u + v * v), 0.0, 1.0)
            dist = np.minimum(dist, np.hypot(X - a[0] - u * t, Y - a[1] - v * t))
    half = 30 if char in "AKNR" else 34
    return dist <= half


def scaffold(target, seed):
    rng = np.random.default_rng([seed, 117])
    # Targets are a distribution in 3-D with a wide range of heights. A
    # smooth preference near the outline also allows some out-of-mask buds.
    density = nd.gaussian_filter(target.astype("f"), 5.0) ** 1.35
    density /= density.sum()
    cells = rng.choice(N * N, 4200, p=density.ravel().astype(float) / density.sum(dtype=float))
    xy = np.column_stack(np.unravel_index(cells, target.shape))
    xyz = np.empty((len(xy), 3))
    xyz[:, :2] = xy
    center = np.mean(xy, axis=0)
    u, v = (xy - center).T
    shoulder = np.clip(np.sqrt((u / 190.0) ** 2 + (v / 213.0) ** 2), 0, 1)
    # Keep the upper outline domed in elevation. Overlapping ripples create
    # sunlit shoulders and valleys, while the target only specifies XY.
    phase = rng.uniform(0, tau)
    bump = 17 * np.sin(0.033 * u + phase) * np.cos(0.024 * v - phase) + 8 * np.sin(0.061 * v)
    zmid = 245.0 - 32 * shoulder**1.7 + 14 * np.cos(phase + 0.014 * u) + bump
    height = (1.0 - shoulder**2) ** 0.65 * 66 + 23
    xyz[:, 2] = zmid + height * rng.uniform(-1.0, 1.0, len(xy))
    xyz = xyz[(xyz[:, 2] < 349) & (xyz[:, 2] > 115)]
    # Put the root beneath a thick stroke. A single central origin would be
    # conspicuous in the negative space of the U or the A.
    inside = nd.distance_transform_edt(target)
    dist = np.hypot(X - center[0], Y - center[1])
    max_depth = inside.max()
    value = dist + 0.57 * Y + 11 * np.maximum(0, min(max_depth * 0.86, 29.0) - inside)
    root = np.r_[np.unravel_index(value.argmin(), value.shape), 13.0]
    wind = (center - root[:2]) * 0.11
    tree = colonize(root, rng.uniform(66, 96), xyz, wind, seed, "oak", limit=2100)
    tree.radius *= 0.59
    return tree


@dataclass
class Choice:
    # Candidate centers and radii of leaf tufts. XY coverage is evaluated at
    # pitch 4 for search, then independently at full voxel resolution.
    centers: np.ndarray
    sizes: np.ndarray
    cells: np.ndarray
    end: np.ndarray


def candidates(tree, seed, stride):
    rng = np.random.default_rng([seed, 119])
    banks = []
    sizes = np.array([0.0, 8.0, 11.0, 13.0, 16.0, 19.0])
    # Priors are shared by every bud, not fitted to a particular letter.
    variant = np.r_[0, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5]
    probability = np.array([0.045, 0.09, 0.19, 0.33, 0.24, 0.105])[variant] / np.bincount(variant)[variant]
    probability /= probability.sum()
    grid = N // stride
    spread = np.arange(-7, 8) * stride
    ox, oy = np.meshgrid(spread, spread, indexing="ij")
    offsets = np.stack((ox.ravel(), oy.ravel()), 1)
    for j in tree.tips:
        pt = tree.xyz[j]
        d = unit(pt - tree.xyz[tree.parent[j]])
        angles = rng.uniform(0, tau) + np.arange(len(variant)) * 2.39996
        direction = unit(
            0.31 * d + np.c_[np.cos(angles), np.sin(angles), rng.uniform(-0.21, 0.86, len(variant))]
        )
        lengths = np.array([0, 6, 10, 12.5, 18, 25])[variant]
        ends = pt + direction * lengths[:, None]
        radii = sizes[variant] * rng.uniform(0.88, 1.15, len(variant))
        jitter = rng.uniform(0, tau, (len(variant), 8))
        distance = rng.uniform(0.2, 0.95, jitter.shape)
        around = np.stack(
            (np.cos(jitter) * distance, np.sin(jitter) * distance, rng.uniform(-0.52, 0.52, jitter.shape)),
            axis=2,
        )
        around[:, 0] = 0
        sizes_j = radii[:, None] * rng.uniform(0.37, 0.71, jitter.shape)
        sizes_j[:, 0] = radii * 0.85
        points = ends[:, None] + around * radii[:, None, None]
        # The first pocket connects the twig. The search proxy uses projected
        # disks for the crown. The final actual twig is a tapered 3-D sweep.
        cells0 = np.floor(ends[:, :2] / stride).astype(int)
        xy = cells0[:, None, :] * stride + offsets[None, :, :] + stride * 0.5
        delta = xy[:, :, None, :] - points[:, None, :, :2]
        filled = ((delta**2).sum(3) < sizes_j[:, None, :] ** 2).any(2)
        banks_j = []
        for k, end in enumerate(ends):
            pos = np.floor(xy[k][filled[k]] / stride).astype(int)
            pos = pos[((pos >= 0) & (pos < grid)).all(1)]
            keys = pos[:, 0] * grid + pos[:, 1]
            banks_j.append(Choice(points[k], sizes_j[k], keys, end))
        banks.append(banks_j)
    return banks, probability


def similarity(mask, target):
    return float(np.count_nonzero(mask & target) / max(1, np.count_nonzero(mask | target)))


def condition(target, tree, steps=9600, stride=4, temperature=0.95):
    """Independence proposals from the local prior, fixed scaffold.

    For a symmetric choice of bud and new spray drawn from its grammar prior,
    forward/reverse proposal probabilities cancel the grammar prior ratio.
    The acceptance probability is min(1, exp((loss_old-loss_new)/T)).
    This is a fixed dimensional Metropolis-Hastings chain. We keep the best
    visited design, so the exported model is an optimization result.
    """
    banks, prior = candidates(tree, tree.seed, stride)
    t = target[stride // 2 :: stride, stride // 2 :: stride].ravel()
    rng = np.random.default_rng([tree.seed, 121])
    n = len(banks)
    states = rng.choice(len(prior), n, p=prior)
    before = states.copy()
    count = np.zeros_like(t, np.int32)
    for j, k in enumerate(states):
        count[banks[j][k].cells] += 1
    weight = np.where(t, -1, 1)
    loss = int(np.count_nonzero(t != (count > 0)))
    log = [(0, loss)]
    best_loss, best = loss, states.copy()
    accepted = 0
    moves = rng.integers(0, n, steps)
    proposals = rng.choice(len(prior), steps, p=prior)
    uniforms = rng.random(steps)
    changed = 0
    for step, (j, k) in enumerate(zip(moves, proposals), 1):
        if step % 400 == 0:
            log.append((step, loss))
        if states[j] == k:
            continue
        changed += 1
        off = banks[j][states[j]].cells
        on = banks[j][k].cells
        count[off] -= 1
        cost = -weight[off[count[off] == 0]].sum() + weight[on[count[on] == 0]].sum()
        if cost <= 0 or uniforms[step - 1] < np.exp(-cost / temperature):
            count[on] += 1
            loss += int(cost)
            states[j] = k
            accepted += 1
            if loss < best_loss:
                best_loss, best = loss, states.copy()
        else:
            count[off] += 1

    def decode(ids):
        return [bank[k] for bank, k in zip(banks, ids)]

    assert loss == np.count_nonzero(t != (count > 0))
    metrics = dict(
        steps=steps,
        temperature=temperature,
        nontrivial=changed,
        accepted=accepted,
        best_loss=best_loss,
        initial_loss=log[0][1],
        final_loss=loss,
        trace=log,
    )
    return decode(before), decode(best), metrics


def foliage(tree, bare, choices):
    """Draw only in 3-D. No target mask or target test is available here."""
    w = Canvas(bare.a.copy())
    rng = np.random.default_rng([tree.seed, 125])
    order = np.argsort(tree.xyz[tree.tips, 2])
    for k in order:
        s = choices[k]
        if not s.cells.size:
            continue
        origin = tree.xyz[tree.tips[k]]
        w.line(origin, s.end, 1.1, 164)
        dist = (s.centers[:, 2] - 137) / 216.0
        ink = 171 + np.clip(np.rint(dist * 4) + rng.integers(0, 2, len(dist)), 0, 6)
        r = s.sizes
        w.scatter(s.centers, np.c_[r, r, r * 0.75], ink)
        # Smaller outer leaves are a held-out change from the disk approximation.
        detail = unit(rng.normal(size=(len(r), 6, 3)))
        pts = (s.centers[:, None, :] + detail * r[:, None, None] * 0.79).reshape(-1, 3)
        size = np.repeat(r, 6) * rng.uniform(0.2, 0.39, len(pts))
        colors = np.repeat(ink, 6) + rng.integers(-1, 2, len(pts))
        w.scatter(pts, np.c_[size, size * 0.89, size * 0.8], np.clip(colors, 170, 178))
    np.copyto(w.a, bare.a, where=bare.a != 0)
    return w


def run(char, seed, steps=9600):
    target = glyph(char)
    tree = scaffold(target, seed)
    initial, conditioned, metrics = condition(target, tree, steps)
    bare = lignify(tree, root_scale=0.46)
    first = foliage(tree, bare, initial)
    last = foliage(tree, bare, conditioned)
    for key, w in [("prior", first), ("best", last)]:
        metrics[key] = similarity(((w.a >= 170) & (w.a < 180)).any(axis=2), target)
        metrics[key + "_all"] = similarity(w.a.any(axis=2), target)
    metrics.update(letter=char, seed=seed, tips=len(tree.tips))
    return first, last, tree, metrics
