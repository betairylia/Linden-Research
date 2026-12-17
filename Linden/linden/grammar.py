"""Tune a whole 3-D tree grammar using a silhouette likelihood on terminal buds."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from .volume import N, ROOT, BUILD, norm, unit
from .arbor import Arbor, lignify
from .topiary import similarity


def compile_grammar():
    src = ROOT / "sapling.rs"
    output = BUILD / ("sapling.exe" if os.name == "nt" else "sapling")
    if not output.exists() or src.stat().st_mtime_ns > output.stat().st_mtime_ns:
        subprocess.run(["rustc", "-O", "--edition=2021", src, "-o", output], check=True)
    return output


@dataclass
class Derivation:
    tree: Arbor
    sizes: np.ndarray
    slots: np.ndarray
    loss: float

    def measure(self):
        return dict(
            loss=round(self.loss, 3),
            nodes=len(self.slots),
            tips=len(self.tree.tips),
            leafy=int(np.count_nonzero(self.sizes)),
            bounds=[fn(self.tree.xyz, axis=0).round(1).tolist() for fn in (np.min, np.max)],
        )

    def wood(self):
        # The root flare and the thinner sweeps need short internodes. Insert
        # intermediate samples on the same shafts before tracing the bark.
        s = self.tree
        rng = np.random.default_rng([s.seed, 1620])
        nodes = [s.xyz[0]]
        radius = [s.radius[0]]
        parent = [0]
        mark = [0]
        for j in range(1, len(s.parent)):
            ancestor = s.parent[j]
            a = s.xyz[ancestor]
            b = s.xyz[j]
            span = norm(b - a)
            count = max(1, int(np.ceil(span / 8.5)))
            normal = unit(np.cross(b - a, rng.normal(size=3)))
            m = mark[ancestor]
            first = min(s.radius[ancestor], s.radius[j] * 1.28 + 0.16)
            for u in np.arange(1, count + 1) / count:
                nodes.append(a + (b - a) * u + normal * np.sin(u * np.pi) * min(3.8, span * 0.046))
                radius.append((1 - u) * first + u * s.radius[j])
                parent.append(m)
                m = len(nodes) - 1
            mark.append(m)
        dense = Arbor(
            np.array(nodes), np.array(parent), np.array(radius), np.array(mark)[s.tips], s.seed, s.habit
        )
        w = lignify(dense, root_scale=0.57)
        w.a[:, :, :4] = 0
        return w

    def paint(self):
        w = self.wood()
        bare = w.a.copy()
        t = self.tree
        rng = np.random.default_rng([t.seed, 1611])
        idx = t.tips[self.sizes[t.tips] > 0.0]
        idx = idx[np.argsort(t.xyz[idx, 2])]
        pos = t.xyz[idx]
        rad = self.sizes[idx]
        scale = np.clip((pos[:, 2] - 122.0) / 148.0, 0.0, 1.0)
        ink = 171 + np.rint(3.15 * scale + rng.uniform(-0.47, 0.93, len(pos)))
        w.scatter(pos, np.c_[rad * 0.89, rad * 0.89, rad * 0.66], ink)
        n = 13
        theta = rng.uniform(0, np.pi * 2.0, (len(idx), 1)) + np.arange(n) * 2.4
        v = np.sqrt((1.0 + np.arange(n)) / n) * rng.uniform(0.64, 0.91, (len(idx), n))
        align = np.stack(
            [np.cos(theta) * v, np.sin(theta) * v, rng.uniform(-0.38, 0.54, (len(idx), n))], axis=2
        )
        centers = pos[:, None, :] + align * rad[:, None, None]
        size = rad[:, None] * rng.uniform(0.238, 0.44, theta.shape)
        p = centers.reshape(-1, 3)
        r = size.ravel()
        col = np.clip(
            ink[:, None] + np.rint(align[:, :, 2] * 2.0) + rng.integers(-1, 2, theta.shape), 170, 177
        )
        w.scatter(p, np.c_[r, r, r * 0.76], col.ravel())
        ragged = p[:, None, :] + unit(rng.normal(size=(len(p), 7, 3))) * r[:, None, None] * 0.85
        small = r[:, None] * rng.uniform(0.28, 0.51, (len(p), 7))
        a = small.ravel()
        w.scatter(
            ragged.reshape(-1, 3),
            np.c_[a, a, 0.84 * a],
            np.clip(np.repeat(col.ravel(), 7) + rng.integers(-1, 2, len(a)), 170, 178),
        )
        np.copyto(w.a, bare, where=bare > 0)
        return w


def arbor(rows, seed, score):
    """Use cumulative distal leaf area to taper parent limbs and ease forks."""
    slot, par, x, y, z, s = rows.T
    parent = par.astype(int)
    p = np.c_[x, y, z]
    tips = np.flatnonzero(np.bincount(parent, minlength=len(par)) == 0)
    weight = (s / 15.0) ** 2 + 0.013
    weight[tips] += 0.093
    for j in range(len(p) - 1, 0, -1):
        weight[parent[j]] += weight[j]
    radius = np.maximum(0.79, (weight / weight[0]) ** 0.51 * (13.0 + weight[0] ** 0.5 * 0.45))
    radius[0] *= 1.27
    children = parent[1:]
    use = np.bincount(parent, minlength=len(p)) > 0
    use[0] = False
    center = np.zeros_like(p)
    np.add.at(center, children, p[1:] * weight[1:, None])
    descendants = np.bincount(children, weights=weight[1:], minlength=len(p))
    mean = center / np.maximum(0.01, descendants[:, None])
    # Terminal points stay where the grammar put them. Interior control points
    # ease the joints before drawing tapered sweeps.
    p[use] = 0.72 * p[use] + 0.14 * (p[parent][use] + mean[use])
    tree = Arbor(p, parent, radius, tips, seed, "grammar")
    return Derivation(tree, s, slot.astype(int), score)


def outline():
    """A soft domed habit in elevation, shared by every letter."""
    u, z = np.ogrid[:N, :N]
    y = z - 237.0 + 8.0 * np.cos(u * 0.027) + 0.074 * (u - 192.0)
    variation = 1.0 + 0.076 * np.sin(u * 0.029 + z * 0.026) - 0.05 * np.sin(u * 0.042 - z * 0.051)
    return ((u - 192.0) / 139.0) ** 2 + (y / 74.0) ** 2 < variation


def infer(mask, seed, steps=20000, temp=1.51, method="mh", wood=0.77, habit=0.0, front=None):
    if mask.shape != (N, N) or not (
        temp > 0 and steps >= 0 and method in ("mh", "sample", "climb", "cool", "tips")
    ):
        raise ValueError("invalid target or search settings")
    exe = compile_grammar()
    with TemporaryDirectory(dir=BUILD) as path:
        f = Path(path) / "outline.bin"
        if front is None:
            front = outline()
        aims = mask.astype(np.uint8) + 2 * front.astype(np.uint8)
        aims[2::4, 2::4].tofile(f)
        output = subprocess.check_output(
            [exe, f, str(seed), str(steps), str(temp), method, str(wood), str(habit)], text=True
        )
    it = iter(output.splitlines())
    states = {}
    stats = dict(seed=seed, method=method, steps=steps, temperature=temp, wood=wood, habit=habit, trace=[])
    for line in it:
        cmd, *args = line.split()
        if cmd == "tree":
            name, total, energy = args
            rows = np.array([list(map(float, next(it).split())) for _ in range(int(total))])
            states[name] = arbor(rows, seed, float(energy))
        elif cmd == "stats":
            keys = [
                "accepted",
                "proposed_resize",
                "accepted_resize",
                "improvements",
                "changed_loss",
                "initial_proposals",
                "inside",
            ]
            stats.update(zip(keys, map(int, args)))
        elif cmd == "trace":
            stats["trace"].append(list(map(float, args)))
    return states, stats


def evaluate(w, goal):
    cover = ((w.a >= 170) & (w.a < 180)).any(axis=2)
    return dict(
        foliage=round(similarity(cover, goal), 6),
        whole=round(similarity(w.a.any(axis=2), goal), 6),
        gap=int((~cover & goal).sum()),
        spill=int((cover & ~goal).sum()),
    )
