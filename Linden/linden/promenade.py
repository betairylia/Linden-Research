"""Trace the *actual* exposed perimeter of a flat setback and support its rail."""

import numpy as np
from scipy import ndimage as nd
from .design import H
from .runs import runs, spans, index


def walks(b):
    w = b.canvas
    top = b.top
    rng = b.plan.rng(719)
    log = []
    for j, c in enumerate(b.surfaces):
        if c.source.section != "terrace":
            continue
        z = b.plan.z + c.source.level * H
        outside = (b.owner == j) & (top == z)
        air = ~w.a[:, :, z + 1 : z + 17].any(2)
        clear = nd.minimum_filter(air, 4, mode="constant")
        for line in runs(c.edge >= 2.32):
            foot = line.probe(-1)
            free = outside[foot] & clear[foot] & clear[line.probe(0.36)]
            for arc in spans(free):
                if len(arc) < 12:
                    continue
                xy = line.xy[arc] - 0.48 * line.normal[arc]
                base = np.c_[xy, np.full(len(arc), z)]
                for h, r, col in [
                    (-1, 2.2, 44),
                    (1, 1.72, 43),
                    (3, 1.08, 45),
                    (10, 1.12, 45),
                    (11, 1.0, 105),
                ]:
                    w.tube(base + [0, 0, h], r, col, False)
                n = max(2, round(len(arc) / 5.8))
                pick = arc[np.rint(np.linspace(0, len(arc) - 1, n + 1)).astype(int)]
                for k, i in enumerate(pick):
                    f = line.frame(i)
                    q = f.at(0, -0.7, z)
                    big = k % 4 == 0 or k == n
                    size = 1.37 if big else 0.96
                    w.line(q - [0, 0, 1.0], q + [0, 0, 11], size, 43)
                    if not big:
                        continue
                    w.oval(q + [0, 0, 11], (2.0, 2.0, 1.4), 105)
                    if k % 12 == 0 and rng.random() < 0.57:
                        w.line(q + [0, 0, 11], q + [0, 0, 14], 1.08, 104)
                        w.oval(q + [0, 0, 15], (1.94, 1.94, 2.76), 130)
                        w.oval(q + [0, 0, 17], (2.0, 2.0, 0.92), 105)
                    # The base climbs to the outer cornice on a scroll bracket.
                    for back in (4.0, 6.0, 8.0, 11.0):
                        u, v = index(f.center - f.out * back)
                        if b.core[u, v, z - 12]:
                            w.tube(
                                [f.at(0, -back, z - 12), f.at(0, -back + 1.61, z - 7), f.at(0, -1, z - 3)],
                                1.31,
                                44,
                            )
                            break
                log.append(dict(z=int(z), length=len(arc)))
    if log:
        b.details["walks"] = log
