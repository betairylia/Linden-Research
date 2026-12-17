"""Second-order growth from the exposed wall of the first pass."""

import numpy as np
from .fields import chart
from .runs import runs, index, spans
from .volume import C, N, norm
from .design import H


def refine(plan):
    r = plan.rng(147)
    charts = [chart(plan, s) for s in plan.strokes]
    perimeter = np.zeros((N, N), bool)
    top = np.zeros((N, N), np.int16)
    owner = np.full_like(top, -1)
    for i, c in enumerate(charts):
        if c.source.first == 0:
            perimeter[c.loc] |= c.storey(0) >= 0
        where = (c.edge >= 0) & (c.top > top[c.loc])
        owner[c.loc][where] = i
        top[c.loc][where] = c.top[where]
    centers = []
    proposals = []
    for j, run in enumerate(runs(perimeter)):
        if len(run) < 70:
            continue
        visible = owner[run.probe(-5)]
        floor = top[run.probe(-5)]
        free = top[run.probe(17)] == 0
        valid = (visible >= 0) & free & (run.curvature < 0.65)
        # Keep away from corners and places where different eaves cross.
        valid &= (visible == np.roll(visible, 8)) & (visible == np.roll(visible, -8))
        for indices in spans(valid):
            if len(indices) < 28:
                continue
            # Favor the center of a quiet stretch and split very long spans.
            k = max(1, round(len(indices) / 78))
            for section in np.array_split(indices, k):
                j = section[int(r.uniform(0.35, 0.66) * len(section))]
                front = run.frame(j)
                source = charts[visible[j]].source
                if source.tip or source.level > 4:
                    continue
                slope = top[index(front.center - front.out * 18)] - floor[j]
                # Choose a contour endpoint with a clear exterior.
                width = float(min(20.0, len(section) * 0.33))
                score = (
                    min(1.0, len(section) / 85)
                    + 0.48 * (-front.out[1] + 0.32 * front.out[0])
                    + r.uniform(-0.20, 0.23)
                )
                proposals.append((score, front, source, width, slope))
    target = {"fork": 4, "court": 7, "span": 4, "delta": 4}[plan.method]
    target = plan.traces.get("buds_budget", target)
    dormant = []
    for score, f, s, w, slope in sorted(proposals, key=lambda p: -p[0]):
        if len(centers) >= target:
            break
        if any(norm(f.center - c) < 54 for c in centers):
            continue
        if min(*f.center, *(N - f.center)) < 40:
            continue
        if any(norm(f.center - np.array(v["center"])) < v["width"] + 28 for v in plan.voids):
            continue
        if abs(f.center[0] - C) > 146 or abs(f.center[1] - C) > 146:
            continue
        chance = r.random()
        if slope > 8 and (chance < 0.52 or "bridge" in s.tags):
            # A short crest lifts a patch of steep roof into a projecting dormer.
            attempt = r.uniform(2, 8)
            depth = r.uniform(18, 27)
            w = min(w, r.uniform(8.4, 13.4))
            # The visible roof may drift away from the base wall. Find the
            # highest sill with a clear head looking *out* of that roof.
            aim = f.center - f.out * attempt
            travel = np.arange(-7.0, 25.0)
            path = aim + f.out * travel[:, None]
            probes = path[:, None, :] + f.tangent * w * np.array([-0.68, 0, 0.68])[None, :, None]
            z = plan.z + H * s.level
            free = top[index(probes + f.out * 2.8)].max(1) < z + 8
            foot = top[index(probes - f.out * 6)].min(1) > z + 4
            near = top[index(probes - f.out * 14)].min(1) > z + 6
            fits = free & foot & near
            if not fits.any():
                continue
            a = path[fits.argmax()]
            b = a - f.out * depth
            plan.trace(
                [b, a],
                w,
                s.level + 1,
                w * r.uniform(1.27, 1.74),
                "bent",
                eaves=3.8,
                first=s.level,
                lift=-r.uniform(13, 17),
                tags=("dormer",),
            )
        elif "bridge" in s.tags:
            continue
        elif chance < 0.73:
            # A hanging bay is supported at the back, narrow at the foot.
            level = min(4, s.level + int(r.choice([0, 1, 1])))
            width = min(w, r.uniform(11.0, 19.0))
            kind = r.choice(["dome", "spire", "needle", "bell"])
            plan.load(
                f.center - f.out * r.uniform(0.0, 4.0),
                width,
                level,
                r,
                kind,
                first=max(0, level - 2),
                tags=("bay",),
            )
        else:
            q = f.center + f.out * r.uniform(9.0, 21.0)
            start = f.center - f.out * (s.radius * 0.82)
            h = s.level + int(r.choice([0, 1]))
            plan.trace(
                [start, q], w, h, w * r.uniform(1.17, 1.77), "sail", power=6.0, eaves=5.0, tags=("cross",)
            )
        centers.append(f.center)
        dormant.append(dict(xy=f.center.tolist(), type=plan.strokes[-1].tags[0], rank=round(float(score), 3)))
    plan.traces["buds"] = dormant
    plan.fit()
    return plan
