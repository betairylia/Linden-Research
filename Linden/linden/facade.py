"""Read back the actual envelope, then subdivide available lengths.

A small compatibility solver works on the ordered openings of each curved run.
These are the only cells in this step. Their lengths vary and they do not affect
the structural plan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as nd

from .design import H, CORE_METHODS
from .joinery import balcony, brace, gate, gable_cap, window
from .runs import Frame, Run, index, runs, spans
from .volume import N, norm, unit


@dataclass
class Face:
    run: Run
    valid: np.ndarray
    level: int
    height: int


def belts(b, look=None):
    """Section the actual shell. Omit bands under sloping roof planes."""
    p, w = b.plan, b.canvas
    for k in range(6):
        z = p.z + H * k
        base = b.core[:, :, z + 3] & b.core[:, :, z + 9]
        if p.voids:
            # At an arch springing the plan widens sharply with z. A course
            # inferred from the upper slice alone would float in the arch.
            base &= b.core[:, :, z - 1]
        if not base.any():
            continue
        # Distinguish true supported wall bands from an attic's sloping cheek.
        walls = np.zeros((N, N), bool)
        for c in b.surfaces:
            if c.source.first <= k < c.source.level:
                walls[c.loc] |= c.storey(k) >= 0
        band = nd.binary_dilation(walls, iterations=4)
        outside = nd.binary_dilation(base, iterations=3) & ~base & band
        outside &= nd.binary_dilation(b.core[:, :, z + 17], iterations=3)
        for h, rad, col in [
            (-5, 1, 43),
            (-4, 2, 45),
            (-3, 3, 43),
            (-2, 3, 47),
            (-1, 3, 105),
            (0, 2, 45),
            (1, 1, 46),
        ]:
            if k == 0:
                col = 35 + int(h == -1)
            elif look is not None:
                if look.stock == "plaster" and k > 0:
                    if h not in (-2, -1, 0):
                        continue
                    col = 24 if h == -2 else 26
                    rad = 1
                elif look.stock == "hall":
                    col = 37 if h in (-1, -4) else 35
                elif col == 105:
                    col = look.metal
            dil = nd.binary_dilation(base, iterations=rad)
            sl = w.a[:, :, z + h]
            allowed = outside & dil & ((sl == 0) | ((sl >= 21) & (sl < 61)))
            sl[allowed] = col
        # A narrower bead at the line where the plaster meets the frame.
        cap = b.core[:, :, z + 29] & b.core[:, :, z + 25]
        mark = nd.binary_dilation(cap, iterations=2) & ~cap & band & ~nd.binary_erosion(walls, iterations=2)
        for h in (28, 29, 30):
            sl = w.a[:, :, z + h]
            sl[mark & (sl == 0)] = 44 if h != 29 else 46


def wall_section(b, k):
    out = np.zeros((N, N), bool)
    for c in b.surfaces:
        if c.source.first <= k < c.source.level:
            out[c.loc] |= c.storey(k) >= 0
    return out


def survey(b):
    """Check the section behind the opening and the exterior depth in front."""
    p = b.plan
    for k in range(7):
        z = p.z + k * H
        if z + 30 >= N:
            continue
        layer = b.core[:, :, z + 15]
        if not layer.any():
            continue
        structural = wall_section(b, k) if b.plan.method in CORE_METHODS else None
        if structural is not None and not structural.any():
            continue
        for run in runs(layer):
            inside = run.probe(-2.8)
            outside = run.probe(3.3)
            free = run.probe(6.6)
            enough = run.curvature < 1.03
            if structural is not None:
                # A section through a steep roof can look exactly like a
                # wall. Require a vertical support on this storey as well.
                enough &= structural[run.probe(-1.8)]
                enough &= ~structural[run.probe(2.3)]
            for h in (6, 15, 25):
                enough &= b.core[inside[0], inside[1], z + h]
                enough &= ~b.core[outside[0], outside[1], z + h]
                enough &= b.canvas.a[free[0], free[1], z + h] == 0
            if enough.any():
                yield Face(run, enough, k, z)


def threshold(b, faces, forbidden=None):
    """Place a door facing the approach. Prefer open sky and a broad landing."""
    p = b.plan
    choices = []
    for face in faces:
        if face.level:
            continue
        run = face.run
        broad = nd.uniform_filter1d(face.valid.astype(float), 25, mode="wrap")
        for j in np.flatnonzero((broad > 0.63) & face.valid)[::3]:
            d = run.normal[j]
            c = run.xy[j]
            if d[1] > 0.05:
                continue
            x, y = index(c + np.arange(2, 46, 3)[:, None] * d)
            if forbidden is not None and forbidden[x, y].any():
                continue
            crowd = np.mean(b.core[x, y, p.z + 12])
            inside = index(c - d * 8.0)
            if not b.core[inside[0], inside[1], p.z + 12]:
                continue
            score = 1.24 * broad[j] - 0.85 * run.curvature[j] - 4 * crowd
            score += (0.26 * d[0] - d[1]) * 1.7 - (c[1] - 96) * 0.014 - abs(c[0] - 190) * 0.006
            score -= max(0, 44.0 - min(*c, *(N - c))) * 0.17
            choices.append((score, run.frame(j)))
    return max(choices, key=lambda a: a[0])[1] if choices else None


STATES = ("blank", "square", "pair", "gothic", "balcony", "rose")
COMPAT = np.ones((6, 6), bool)
for s in [0, 4, 5]:
    COMPAT[s, s] = False
COMPAT[4, 5] = COMPAT[5, 4] = False


def settle(domains, weights, rng):
    """Collapse the most constrained site, propagating arc consistency both ways."""
    possible = domains.copy()
    pending = list(range(len(domains)))
    while True:
        while pending:
            i = pending.pop()
            for j in (i - 1, i + 1):
                if 0 <= j < len(possible):
                    keep = possible[j] & COMPAT[possible[i]].any(0)
                    if not keep.any():
                        raise ValueError("empty facade domain")
                    if not np.array_equal(keep, possible[j]):
                        possible[j] = keep
                        pending.append(j)
        counts = possible.sum(axis=1)
        if np.all(counts == 1):
            return [STATES[k] for k in possible.argmax(axis=1)]
        k = np.argmin(np.where(counts > 1, counts, 100) + rng.random(len(counts)))
        w = weights[k] * possible[k]
        state = rng.choice(len(w), p=w / w.sum())
        possible[k] = False
        possible[k, state] = True
        pending.append(k)


def break_run(face, entry, b, rng, look=None):
    run = face.run
    valid = face.valid.copy()
    if face.level == 0 and entry is not None:
        valid &= norm(run.xy - entry.center) > 18.0
    # Close one-voxel discontinuities in the traced outline.
    valid = nd.minimum_filter1d(nd.maximum_filter1d(valid, 3, mode="wrap"), 3, mode="wrap")
    for arc in spans(valid):
        if len(arc) < 13:
            continue
        base = rng.uniform(20.0, 29.0)
        if look:
            base = look.pitch * rng.uniform(0.87, 1.2)
        count = max(1, round(len(arc) / base))
        intervals = np.linspace(0, len(arc), count + 1)
        if count > 2:
            intervals[1:-1] += rng.uniform(-1.7, 1.7, count - 1)
        pts = arc[((intervals[:-1] + intervals[1:]) * 0.5).astype(int)]
        widths = np.diff(intervals)
        if look and count > 1:
            weights = rng.uniform(1 - look.gap, 1 + look.gap, count)
            widths = 13.0 + (len(arc) - 13.0 * count) * weights / weights.sum()
            intervals = np.r_[0, widths.cumsum()]
            pts = arc[((intervals[:-1] + intervals[1:]) * 0.5).astype(int)]
        # Broad, flat, elevated bays with enough air ahead may carry a balcony.
        dom = np.ones((count, len(STATES)), bool)
        dom[:, 2] = widths > 17
        dom[:, 5] = (face.level > 0) & (widths > 21)
        dom[:, 4] = (face.level > 0) & (run.curvature[pts] < 0.54) & (widths > 19)
        for reach in (7, 14):
            x, y = run.probe(reach)
            for h in (-1, 6, 12):
                dom[:, 4] &= b.canvas.a[x[pts], y[pts], face.height + h] == 0
        x, y = run.probe(-3)
        dom[:, 4] &= b.core[x[pts], y[pts], face.height - 13]
        weights = np.tile([0.19, 0.44, 1.5, 1.16, 0.73, 0.34], (count, 1))
        if face.level == 0:
            weights[:, 1] *= 1.6
            weights[:, 0] *= 2
        # Local family resemblance instead of independently drawing every style.
        weights[:, rng.choice([1, 2, 3])] *= 2.1
        if look:
            weights[:, 0] *= look.blank
            weights[:, 4] *= 0.51
            if look.stock == "plaster":
                weights[:, 5] *= 1.37
        if count == 1:
            weights[0, 0] *= 0.2
        states = settle(dom, weights, rng)
        yield arc, intervals, pts, widths, states


def posts(b, f, level, j, z, sign, support=False):
    w = b.canvas
    stone = b.plan.method in ("delta", "span") and level == 0
    ink = 34 if stone else 44
    # The post grows heavier toward load-bearing corners.
    radius = (2.05 if support else 1.45) + (0.73 if stone else 0)
    pos = f.at(0, 0.26, z + 3)
    high = f.at(0, 0.26, z + 30)
    w.line(pos, high, radius, ink)
    for h in (4, 27):
        w.oval(f.at(0, 0.4, z + h), (radius + 0.45, radius + 0.45, 1.55), ink + 1)
    if support:
        w.line(f.at(0, -0.25, z + 20), f.at(0, 3.1, z + 30), radius * 0.89, ink)
    if not stone and j % 3 and sign:
        brace(w, f, z + 31, sign, 6.35, 45)


def fit_openings(b, faces, entry, look=None):
    p = b.plan
    rng = p.rng(218)
    features = []
    w = b.canvas
    for a in faces:
        z = a.height
        run = a.run
        stone = (p.method in ("span", "delta") and a.level == 0) or bool(look and look.stock == "hall")
        for arc, cuts, pts, widths, states in break_run(a, entry, b, rng, look):
            # Put posts at the joins, including unpaired ends near a corner.
            for k, u in enumerate(cuts):
                j = arc[min(len(arc) - 1, int(u))]
                if look and ((look.stock == "plaster") or (look.stock == "hall" and k % 3)):
                    continue
                f = run.frame(j)
                if a.level == 0 and entry is not None and norm(f.center - entry.center) < 17:
                    continue
                if not a.valid[j]:
                    continue
                posts(b, f, a.level, k, z, (1 if k % 2 == 0 else -1), k in (0, len(cuts) - 1))
            for j, width, state in zip(pts, widths, states):
                if state == "blank" or not a.valid[j]:
                    continue
                f = run.frame(j)
                if entry is not None and a.level == 0 and norm(f.center - entry.center) < 22:
                    continue
                half = min(width * 0.259, 7.25)
                if look:
                    half = min(10.0, width * rng.uniform(0.177, 0.312))
                    if look.stock == "plaster":
                        half *= 0.84
                if state == "gothic":
                    half *= 0.87
                height = int(rng.integers(14, 19))
                if look:
                    height = int(rng.integers(12, 21))
                low = z + 8
                if state == "balcony":
                    balcony(w, f, z, min(14.0, width * 0.59))
                    low = z + 2
                    height = 22
                if state == "rose":
                    half = min(8.2, width * 0.305)
                    height = half * 2
                    low = z + 16 - half
                tint = int(rng.choice([129, 130, 130, 131]))
                window(w, f, low, half, height, state, tint=tint, stone=stone)
                features.append([round(float(x), 2) for x in (*f.center, z, *f.out)] + [state])
    b.details.update(openings=features)


def gables(b):
    """Recover the exposed end of a sweep to frame its attic and its verge."""
    p = b.plan
    w = b.canvas
    count = 0
    for c in b.surfaces:
        s = c.source
        if s.hip > 0.24 or s.field or s.tip:
            continue
        for j, adj, sign in ((0, 1, -1), (-1, -2, 1)):
            if j == 0 and set(s.tags).intersection(("bough", "cross")):
                continue
            pt = np.array(s.path[j])
            direction = unit(pt - s.path[adj])
            frame = Frame(pt, direction)
            eave = round(p.z + s.level * H + s.lift)
            if s.crown:
                # The ends have different curvature. Measure the verge just
                # inside the gable, away from the projecting tiles.
                q = frame.at(0, -3, 0)[:2]
                x, y = index(q)
                h = int(c.top[x - c.loc[0].start, y - c.loc[1].start])
                eave += round(np.clip(0.56 * (h - eave - s.rise), -3, 12))
            center = pt + direction * 3
            peak_z = eave + int(s.rise * 0.45)
            x, y = index(center)
            if b.core[x, y, peak_z]:
                continue
            x0, y0 = index(pt - direction * 3)
            if not b.core[x0, y0, peak_z]:
                continue
            # The front and back of a short dormer have different jobs.
            small = "dormer" in s.tags
            if small and j == 0:
                continue
            if p.method in CORE_METHODS:
                # Keep trusses and dormant windows out of a neighboring skirt.
                lo = round(p.z + s.first * H + 6) if small else eave
                side = np.linspace(-s.radius * 0.64, s.radius * 0.64, 13)
                probe = pt + direction * 3 + frame.tangent * side[:, None]
                x, y = index(probe)
                heights = lo + np.array([1, 5, 9])
                if np.mean(b.canvas.a[x[:, None], y[:, None], heights] != 0) > 0.15:
                    continue
            r = s.radius * (1 + sign * s.taper)
            if not small:
                x, y = index(pt + direction * 6)
                if b.core[x, y, eave + 6]:
                    continue
                w.line(frame.at(-r * 0.91, 0.6, eave + 1), frame.at(r * 0.91, 0.6, eave + 1), 1.86, 44)
                for side in (-1, 1):
                    # Inclined truss: follow the sloping cross section.
                    a = frame.at(side * r * 0.82, 0.2, eave)
                    d = frame.at(side * r * 0.37, 0.35, eave + s.rise * 0.29)
                    e = frame.at(0, 0.6, eave + s.rise * 0.86)
                    w.tube([a, d, e], 1.72, 44)
                    w.line(frame.at(side * r * 0.41, 0.7, eave), d, 1.29, 46)
                w.line(frame.at(0, 0.5, eave), frame.at(0, 0.5, eave + s.rise * 0.92), 1.58, 45)
                radius = min(11.4, 0.244 * r, 0.21 * s.rise)
                window(w, frame, eave + s.rise * 0.34 - radius, radius, 2 * radius, "rose", tint=131)
            else:
                h = round(p.z + s.first * H + 6)
                window(w, frame, h, min(5.0, r * 0.45), max(10, eave - h + 4), "gothic")
                for side in (-1, 1):
                    w.line(
                        frame.at(side * r * 0.81, 0.3, h - 4),
                        frame.at(side * r * 0.81, 0.3, eave + 2),
                        1.19,
                        44,
                    )
            count += 1
    b.details["gables"] = count


def dress(b, forbidden=None, entry=None, frontage=True):
    faces = list(survey(b))
    if entry is None:
        entry = threshold(b, faces, forbidden)
    if entry is None and forbidden is not None:
        entry = threshold(b, faces)
    look = None
    if frontage and b.plan.method in CORE_METHODS:
        from .frontage import style, zone

        look = style(b.plan)
        b.details["style"] = look.stock
    belts(b, look)
    if look:
        zone(b, faces, entry, look)
    fit_openings(b, faces, entry, look)
    gables(b)
    if entry is not None:
        z = b.plan.z
        gate(b.canvas, entry, z)
        gable_cap(b.canvas, entry, z + 27, 17, 7)
        b.details["entry"] = [*entry.center, *entry.out]
    return entry
