"""Let the aisles, socket envelopes and long links draw the exterior."""

from __future__ import annotations
import numpy as np
from scipy import ndimage as nd
from .brief import Layout
from .design import Plan, bowed
from .volume import N, X, Y, norm, unit


def walking_field(data):
    """Offset continuous paths and rounded fixture footprints, then smooth.

    The larger raised roofs go through the same union and shell pass. The
    lower envelope closes even those parts touched only by the public route.
    """
    d = np.full((N, N), -100.0, np.float32)
    for a, b, r, s in data["arcs"]:
        u = X - a[0]
        v = Y - a[1]
        x, y = b[0] - a[0], b[1] - a[1]
        t = np.clip((u * x + v * y) / max(1, x * x + y * y), 0, 1)
        width = r * (1 - t) + s * t
        reach = width - np.hypot(u - t * x, v - t * y)
        d = np.maximum(d, reach)
    for c, v, w, h, pad in data["desks"]:
        u = (X - c[0]) * v[1] - (Y - c[1]) * v[0]
        t = (X - c[0]) * v[0] + (Y - c[1]) * v[1]
        d = np.maximum(d, pad - np.hypot(np.maximum(0, abs(u) - w), np.maximum(0, abs(t) - h)))
    # Round tight internal corners first. A gap that still separates two
    # outside walls remains a courtyard and can let the host come through.
    d = nd.grey_closing(d, size=(12, 12))
    d = nd.gaussian_filter(d, 3.6)
    u, v = data["door"]
    d = np.minimum(d, np.maximum(Y - v, abs(X - u) - 24))
    mask = d >= 0
    holes = nd.binary_fill_holes(mask) & ~mask
    near = nd.distance_transform_edt(holes)
    comp, _ = nd.label(holes)
    big = np.unique(comp[near > 6])
    return mask | (holes & ~np.isin(comp, big))


def apron(p, q):
    rng = p.rng(520)
    pos = q.feet
    weights = rng.uniform(14.5, 21, len(pos))
    weights[0] = 21.5
    weights[1] = 27
    field = dict(door=list(pos[0]), arcs=[], desks=[])
    for i, j in q.brief.edges:
        field["arcs"].append((list(pos[i]), list(pos[j]), weights[i], weights[j]))
    for j, f in enumerate(q.brief.furniture):
        if not j:
            continue
        field["desks"].append(
            (list(q.centers[j]), list(q.forward[j]), f.half, f.back, rng.uniform(12.5, 18.5))
        )
    p.trace(
        [pos[0]], 24.5, 1, rng.uniform(16, 26), "apron", field=field, eaves=rng.uniform(5.1, 8.5), lift=2.0
    )


def axis(p, sites, look, rng, emphasis=False):
    a = sites[0]
    b = sites[-1]
    v = unit(b - a)
    w = float(rng.uniform(20, 29) if emphasis else rng.uniform(16, 24))
    width = look.get("span", 1) * w
    rise = width * rng.uniform(1.12, 1.78)
    level = look["level"] if emphasis else int(rng.choice([1, 1, 2]))
    back = a - v * min(11.0, norm(b - a) * 0.25)
    tip = b + v * rng.uniform(3.0, 13.0)
    if len(sites) == 2:
        path = bowed(back, tip, rng.uniform(-4.5, 4.5))
    else:
        path = [back, *(np.asarray(sites)[1:-1]), tip]
    p.trace(
        path,
        width,
        level,
        rise,
        look["cover"],
        taper=rng.uniform(-0.10, 0.12),
        twist=rng.uniform(-0.77, 0.77),
        hip=look["hip"],
        eaves=7.5,
        crown=rng.uniform(-3, 8),
        first=0 if level == 1 else 1,
        tags=("cross",),
    )


def shape(p: Plan, q: Layout, shade, variant=None):
    apron(p, q)
    rng = p.rng(521)
    # These are roof habits, not floor plans. Where the actual ridges and
    # bays can lie comes from clearances and the graph embedding.
    family = int(rng.integers(5) if variant is None else variant)
    look = [
        dict(gate=2, level=2, span=1.09, cover="bent", hip=0.0, spire="bell"),
        dict(gate=1, level=2, span=1.06, cover="gambrel", hip=0.68, spire="needle"),
        dict(gate=2, level=1, span=0.89, cover="sail", hip=0.18, spire="ogee"),
        dict(gate=1, level=1, span=0.92, cover="sail", hip=0.86, spire="lantern"),
        dict(gate=2, level=2, span=1.06, cover="bent", hip=0.46, spire="spire"),
    ][family]
    p.traces["habit"] = family
    p.traces["theme"] = str(rng.choice(["lagoon", "oxblood", "juniper", "iris"]))
    position = q.feet
    centers = q.centers * 0.48 + position * 0.52
    roles = q.brief.nodes
    door = position[0]
    porch = position[1]
    # The tall transverse gable always lands on the public face.
    deep = porch + np.array([0, rng.uniform(10.0, 29.0)])
    width = float(rng.uniform(25, 37) if family in (0, 2, 4) else rng.uniform(18, 26))
    gable = float(width * rng.uniform(1.47, 2.12))
    p.trace(
        [deep, porch * 0.81 + door * 0.19, [door[0], door[1] + 15], door],
        width,
        look["gate"],
        gable,
        look["cover"] if family != 3 else "bent",
        taper=rng.uniform(-0.095, 0.064),
        twist=rng.uniform(-0.68, 0.68),
        crown=rng.uniform(1.4, 8),
        eaves=8.4,
        belly=rng.uniform(-1.5, 1.8),
        tags=("entry",),
    )

    # Join near-collinear interactions into one long crest.
    towards = unit(centers[2] - centers[1])
    beyond = unit(centers[3] - centers[2])
    long = bool(towards @ beyond > 0.68)
    axis(p, centers[1 : 4 if long else 3], look, rng, True)
    for i, j in q.brief.edges:
        if i == 0 or (i, j) == (1, 2) or (long and (i, j) == (2, 3)):
            continue
        delta = norm(centers[j] - centers[i])
        if delta > 39 and (rng.random() < 0.64 or roles[j] == "Garden"):
            axis(p, [centers[i], centers[j]], look, rng)
    # Prefer prominent, unshaded, widely separated endpoints. A support
    # under one ridge can continue up into a circular tower or a square lantern.
    candidates = np.arange(2, len(roles))
    xy = centers[candidates]
    light = np.minimum(1, shade[tuple(np.rint(xy).astype(int).T)] / 39)
    grade = (
        norm(xy - porch) / 67
        + 0.71 * light
        + rng.normal(0, 0.35, len(xy))
        - 0.76 * np.array([roles[i] in ("Furnace", "Water") for i in candidates])
    )
    points = [porch]
    count = 0
    for i in candidates[np.argsort(-grade)]:
        dest = centers[i]
        r = float(rng.uniform(19, 28) if not count else rng.uniform(14, 21))
        if np.min(norm(np.asarray(points) - dest)) < r * 1.56:
            continue
        kind = look["spire"] if not count else str(rng.choice(["spire", "ogee", "bell", "hood", "parapet"]))
        level = int(rng.choice([2, 3, 3, 4]) if family in (1, 3, 4) and not count else rng.choice([2, 2, 3]))
        s = p.load(dest, r, level, rng, kind, first=int(rng.integers(2)), tags=("beacon",))
        s.angle = float(rng.uniform(-0.65, 0.65)) if s.power > 3 else 0
        s.drift = tuple(unit(porch - dest) * rng.uniform(2.5, 7.5))
        points.append(dest)
        count += 1
        if count >= min(3, len(roles) // 3):
            break
    p.fit()
    return p
