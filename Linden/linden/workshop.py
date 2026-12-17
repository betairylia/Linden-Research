"""Questioning a site, drawing a shop and verifying its interaction graph."""

from __future__ import annotations
import numpy as np
from scipy import ndimage as nd

from .arbor import space, colonize, leaves
from .balance import LoadPath, weigh
from .brief import request
from .cambium import flush, fibers
from .crest import embellish, flue
from .design import Plan
from .eaves import shape
from .facade import dress
from .fixtures import furnish, instance
from .garden import garlands, ground
from .lane import connect
from .land import landform
from .operate import audit
from .placement import refine
from .perch import saddle, daylight, light_profiles, pendants
from .runs import Frame
from .shell import raise_shell
from .siting import Site, Siting
from .terrace import veranda
from .volume import C, N, X, Y, Canvas


def nursery(seed):
    rng = np.random.default_rng([seed, 500])
    habit = str(rng.choice(["crown", "oak", "old"], p=[0.34, 0.31, 0.35]))
    root, high, cloud, wind = space(habit, seed)
    # A mature edge tree receiving more lateral light on the open side.
    offset = rng.uniform(26, 59)
    root[1] += offset
    cloud[:, 1] = C + offset + (cloud[:, 1] - C) * (1 - offset / 194)
    cloud[:, 2] = 281 + (cloud[:, 2] - 245) * 0.80
    cloud = cloud[(cloud[:, 2] < N - 34) & (cloud[:, 1] < N - 34)]
    tree = flush(colonize(root, high + rng.uniform(2, 27), cloud, wind, seed, habit))
    tree.radius *= rng.uniform(1.08, 1.20)
    z = int(rng.integers(52, 92))
    return tree, z


def materialize(tree, z):
    w = fibers(tree, root_scale=0.81)
    return w, Site.survey(w.a, z, tree.xyz[0, :2])


def planks(b):
    w = b.canvas
    z = b.plan.z
    floor = b.core[:, :, z]
    rng = b.plan.rng(591)
    grain = rng.uniform(-0.9, 0.9)
    u = X * np.cos(grain) + Y * np.sin(grain)
    v = Y * np.cos(grain) - X * np.sin(grain)
    row = np.floor(v / 4)
    run = np.floor((u + (row % 2) * 11) / 24)
    panel = 54 + np.mod(row * 7 + run * 11 + row * run, 4)
    accent = nd.distance_transform_edt(floor)
    warm = np.where((accent > 4) & (accent < 6), 46, panel)
    w.a[:, :, z][floor] = warm[floor]


def front_door(w, f, z):
    # Open the removable leaf in the marked arch, retaining the landing.
    a, u, d, h = f.patch(w, 13, 10, z + 1, z + 24, flat=True)
    hole = np.hypot(u, np.maximum(0, h - z - 14)) < 8.15
    a[hole & (d > -5.4) & (d < 5.4)] = 0


def chimney(b, records):
    for r in records:
        if r["role"] != "Furnace":
            continue
        u, v, z = r["socket"]
        x, y = round(u), round(v)
        z0 = z + r["size"][2]
        z1 = min(341, max(z0 + 21, int(b.top[x - 6 : x + 7, y - 6 : y + 7].max()) + 19))
        # The stack starts at the first layer above the hearth asset.
        flue(b.canvas, x, y, z0 + 2, z1, b.plan.rng(592))
        b.details["chimneys"] = [[x, y, z0, z1]]


def house(p, q, wood, decor=True, *, adjust=False):
    exclusion = nd.maximum_filter(wood, size=3) if wood is not None else None
    if adjust:
        if exclusion is None:
            exclusion = np.zeros((N,) * 3, bool)
        # A protected entrance is a condition on every sweep. Cut before the
        # wall is built, so an intersecting wing gets a real jamb and soffit.
        x, y = q.feet[0].astype(int)
        depth = np.arange(1, 41)
        delta = np.arange(-24, 25)
        arch = np.rint(24.0 + 8.0 * np.sqrt(np.maximum(0.0, 1 - (delta / 24.0) ** 2)))
        mask = (np.abs(delta[:, None, None]) < 17 + 0.18 * depth[None, :, None]) & (
            np.arange(-4, 33) < arch[:, None, None]
        )
        exclusion[x + delta[:, None], y - depth[None, :], p.z - 4 : p.z + 33] |= mask
    b = raise_shell(p, cut=exclusion)
    f = Frame(q.feet[0], np.array([0.0, -1.0]))
    dress(b, entry=f)
    if decor:
        embellish(b)
    veranda(b, f, wood)
    planks(b)
    front_door(b.canvas, f, p.z)
    report = q.records(p.z)
    if wood is not None:
        b.canvas.a[wood] = 0
        if adjust:
            b.canvas.a[:, :, p.z :][wood[:, :, p.z :]] = 162
    if adjust:
        refine(b, report)
    chimney(b, report["anchors"])
    report["rejected"] = furnish(b.canvas, report["anchors"])
    b.details["work"] = report
    return b, f


def settle_growth(b):
    """Drop detached plant stamps and minor trim. Protect every rigid reservation."""
    w = b.canvas
    labels, n = w.components()
    main = n.argmax()
    keep = np.ones(len(n), bool)
    parts = []
    for i in np.flatnonzero(n):
        if i == main or n[i] > 3000:
            continue
        parts.append(i)
    chips = np.zeros_like(keep)
    if parts:
        # Find materials in small disconnected groups in a single scan.
        test = np.zeros(len(n), bool)
        test[parts] = True
        pos = np.nonzero(test[labels])
        ids, ink = labels[pos], w.a[pos]
        outside = pos[2] < b.plan.z - 20
        flower = ((ink >= 170) & (ink < 190)) | ((ink >= 210) & (ink < 220)) | ((ink >= 150) & (ink < 160))
        dirt = (ink >= 140) & (ink < 160) & outside
        other = np.unique(ids[~(flower | dirt)])
        keep[parts] = False
        keep[other] = True
        chips[other] = n[other] <= 32
        keep[chips] = False
        # A rotated ornament can share the same colour as a rigid socket
        # detail. Refuse to clean up any part touched by the installation.
        for t in b.details["work"]["anchors"][1:]:
            sl, mask, _, _ = instance(t["socket"], t["look"], t["size"])
            keep[labels[sl][mask]] = True
        w.a[pos] = np.where(keep[ids], ink, 0)
    b.details["shed"] = int(n[~keep].sum())
    b.details["chips"] = int(n[~keep & chips].sum())
    b.details["largest_loose"] = int(np.max(np.where(keep & (np.arange(len(n)) != main), n, 0)))


def landscape(b, entry, tree, w, wood, options):
    p = b.plan
    if options.leaves:
        aperture = light_profiles(b)
        pose = (C, C, p.z, 0)
        leaves(w, tree, scale=0.93, guard=True)
        pendants(w, tree, aperture, pose)
    if options.crops:
        garlands(b)
    wood[:, :, :4] = False
    np.copyto(b.canvas.a, w.a, where=wood)
    a = connect(b, entry)
    terrain = Canvas()
    land = landform(terrain, b, a, wood)
    terrain_ids, _ = nd.label(land > 0)
    islet = terrain_ids != np.bincount(terrain_ids.ravel())[1:].argmax() + 1
    detached = (land > 0) & islet
    terrain.a[detached] = 0
    land[detached] = 0
    if options.crops:
        ground(terrain, b, land, a, reserved=a.offset <= 7, margin=25)
    out = b.canvas
    np.copyto(out.a, terrain.a, where=out.a == 0)
    if options.leaves:
        np.copyto(out.a, w.a, where=(w.a >= 170) & (out.a == 0) & ~b.core)


def workshop(
    seed,
    options=None,
    *,
    source="smith",
    graph=None,
    site_mode="axis",
    attempt=0,
    paths=False,
    variant=None,
    adaptation="bend",
):
    from .assemble import Study

    o = options or Study()
    g = graph or request(seed, source)
    tree, z = nursery(seed)
    if site_mode == "axis":
        guide = Site.sketch(tree, z)
    else:
        raw, site = materialize(tree, z)
        guide = dict(bark=site, cylinder=site.cylinder(), empty=site.empty())[site_mode]
        del raw
    q = Siting(g, guide, seed, street=True).fit(attempt=attempt)
    plan = Plan("workshop", seed, "elder", datum=z)
    shape(plan, q, guide.upper, variant)
    first, gate = house(plan, q, None, adjust=True)
    if not o.surroundings:
        first.details["audit"] = audit(first, paths=paths)
        return first
    load = weigh(first, 8)
    bending = {}
    if adaptation == "prune":
        living, kept = daylight(tree, light_profiles(first), (C, C, z, 0))
    elif adaptation in ("bend", "raw"):
        if adaptation == "bend":
            from .bend import bend

            tree, bending = bend(first, tree)
        living, kept = tree, slice(None)
    else:
        raise ValueError(adaptation)
    model = LoadPath(tree)
    start, final, radii, piers = model.react(load, z)
    del first
    woodwork = fibers(living, radii[kept], root_scale=0.81)
    wood = woodwork.a > 0
    b, gate = house(plan, q, wood, adjust=True)
    # Limit connection hardware to the underside of the floor.
    shell = b.canvas
    b.canvas = Canvas()
    saddle(b, tree, final, load, radii, piers)
    frame = b.canvas.a[:, :, : z - 1]
    frame[:, :, :4] = 0
    np.copyto(shell.a[:, :, : z - 1], frame, where=frame != 0)
    b.canvas = shell
    landscape(b, gate, living, woodwork, wood, o)
    b.details["bending"] = bending
    settle_growth(b)
    b.details["gravity"] = dict(
        weight=round(load.weight, 3),
        before=start.summary(),
        after=final.summary(),
        added_piers=piers,
        max_growth=round(float((radii / tree.radius).max()), 4),
    )
    b.details["audit"] = audit(b, paths=paths)
    return b
