"""Train growing crowns against an actual walk and a sequence of views."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bend import Barrier, Reorient
from .bower import open_arch
from .fig import Grove
from .lantern import scene
from .twins import Twins
from .volume import BUILD, N, norm
from .world import World, eye


def gazes(street, which, steps=11):
    """Near a doorway, starting on the remote side of a bend."""
    s = np.linspace(min(202.0, street.length * 0.8), 46.0, steps)
    return street.at(street.length - s if which else s, 0, 16.5)


def aim(h):
    return h.loc + np.array([0.0, 0.0, 0.45 * (h.house.size[2] + h.house.low[2])])


def vista(project, points, focus, pitch, side=1.0):
    """The protected section widens from an eye to a vertical patch of facade."""
    for origin in points:
        count = max(2, int(np.ceil(norm(focus - origin) / (pitch * 0.56))))
        for a in np.linspace(0, 1, count):
            start = origin + a * (focus - origin)
            r = np.array([3 + 17 * a * side, 3 + 17 * a * side, 4 + 33 * a * side])
            low = np.maximum(0, np.floor((start - r) / pitch)).astype(int)
            hi = np.minimum(project.shape, np.ceil((start + r) / pitch)).astype(int)
            if (low >= hi).any():
                continue
            sl = tuple(slice(i, j) for i, j in zip(low, hi))
            axes = np.ogrid[sl]
            d = sum(((idx * pitch + pitch * 0.5 - start[k]) / r[k]) ** 2 for k, idx in enumerate(axes))
            project[sl] |= d < 1.0


def reserves(h, pose, band, pitch=4):
    """Reserve the landing, body and railing in the original tree's coordinates."""
    s = N // pitch
    point = pose.revert(np.c_[band.xy, band.z])
    x, y, z = point.T
    include = (x >= 0) & (x < N) & (y >= 0) & (y < N) & (z >= 7) & (z < N - 26)
    x, y, z = point[include].T
    mask = np.zeros((s,) * 3, bool)
    back = np.zeros((N, N), bool)
    back[x, y] = True
    mask[x[:, None] // pitch, y[:, None] // pitch, (z[:, None] + np.arange(-7, 26)) // pitch] = True
    # Take care of the short gap from the street to the original door threshold.
    patch = np.zeros((N,) * 3, bool)
    patch[h.house.extent(h.loc)] = h.house.occupied
    mask |= patch.reshape((s, pitch) * 3).any(axis=(1, 3, 5))
    return Barrier.from_mask(mask, pitch), back


def train(h, pose, which, street, band, *, light=1.0, extent=1.0, steps=68):
    old = h.tree
    t = old.tree
    contact, curtains = reserves(h, pose, band)
    protect = np.zeros_like(contact.volume, dtype=bool)
    if light > 0:
        eyes = pose.revert(gazes(street, which, steps=6))
        vista(protect, eyes, aim(h), contact.pitch, extent)
        view = Barrier.from_mask(protect, contact.pitch)
    else:
        view = contact
    fixed = np.zeros(len(t.xyz), bool)
    fixed[old.limbs.kept] = True
    task = Reorient(t, (contact, view), 0, light=light, flex=1.25, fixed=fixed)
    task.weight *= 3.56
    task.clear += 1.35
    bent, record = task.solve(steps)
    np.testing.assert_array_equal(t.xyz[fixed], bent.xyz[fixed])
    np.testing.assert_allclose(t.lengths(), bent.lengths(), atol=1e-8)
    g = Grove(bent)
    np.testing.assert_array_equal(old.nodes, g.nodes)
    try:
        w = scene(g, h.house, h.choice.place, h.choice.roots, street=curtains)
    except ValueError as e:
        record["rejected"] = str(e)
        return h, record
    open_arch(w.a, h.door)
    return replace(h, tree=g, model=w.a), record


def guide(site, street, *, light=1.0, extent=1.0, steps=68):
    band = street.band(margin=1.5)
    report = []
    ends = []
    for j, (h, p) in enumerate(site.ends):
        result, r = train(h, p, j, street, band, light=light, extent=extent, steps=steps)
        report.append(r)
        ends.append((result, p))
    return Twins(site.seed, *ends), report


class Survey:
    """Which pixels of each isolated building are visible on the complete route?"""

    def __init__(self, site, street, *, size=(172, 116), steps=11):
        self.size = size
        self.steps = steps
        self.angles = []
        tags = []
        alone = World(1088)
        for i, (h, p) in enumerate(site.ends):
            angles = gazes(street, i, steps)
            self.angles.extend([eye(o, p.apply(aim(h)), 57.0) for o in angles])
            part = h.model[h.house.extent(h.loc)]
            kept = (part != 0) & (part == h.house.part)
            pixels, low = p.box(np.where(kept, part, 0), h.house.low + h.loc)
            tag = np.zeros((256, 4), np.uint8)
            tag[0, 0] = i
            tags.append(alone.add(tag))
            alone.stamp(pixels, low, tags[-1], "strict")
        channel = self.see(alone, tags)
        id = channel[..., 0]
        # Camera-facing areas of the eaves and upper roof, and all lit glass.
        self.masks = [
            channel[..., 1].astype(bool),
            ((id >= 1) & (id <= 20)) | ((id >= 71) & (id <= 90)),
            (id >= 128) & (id <= 132),
        ]
        self.masks = [m & self.masks[0] for m in self.masks]
        self.target = channel

    def see(self, w, tags):
        width, height = self.size
        with TemporaryDirectory(dir=BUILD) as tmp:
            file = Path(tmp) / "visibility.rgb"
            w.track(file, self.angles, mode="identity", spp=1, size=self.size)
            images = np.fromfile(file, np.uint8).reshape((2, self.steps, height, width, 3))
        for j, k in enumerate(tags):
            v = images[j]
            v[..., 1] = (v[..., 0] != 0) & (v[..., 1] == k)
        return images

    def counts(self, w, tags):
        output = self.see(w, tags)
        # Both world and isolated house use identical rays. A first hit
        # carrying the house tag also needs the same material and depth.
        found = (output == self.target).all(-1)
        r = {}
        for tag, mask in zip(["house", "roof", "glass"], self.masks):
            visible = (found & mask).sum(axis=(-2, -1))
            actual = mask.sum(axis=(-2, -1))
            r[tag] = dict(
                hits=visible.tolist(),
                area=actual.tolist(),
                fraction=np.divide(visible, actual, out=np.zeros_like(actual, float), where=actual != 0)
                .round(5)
                .tolist(),
            )
        return r
