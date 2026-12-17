"""VOX asset import, profile mapping and small voxel brushes. World order is x,y,z."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import vox

ROOT = Path(__file__).resolve().parent
RED = 240


@dataclass
class Profile:
    image: np.ndarray
    wall: int
    seat: int
    fit: str

    def scale(self, radius, stretch):
        if radius <= 0 or stretch <= 0:
            raise ValueError("Positive radius and stretch required")
        sx = radius / (self.wall + 1) if self.fit == "scale" else 1.0
        return sx, sx * stretch

    def bounds(self, radius, stretch):
        sx, sz = self.scale(radius, stretch)
        width, height = self.image.shape
        reach = width * sx if self.fit == "scale" else radius + width - self.wall - 1
        return reach, -self.seat * sz, (height - self.seat) * sz

    def sample(self, distance, z, radius, stretch):
        sx, sz = self.scale(radius, stretch)
        if self.fit == "wall":
            col = np.maximum(0.0, distance - radius + self.wall + 1)
        else:
            col = distance / sx
        # z=0 starts the seat row. Vertical voxel centres are half a cell higher.
        row = (z + 0.5) / sz + self.seat
        width, height = self.image.shape
        inside = (col < width) & (row >= 0) & (row < height)
        return np.where(
            inside,
            self.image[np.minimum(col.astype(int), width - 1), np.clip(row.astype(int), 0, height - 1)],
            0,
        )


class Kit:
    """Each named model stays editable. The profile's second layer encodes its pivot."""

    def __init__(self):
        self.palette = vox.magica_default_palette()
        self.palette[RED] = [255, 0, 0, 255]
        self.profiles = {}
        self.swatches = {}
        self.pieces = {}

    def colors(self, first, colors):
        for i, value in enumerate(colors.split(), first):
            self.palette[i] = [*bytes.fromhex(value.lstrip("#")), 255]

    def profile(self, name, img, wall, seat=0, fit="scale"):
        image = np.asarray(img, np.uint8)
        if fit not in ("wall", "scale") or not (0 <= wall < image.shape[0] and 0 <= seat < image.shape[1]):
            raise ValueError(f"Invalid profile marker or fit: {name}")
        self.profiles[name] = Profile(image, int(wall), int(seat), fit)

    def piece(self, name, grid):
        self.pieces[name] = np.asarray(grid, np.uint8)

    def swatch(self, name, tile, zone):
        self.swatches[int(zone)] = name, np.asarray(tile, np.uint8)

    def models(self):
        for name, p in self.profiles.items():
            a = np.zeros((p.image.shape[0], 2, p.image.shape[1]), np.uint8)
            a[:, 0] = p.image
            a[p.wall, 1, p.seat] = RED
            yield "profiles", name + "#fit=" + p.fit, a
        for zone, (name, a) in self.swatches.items():
            yield "swatches", name + "#zone=" + str(zone), a
        for name, a in self.pieces.items():
            yield "pieces", name, a

    def save(self, directory):
        directory.mkdir(exist_ok=True, parents=True)
        groups = {}
        for group, name, a in self.models():
            groups.setdefault(group, []).append(vox.VoxModel(a, name))
        for group, models in groups.items():
            x = y = depth = 0
            for model in models:
                w, d, _ = model.voxels.shape
                if x + w > 192:
                    y += depth + 16
                    depth = x = 0
                model.position = (x, y, 0)
                x += w + 10
                depth = max(depth, d)
            vox.write_vox(directory / (group + ".vox"), vox.VoxScene(models, self.palette))

    @classmethod
    def load(cls, directory):
        kit = cls()
        for group in ("profiles", "swatches", "pieces"):
            scene = vox.read_vox(directory / (group + ".vox"))
            if group == "profiles":
                kit.palette = scene.palette
            for model in scene.models:
                name, *tags = model.name.split("#")
                options = dict(t.split("=", 1) for t in tags if "=" in t)
                a = model.voxels
                if group == "profiles":
                    pivots = np.argwhere(a[:, 1] == RED)
                    if len(pivots) != 1:
                        raise ValueError(f"{name} needs one red alignment voxel at Y=1")
                    kit.profile(name, a[:, 0], *pivots[0], options.get("fit", "scale"))
                elif group == "pieces":
                    kit.piece(name, a)
                else:
                    kit.swatch(name, a, int(options["zone"]))
        return kit


def extent(lo, hi):
    return tuple(
        slice(min(256, max(0, int(np.floor(x)))), min(256, max(0, int(np.ceil(y)) + 1)))
        for x, y in zip(lo, hi)
    )


def coords(region):
    return [q.astype(np.float32) for q in np.ogrid[region]]


class World:
    def __init__(self, kit):
        self.k = kit
        self.a = np.zeros((256,) * 3, np.uint8)
        self.uses = []

    def box(self, lo, hi, c):
        self.a[extent(lo, hi)] = c

    def ball(self, pos, r, c):
        p = np.array(pos)
        region = extent(p - r, p + r)
        if np.isscalar(r) and r < 0.9:
            self.box(np.rint(p), np.rint(p), c)
            return
        x, y, z = coords(region)
        rx, ry, rz = np.maximum(0.01, np.broadcast_to(r, (3,)))
        mask = ((x - p[0]) / rx) ** 2 + ((y - p[1]) / ry) ** 2 + ((z - p[2]) / rz) ** 2 <= 1.0
        self.a[region][mask] = c

    def line(self, p, q, r, c):
        a = np.asarray(p, dtype=float)
        b = np.asarray(q, dtype=float)
        v = b - a
        if r < 1.25:
            # Walk across one cell boundary per step to keep even diagonal threads joined.
            t = np.linspace(0, 1, int(np.max(np.abs(v)) * 2) + 2)
            path = np.rint(a + t[:, None] * v).astype(int)
            for i in range(3):
                pts = np.column_stack((path[:-1, :i], path[1:, i:]))
                self.a[tuple(pts[((pts >= 0) & (pts < 256)).all(axis=1)].T)] = c
            if r < 0.85:
                return
        region = extent(np.minimum(a, b) - r, np.maximum(a, b) + r)
        xyz = [x - m for x, m in zip(coords(region), a)]
        t = np.clip(sum(x * d for x, d in zip(xyz, v)) / max(v @ v, 0.0001), 0, 1)
        self.a[region][sum((x - t * d) ** 2 for x, d in zip(xyz, v)) <= r * r] = c

    def put(self, name, pos, turn=0):
        tile = np.rot90(self.k.pieces[name], int(turn) % 4, axes=(0, 1))
        lo = np.rint(pos).astype(int) - [tile.shape[0] // 2, tile.shape[1] // 2, 0]
        hi = lo + tile.shape
        if np.any(hi <= 0) or np.any(lo >= 256):
            return
        src = tuple(slice(max(0, -a), min(b, 256) - a) for a, b in zip(lo, hi))
        data = tile[src]
        np.copyto(self.a[extent(lo, hi - 1)], data, where=data != 0)
        self.uses.append(dict(op="put", asset=name, pos=pos, turn=turn))

    def _apply(self, region, data, u, v, shell):
        target = self.a[region]
        active = data != 0
        if not active.any():
            return
        tiles = [(zone, tile) for zone, (_, tile) in self.k.swatches.items() if np.any(data == zone)]
        depth_count = max([int(shell)] + [a.shape[1] - 1 for _, a in tiles])
        depth = np.zeros(data.shape, np.uint8)
        core = active
        for _ in range(depth_count):
            core = ndi.binary_erosion(core)
            depth += core
        if shell:
            data[depth >= shell] = 0
        original = data.copy() if tiles else data
        for zone, tile in tiles:
            mask = original == zone
            w, d, h = tile.shape
            col = np.floor(np.broadcast_to(u, data.shape)[mask]).astype(int) % w
            row = np.floor(np.broadcast_to(v, data.shape)[mask]).astype(int) % h
            data[mask] = tile[col, np.minimum(depth[mask], d - 1), row]
        target[active] = data[active]

    def spin(
        self,
        name,
        pos,
        r,
        *,
        stretch=1,
        p=2,
        bend=(0, 0),
        petals=0,
        wave=0,
        twist=0,
        shell=0,
        phase=0,
        lift=0,
        inverted=False,
    ):
        profile = self.k.profiles[name]
        width, bottom, top = profile.bounds(r, stretch)
        self.uses.append(
            dict(
                op="spin",
                asset=name,
                pos=pos,
                radius=r,
                stretch=stretch,
                p=p,
                bend=bend,
                petals=petals,
                wave=wave,
                twist=twist,
                shell=shell,
                phase=phase,
                lift=lift,
                inverted=inverted,
            )
        )
        rad = width * (1 + abs(wave)) + max(map(abs, bend)) + 1
        lo, hi = (-top, -bottom) if inverted else (bottom, top)
        region = extent(
            np.array(pos) + [-rad, -rad, lo - abs(lift) - 2],
            np.array(pos) + [rad, rad, hi + abs(lift) + 2],
        )
        x, y, z = [a - b for a, b in zip(coords(region), pos)]
        if inverted:
            z = -z
        t = np.clip(z / max(1, top), 0, 1)
        if bend[0]:
            x = x - bend[0] * t * t
        if bend[1]:
            y = y - bend[1] * t * t
        angle = np.arctan2(y, x)
        rho = np.hypot(x, y) if p == 2 else (np.abs(x) ** p + np.abs(y) ** p) ** (1.0 / p)
        if wave or lift:
            a = petals * angle + phase
            if twist:
                a = a + twist * t
            lobe = np.cos(a)
            if lift:
                z = z - lift * lobe * np.minimum(1.0, rho / r)
            rho = rho / np.maximum(0.05, 1.0 + wave * lobe)
        data = profile.sample(rho, z, r, stretch)
        self._apply(region, data, angle * r, z, shell)

    def sweep(self, name, path, r, *, stretch=1, shell=0, ends="round", inverted=False):
        curve = np.asarray(path, dtype=float)
        profile = self.k.profiles[name]
        width, bottom, top = profile.bounds(r, stretch)
        self.uses.append(
            dict(
                op="sweep",
                asset=name,
                path=curve,
                radius=r,
                ends=ends,
                stretch=stretch,
                shell=shell,
                inverted=inverted,
            )
        )
        if inverted:
            bottom, top = -top, -bottom
        region = extent(curve.min(0) + [-width, -width, bottom - 1], curve.max(0) + [width, width, top + 1])
        x, y, z = coords(region)
        dist = np.full((x.size, y.size, 1), np.inf, np.float32)
        s = np.zeros_like(dist)
        base = np.zeros_like(dist)
        cut = np.zeros(dist.shape, bool)
        length = 0.0
        for i, (a, step) in enumerate(zip(curve, np.diff(curve, axis=0))):
            size = np.linalg.norm(step[:2])
            if size < 1e-6:
                continue
            dx, dy = x - a[0], y - a[1]
            j = (dx * step[0] + dy * step[1]) / (size * size)
            f = np.clip(j, 0, 1)
            sq = (dx - f * step[0]) ** 2 + (dy - f * step[1]) ** 2
            closer = sq < dist
            dist[closer] = sq[closer]
            s[closer] = length + f[closer] * size
            base[closer] = a[2] + step[2] * f[closer]
            cut[closer] = ((i == 0) & (j[closer] < 0)) | ((i == len(curve) - 2) & (j[closer] > 1))
            length += size
        if not length:
            raise ValueError(f"{name} needs path length in XY")
        local = base - z if inverted else z - base
        data = profile.sample(np.sqrt(dist), local, r, stretch)
        if ends == "flat":
            data[cut[:, :, 0]] = 0
        self._apply(region, data, s, local, shell)
