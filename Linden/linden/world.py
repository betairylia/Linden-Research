"""A sparse common volume for streets, plants, vehicles and whole settlements.

There is no snapping of a plan to this indexing scheme. World positions
become integers at the last drawing step. Blocks group the resulting
samples for fast region edits and empty-space skipping in the renderer.
"""

from __future__ import annotations

import ctypes as ct
import struct
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import numpy as np
from numpy.ctypeslib import ndpointer
from PIL import Image

from .volume import BUILD, RENDER, _native

_regions = _native.regions
_regions.argtypes = [
    ndpointer(np.uintp, ndim=1, flags="C_CONTIGUOUS"),
    ct.c_size_t,
    ndpointer(np.uint8, ndim=1, flags="C_CONTIGUOUS"),
    ndpointer(np.uint64, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE")),
    ct.c_size_t,
]
_regions.restype = ct.c_size_t

TILE = 32
BRICK = 8
BYTES = np.dtype([("key", "<u4"), ("cells", "<u2", (BRICK,) * 3)])


def as_point(p):
    q = np.asarray(p)
    if q.shape != (3,) or not np.isfinite(q).all() or (np.rint(q) != q).any():
        raise ValueError(f"need three integral coordinates, got {p!r}")
    return q.astype(int)


def colors(art):
    """The high byte identifies an artist's palette, the low byte keeps the material."""
    out = np.asarray(art, np.uint8)
    if out.shape != (256, 4):
        raise ValueError("Each palette has 256 RGBA entries")
    return np.ascontiguousarray(out)


def eye(pos, target, vfov=59):
    """Look from a point at eye height. Use absolute voxel coordinates, Z up."""
    a, b = np.asarray(pos, float), np.asarray(target, float)
    x, y, z = b - a
    if np.linalg.norm(b - a) < 1e-6 or not 1 <= vfov < 175:
        raise ValueError("Look at a distinct point through a valid field of view")
    return (np.rad2deg(np.arctan2(-x, y)), -np.rad2deg(np.arctan2(z, np.hypot(x, y))), *a, -vfov)


class World:
    def __init__(self, size):
        self.size = int(size)
        if self.size < 32 or self.size % TILE or self.size > 4096:
            raise ValueError("World size must be a multiple of 32 in [32,4096]")
        self.tiles: dict[tuple[int, int, int], np.ndarray] = {}
        self.banks = []

    def add(self, palette):
        table = colors(palette)
        for i, p in enumerate(self.banks):
            if np.array_equal(p, table):
                return i
        if len(self.banks) >= 256:
            raise OverflowError("Too many distinct material palettes")
        self.banks.append(table.copy())
        return len(self.banks) - 1

    def _overlaps(self, start, shape):
        """Matching slices of tile and caller arrays. End is exclusive."""
        a = as_point(start)
        b = a + as_point(shape)
        if np.min(a) < 0 or np.max(b) > self.size or (b < a).any():
            raise IndexError(f"Out of world bounds {a}..{b}")

        def axis(lo, hi):
            for i in range(lo // TILE, (hi + TILE - 1) // TILE):
                o = i * TILE
                u = max(o, lo)
                v = min(o + TILE, hi)
                yield int(i), slice(u - o, v - o), slice(u - lo, v - lo)

        for crossing in product(*(axis(int(u), int(v)) for u, v in zip(a, b))):
            yield tuple(zip(*crossing))

    def copy(self):
        out = World(self.size)
        out.banks = self.banks.copy()
        out.tiles = {k: t.copy() for k, t in self.tiles.items()}
        return out

    def patch(self, start, shape):
        out = np.zeros(shape, np.uint16)
        for key, local, region in self._overlaps(start, shape):
            tile = self.tiles.get(key)
            if tile is not None:
                out[region] = tile[local]
        return out

    def stamp(self, part, start, bank=0, mode="paint"):
        """Copy a dense patch, combining only nonzero samples except in overwrite mode.

        With bank=None the patch is already a world field, including its
        palette codes. In check mode count all occupied conflicts without edits.
        """
        if mode not in ("paint", "under", "overwrite", "check", "strict"):
            raise ValueError(mode)
        a = np.asarray(part)
        if bank is not None:
            if not 0 <= bank < len(self.banks):
                raise ValueError(f"Unknown palette {bank}")
            if a.dtype != np.uint8:
                raise TypeError("Use a uint8 material array with a palette")
        elif a.dtype != np.uint16 or a.max(initial=0) >= len(self.banks) * 256:
            raise TypeError("Use a uint16 world patch with registered palettes")
        if mode == "strict":
            count = self.stamp(a, start, bank, "check")
            if count:
                raise ValueError(f"blocked by {count} existing voxels")
            mode = "paint"
        count = 0
        for key, local, region in self._overlaps(start, a.shape):
            b = a[region]
            tile = self.tiles.get(key)
            if mode == "check":
                if tile is not None:
                    count += np.count_nonzero((tile[local] != 0) & (b != 0))
                continue
            if not b.any() and (tile is None or mode != "overwrite"):
                continue
            if tile is None:
                tile = self.tiles[key] = np.zeros((TILE,) * 3, np.uint16)
            view = tile[local]
            if bank:
                ink = b.astype(np.uint16) + bank * 256
                if mode == "overwrite":
                    ink[b == 0] = 0
            else:
                ink = b
            if mode == "overwrite":
                view[:] = ink
            else:
                use = b != 0
                if mode == "under":
                    use &= view == 0
                np.copyto(view, ink, where=use)
        return int(count)

    def addresses(self):
        """Native routines read this directory while its tiles are kept alive."""
        grid = np.zeros((self.size // TILE,) * 3, np.uintp)
        keep = list(self.tiles.items())
        for key, tile in keep:
            if tile.shape != (32, 32, 32) or tile.dtype != np.uint16 or not tile.flags.c_contiguous:
                raise ValueError("Expected contiguous 32^3 voxels per tile")
            grid[key] = tile.ctypes.data
        return grid.ravel(), keep

    def pieces(self, materials=None):
        """Face-connected components, largest first.

        Each row contains size, one XYZ sample and inclusive bottom/top.
        A material filter applies across all palette banks.
        """
        grid, keep = self.addresses()
        permit = np.ones(256, np.uint8)
        if materials is not None:
            permit.fill(0)
            permit[list(materials)] = 1
        permit[0] = 0
        out = np.empty((2048, 6), np.uint64)
        count = _regions(grid, self.size, permit, out, len(out))
        if count > len(out):
            out = np.empty((count, 6), np.uint64)
            if _regions(grid, self.size, permit, out, len(out)) != count:
                raise RuntimeError("World changed while counting components")
        return out[:count][np.argsort(out[:count, 0])[::-1]].astype(np.int64)

    def sample(self, pts):
        """Gather arbitrary world addresses, in caller order."""
        p = np.asarray(pts, int).reshape(-1, 3)
        if np.any((p < 0) | (p >= self.size)):
            raise IndexError("sample outside world")
        result = np.zeros(len(p), np.uint16)
        if not len(p):
            return result
        m = self.size // TILE
        name = np.ravel_multi_index((p // TILE).T, (m,) * 3)
        order = np.argsort(name)
        for group in np.split(order, np.flatnonzero(np.diff(name[order])) + 1):
            tile = self.tiles.get(tuple(p[group[0]] // TILE))
            if tile is not None:
                result[group] = tile[tuple((p[group] % TILE).T)]
        return result

    def blocks(self) -> Iterator[np.ndarray]:
        """Yield groups of 8³ bricks. A group's order never depends on a hash."""
        n = self.size // BRICK
        along = TILE // BRICK
        for key, part in sorted(self.tiles.items()):
            volume = part.reshape((along, BRICK) * 3)
            cells = volume.transpose(0, 2, 4, 1, 3, 5)
            on = cells.any(axis=(3, 4, 5))
            if not on.any():
                continue
            out = np.empty(int(on.sum()), BYTES)
            which = np.array(np.nonzero(on)) + np.asarray(key)[:, None] * along
            out["key"] = np.ravel_multi_index(which, (n,) * 3)
            out["cells"] = cells[on]
            yield out

    def native_file(self, file):
        if not len(self.banks):
            raise ValueError("Empty palette")
        with Path(file).open("wb") as stream:
            stream.write(struct.pack("<4sIII", b"LND2", self.size, len(self.banks), 0))
            for pal in self.banks:
                stream.write(pal.tobytes())
            total = 0
            for group in self.blocks():
                stream.write(group.tobytes())
                total += len(group)
            stream.seek(12)
            stream.write(struct.pack("<I", total))
        return total

    @classmethod
    def read(cls, file):
        with Path(file).open("rb") as stream:
            magic, size, banks, count = struct.unpack("<4sIII", stream.read(16))
            if magic != b"LND2" or not 0 < banks <= 256:
                raise ValueError("not a district")
            w = cls(size)
            w.banks = [
                np.frombuffer(stream.read(1024), np.uint8).reshape(256, 4).copy() for _ in range(banks)
            ]
            side = size // BRICK
            while count:
                n = min(count, 4096)
                chunk = np.fromfile(stream, BYTES, count=n)
                if len(chunk) != n:
                    raise ValueError("short brick record")
                at = np.array(np.unravel_index(chunk["key"], (side,) * 3)).T * BRICK
                for start, row in zip(at, chunk["cells"]):
                    k = tuple(start // TILE)
                    if k not in w.tiles:
                        w.tiles[k] = np.zeros((TILE,) * 3, np.uint16)
                    dest = w.tiles[k][tuple(slice(v, v + BRICK) for v in start % TILE)]
                    if dest.any():
                        raise ValueError("duplicate brick")
                    dest[:] = row
                count -= n
            if stream.read(1):
                raise ValueError("unused records")
        return w

    def track(
        self,
        destination,
        angles,
        *,
        size=(900, 600),
        spp=8,
        mode="portrait",
        poses=None,
        actors=(),
        cache=None,
        **options,
    ):
        """Optional per-frame edits are pairs of world XYZ addresses and paint codes."""
        with TemporaryDirectory(dir=BUILD) as tmp:
            path = Path(tmp)
            src = path / "map.lnd"
            if cache is None:
                self.native_file(src)
            else:
                src = cache
            camera = path / "track.txt"
            angles = np.atleast_2d(angles)
            if angles.shape[1] not in (6, 7):
                raise ValueError("Expected six or seven camera coordinates")
            if actors and angles.shape[1] == 6:
                angles = np.c_[angles, np.zeros(len(angles))]
            parts = [angles]
            paths = []
            for i, (model, frames) in enumerate(actors):
                if not all(any(np.array_equal(p, q) for p in self.banks) for q in model.banks):
                    raise ValueError("Register all actor palettes on the stage before rendering")
                path_to_model = path / f"actor-{i}.lnd"
                rows = np.asarray(frames, float)
                if rows.shape != (len(angles), 4, 3) or not np.isfinite(rows).all():
                    raise ValueError("Expected one offset and three axes per frame")
                rot = rows[:, 1:]
                pitch = np.linalg.norm(rot[0, 0])
                if (
                    not 1 / 128 <= pitch <= 16
                    or np.max(abs((rot @ rot.transpose(0, 2, 1)) / pitch**2 - np.eye(3))) > 1.0e-6
                ):
                    raise ValueError("Use one fixed voxel pitch and rigid motion for each model")
                model.native_file(path_to_model)
                paths.append(path_to_model)
                parts.append(rows.reshape(len(angles), 12))
            np.savetxt(camera, np.hstack(parts), fmt="%.8f")
            args = [RENDER, src, destination, *map(str, size), "0", "0", str(spp), mode, "--track", camera]
            if poses is not None:
                motion = path / "motion.bin"
                with motion.open("wb") as stream:
                    for shot, (xyz, values) in zip(angles, poses, strict=True):
                        pts = np.asarray(xyz).reshape(-1, 3)
                        v = np.asarray(values)
                        if np.any((pts < 0) | (pts >= self.size)) or np.any(
                            (v < 0) | (v >= 256 * len(self.banks))
                        ):
                            raise ValueError("Motion outside bounds")
                        packet = np.empty((len(pts), 4), dtype="<u2")
                        packet[:, :3] = pts
                        packet[:, 3] = values
                        stream.write(struct.pack("<I", len(pts)))
                        stream.write(packet.tobytes())
                args.append(motion)
            if paths:
                args.extend(["--actors", *paths])
            subprocess.run(args, check=True, **options)

    def image(self, yaw=20, pitch=24, *, size=(1300, 940), spp=8, frame=None, mode="portrait", cache=None):
        with TemporaryDirectory(dir=BUILD) as tmp:
            dest = Path(tmp) / "image.rgb"
            src = Path(tmp) / "map.lnd"
            if cache is None:
                self.native_file(src)
            else:
                src = cache
            subprocess.run(
                [
                    RENDER,
                    src,
                    dest,
                    *map(str, size),
                    str(yaw),
                    str(pitch),
                    str(spp),
                    mode,
                    *map(str, frame if frame is not None else ()),
                ],
                check=True,
            )
            return Image.frombytes("RGB", size, dest.read_bytes())

    def look(self, pos, target, vfov=59, **kwargs):
        yaw, pitch, *frame = eye(pos, target, vfov)
        return self.image(yaw, pitch, frame=frame, **kwargs)
