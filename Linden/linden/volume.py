"""The voxel grid is an output raster. Geometry uses floating point, z is up."""

from __future__ import annotations

import ctypes as ct
import os
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.ctypeslib import ndpointer
from PIL import Image
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
N = 384
C = N // 2
X, Y = np.ogrid[:N, :N]
X, Y = X.astype("f"), Y.astype("f")


def compile_native():
    BUILD.mkdir(exist_ok=True)
    for name in ("brush", "render"):
        suffix = (
            (".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so")
            if name == "brush"
            else (".exe" if os.name == "nt" else "")
        )
        src, binary = ROOT / (name + ".rs"), BUILD / (name + suffix)
        sources = [src] + (
            [ROOT / "light.rs", ROOT / "rigid.rs"] if name == "render" else [ROOT / "strata.rs"]
        )
        if not binary.exists() or max(s.stat().st_mtime_ns for s in sources) > binary.stat().st_mtime_ns:
            flags = ["--crate-type", "cdylib"] if name == "brush" else []
            subprocess.run(["rustc", "--edition=2021", "-O", *flags, str(src), "-o", str(binary)], check=True)
        if name == "brush":
            brush = binary
    return brush, binary


brush, RENDER = compile_native()
_native = ct.CDLL(str(brush))
_bytes = ndpointer(dtype=np.uint8, ndim=3, shape=(N,) * 3, flags=("C_CONTIGUOUS", "WRITEABLE"))
_native.paint.argtypes = [
    _bytes,
    ct.c_size_t,
    ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS"),
    ct.c_size_t,
]
_native.paint.restype = None
_native.components.argtypes = [
    _bytes,
    ct.c_size_t,
    ndpointer(dtype=np.uint32, shape=(N,) * 3, flags=("C_CONTIGUOUS", "WRITEABLE")),
]
_native.components.restype = ct.c_uint32


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(1e-7, norm(v))[..., None]


def polar(angle):
    return np.array([np.cos(angle), np.sin(angle)]).T


def spline(points, step=1.2, smooth=True):
    """Resample a line, with optional extra channels such as width and roll."""
    a = np.asarray(points, float)
    length = np.r_[0, norm(np.diff(a[:, :3], axis=0)).cumsum()]
    t = np.linspace(0, length[-1], max(2, 1 + int(np.ceil(length[-1] / step))))
    if length[-1] < 0.0001:
        return a[:1]
    keep = np.r_[True, np.diff(length) > 1e-6]
    if smooth and keep.sum() > 2:
        return CubicSpline(length[keep], a[keep], bc_type="natural")(t)
    return np.column_stack([np.interp(t, length, a[:, i]) for i in range(a.shape[1])])


def box3(lo, hi):
    return tuple(slice(max(0, int(np.floor(a))), max(0, min(N, 1 + int(np.ceil(b))))) for a, b in zip(lo, hi))


class Canvas:
    def __init__(self, a=None):
        self.a = np.zeros((N, N, N), np.uint8) if a is None else a

    def patch(self, lo, hi):
        sl = box3(lo, hi)
        x, y, z = np.ogrid[sl]
        return self.a[sl], x.astype("f"), y.astype("f"), z.astype("f")

    def box(self, a, b, ink):
        self.a[box3(np.rint(np.minimum(a, b)), np.rint(np.maximum(a, b)))] = ink

    def stamps(self, rows):
        rows = np.ascontiguousarray(rows, dtype="f").reshape(-1, 7)
        _native.paint(self.a, N, rows, len(rows))

    def oval(self, c, r, ink):
        if np.isscalar(r):
            r = (r, r, r)
        self.stamps([*c, *r, ink])

    def scatter(self, pts, radii, ink):
        p = np.asarray(pts)
        b = np.empty((len(p), 7), np.float32)
        b[:, :3] = p[:, :3]
        r = np.asarray(radii)
        b[:, 3:6] = r[:, None] if r.ndim == 1 else r
        b[:, 6] = ink
        self.stamps(b)

    def tube(self, path, r, ink, smooth=True, step=None):
        if step is None:
            step = min(2.8, max(0.45, np.min(r) * 0.73))
        pts = spline(path, step, smooth)
        if not np.isscalar(r):
            r = np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(r)), r)
        self.scatter(pts, r, ink)

    def line(self, a, b, r, ink):
        self.tube([a, b], r, ink, False)

    def components(self):
        labels = np.zeros(self.a.shape, np.uint32)
        total = _native.components(self.a, N, labels)
        areas = np.bincount(labels[self.a != 0], minlength=total + 1)
        return labels, areas

    def native_file(self, file, palette):
        """Write the stream consumed by the static renderer and camera tracks."""
        with Path(file).open("wb") as stream:
            stream.write(struct.pack("<I", N))
            stream.write(np.asarray(palette, np.uint8).reshape(256, 4).tobytes())
            self.a.tofile(stream)

    def track(self, path, palette, angles, size=320, spp=10, mode="portrait", *, poses=None, **kwargs):
        """Render (yaw,pitch,cx,cy,cz,span[,seconds]) with optional sparse voxel poses.

        One pose per frame, expressed as flat XYZ addresses and materials. A
        pose is overlaid only on its own frame, always on the original canvas.
        """
        w, h = (size, size) if isinstance(size, int) else size
        with TemporaryDirectory(dir=BUILD) as tmp:
            volume, camera = Path(tmp) / "model.bin", Path(tmp) / "camera.txt"
            self.native_file(volume, palette)
            rows = np.asarray(angles, float)
            frames = rows.reshape(-1, 7 if rows.shape[-1] == 7 else 6)
            np.savetxt(camera, frames, fmt="%.8f")
            command = [RENDER, volume, path, str(w), str(h), "0", "0", str(spp), mode, "--track", camera]
            if poses is not None:
                file = Path(tmp) / "animation.bin"
                with file.open("wb") as stream:
                    for _, (addresses, colors) in zip(frames, poses, strict=True):
                        indices = np.asarray(addresses).ravel()
                        if len(indices) > self.a.size or np.any((indices < 0) | (indices >= self.a.size)):
                            raise ValueError("Motion outside volume")
                        packet = np.empty(len(indices), [("i", "<u4"), ("ink", "u1")])
                        packet["i"] = indices
                        packet["ink"] = colors
                        stream.write(struct.pack("<I", len(indices)))
                        stream.write(packet.tobytes())
                command.append(file)
            subprocess.run(command, check=True, **kwargs)

    def image(self, palette, size=680, yaw=29, pitch=22, spp=5, clay=False, *, frame=None, mode=None):
        w, h = (size, size) if isinstance(size, int) else size
        with TemporaryDirectory(dir=BUILD) as tmp:
            file = Path(tmp) / "volume.bin"
            rgb = Path(tmp) / "frame.rgb"
            self.native_file(file, palette)
            subprocess.run(
                [
                    RENDER,
                    file,
                    rgb,
                    str(w),
                    str(h),
                    str(yaw),
                    str(pitch),
                    str(spp),
                    mode or ("clay" if clay else "color"),
                    *map(str, frame if frame is not None else ()),
                ],
                check=True,
            )
            return Image.frombytes("RGB", (w, h), rgb.read_bytes())
