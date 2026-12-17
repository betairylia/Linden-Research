"""MagicaVoxel .vox reader and writer, with the scene graph (many models, names, layers).

Format reference:
  https://github.com/ephtracy/voxel-model/blob/master/MagicaVoxel-file-format-vox.txt
  https://github.com/ephtracy/voxel-model/blob/master/MagicaVoxel-file-format-vox-extension.txt

Facts to respect:
- One model is at most 256 voxels per axis. A larger volume is a scene of many models.
- The RGBA chunk holds 256 colours; colour k of the chunk is palette index k + 1
  (chunk colour 255 is palette row 0, which no voxel uses).
- The nTRN translation `_t` is the position of the model CENTRE: min corner = t - floor(size / 2).
- The nTRN `_r` byte is a rotation (MagicaVoxel also stores mirrors: 48 orientations);
  `read_vox` applies it to the voxel array.
- The nTRN `_name` is the object name that the MagicaVoxel outline shows; `_hidden` hides it.
- The LAYR chunk has the layer names; an nTRN refers to a layer id.

Rotation convention of the reader (an assumption, the format text does not say it): the pivot
of a model is the CENTRE of the voxel floor(size / 2). A voxel v of the model goes to the world
cell  R @ (v + 0.5 - floor(size / 2)) + t - 0.5.  Without a rotation this is v - floor(size/2) + t,
the documented rule. With a rotation of an axis of odd size, other readers can differ by one voxel.

File structure that `write_vox` writes (the same order as MagicaVoxel 0.99.x files):
MAIN { SIZE, XYZI per model; nTRN 0 (root); nGRP 1; nTRN 2+2k and nSHP 3+2k per model k;
LAYR 0..max(7, highest used layer); RGBA }. Version 200. No MATL, rOBJ, rCAM, NOTE chunks.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_MODEL_SIZE = 256


@dataclass
class VoxModel:
    voxels: np.ndarray  # uint8 [x, y, z], at most 256 per axis
    name: str = ""  # object name (nTRN _name)
    position: tuple[int, int, int] = (0, 0, 0)  # world voxel coordinate of the model's min corner
    layer: int = 0
    hidden: bool = False


@dataclass
class VoxScene:
    models: list[VoxModel]
    palette: np.ndarray  # uint8 (256, 4) RGBA; row i = colour of palette index i
    layer_names: dict[int, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------
# Default palette (used when a file has no RGBA chunk). Row i = colour of palette index i.
# Same values as the table in the format text (checked against it).
# ---------------------------------------------------------------------------------------
def magica_default_palette() -> np.ndarray:
    """The MagicaVoxel default palette, (256, 4) uint8 RGBA, row i = palette index i."""
    p = np.zeros((256, 4), np.uint8)
    p[1:, 3] = 255
    k = np.arange(215)
    p[1:216, 0] = 255 - 51 * (k // 36)
    p[1:216, 1] = 255 - 51 * ((k // 6) % 6)
    p[1:216, 2] = 255 - 51 * (k % 6)
    ramp = np.array([0xEE, 0xDD, 0xBB, 0xAA, 0x88, 0x77, 0x55, 0x44, 0x22, 0x11], np.uint8)
    p[216:226, 0] = ramp
    p[226:236, 1] = ramp
    p[236:246, 2] = ramp
    p[246:256, 0:3] = ramp[:, None]
    return p


# ---------------------------------------------------------------------------------------
# Rotation byte
# ---------------------------------------------------------------------------------------
def decode_rotation(byte: int) -> np.ndarray:
    """Decode the `_r` byte into a 3x3 int matrix (rows = world axes). A bad byte gives identity."""
    c0 = byte & 3
    c1 = (byte >> 2) & 3
    if c0 > 2 or c1 > 2 or c0 == c1:
        return np.eye(3, dtype=np.int64)
    c2 = 3 - c0 - c1
    r = np.zeros((3, 3), np.int64)
    r[0, c0] = -1 if byte & 16 else 1
    r[1, c1] = -1 if byte & 32 else 1
    r[2, c2] = -1 if byte & 64 else 1
    return r


def encode_rotation(r: np.ndarray) -> int:
    """Encode a signed permutation matrix as the `_r` byte."""
    r = np.asarray(r)
    cols = [int(np.flatnonzero(r[i])[0]) for i in range(3)]
    signs = [int(r[i, cols[i]] < 0) for i in range(3)]
    return cols[0] | (cols[1] << 2) | (signs[0] << 4) | (signs[1] << 5) | (signs[2] << 6)


def transform_model(
    voxels: np.ndarray, rot: np.ndarray, t: tuple[int, int, int]
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Apply a scene transform (rotation `rot`, translation `t` of the model centre) to a model.

    Returns (axis aligned voxel array, world min corner). See the module text for the pivot rule.
    """
    rot = np.asarray(rot, np.int64)
    size = np.array(voxels.shape, np.int64)
    c = size // 2
    perm = [int(np.flatnonzero(rot[i])[0]) for i in range(3)]  # world axis i <- local axis perm[i]
    out = np.transpose(voxels, perm)
    flips = [i for i in range(3) if rot[i, perm[i]] < 0]
    if flips:
        out = np.flip(out, axis=flips)
    out = np.ascontiguousarray(out)
    mn = []
    for i in range(3):
        j = perm[i]
        s = int(rot[i, j])
        # doubled coordinates: 2 * cell = s * (2 v + 1 - 2 c) + 2 t - 1
        a = (s * (1 - 2 * c[j]) + 2 * t[i] - 1) // 2  # v = 0
        b = (s * (2 * (size[j] - 1) + 1 - 2 * c[j]) + 2 * t[i] - 1) // 2  # v = size - 1
        mn.append(int(min(a, b)))
    return out, (mn[0], mn[1], mn[2])


# ---------------------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------------------
class _Buf:
    __slots__ = ("b", "p")

    def __init__(self, b: bytes, p: int):
        self.b = b
        self.p = p

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.b, self.p)[0]
        self.p += 4
        return v

    def string(self) -> str:
        n = self.i32()
        s = self.b[self.p : self.p + n].decode("utf-8", errors="replace")
        self.p += n
        return s

    def dict(self) -> dict[str, str]:
        n = self.i32()
        d = {}
        for _ in range(n):
            k = self.string()
            d[k] = self.string()
        return d


def _parse_t(s: str | None) -> tuple[int, int, int]:
    if not s:
        return (0, 0, 0)
    parts = s.split()
    vals = [int(float(v)) for v in parts[:3]] + [0] * (3 - len(parts[:3]))
    return (vals[0], vals[1], vals[2])


def read_vox(path: str | Path) -> VoxScene:
    """Read a .vox file (single model or scene).

    Rotations of the scene graph are applied to the voxel arrays: every returned model is axis
    aligned and `position` is its min corner in world voxels. Nested groups are flattened
    (translations and rotations accumulate). A model that several shape nodes share is returned
    one time per instance (each instance has its own array).
    A file without a scene graph gives its models at position (0, 0, 0) (one model for a
    normal file; a PACK file can hold several). A file without an RGBA chunk gets the
    MagicaVoxel default palette.
    `name` and `layer` come from the nTRN directly above the shape node. `hidden` is True when
    that nTRN, an nTRN above it, or its layer is hidden. Only the first animation frame is read.
    """
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"VOX ":
        raise ValueError(f"{path}: not a MagicaVoxel file")
    if data[8:12] != b"MAIN":
        raise ValueError(f"{path}: no MAIN chunk")
    main_n, main_m = struct.unpack_from("<ii", data, 12)
    p = 20 + main_n
    end = min(len(data), p + main_m)

    sizes: list[tuple[int, int, int]] = []
    arrays: list[np.ndarray] = []
    nodes: dict[int, tuple] = {}
    layers: dict[int, dict[str, str]] = {}
    palette: np.ndarray | None = None

    while p + 12 <= end:
        cid = data[p : p + 4]
        n, m = struct.unpack_from("<ii", data, p + 4)
        q = p + 12
        if cid == b"SIZE":
            sizes.append(struct.unpack_from("<iii", data, q))
        elif cid == b"XYZI":
            cnt = struct.unpack_from("<i", data, q)[0]
            cnt = max(0, min(cnt, (n - 4) // 4))
            xyzi = np.frombuffer(data, np.uint8, count=4 * cnt, offset=q + 4).reshape(cnt, 4)
            sx, sy, sz = sizes[-1] if sizes else (256, 256, 256)
            arr = np.zeros((max(sx, 1), max(sy, 1), max(sz, 1)), np.uint8)
            if cnt:
                x = xyzi[:, 0].astype(np.intp)
                y = xyzi[:, 1].astype(np.intp)
                z = xyzi[:, 2].astype(np.intp)
                ok = (x < arr.shape[0]) & (y < arr.shape[1]) & (z < arr.shape[2])
                if not ok.all():
                    x, y, z, ci = x[ok], y[ok], z[ok], xyzi[ok, 3]
                else:
                    ci = xyzi[:, 3]
                arr[x, y, z] = ci
            arrays.append(arr)
        elif cid == b"RGBA":
            chunk = np.frombuffer(data, np.uint8, count=1024, offset=q).reshape(256, 4)
            palette = np.roll(chunk, 1, axis=0).copy()  # chunk colour k -> row k + 1
        elif cid in (b"nTRN", b"nGRP", b"nSHP", b"LAYR"):
            buf = _Buf(data, q)
            nid = buf.i32()
            attr = buf.dict()
            if cid == b"nTRN":
                child = buf.i32()
                buf.i32()  # reserved
                layer = buf.i32()
                nframes = buf.i32()
                frame = buf.dict() if nframes > 0 else {}
                nodes[nid] = ("T", attr, child, layer, frame)
            elif cid == b"nGRP":
                nc = buf.i32()
                children = list(struct.unpack_from(f"<{nc}i", data, buf.p)) if nc > 0 else []
                nodes[nid] = ("G", attr, children)
            elif cid == b"nSHP":
                nm = buf.i32()
                model_id = buf.i32() if nm > 0 else -1
                nodes[nid] = ("S", attr, model_id)
            else:
                layers[nid] = attr
        # PACK, MATL, rOBJ, rCAM, NOTE, IMAP, MATT and unknown chunks are skipped.
        p = q + n + m

    if palette is None:
        palette = magica_default_palette()
    layer_names = {lid: a["_name"] for lid, a in layers.items() if a.get("_name")}
    hidden_layers = {lid for lid, a in layers.items() if a.get("_hidden") == "1"}

    models: list[VoxModel] = []
    if not nodes:
        for arr in arrays:
            models.append(VoxModel(voxels=arr))
        return VoxScene(models=models, palette=palette, layer_names=layer_names)

    referenced = set()
    for nd in nodes.values():
        if nd[0] == "T":
            referenced.add(nd[2])
        elif nd[0] == "G":
            referenced.update(nd[2])
    roots = [0] if 0 in nodes else sorted(set(nodes) - referenced)[:1]

    eye = np.eye(3, dtype=np.int64)
    # stack items: (node id, R, doubled translation t2, hidden, layer, name)
    stack = [(r, eye, np.zeros(3, np.int64), False, 0, "") for r in roots]
    visits = 0
    while stack:
        nid, rot, t2, hid, layer, name = stack.pop()
        visits += 1
        if visits > 4 * len(nodes) + 16 or nid not in nodes:
            continue
        nd = nodes[nid]
        if nd[0] == "T":
            _, attr, child, lay, frame = nd
            r_local = decode_rotation(int(frame["_r"])) if "_r" in frame else eye
            t_local = np.array(_parse_t(frame.get("_t")), np.int64)
            new_rot = rot @ r_local
            new_t2 = rot @ (2 * t_local) + t2
            stack.append(
                (
                    child,
                    new_rot,
                    new_t2,
                    hid or attr.get("_hidden") == "1",
                    lay if lay >= 0 else 0,
                    attr.get("_name", ""),
                )
            )
        elif nd[0] == "G":
            # push in reverse so that children come out in file order
            for c in reversed(nd[2]):
                stack.append((c, rot, t2, hid, layer, name))
        else:
            mid = nd[2]
            if not (0 <= mid < len(arrays)):
                continue
            arr = arrays[mid]
            # t2 is 2 * t of the model centre (always even here: integer translations)
            t = (int(t2[0]) // 2, int(t2[1]) // 2, int(t2[2]) // 2)
            vox, mn = transform_model(arr, rot, t)
            if np.shares_memory(vox, arr):
                vox = vox.copy()  # each instance owns its array (shared models)
            models.append(
                VoxModel(
                    voxels=vox, name=name, position=mn, layer=layer, hidden=hid or layer in hidden_layers
                )
            )
    return VoxScene(models=models, palette=palette, layer_names=layer_names)


# ---------------------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------------------
def _s(v: str) -> bytes:
    b = v.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def _d(d: dict[str, str]) -> bytes:
    return struct.pack("<i", len(d)) + b"".join(_s(k) + _s(v) for k, v in d.items())


def _chunk(cid: bytes, content: bytes, children: bytes = b"") -> bytes:
    return cid + struct.pack("<ii", len(content), len(children)) + content + children


def _xyzi(voxels: np.ndarray) -> bytes:
    idx = np.nonzero(voxels)
    n = idx[0].size
    rec = np.empty((n, 4), np.uint8)
    rec[:, 0] = idx[0]
    rec[:, 1] = idx[1]
    rec[:, 2] = idx[2]
    rec[:, 3] = voxels[idx]
    return struct.pack("<i", n) + rec.tobytes()


def write_vox(path: str | Path, scene: VoxScene) -> None:
    """Write a scene. MagicaVoxel 0.99.7 must open the file with every model at its position,
    with its name and its layer.

    One nTRN + nSHP per model under one root group; nTRN `_t` = min corner + floor(size / 2),
    no rotation. LAYR chunks for the layers 0..max(7, highest used layer, highest named layer).
    MagicaVoxel shows only 16 layers (0..15): use layer ids in that range.
    Raises ValueError for a model with a size of 0 or more than 256 on an axis.
    """
    models = scene.models
    pal = np.asarray(scene.palette, np.uint8)
    if pal.shape != (256, 4):
        raise ValueError(f"palette must be (256, 4), got {pal.shape}")
    parts: list[bytes] = []
    for k, md in enumerate(models):
        v = np.asarray(md.voxels)
        if v.ndim != 3 or min(v.shape) < 1 or max(v.shape) > MAX_MODEL_SIZE:
            raise ValueError(f"model {k} ({md.name!r}): size {v.shape} is not 1..256 per axis")
        if v.dtype != np.uint8:
            v = v.astype(np.uint8)
        parts.append(_chunk(b"SIZE", struct.pack("<iii", *v.shape)))
        parts.append(_chunk(b"XYZI", _xyzi(v)))
    # scene graph
    parts.append(_chunk(b"nTRN", struct.pack("<i", 0) + _d({}) + struct.pack("<iiii", 1, -1, -1, 1) + _d({})))
    child_ids = [2 + 2 * k for k in range(len(models))]
    parts.append(
        _chunk(
            b"nGRP",
            struct.pack("<i", 1)
            + _d({})
            + struct.pack("<i", len(models))
            + struct.pack(f"<{len(models)}i", *child_ids),
        )
    )
    for k, md in enumerate(models):
        attr: dict[str, str] = {}
        if md.name:
            attr["_name"] = md.name
        if md.hidden:
            attr["_hidden"] = "1"
        shape = np.asarray(md.voxels).shape
        t = [int(md.position[i]) + shape[i] // 2 for i in range(3)]
        frame = {"_t": f"{t[0]} {t[1]} {t[2]}"}
        parts.append(
            _chunk(
                b"nTRN",
                struct.pack("<i", 2 + 2 * k)
                + _d(attr)
                + struct.pack("<iiii", 3 + 2 * k, -1, int(md.layer), 1)
                + _d(frame),
            )
        )
        parts.append(
            _chunk(b"nSHP", struct.pack("<i", 3 + 2 * k) + _d({}) + struct.pack("<ii", 1, k) + _d({}))
        )
    top = max([7] + [int(md.layer) for md in models] + [int(k) for k in scene.layer_names])
    for lid in range(top + 1):
        attr = {}
        nm = scene.layer_names.get(lid, "")
        if nm:
            attr["_name"] = nm
        parts.append(_chunk(b"LAYR", struct.pack("<i", lid) + _d(attr) + struct.pack("<i", -1)))
    parts.append(_chunk(b"RGBA", np.roll(pal, -1, axis=0).tobytes()))  # chunk colour k = row k + 1
    children = b"".join(parts)
    data = b"VOX " + struct.pack("<i", 200) + _chunk(b"MAIN", b"", children)
    Path(path).write_bytes(data)


# ---------------------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------------------
def _base_name(name: str) -> str:
    return name.split("#", 1)[0].strip()


def read_volume(
    path: str | Path,
    *,
    layers: list[str] | None = None,
    names: list[str] | None = None,
    include_hidden: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Flatten a scene into one volume.

    Returns (vol, palette, origin): `origin` is the world coordinate of vol[0, 0, 0]. The volume
    is the bounding box of the kept models (later models overwrite earlier ones where they
    overlap; 0 never overwrites). No kept model gives an array of shape (0, 0, 0) at (0, 0, 0).
    `layers` / `names` keep only the models of those layer names / object names. A name matches
    the full object name or the part before the first '#' (the kit tag separator).
    """
    scene = read_vox(path)
    keep: list[VoxModel] = []
    for md in scene.models:
        if md.hidden and not include_hidden:
            continue
        if layers is not None and scene.layer_names.get(md.layer, "") not in layers:
            continue
        if names is not None and md.name not in names and _base_name(md.name) not in names:
            continue
        keep.append(md)
    if not keep:
        return np.zeros((0, 0, 0), np.uint8), scene.palette, (0, 0, 0)
    lo = np.min([md.position for md in keep], axis=0)
    hi = np.max([np.add(md.position, md.voxels.shape) for md in keep], axis=0)
    vol = np.zeros(tuple(int(v) for v in hi - lo), np.uint8)
    for md in keep:
        o = np.subtract(md.position, lo)
        sx, sy, sz = md.voxels.shape
        dst = vol[o[0] : o[0] + sx, o[1] : o[1] + sy, o[2] : o[2] + sz]
        nz = md.voxels != 0
        dst[nz] = md.voxels[nz]
    return vol, scene.palette, (int(lo[0]), int(lo[1]), int(lo[2]))


def volume_models(
    vol: np.ndarray,
    *,
    name: str = "",
    origin: tuple[int, int, int] = (0, 0, 0),
    chunk: int = 256,
    layer: int = 0,
) -> list[VoxModel]:
    """Split a volume into cropped models (the model list of `write_volume`)."""
    if not 1 <= chunk <= MAX_MODEL_SIZE:
        raise ValueError("chunk must be 1..256")
    vol = np.asarray(vol)
    if vol.dtype != np.uint8:
        vol = vol.astype(np.uint8)
    nx, ny, nz = (-(-s // chunk) for s in vol.shape)
    multi = nx * ny * nz > 1
    models: list[VoxModel] = []
    if vol.size == 0:
        return models
    # occupancy per chunk cell along each axis, without a Python loop over voxels
    for cx in range(nx):
        for cy in range(ny):
            for cz in range(nz):
                x0, y0, z0 = cx * chunk, cy * chunk, cz * chunk
                sub = vol[x0 : x0 + chunk, y0 : y0 + chunk, z0 : z0 + chunk]
                occ = sub != 0
                ax = np.flatnonzero(occ.any(axis=(1, 2)))
                if ax.size == 0:
                    continue
                ay = np.flatnonzero(occ.any(axis=(0, 2)))
                az = np.flatnonzero(occ.any(axis=(0, 1)))
                crop = sub[ax[0] : ax[-1] + 1, ay[0] : ay[-1] + 1, az[0] : az[-1] + 1].copy()
                if multi:
                    nm = f"{name}_{cx}_{cy}_{cz}" if name else f"chunk_{cx}_{cy}_{cz}"
                else:
                    nm = name
                pos = (origin[0] + x0 + int(ax[0]), origin[1] + y0 + int(ay[0]), origin[2] + z0 + int(az[0]))
                models.append(VoxModel(voxels=crop, name=nm, position=pos, layer=layer))
    return models


def write_volume(
    path: str | Path,
    vol: np.ndarray,
    palette: np.ndarray,
    *,
    name: str = "",
    origin: tuple[int, int, int] = (0, 0, 0),
    chunk: int = 256,
    extra_models: list[VoxModel] | None = None,
    layer_names: dict[int, str] | None = None,
) -> None:
    """Write one volume of any size.

    The volume is cut on a regular grid of step `chunk` from vol[0, 0, 0]. Empty chunks are
    skipped. Each chunk is cropped to its occupied bounds and placed so that vol[0, 0, 0] is at
    `origin`. A volume that fits in one chunk gives a file with one model named `name`; with
    more than one grid cell, the model names are name + "_cx_cy_cz" ("chunk_cx_cy_cz" when
    `name` is empty). `extra_models` are added as they are, after the volume models.
    """
    models = volume_models(vol, name=name, origin=origin, chunk=chunk)
    if extra_models:
        models = models + list(extra_models)
    write_vox(
        path,
        VoxScene(models=models, palette=np.asarray(palette, np.uint8), layer_names=dict(layer_names or {})),
    )
