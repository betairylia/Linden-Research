"""Extract an independently drawable windmill from a saved promenade city.

Run python -m studies.rotorpack [seed ...]. The patch contains unsigned little
endian 16-bit rows (x, y, z, wheel material, material on the fixed building).
"""

import argparse
import json
import struct

import numpy as np

from linden.city.drive import polar
from linden.city.windmill import Wind
from linden.ink import Pens
from linden.volume import BUILD, ROOT
from linden.world import BRICK, BYTES, TILE

OUT = BUILD / "rotors"


def sample(path, xyz):
    """Look up the requested bricks without materialising the whole city."""
    with path.open("rb") as stream:
        magic, size, banks, count = struct.unpack("<4sIII", stream.read(16))
    if magic != b"LND2" or not count:
        raise ValueError("Not a Linden city")
    bricks = np.memmap(path, mode="r", offset=16 + 1024 * banks, dtype=BYTES, shape=count)
    side, along = size // BRICK, TILE // BRICK

    def order(keys):
        # World.blocks() emits sorted tiles and then sorted local bricks.
        # The stored keys encode absolute brick coordinates in XYZ order.
        x, y, z = keys // side**2, keys // side % side, keys % side
        m = side // along
        tile = (x // along * m + y // along) * m + z // along
        slot = (x % along * along + y % along) * along + z % along
        return tile * along**3 + slot

    request = np.ravel_multi_index((xyz // BRICK).T, (side,) * 3)
    keys, inverse = np.unique(request, return_inverse=True)
    goal = order(keys)
    lo, hi = np.zeros_like(goal), np.full_like(goal, count)
    while (lo < hi).any():
        mid = (lo + hi) // 2
        lower = (lo < hi) & (order(bricks["key"][np.minimum(count - 1, mid)]) < goal)
        lo = np.where(lower, mid + 1, lo)
        hi = np.where(lower, hi, mid)
    hit = (lo < count) & (bricks["key"][np.minimum(count - 1, lo)] == keys)
    keep = hit[inverse]
    vals = np.zeros(len(xyz), dtype="<u2")
    vals[keep] = bricks["cells"][(lo[inverse[keep]], *(xyz[keep] % BRICK).T)]
    return vals


def axle(work, xyz, wind):
    """Replay the fixed axle strokes from windmill.mint in building coordinates."""
    local = wind.hub - work["center"]
    origin = np.array([0.0, 0.0, local[2]])
    pen = Pens()
    pen.line(origin, local, 6.6, 43)
    pen.line(origin - [0, 0, 10], local - 9.0 * wind.axis, 2.24, 104)
    for scale in (0.79, 1.03, 1.29):
        pen.oval(origin + work["facts"]["radius"] * scale * wind.axis, 8.66, 104)
    shaft = pen.finish()
    q = xyz - work["center"] - shaft.low
    inside = ((q >= 0) & (q < shaft.a.shape)).all(axis=1)
    result = np.zeros(len(q), dtype="<u2")
    result[inside] = shaft.a[tuple(q[inside].T)]
    result[result != 0] += 256 * work["bank"]
    return result


def pack(seed):
    src = ROOT / "plates" / "city" / "promenade" / f"{seed:03}" / "record.json"
    record = json.loads(src.read_text(encoding="utf-8"))
    (work,) = (w for w in record["works"] if w["facts"]["kind"] == "Mint")
    motion = work["facts"]["motion"].copy()
    motion["hub"] = np.add(work["center"], motion["hub"])
    motion["axis"] = np.array(motion["axis"])
    wind = Wind(**motion)
    wheel = wind.wheel().finish()
    active = np.argwhere(wheel.a)
    xyz = active + wheel.low
    old = sample(BUILD / f"promenade-{seed}.lnd", xyz)
    expected = 256 * work["bank"] + wheel.a[tuple(active.T)].astype("<u2")
    if not np.array_equal(old, expected):
        raise ValueError(f"{seed}: {np.count_nonzero(old != expected)} unexpected wheel materials")
    restored = axle(work, xyz, wind)
    fixed = BUILD / f"promenade-{seed}-fixed.lnd"
    if fixed.exists():
        control = sample(fixed, xyz)
        if not np.array_equal(restored, control):
            raise ValueError(f"{seed}: {np.count_nonzero(restored != control)} axle discrepancies")
    audit = record["drive"]
    contacts = int(np.count_nonzero(restored))
    if contacts != audit["axle"] or len(xyz) != audit["material"]:
        raise ValueError("Rotor size changed")
    radius, depth = polar(xyz, wind)
    diagonal = np.sqrt(3.0)
    extent = [
        radius[restored != 0].max(),
        radius.max() + diagonal,
        depth[radius + diagonal > 21.5].max() + diagonal,
    ]
    original = [audit["axle_radius"], audit["outer_radius"], audit["half_depth"]]
    if not np.allclose(extent, original, atol=1e-9, rtol=0) or not np.isclose(np.linalg.norm(wind.axis), 1):
        raise ValueError("Changed radius, depth or axis")
    # actors.Body.path treats the pivot as a sample index and adds half a
    # voxel before rotation. Use that same continuous origin for the GPU.
    meta = dict(
        hub=(wind.hub + 0.5).tolist(),
        axis=wind.axis.tolist(),
        n=len(xyz),
        axle=contacts,
        radius=wind.radius,
        blades=wind.blades,
        bank=work["bank"],
    )
    OUT.mkdir(exist_ok=True)
    np.column_stack((xyz, old, restored)).astype("<u2").tofile(OUT / f"{seed}.bin")
    (OUT / f"{seed}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{seed:03}  wheel {len(xyz)}  shaft {contacts}  fixed control {fixed.exists()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="*", default=[2, 6, 8, 12, 42, 211])
    for number in parser.parse_args().seeds:
        pack(number)
