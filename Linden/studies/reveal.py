"""An orthographic flight over the two rows of voxel trees.

Every tilt is a fresh volume ray trace. Only the caption band and the
seventeen side-by-side placements are drawn in image space.
"""

from __future__ import annotations

import argparse
from itertools import repeat
import os
import subprocess
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw

from linden.volume import BUILD
from .orchard import OUT, plant, colors
from .plates import write, GREEN, INK, PAPER, MUTED

W, H = 2560, 960
TILE = 268
START = 4.0
END = 90.0
FPS = 30
NFRAMES = 212
WORK = BUILD / "reveal"


def flight(n=NFRAMES):
    # A smootherstep curve at each end lets the viewer read both poses.
    u = np.linspace(0.0, 1.0, n)
    r = u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
    pitch = START + (END - START) * r
    span = 398.0 + 64.0 * np.sin(np.radians(pitch) * 2.0) ** 1.5
    return np.c_[u * 0.0, pitch, np.tile([192, 192, 181], (len(u), 1)), span]


def render(i, track, spp=16):
    path = WORK / f"{i:02}.rgb"
    w = plant(i).paint()
    # Check the full projected occupancy in all views before tracing.
    y, z = np.nonzero((w.a > 0).any(axis=0))
    span = 0.0
    for _, angle, _, _, _, extent in track:
        a = np.radians(angle)
        highest = np.max(np.abs((y - 191.5) * np.sin(a) + (z - 180.5) * np.cos(a)))
        span = max(span, highest / extent * 2.0)
    w.track(path, colors(i), track, TILE, spp=spp, env=dict(os.environ, LINDEN_THREADS="6"), timeout=600)
    assert path.stat().st_size == TILE**2 * 3 * len(track)
    return float(span)


def plate(panels, pos, angle):
    out = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(out)
    x0 = (W - 9 * TILE) // 2
    write(d, x0, 62, "L I N D E N    /    T R E E   S T U D I E S", 25, GREEN, True)
    write(d, x0, 143, "十七棵树", 60, INK, True)
    write(d, x0 + 320, 150, "沿着树干向上看，再飞过树梢。", 31, MUTED)
    x1 = W - x0
    write(d, x1, 131, f"{angle:04.1f}°", 60, GREEN, True, "rm")
    scale = 543
    start = x1 - 812
    line = "#b3c7bf"
    d.line((start, 132, start + scale, 132), fill=line, width=3)
    d.line((start, 132, start + scale * angle / 90.0, 132), fill=GREEN, width=4)
    for k in range(7):
        x = start + scale * k / 6.0
        d.line((x, 121, x, 143), fill=GREEN if k * 15 <= angle else line, width=3)
    x = start + scale * angle / 90.0
    d.ellipse((x - 12, 120, x + 12, 144), fill="#e47b46")
    write(d, start, 87, "平视", 22, MUTED, False, "mm")
    write(d, start + scale, 87, "俯视", 22, MUTED, False, "mm")
    for j, array in enumerate(panels):
        origin = x0 if j < 9 else x0 + TILE // 2
        col = j if j < 9 else j - 9
        out.paste(Image.fromarray(array[pos]), (origin + TILE * col, 222 if j < 9 else 526))
    d.line((x0, H - 103, W - x0, H - 103), fill=line, width=2)
    write(d, x0, H - 55, "生长条件", 29, GREEN, True)
    write(d, x0 + 184, H - 55, "共用一套分枝规则。平视时让树冠舒展开，俯视时让它们排成字。", 29, INK)
    write(d, W - x0, H - 55, "TINKALUNE     /     01", 25, GREEN, True, "rm")
    return out


def main(draft=False, workers=4, spp=16):
    WORK.mkdir(exist_ok=True)
    source = flight(5 if draft else NFRAMES)
    with ProcessPoolExecutor(workers) as pool:
        maxima = list(pool.map(render, range(17), repeat(source), repeat(spp)))
    arrays = [
        np.memmap(WORK / f"{i:02}.rgb", np.uint8, "r", shape=(len(source), TILE, TILE, 3)) for i in range(17)
    ]
    if draft:
        for i, row in enumerate(source):
            plate(arrays, i, row[1]).save(WORK / f"draft{i}.jpg", quality=96)
        print("frame coverage", max(maxima))
        return
    assert max(maxima) < 0.988
    filename = OUT / "from-below.mp4"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=in_range=full:out_color_matrix=bt709:out_range=tv",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "slow",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        str(filename),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0
    for i, q in enumerate(source):
        frame = plate(arrays, i, q[1])
        if i in [0, NFRAMES // 2, NFRAMES - 1]:
            frame.save(OUT / f"view-{i}.jpg", quality=95, subsampling=0)
        packed = frame.tobytes()
        for _ in range(49 if i == 0 else 94 if i == len(source) - 1 else 1):
            proc.stdin.write(packed)
            count += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    result = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", filename])
    )
    stream = result["streams"][0]
    assert int(stream["nb_frames"]) == count
    log = dict(
        frames=count,
        tilts=len(source),
        camera=source.round(4).tolist(),
        fps=FPS,
        panel=TILE,
        width=stream["width"],
        height=stream["height"],
        duration=stream["duration"],
        coverage=max(maxima),
    )
    (OUT / "flight.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(log["duration"], count, filename)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--spp", type=int, default=16)
    main(**vars(ap.parse_args()))
