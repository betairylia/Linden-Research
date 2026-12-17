"""A crossing performed by a voxel actor and a moving car in the measured harbour."""

from __future__ import annotations

import json
import argparse

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from linden.citadel import settlement
from linden.ferry import Ferry
from linden.landmarks import instrument
from linden.palette import palette
from linden.volume import Canvas
from linden.traveller import walker
from linden.volume import BUILD
from .film import frames, writer, inspect
from .ride import OUT

SEED = 15
FPS = 30


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def cycle(f, cross, times):
    # Hard cuts at boarding and at arrival. Long intervals kept at each
    # end of the stroke make it possible to board or leave on a stopped car.
    low, high = f.low, f.high
    travel = ease((times - 5.1) / 4.75)
    heights = np.rint(low + travel * (high - low)).astype(int)
    positions = []
    aim = []
    stride = []
    for t, h in zip(times, heights):
        if t < 4.6 or t >= 10.35:
            board = t < 4.6
            pts = cross.lower if board else cross.upper
            n = len(pts) - 1
            d = (t - 2.97) / 1.55 if board else (t - 10.53) / 4.5
            u = 0.64 * np.clip(d, 0, 1) + 0.36 * ease(d)
            k = round(n * u)
            at = pts[k]
            target = pts[min(n, k + 6)] - pts[max(0, k - 6)]
            step = k if k > 0 and k < n else None
        else:
            at = np.array([*f.cabin, h])
            # The visitor turns to look back over the water.
            theta = np.pi * (ease((t - 4.58) / 0.82) - ease((t - 9.49) / 0.8))
            target = [np.sin(theta), np.cos(theta)]
            step = None
        positions.append(at)
        aim.append(np.asarray(target, float)[:2])
        stride.append(step)
    camera = []
    deck = PchipInterpolator(
        [2.7, 4.8, 6.9, 8.35, 10.3],
        [
            [26, 24, 110, 60, 13, 102],
            [8, 13, 98, 69, 20, 93],
            [-10, 9, 93, 69, 24, 154],
            [-19, 15, 95, 69, 1, 131],
            [-28, 20, 102, 72, 5, 115],
        ],
    )
    for t, travelled in zip(times, travel):
        if t < 2.7:
            u = t / 2.7
            lens = [-24 + 19 * u, 20 - u * 6, 188 - 11 * u, 189 - 12 * u, 158 - 2 * u, 461 - 36 * u]
        elif t < 10.75:
            lens = deck(min(10.3, t))
            lens[4] += low + (high - low) * travelled
        elif t < 15.42:
            phase = (t - 10.75) / 4.67
            u = ease(phase)
            turn = 0.64 * phase + 0.36 * u
            lens = [-135 + 104 * turn, 34 + 18 * u, 103 - 16 * u, 79 + 59 * u, 146 + 2 * u, 97 - 8 * u]
        else:
            u = ease((t - 15.42) / 3.91)
            lens = [30.0 - 22 * u, 14.0 + 3 * u, 279 - 90 * u, 244 - 58 * u, 300 - 139 * u, 140 + 295 * u]
        camera.append([*lens, t])
    return dict(
        camera=np.array(camera),
        height=heights,
        position=np.array(positions),
        aim=np.array(aim),
        stride=stride,
    )


def make(draft=False, width=1280, spp=12):
    OUT.mkdir(exist_ok=True)
    b = settlement(SEED)
    f = Ferry(b)
    cross = f.plan(prefer_center=True)
    assert cross.complete and f.seats()
    if draft:
        times = np.array(
            [
                0.1,
                2.65,
                2.7,
                3.8,
                4.8,
                5.75,
                6.5,
                7.4,
                8.3,
                9.0,
                10.70,
                10.76,
                11.15,
                12.0,
                13.55,
                14.35,
                15.4,
                15.46,
                16.2,
                19.23,
            ]
        )
    else:
        times = np.arange(19.43 * FPS) / FPS
    data = cycle(f, cross, times)
    world = f.fixed
    pal = palette(b.plan.theme)
    moving = Canvas()
    spec = b.details["instruments"][0]
    center, h, *_ = spec
    x, y = np.rint(center).astype(int)
    window = np.s_[x - 38 : x + 39, y - 38 : y + 39, h - 6 : h + 84]
    address = np.ravel_multi_index(np.ogrid[window], moving.a.shape)
    instrument(moving, *spec)
    region = moving.a[window]
    # Preserve the plinth under the dial. Only its open sky changes.
    remove = (region > 0) & (np.arange(region.shape[2]) >= 29)
    world.a[window][remove] = 0

    def dial(time):
        region.fill(0)
        instrument(moving, *spec, clock=time)
        actual = (region > 0) & (np.arange(region.shape[2]) >= 29)
        return address[actual], region[actual]

    # The traveller uses the six bright coat swatches within the ordinary
    # furniture palette so the entire shot can be re-rendered as voxels.
    def pose(i):
        passenger = walker(data["position"][i], data["aim"][i], data["stride"][i])
        mobile = f.pose(data["height"][i])
        if world.a.ravel()[passenger[0]].any() or np.isin(passenger[0], mobile[0]).any():
            raise ValueError(f"Contact at {i}")
        return tuple(np.concatenate(piece) for piece in zip(mobile, passenger, dial(times[i])))

    size = (width, width * 9 // 16)
    stream = frames(world, pal, data["camera"], size, spp, pose, key="quay", block=24)
    if draft:
        for i, a in enumerate(stream):
            Image.fromarray(a).save(BUILD / f"deck{i:02}.png")
        return
    path = OUT / "to-the-stars.mp4"
    with writer(path, *size, FPS, 15) as pipe:
        for i, a in enumerate(stream):
            pipe.write(a.tobytes())
            if i in (0, 104, 198, 231, 284, 385, 446, 575):
                Image.fromarray(a).save(OUT / f"boarding{i:03}.webp", quality=95)
    report = inspect(path, len(times))
    report.update(
        seed=SEED,
        low=f.low,
        high=f.high,
        approach=cross.record(),
        cameras=data["camera"].round(4).tolist(),
        height=data["height"].tolist(),
        feet=data["position"].tolist(),
    )
    (OUT / "trip.json").write_text(json.dumps(report, separators=(",", ":")))
    print(report["duration"], report["nb_frames"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--spp", type=int, default=12)
    ap.add_argument("--draft", action="store_true")
    make(**vars(ap.parse_args()))
