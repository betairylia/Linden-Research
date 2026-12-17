"""From quay to cabin, in one continuous simulation of harbour 003."""

import argparse
import json
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw

from linden.boarding import cruise
from linden.palette import palette
from linden.port.harbor import Harbor
from linden.port.ticket import paper
from linden.port.travel import Trip, accelerate, ease
from linden.traveller import costume
from linden.volume import BUILD
from linden.world import eye

from .concourse import OUT
from .film import inspect, writer
from .ports import options

DURATION = 50.5
WORK = BUILD / "departure"
FILM = OUT / "the-koi.mp4"


def vantage(trip, passage, t, voyage):
    """Return lens, followed by whether to include the walking figure."""
    p, look, gait = trip.at(t)
    deck = p + 0.5
    if t < 4:
        u = t / 4
        boat = passage.pose(voyage)[0][0]
        return (50 - 19 * u, 4 + 5 * u, *(boat + [0, 0, 34]), 117 + 26 * u), True
    if t < 8:
        u = (t - 4) / 4
        return (36 - 24 * u, 18 - 10 * u, *(deck + [0, 5 - 4 * u, 12]), 83 - 12 * u), True
    if t < 13.4:
        u = (t - 8) / 5.4
        return (12 - 25 * u, 8 + 10 * u, *(deck + [0, 1 - u, 12 + 3 * u]), 71 + 44 * u), True
    head = deck + [0, 0, 16.2]
    if t < 18.6:
        w = ease(t, 15.44, 17.59)
        v = np.deg2rad(39 * ease(t, 14.26, 16.25) + 89 * ease(t, 16.03, 17.31))
        return eye(
            head,
            head + [np.sin(v) * 12, np.cos(v) * 12, 2.33 - 3.46 * w + 1.36 * ease(t, 17.3, 17.85)],
            65 - 11 * ease(t, 16.23, 17.78),
        ), False
    if t < 22.25:
        u = (t - 18.6) / (22.25 - 18.6)
        a = np.deg2rad(34 + 19 * ease(u, 0.24, 0.72) - 44 * ease(u, 0.72, 1.16))
        return eye(head, head + [20 * np.sin(a), 20 * np.cos(a), 3.8], 63), False
    if t < 27.22:
        a = trip.dock(t)[0]
        u = (t - 22.25) / (27.22 - 22.25)
        return (69 - 24 * u, 10 + 7 * u, 874, 987 + 120 * (1 - a), 440, 521 - 16 * u), True
    if t < 30.63:
        u = (t - 27.22) / (30.63 - 27.22)
        return (104 - 31 * u, 14 + 12 * u, 880, 895, 335 - 15 * u, 158 - 36 * u), True
    if t < 34.31:
        return eye(head, head + [0, 20, 2.0], 62), False
    if t < 36.95:
        u = (t - 34.31) / (36.95 - 34.31)
        return eye(deck + [14 - 24 * u, -23, 30 + 2 * u], deck + [0, 9, 9.5], 52), True
    if t < 39.88:
        u = (t - 36.95) / (39.88 - 36.95)
        return eye(head, head + [-2 * ease(u, 0.28, 0.91), 15, 3 - 8.5 * ease(u, 0.24, 0.94)], 60), False
    if t < 43.58:
        u = (t - 39.88) / (43.58 - 39.88)
        return (73 - 24 * u, 12 + 6 * u, 852, 870, 338, 188 + 125 * u), True
    u = (t - 43.58) / (DURATION - 43.58)
    q = ease(u, 0.0, 1.0)
    return (47 - 19 * q, 9 + 6 * u, 837, 827 + 130 * q, 376 - 20 * q, 641 + 263 * q), True


def preview(path, frames, times):
    w, h = frames.shape[2], frames.shape[1]
    n = 4
    a = Image.new("RGB", (w * n, (h + 21) * ((len(times) + n - 1) // n)), (25, 28, 35))
    d = ImageDraw.Draw(a)
    for j, (t, q) in enumerate(zip(times, frames)):
        x, y = j % n * w, j // n * (h + 21)
        a.paste(Image.fromarray(np.asarray(q)), (x, y))
        d.text((x + 12, y + h + 2), f"{t:.2f}", fill="white")
    a.save(path, quality=94, subsampling=0)


def animate(h, trip, times):
    t = h.terminal
    s = h.site
    w = h.stage.copy()
    t.dock.install(w)
    actors, edits = cruise(t.dock, w, *trip.dock(times))
    boat_t = 0.515 + 0.38 * accelerate(times, -0.84, 5.65, 1.35)
    actors.append(s.passage.actor(w, boat_t, s.mast))
    if np.any((times < 18.6) | (times >= 38.14)):
        actors.append(paper(w, t, times, trip))
    bank = w.add(palette(t.route.theme))
    shots = [vantage(trip, s.passage, k, b) for k, b in zip(times, boat_t)]
    camera = np.array([[*coords, k] for (coords, _), k in zip(shots, times)])

    def poses():
        for (p, c), k, (_, show) in zip(edits, times, shots, strict=True):
            xyz, ink = t.lift.pose(trip.car(k))
            if show:
                g, v = costume(*trip.at(k))
                xyz = np.vstack([xyz, g])
                ink = np.r_[ink, v]
            yield np.vstack([p, xyz]), np.r_[c, ink.astype("u2") + 256 * bank]

    return w, camera, actors, poses()


def frames(h, trip, times, *, size, spp, mood="sun", part="draft"):
    path = WORK / (part + ".rgb")
    w, camera, actors, poses = animate(h, trip, times)
    w.track(path, camera, size=size, spp=spp, mode=mood, poses=poses, actors=actors)
    return np.memmap(path, mode="r", dtype="u1", shape=(len(times), size[1], size[0], 3))


def screening(h, trip, times=None, mood="sun"):
    WORK.mkdir(exist_ok=True, parents=True)
    if not times:
        times = [
            0,
            1.4,
            2.8,
            3.95,
            4.01,
            5.4,
            6.54,
            7.97,
            8.03,
            10,
            11.25,
            13.34,
            13.41,
            14.48,
            15.25,
            16.33,
            17.3,
            18.56,
            18.65,
            19.9,
            20.91,
            21.84,
            22.23,
            22.26,
            23.72,
            25.23,
            27.2,
            27.24,
            28.54,
            29.48,
            30.6,
            30.66,
            31.47,
            32.92,
            34.27,
            34.33,
            35.5,
            36.92,
            36.96,
            37.9,
            38.61,
            39.8,
            39.89,
            40.86,
            41.92,
            43.54,
            43.61,
            45.7,
            47.8,
            50.47,
        ]
    times = np.array(times)
    for i in range(0, len(times), 16):
        q = times[i : i + 16]
        pic = frames(h, trip, q, size=(448, 252), spp=4, mood=mood)
        preview(WORK / f"check{i // 16}.jpg", pic, q)
        del pic
        print("check", i, flush=True)


def movie(h, trip, width=1920, spp=12, fps=30, resume=False, **kwargs):
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    size = width, width * 9 // 16
    times = np.arange(round(DURATION * fps)) / fps
    length = 45
    start = monotonic()
    with writer(FILM, *size, fps, 15) as stream:
        for j in range(0, len(times), length):
            q = times[j : j + length]
            part = f"sun-{width}-{spp}-{fps}-{j:05d}"
            fname = WORK / (part + ".rgb")
            total = len(q) * size[0] * size[1] * 3
            if resume and fname.exists() and fname.stat().st_size == total:
                pic = np.memmap(fname, mode="r", dtype="u1", shape=(len(q), size[1], size[0], 3))
            else:
                pic = frames(h, trip, q, size=size, spp=spp, part=part, **kwargs)
            for k in pic:
                stream.write(k.tobytes())
            del k, pic
            print("frames", j + len(q), "/", len(times), round(monotonic() - start, 2), flush=True)
    verify = inspect(FILM, len(times))
    (OUT / "journey.json").write_text(
        json.dumps(dict(verify=verify, spp=spp, steps=[x.length for a, b, x in trip.steps]), indent=2)
    )
    print(verify, flush=True)


def main(finish, times, width, spp, resume):
    h = Harbor.build(3, *options(3))
    trip = Trip(h)
    if finish:
        movie(h, trip, width=width, spp=spp, resume=resume)
    else:
        screening(h, trip, times)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--finish", action="store_true")
    arg.add_argument("--times", type=float, nargs="+")
    arg.add_argument("--width", type=int, default=1920)
    arg.add_argument("--spp", type=int, default=12)
    arg.add_argument("--resume", action="store_true", help="Reuse completed blocks from this same revision")
    main(**vars(arg.parse_args()))
