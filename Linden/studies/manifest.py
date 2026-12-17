"""Bundle calibrated views of the freight pier with the signed load experiment."""

import argparse
import base64
import json
from io import BytesIO

import numpy as np
from PIL import Image

from linden.palette import palette
from linden.port.freight import choices, package
from linden.volume import BUILD, ROOT
from linden.world import World

from .ports import serialize
from .trim import stage
from .weather import pulls

RAW = BUILD / "freight"
SEEDS = [103, 124, 131, 126]
INCLINE = np.rad2deg(np.arcsin(0.90))
RATIO = 10
SIDE = 1600
THEME = [(52, "135067"), (56, "24a2b5"), (44, "ffce62"), (46, "f5bd54"), (58, "6addd8")]


def data_uri(a, form="webp", quality=92):
    with BytesIO() as stream:
        a.save(stream, format=form, quality=quality, method=5)
        return "data:image/" + form + ";base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def model(h):
    chart = {}
    row = choices(h.host, pulls, chart=chart)
    # A compact response table, including the worst-case diagram for each
    # distinct placement. Numeric scores remain separate from display colors.
    q = chart["stress"]
    scale = np.rint(np.clip((np.log2(np.maximum(1e-6, q)) + 5) / 7, 0, 1) * 255).astype("u1")
    keys = {}
    for pair, key in zip(chart["locations"], chart["position"]):
        a, b = [int(y + 84 + 33 * (x > 0)) for x, y in pair]
        keys[min(a, b) * 66 + max(a, b)] = int(key)
    presets = {}
    for k, info in row["loads"].items():
        presets[k] = [int(y + 84 + 33 * (x > 0)) for x, y in info["positions"]]
    return dict(
        keys=keys,
        presets=presets,
        count=q.shape[-1],
        peak=chart["peak"].round(6),
        at=chart["effective"].round(3),
        cases=scale.shape[0],
        response=base64.b64encode(scale.tobytes()).decode("ascii"),
    )


def technical(h):
    host = h.host
    t = h.terminal
    w = World(t.route.space)
    t.hall.install(w, t.pivot)
    t.dock.install(w)
    host.attach(w)
    # Bare limbs in front of a neutral, still recognizable station.
    for i, a in enumerate(w.banks):
        l = 63 + 0.51 * a[:, :3].mean(1)
        b = a.copy()
        b[:, :3] = np.clip(np.c_[l * 0.97, l * 1.14, l * 1.09] + 18, 0, 255)
        w.banks[i] = b
    bank = w.add(palette("dawn"))
    n = len(host.net.links)
    if n > 254:
        raise ValueError("too many edges")
    host.frame.ink(host.design.radius, tint=np.arange(n) + 1, roots=False).draw(w, bank)
    yaw = 80
    x1 = t.points[0, 1]
    x2 = t.pivot[1]
    depth = x2 - x1
    z0 = t.route.spindle[2]
    center = np.array([np.mean(t.points[:, 0]), x1 + depth * 0.5, z0 * 0.59])
    size = (928, 510)
    camera = (yaw, -7)
    frame = (*center, max(z0 * 1.14, 310))
    raw = np.asarray(w.image(*camera, size=size, spp=1, frame=frame, mode="identity"))
    tags = np.where(raw[:, :, 1] == bank, raw[:, :, 0], 0).astype("u1")
    for tile in w.tiles.values():
        tile[(tile >> 8) == bank] = 256 * bank + 25
    w.banks[bank][25, :3] = 255
    paint = w.image(*camera, size=size, spp=11, frame=frame, mode="matte")
    paint.putalpha(Image.fromarray(((raw[:, :, 0] > 0) * 255).astype("u1")))
    return data_uri(paint, quality=92), data_uri(Image.fromarray(tags), "png")


def crate_atlas(w, terminal, seed):
    """Trace each individual packing location at its actual point and lighting."""
    o = terminal.pivot
    table = palette("lagoon")
    for i, c in THEME:
        table[i, :3] = list(bytes.fromhex(c))
    bank = w.add(table)
    dims = (568, 352)
    mask = World(128)
    mask.add(table)
    center = np.array([64, 64, 20])
    items = []
    for x in [-18, 18]:
        p, _ = package(x, 0)
        mask.stamp(p.a, p.low + center)
        i = np.argwhere(p.a)
        items.append((i + p.low, p.a[tuple(i.T)].astype("u2") + bank * 256))
    ident = mask.image(
        0,
        INCLINE,
        size=(dims[0] * 3, dims[1] * 3),
        frame=(*(center + 0.5), dims[1] / RATIO),
        spp=1,
        mode="identity",
    )
    alpha = (np.asarray(ident)[:, :, 0] > 0).astype("u1")
    alpha = np.rint(alpha.reshape(dims[1], 3, dims[0], 3).mean((1, 3)) * 255).astype("u1")
    points = np.vstack([xy for xy, _ in items])
    ink = np.concatenate([v for _, v in items])
    ys = np.arange(-84, -51)
    path = RAW / f"sprites-{seed}.rgb"
    shots = np.array([[0, INCLINE, *(o + 0.5 + [0, y, 0]), dims[1] / RATIO] for y in ys])

    def edits():
        for y in ys:
            m = points + o + [0, y, 0]
            if np.any(w.sample(m)):
                raise ValueError("Sprite overlaps environment")
            yield m, ink

    w.track(path, shots, size=dims, spp=11, poses=edits(), mode="sun")
    view = np.memmap(path, "u1", "r", shape=(len(ys), dims[1], dims[0], 3))
    sheet = Image.new("RGBA", (168 * 11, 268 * 6))
    for i, photo in enumerate(view):
        pic = Image.fromarray(np.asarray(photo))
        pic.putalpha(Image.fromarray(alpha))
        for side in [0, 1]:
            j = i + 33 * side
            x = dims[0] // 2 + (-180, 180)[side]
            box = (x - 84, 12, x + 84, 280)
            sheet.paste(pic.crop(box), (j % 11 * 168, j // 11 * 268))
    return data_uri(sheet, quality=88)


def prepare(seed, h=None):
    RAW.mkdir(exist_ok=True, parents=True)
    if h is None:
        h = stage(seed)[0]
    result = model(h)
    t = h.terminal
    w = h.stage.copy()
    t.dock.arrive(w, t=0.77)
    t.lift.put(w, t.lift.span)
    c = t.pivot + [0.5, -46.5, 0.5]
    picture = w.image(0, INCLINE, size=(SIDE, SIDE), spp=18, mode="sun", frame=(*c, SIDE / RATIO))
    picture.save(RAW / f"base{seed}.jpg", quality=91)
    sky = w.image(47, 12, size=(920, 810), spp=10, mode="sun")
    print(seed, "scenery", flush=True)
    face, tag = technical(h)
    print(seed, "anatomy", flush=True)
    sprites = crate_atlas(w, t, seed)
    result.update(
        seed=seed,
        art=data_uri(picture, quality=95),
        thumbnail=data_uri(sky, quality=91),
        wood=face,
        ids=tag,
        sprites=sprites,
    )
    (RAW / f"{seed}.json").write_text(json.dumps(result, default=serialize, separators=(",", ":")))
    print(seed, "ready", flush=True)


def build(seeds):
    views = [json.loads((RAW / f"{seed}.json").read_text()) for seed in seeds]
    home = ROOT / "freight"
    template = (home / "template.html").read_text(encoding="utf-8")
    page = template.replace("%CSS%", (home / "manifest.css").read_text(encoding="utf-8"))
    page = page.replace("%JS%", (home / "manifest.js").read_text(encoding="utf-8"))
    page = page.replace("%CASES%", json.dumps(views, separators=(",", ":")))
    (ROOT / "Freight.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--render", type=int, nargs="+")
    arg.add_argument("--build", action="store_true")
    args = arg.parse_args()
    for seed in args.render or []:
        prepare(seed)
    if args.build:
        build(SEEDS)
