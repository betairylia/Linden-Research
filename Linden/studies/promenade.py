"""Three stages of the same hanging village. Cut away shell only after walking."""

from __future__ import annotations
from PIL import Image, ImageDraw
import numpy as np
from scipy.spatial import cKDTree

from .plates import write, INK, PAPER, GREEN, MUTED
from linden.volume import ROOT, Canvas, N, norm
from linden.assemble import generate, Study
from linden.palette import palette
from linden.passage import porch_test


def under(b, reach):
    """Expose a ribbon of material under the route. Also include each entire porch."""
    zone = []
    for head in b.details["heads"]:
        loc = np.indices((N, N)).transpose(1, 2, 0)
        i, j = np.nonzero(norm(loc - head["center"]) < head["radius"] + 23)
        zone.append(np.c_[i, j, np.full(len(i), head["deck"])])
    x, y, z, r = b.details["dock"]
    i, j = np.nonzero(norm(loc - [x, y]) < r + 1.0)
    zone.append(np.c_[i, j, np.full(len(i), z)])
    for e in b.details["walks"]:
        zone.append(e["xyz"])
    centerline = np.vstack(zone)
    tree = cKDTree(centerline)
    p = np.column_stack(b.canvas.a.nonzero())
    dist, _ = tree.query(p, distance_upper_bound=16.0)
    p = p[dist < 15.0]
    _, index = cKDTree(centerline[:, :2]).query(p[:, :2])
    p = p[p[:, 2] <= centerline[index, 2] + 0.74]
    w = Canvas()
    w.a[tuple(p.T)] = b.canvas.a[tuple(p.T)]
    # Remove only context left dangling by this diagnostic cut.
    ids, sizes = w.components()
    w.a[ids != sizes.argmax()] = 0
    pal = palette(b.plan.theme)
    for i in range(1, 256):
        val = pal[i, :3].mean()
        pal[i, :3] = np.array([111.0, 118.0, 119.0]) + val * 0.52
    pal[128, :3] = [250, 66, 35]
    pal[129, :3] = [95, 241, 254]
    pal[130, :3] = [255, 196, 58]
    first = np.rint(b.details["dock"][:3])
    w.oval(first + [0, 0, 2], (9, 9, 3), 130)
    for g in reach["gates"]:
        path = np.array(g["path"])
        w.tube(path + [0, 0, 2.4], 2.24, 128, False)
        last = path[-1]
        w.line(last + [0, 0, 1], last + [0, 0, 16], 3.29, 129)
        w.oval(last + [0, 0, 18], 4.58, 129)
    return w, pal


def board(seed=7, side=668):
    b = generate("calyx", seed, "pond")
    c = b.canvas
    reach = porch_test(b, records=True)
    assert all(g["reached"] for g in reach["gates"])
    f = ROOT / "plates" / "blossoms"
    p = palette(b.plan.theme)
    frames = []
    bare = generate("calyx", seed, "pond", Study(leaves=False, crops=False)).canvas.a
    bare[((bare >= 170) & (bare <= 199)) | ((bare >= 210) & (bare <= 219))] = 0
    frames.append(Canvas(bare).image(p, side * 2, 17, 19, 12, clay=True))
    frames.append(c.image(p, side * 2, 17, 19, 22, mode="portrait"))
    w, pal = under(b, reach)
    frames.append(w.image(pal, side * 2, 11, 46, 12))
    img = Image.new("RGB", (3 * side + 172, side + 398), PAPER)
    d = ImageDraw.Draw(img)
    write(d, 52, 52, f"L I N D E N     /     {seed:03}      +      花 萼", 22, GREEN, True)
    write(d, 52, 133, "一棵植物，四个门口，一条能走的路", 52, INK, True)
    titles = [
        ("枝条、楼板和两层花瓣", "先称花房的重量，再确定长茎各段的粗细。"),
        ("完整植株", "花苞、叶片和栏杆都要为通行留出空间。"),
        ("沿脚下真实的体素找路", "出发点为黄，沿红线可以走到四个蓝色门口。"),
    ]
    for j, v in enumerate(frames):
        x = 52 + j * (side + 34)
        img.paste(v.resize((side, side), Image.Resampling.LANCZOS), (x, 200))
        title, sub = titles[j]
        write(d, x, side + 244, title, 32, INK, True)
        write(d, x, side + 292, sub, 25, MUTED)
    y = side + 337
    d.line((52, y, img.width - 52, y), fill="#aac6bd", width=2)
    write(
        d,
        52,
        y + 28,
        "角色半径 3、高 18，单步高差最多 2。右图在完整场景验算后剥去上层，露出各扇门前的落脚处。",
        23,
        MUTED,
    )
    img.save(f / "paths.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    board()
