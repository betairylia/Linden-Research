"""Three facing-camera comparisons and an adverse view left outside the aim."""

from __future__ import annotations
import json
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw
import numpy as np
from linden.arbor import leaves
from linden.cambium import fibers
from linden.palette import palette
from .canopy import VIEWS, setup, responses, OUT
from .plates import INK, GREEN, PAPER, ACCENT, MUTED, write


def render(row):
    k, j = row
    tr, b = setup(k, 72)
    a = b.canvas.a
    yaw, pitch = VIEWS[j]
    for key, living, meta in responses(tr, b):
        w = fibers(living, root_scale=0.81)
        leaves(w, living, 0.93)
        w.a[:, :, :4] = 0
        np.copyto(w.a, a, where=(a != 0) & (w.a == 0))
        w.image(palette(b.plan.theme), 710, yaw, pitch, 16, mode="portrait", frame=(192, 192, 178, 444)).save(
            OUT / f"look-{k}-{key}.webp", quality=96
        )


def sheet(cases):
    data = json.loads((OUT / "checks-72.json").read_text())
    sz, pad = 468, 36
    page = Image.new("RGB", (4 * sz + 5 * pad, 342 + len(cases) * (sz + 72)), PAPER)
    d = ImageDraw.Draw(page)
    write(d, pad, 48, "L I N D E N       /       从 树 干 到 树 冠", 20, GREEN, True)
    write(d, pad, 108, "让屋顶抬起一片枝叶", 49, INK, True)
    write(
        d,
        page.width - pad,
        116,
        "抬高 72 格的作坊     /     相同树、相同屋顶、相同镜头",
        25,
        MUTED,
        False,
        "rm",
    )
    for i, name in enumerate(["原来的树", "沿屋顶修枝", "枝条回避建筑", "再让出南面的光"]):
        write(d, pad + i * (sz + pad), 200, name, 28, INK, True)
    for j, (seed, view) in enumerate(cases):
        info = data[seed - 1]
        y = 234 + j * (sz + 72)
        for i, key in enumerate(["raw", "prune", "contact", "bend"]):
            x = pad + i * (sz + pad)
            pic = Image.open(OUT / f"look-{seed}-{key}.webp").resize((sz, sz), Image.Resampling.LANCZOS)
            page.paste(pic, (x, y))
            item = info[key]
            v = item["light"][view]
            ratio = v["hidden"] / v["roof"]
            if not i:
                write(d, x + 14, y + 28, f"{seed:03}  /  " + ("正面" if view == 0 else "背面"), 20, INK, True)
            write(d, x, y + sz + 27, f"保留 {item['tips']} 个枝梢", 21, MUTED)
            write(
                d, x + sz, y + sz + 27, f"遮挡 {ratio:.1%}", 22, GREEN if ratio < 0.2 else ACCENT, True, "rm"
            )
    y = page.height - 71
    d.line([pad, y - 14, page.width - pad, y - 14], fill="#acb7b3", width=2)
    write(
        d,
        pad,
        y + 24,
        "右两列保留每一根枝条的长度和连接关系。最后一排故意走到背面，看同一次让光会不会让另一侧变暗。",
        23,
        MUTED,
    )
    page.save(OUT / "bending.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    cases = [(32, 0), (51, 0), (34, 4)]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(render, cases))
    sheet(cases)
