"""Shared light rays, the three growth policies, and matched-volume controls."""

import json
from PIL import Image, ImageDraw
import numpy as np
from .plates import PLATES, PAPER, INK, GREEN, MUTED, ACCENT, frame, write

METHODS = ("free", "near", "outlook")
LABELS = ("仅避开通路", "窗边留空", "再留出向外的视野")
ROOT = PLATES / "vines"


def report():
    rows = json.loads((ROOT / "light.json").read_text())
    stats = {}
    for policy in METHODS:
        info = [r[policy] for r in rows]
        answer = dict(
            volume=sum(s["spread"] for s in info),
            realized=sum(s["realized"] for s in info),
            target=sum(s["goals"] for s in info),
            passages=sum(sum(s.get("access", [])) for s in info),
        )
        for setname in ("light", "same_volume"):
            shots = np.array(
                [[sum(v[k] for v in s[setname]) for k in ("light", "eclipsed", "ivy")] for s in info]
            )
            light, loss, screen = shots.sum(0)
            answer[setname] = dict(
                lights=int(light),
                blocked=int(loss),
                ivy_pixels=int(screen),
                occlusion=round(float(loss / light), 6),
                each=np.round(shots[:, 1] / shots[:, 0], 6).tolist(),
            )
        stats[policy] = answer
    stats["equal"] = sum(r["matched"] for r in rows)
    for field in ("light", "same_volume"):
        for m in METHODS[:2]:
            x = np.array(stats[m][field]["each"])
            y = np.array(stats["outlook"][field]["each"])
            stats["outlook"][field][f"better_than_{m}"] = int(np.sum(y < x))
    (ROOT / "summary.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return rows, stats


def write_page():
    rows, stats = report()
    w = 443
    width = (w + 15) * 4 + 90
    page = Image.new("RGB", (width, 2510), PAPER)
    draw = ImageDraw.Draw(page)
    write(draw, 54, 49, "L I N D E N     /     0 3        +        贴 面 生 长", 23, GREEN, True)
    write(draw, 53, 113, "让藤蔓绕开窗，再给窗前留一点光", 55, INK, True)
    write(
        draw,
        54,
        173,
        "每行用同一组根和目标。留出的视野沿窗口朝外延伸，种植时能同时看见树皮、屋檐、岩面和路。",
        25,
        MUTED,
    )
    for x, title in enumerate(("原景", *LABELS)):
        write(draw, 53 + (w + 15) * x, 239, title, 29, GREEN, True)
    for j, (name, k) in enumerate([("delta", 2), ("span", 2), ("perch", 1), ("crag", 1)]):
        y = 276 + j * (w + 16)
        for i, policy in enumerate(("host", *METHODS)):
            x = 53 + (w + 15) * i
            frame(page, ROOT / f"{name}-{k}-{policy}.webp", (x, y), (w, w))
    y = 2164
    write(draw, 53, y, "原本可见的灯光中，有多少被藤遮住", 31, INK, True)
    write(draw, 54, y + 46, "48 景合计，三个视角。下排把每座场景内的三种藤修剪到相同体积。", 23, MUTED)
    for j, (key, title) in enumerate([("light", "自由长到终点"), ("same_volume", "每景等量修剪")]):
        h = y + 124 + j * 70
        write(draw, 54, h, title, 26, INK, True)
        for i, policy in enumerate(METHODS):
            val = stats[policy][key]["occlusion"]
            x = 53 + (w + 15) * (i + 1)
            draw.rectangle((x, h - 8, x + 274, h + 9), fill="#dadcd2")
            draw.rectangle(
                (x, h - 8, x + min(274, 274 * val / 0.25), h + 9), fill=[ACCENT, "#d28d3b", GREEN][i]
            )
            write(draw, x + 298, h, f"{100 * val:.1f}%", 31, INK, True)
    draw.line((54, 2423, width - 51, 2423), fill="#b7c0b8", width=2)
    write(
        draw,
        54,
        2461,
        "上图显示修剪前的结果。光线只追到第一个可见体素，计算发光窗格和灯具的遮挡比例，不等同于房间内的照度。",
        22,
        MUTED,
    )
    page.save(PLATES / "windows.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    write_page()
