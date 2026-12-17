"""Paired comparisons. Seeds, not the pairs they share, are the sampling units."""

from __future__ import annotations
from itertools import combinations
import json
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw

from linden.design import CORE_METHODS
from linden.measure import symmetries, gap
from .plates import PLATES, write, frame, PAPER, GREEN, INK, MUTED, ACCENT

NAMES = ["分枝", "围院", "等高线", "跨桥"]
OLD = [
    "模块邻接",
    "分割文法",
    "房间图",
    "局部改写",
    "拼接件",
    "空间殖民",
    "随机搜索",
    "样例缝合",
    "双网格",
    "约束求解",
]


def packed_gaps(views):
    """Byte version of linden.measure.gap. Check against the reference for each run."""
    lut = np.array([k.bit_count() for k in range(256)], np.uint8)
    pairs = np.array(list(combinations(range(len(views)), 2)))
    all_views = np.packbits(views.reshape(*views.shape[:2], -1), axis=-1)
    counts = views.sum(axis=(2, 3), dtype=np.int32)
    result = np.ones(len(pairs))
    for j in range(8):
        remap = np.array([list(symmetries(a))[j] for a in views])
        packed = np.packbits(remap.reshape(*views.shape[:2], -1), axis=-1)
        c = remap.sum(axis=(2, 3), dtype=np.int32)
        for start in range(0, len(pairs), 200):
            i, k = pairs[start : start + 200].T
            shared = all_views[i] & packed[k]
            overlap = lut[shared].sum(axis=-1, dtype=np.int32)
            union = counts[i] + c[k] - overlap
            distance = 1 - np.mean(overlap / np.maximum(1, union), axis=1)
            block = result[start : start + len(i)]
            np.minimum(block, distance, out=block)
    for idx in (0, len(result) // 2, -1):
        u, v = pairs[idx]
        assert abs(gap(views[u], views[v]) - result[idx]) < 1e-9
    return result


def stats(values):
    q = np.percentile(values, [10, 50, 90])
    return dict(
        pairs=len(values), p10=round(float(q[0]), 5), median=round(float(q[1]), 5), p90=round(float(q[2]), 5)
    )


def first24(m, phase):
    row = json.loads((PLATES / phase / (m + ".json")).read_text())
    return np.array(row["pairs" if phase == "first" else "first24"])


def compute():
    archive = json.loads((PLATES / "archive" / "measure.json").read_text())
    out = dict(archive={k: stats(v["gaps"]) for k, v in archive.items()})
    for m in CORE_METHODS:
        result = out[m] = {}
        for phase in ("first", "spread", "shapes", "cores"):
            row = json.loads((PLATES / phase / (m + ".json")).read_text())
            data = np.load(PLATES / phase / (m + ".npz"))["views"]
            vals = first24(m, phase)
            assert np.allclose(vals, packed_gaps(data[:24]))
            result[phase] = dict(six=stats(row["first6"]), paired=stats(vals))
            if phase == "shapes":
                result["25to96"] = stats(packed_gaps(data[24:96]))
                result["97to144"] = stats(packed_gaps(data[96:144]))
                rows = row["rows"]
                dims = np.asarray([v["dimensions"] for v in rows])
                aspect = dims[:, 2] / dims[:, :2].max(1)
                result["samples"] = dict(
                    total=len(rows),
                    door=sum(v["door"] for v in rows),
                    tightest_margin=min(min(v["margins"]) for v in rows),
                    largest_stray=max(v["second"] for v in rows),
                    single=sum(v["outside"] == 0 for v in rows),
                    stray_volume=sum(v["outside"] for v in rows),
                    volume=sum(v["total"] for v in rows),
                    residual=[int(sum(j["free"] for j in v["floors"])) for v in rows],
                    levels=dict(Counter(len(v["floors"]) for v in rows)),
                    hw=np.round(np.percentile(aspect, [10, 50, 90]), 3).tolist(),
                    strokes=[min(v["strokes"] for v in rows), max(v["strokes"] for v in rows)],
                    pointed=[min(v["spires"] for v in rows), max(v["spires"] for v in rows)],
                )
        a, b = first24(m, "first"), first24(m, "shapes")
        pairs = np.array(list(combinations(range(24), 2)))
        delta = []
        for s in range(24):
            keep = ~np.any(pairs == s, axis=1)
            delta.append(np.median(b[keep]) - np.median(a[keep]))
        result["change"] = dict(
            delta=round(float(np.median(b) - np.median(a)), 5),
            more=int(np.sum(b > a)),
            of=len(a),
            omit_one_low=round(float(min(delta)), 5),
            omit_one_high=round(float(max(delta)), 5),
        )
    (PLATES / "comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def comparison_page(result):
    w = 267
    left = 322
    width = left + 6 * (w + 8) + 50
    canvas = Image.new("RGB", (width, 268 + 14 * (w + 15) + 122), PAPER)
    draw = ImageDraw.Draw(canvas)
    write(draw, 54, 48, "L I N D E N     /     1 4   ×   6        +        轮 廓 对 照", 24, GREEN, True)
    write(draw, 52, 117, "去掉颜色和场地，同一盏灯下看 84 栋房子", 52, INK, True)
    write(
        draw,
        53,
        181,
        "上十排是原研究的平地小屋。下四排是新实验，尺寸和功能要求不同。每栋独立等比取景，编号取自原始种子。",
        24,
        MUTED,
    )
    for j in range(6):
        write(draw, left + j * (w + 8) + w // 2, 231, f"0{j + 1}", 25, GREEN, True, "mm")
    lines = list(result["archive"]) + list(CORE_METHODS)
    for i, m in enumerate(lines):
        name = OLD[i] if i < 10 else NAMES[i - 10]
        y = 262 + i * (w + 15)
        new = i >= 10
        value = result[m]["shapes"]["six"] if new else result["archive"][m]
        code = "L    " + m.upper() if new else m[:2]
        write(draw, 54, y + 51, code, 24, ACCENT if new else GREEN, True)
        write(draw, 52, y + 103, name, 36, INK, True)
        write(draw, 53, y + 168, "轮廓差异中位数", 22, MUTED)
        write(draw, 53, y + 208, f"{value['median']:.3f}", 34, INK, True)
        for j in range(6):
            path = PLATES / ("shapes" if new else "archive") / f"{m if new else m[:2]}-{j + 1}.webp"
            frame(canvas, path, (left + j * (w + 8), y), (w, w))
        if i == 10:
            draw.line((52, y - 8, width - 55, y - 8), fill=ACCENT, width=3)
    write(
        draw,
        53,
        canvas.height - 75,
        "同一行的 6 栋组成 15 对。轮廓差异取正面、侧面、顶面投影的平均重叠损失，按 90° 旋转和镜像取最接近的方向。",
        22,
        MUTED,
    )
    write(
        draw,
        53,
        canvas.height - 35,
        "差异越大，表示剪影越不相像。这个数无法判断造型是否好看、是否合理，或结构是否可用。",
        22,
        MUTED,
    )
    canvas.save(PLATES / "lineup.jpg", quality=93, subsampling=0)


def phases(result):
    w = 343
    left = 326
    width = left + (w + 18) * 4 + 40
    canvas = Image.new("RGB", (width, 270 + (w + 41) * 4 + 149), PAPER)
    draw = ImageDraw.Draw(canvas)
    write(draw, 51, 49, "L I N D E N     /     0 2        +        同 种 子", 24, GREEN, True)
    write(draw, 51, 118, "宽度、层高和分叉一起变，窗户沿最后的墙面生长", 46, INK, True)
    write(
        draw,
        51,
        183,
        "每列固定一种方法和一个种子。每行都取同一视角，底部数字用 24 个种子两两比较。",
        25,
        MUTED,
    )
    for j, (name, k) in enumerate(zip(NAMES, (3, 5, 4, 6))):
        x = left + (w + 18) * j
        write(draw, x, 233, name + f"  /  {k:02d}", 27, GREEN, True)
        m = CORE_METHODS[j]
        for i, (phase, title, hint) in enumerate(
            [
                ("first", "初步试验", "收窄形态参数"),
                ("cores", "主体", "省去次生结构和装饰"),
                ("spread", "展开", "加上支翼和老虎窗"),
                ("shapes", "调整后", "收层、露台与长廊"),
            ]
        ):
            y = 266 + i * (w + 41)
            if not j:
                write(draw, 50, y + 96, chr(65 + i), 28, ACCENT, True)
                write(draw, 50, y + 148, title, 35, INK, True)
                write(draw, 50, y + 201, hint, 21, MUTED)
            path = PLATES / phase / f"{m}-{k}.webp"
            frame(canvas, path, (x, y), (w, w))
            write(draw, x, y + w + 20, f"24  /  {result[m][phase]['paired']['median']:.3f}", 21, MUTED)
    write(
        draw,
        50,
        canvas.height - 94,
        "A 与 D 的形态分布可直接对照。B 单独关闭细化，采用 D 的主体规则。C 保留了调整退台和山墙收头之前的一版。",
        21,
        MUTED,
    )
    write(
        draw,
        50,
        canvas.height - 48,
        "各列的种子相同，规则变动会改变一次随机绘制的后续走向。A 到 D 的变化不能单独归因于某个参数。",
        21,
        MUTED,
    )
    canvas.save(PLATES / "phases.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    data = compute()
    comparison_page(data)
    phases(data)
