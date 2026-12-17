"""Encode a sequence of fully traced 3D frames with a declared color space."""

from contextlib import contextmanager
import json
import subprocess
import numpy as np
from linden.volume import BUILD


@contextmanager
def writer(path, width, height, fps=30, crf=16):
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
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=in_range=full:out_color_matrix=bt709:out_range=tv",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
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
        "-threads",
        "4",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        yield proc.stdin
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {path}")


def inspect(path, count):
    data = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path])
    )
    stream = data["streams"][0]
    assert int(stream["nb_frames"]) == count
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        check=True,
    )
    return {k: stream[k] for k in ("width", "height", "duration", "nb_frames", "pix_fmt", "avg_frame_rate")}


def frames(w, colors, camera, dimensions, samples, motion=None, key="travel", block=30, **kwargs):
    path = BUILD / f"{key}.rgb"
    width, height = dimensions
    for start in range(0, len(camera), block):
        stop = min(len(camera), start + block)
        poses = (motion(i) for i in range(start, stop)) if motion else None
        w.track(path, colors, camera[start:stop], dimensions, spp=samples, poses=poses, **kwargs)
        seq = np.fromfile(path, "u1").reshape(stop - start, height, width, 3)
        for frame in seq:
            yield frame
        print(key, stop, len(camera), flush=True)
