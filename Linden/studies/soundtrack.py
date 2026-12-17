"""Mix the departure film and verify its picture and stereo tracks."""

from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile

from linden.ensemble import RATE, curve, ramp, seconds
from linden.port.foley import effects
from linden.tune import song
from linden.volume import BUILD

from .departure import FILM, OUT
from .film import inspect

WAV = BUILD / "cast-off.wav"
FILMED = OUT / "cast-off.mp4"


def mix():
    steps = json.loads((OUT / "journey.json").read_text())["steps"]
    music = song()
    m = music.finish()
    ambient, feet = effects(steps)
    f = ambient.finish(1.108)
    t = seconds(50.5)
    gain = curve(
        t,
        [
            (0, 0.832),
            (4.0, 0.741),
            (7.94, 0.7),
            (9.8, 0.872),
            (12.94, 0.743),
            (14.0, 0.884),
            (17.0, 0.72),
            (18.6, 0.66),
            (20.2, 0.902),
            (22.25, 1.03),
            (26.7, 0.781),
            (30.0, 0.8),
            (31.5, 0.626),
            (33.0, 0.86),
            (36.6, 0.91),
            (38.2, 0.71),
            (39.65, 0.641),
            (43.2, 0.704),
            (44.6, 0.93),
            (47.4, 0.98),
            (49.71, 0.84),
        ],
    )
    dry = m * gain[:, None] + f * 1.23
    eq = signal.butter(2, 37.0, fs=RATE, btype="highpass", output="sos")
    y = signal.sosfilt(eq, dry, axis=0)
    # Couple the channels to keep the balance through short mechanical
    # peaks. One gain envelope, followed by a small soft saturation.
    level = np.max(abs(y), axis=1)
    control = signal.oaconvolve(level**2, signal.windows.hann(13440) / 6720.0, mode="same")
    gain = 0.954 / (1.0 + np.maximum(0.0, control - 0.032) * 6.7) ** 0.48
    fade = ramp(t, 0.0, 0.077) * ramp(t, 50.49, 49.14)
    out = np.tanh(y * gain[:, None] * 1.29) * fade[:, None] * 0.848
    info = dict(
        samples=len(t),
        rate=RATE,
        footfalls=len(feet),
        contacts=[round(t, 4) for t in feet],
        notes=len(music.events),
        peak=float(abs(out).max()),
        rms=float(np.std(out)),
    )
    print({k: v for k, v in info.items() if k != "contacts"}, flush=True)
    if not np.isfinite(out).all() or abs(out).max() > 0.89:
        raise ValueError("Clipped")
    wavfile.write(WAV, RATE, out.astype("f"))
    return info


def measure(path):
    q = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-hide_banner",
            "-i",
            str(path),
            "-vn",
            "-af",
            "loudnorm=I=-17:TP=-1.25:LRA=12:print_format=json",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stderr.decode("utf-8", errors="replace")
    d = json.loads(q[q.rfind("{") : q.rfind("}") + 1])
    return {k: float(d["input_" + k]) for k in ["i", "tp", "lra"]}


def mux(stats):
    before = measure(WAV)
    target = min(-17.0 - before["i"], -1.73 - before["tp"])
    cmds = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(FILM),
        "-i",
        str(WAV),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-threads",
        "6",
        "-crf",
        "19.8",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-ar",
        str(RATE),
        "-af",
        f"volume={target:.4f}dB",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=Linden / Cast Off",
        str(FILMED),
    ]
    subprocess.run(cmds, check=True)
    report = inspect(FILMED, 1515)
    tracks = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", FILMED])
    )
    a = next(row for row in tracks["streams"] if row["codec_type"] == "audio")
    sound = {k: a[k] for k in ["codec_name", "channels", "sample_rate", "duration"]}
    info = measure(FILMED)
    print(report, sound, info, flush=True)
    if abs(float(a["duration"]) - 50.5) > 0.03 or a["channels"] != 2 or info["tp"] >= 0:
        raise ValueError("Mix verification failed")
    stats.update(picture=report, encoded=sound, level=info)
    (OUT / "sound.json").write_text(json.dumps(stats, indent=2))


def master():
    """Copy the original picture and final audio tracks without another encode."""
    dest = BUILD / "cast-off-master.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            FILM,
            "-i",
            FILMED,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
    )
    return inspect(dest, 1515)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", action="store_true")
    a = cli.parse_args()
    stats = mix()
    if a.preview:
        print(measure(WAV))
    else:
        mux(stats)
        master()
