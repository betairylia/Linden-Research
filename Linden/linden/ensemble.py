"""A small acoustic ensemble made of resonators, noise and bowed harmonics.

The sound of an instrument can vary with register and how hard the note
is played. A single seed drives mechanical jitter and the stereo room.
"""

from __future__ import annotations

from math import pi, tau

import numpy as np
from scipy import signal

RATE = 48000


def seconds(duration):
    return np.arange(round(duration * RATE), dtype="f") / RATE


def hz(key):
    return 440.0 * 2.0 ** ((key - 69.0) / 12.0)


def ramp(t, lo, hi):
    a = np.clip((t - lo) / (hi - lo), 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def curve(t, pts):
    x, y = np.asarray(pts).T
    return np.interp(t, x, y).astype("f")


def phase(f):
    return np.cumsum(f, dtype=float) * (tau / RATE)


def band(samples, lo, hi):
    filters = signal.butter(2, [lo, hi], fs=RATE, btype="band", output="sos")
    return signal.sosfilt(filters, samples).astype("f")


def noise(rng, n, lo=390.0, hi=5200.0):
    f = band(rng.standard_normal(n, dtype="f"), lo, hi)
    return f / max(0.00001, float(np.sqrt(np.mean(f**2))))


def pluck(rng, tone, kind, length, accent):
    """Two slightly different strings, losing their high partials first."""
    f = hz(tone)
    t = seconds(max(1.7, length + 0.62))
    harp = kind == "harp"
    ratio = 1.0 if harp else 0.64
    d = 0.36 * (220.0 / f) ** 0.3 * ratio
    eps = rng.uniform(-0.0011, 0.0011)
    bend = 0.0032 * np.exp(-t / 0.057)
    place = rng.uniform(0.146, 0.234)
    part = np.zeros_like(t)
    for n in range(1, 16):
        if n * f > 14200.0:
            break
        base = 1.0 if n == 1 else np.sin(n * pi * place) / np.sin(pi * place)
        brightness = 1.4 if harp else 1.0
        # Pluck position can place a node right on a harmonic.
        amp = base * (1 / n ** (1.43 - 0.16 * accent)) * (brightness if n > 1 else 1.0)
        v = tau * f * n * t * (1.0 + eps + 0.00012 * n * n + bend)
        envelope = amp * np.exp(-t / d * (1.0 + 0.26 * (n - 1) ** 0.78))
        vibration = np.sin(v)
        if harp:
            vibration = 0.68 * vibration + 0.32 * np.sin(v * 1.0023)
        part += envelope * vibration
    sound = part * (1.0 - np.exp(-t / 0.0024)) * ramp(t, length + 0.23, length + 0.008)
    edge = 0.11 * noise(rng, len(t), 430 if harp else 165, 4600 if harp else 1350)
    return sound + edge * np.exp(-t / 0.012)


def struck(tone, kind, duration):
    """Inharmonic metal, with a brighter octave in the tiny music box."""
    f = hz(tone)
    if kind == "glass":
        series = [
            (1.0, 0.84, 1.0),
            (1.00174, 0.47, 0.86),
            (2.004, 0.3, 0.7),
            (2.748, 0.12, 0.54),
            (4.087, 0.087, 0.4),
            (5.378, 0.068, 0.17),
            (8.321, 0.034, 0.084),
        ]
        decay = 0.89
    elif kind == "chime":
        series = [
            (0.5, 0.27, 1.46),
            (1.0, 0.75, 1.21),
            (1.0026, 0.17, 1.23),
            (1.193, 0.14, 1.0),
            (1.503, 0.16, 0.73),
            (2.005, 0.43, 0.51),
            (2.39, 0.14, 0.39),
            (3.047, 0.13, 0.33),
            (4.121, 0.091, 0.24),
            (6.23, 0.047, 0.12),
        ]
        decay = 1.3
    else:
        series = [(1.0, 0.95, 0.72), (2.0, 0.121, 0.43), (3.975, 0.27, 0.19), (9.17, 0.144, 0.081)]
        decay = 0.287
    t = seconds(duration + 1.45)
    wave = np.zeros_like(t)
    for r, a, e in series:
        if f * r > 15500:
            continue
        wave += a * np.exp(-t / (decay * e)) * np.sin(t * tau * f * r)
    return wave * (1.0 - np.exp(-t / 0.0023)) * ramp(t, t[-1], duration * 0.72)


def wind(rng, tone, kind, duration, accent, slur):
    """Voiced breath or two bow strokes with separate slow pitch motion."""
    base = hz(tone)
    reeds = kind == "reed"
    string = kind == "bow"
    t = seconds(duration + 0.278)
    body = np.zeros_like(t)
    vibrato = 0.0007 + 0.0034 * accent * ramp(t, 0.04, 0.5)
    for _ in range(3 if string else 1):
        slight = rng.normal(0, 0.0015 if string else 0.0009)
        mod = np.sin(tau * rng.uniform(4.75, 5.45) * t + rng.random() * tau)
        slide = (0.009 if slur else 0.02) * np.exp(-t / 0.023)
        drift = np.interp(
            t, np.arange(0, t[-1] + 0.13, 0.13), rng.normal(0, 0.00075, len(np.arange(0, t[-1] + 0.13, 0.13)))
        )
        v = phase(base * (1.0 + vibrato * mod + slight + drift - slide))
        amplitudes = (
            [1.0, 0.52, 0.32, 0.17, 0.12, 0.089, 0.091, 0.061, 0.051, 0.064, 0.038, 0.026, 0.021, 0.022]
            if string
            else (
                [1.0, 0.091, 0.464, 0.057, 0.193, 0.029, 0.109, 0.042, 0.068, 0.01, 0.02]
                if reeds
                else [1.0, 0.238, 0.152, 0.038, 0.022, 0.014]
            )
        )
        wood = np.zeros_like(t)
        for n, a in enumerate(amplitudes, 1):
            if n * base > 9700:
                break
            strength = 1.0 if n == 1 else 0.59 + 0.36 * accent
            wood += a * strength * np.sin(v * n + rng.uniform(-0.18, 0.18))
        body += wood * (1 + 0.04 * mod)
    attack = 0.134 if string else 0.024 if slur else 0.061
    release = 0.235 if string else 0.101
    if string:
        body *= 0.41
    air = band(rng.normal(size=len(t)), 1100 if not string else 550, 6600)
    envelope = ramp(t, 0.0, min(attack, 0.38 * duration)) * ramp(t, duration + release, duration * 0.84)
    env = 0.85 + 0.15 * np.cos((t / max(duration, 0.18) - 0.35) * pi)
    return envelope * env * (body + (0.047 if string else 0.036) * air) + 0.056 * air * ramp(
        t, 0.0, 0.008
    ) * np.exp(-t / 0.056)


def space(rng, src, decay=1.78):
    """Decorrelated early taps in front of a darker diffuse tail."""
    t = seconds(decay)
    stereo = np.empty_like(src)
    for ch in range(2):
        late = np.exp(-6.84 * t / decay) * ramp(t, 0.017, 0.087)
        ir = late * band(rng.normal(size=len(t)), 115, 5040)
        ir /= max(np.linalg.norm(ir), 1.0e-7)
        for v in [0.018, 0.029, 0.036, 0.047, 0.054, 0.088, 0.115, 0.207]:
            i = int(RATE * (v + rng.uniform(-0.004, 0.004)))
            ir[i] += rng.uniform(0.16, 0.29) * np.exp(-v * 7.0)
        stereo[:, ch] = signal.oaconvolve(src[:, ch] + 0.22 * src[:, 1 - ch], ir, mode="full")[: len(src)]
    return stereo


PAN = {
    "bow": 0.375,
    "flute": -0.105,
    "reed": 0.113,
    "harp": -0.46,
    "pizz": 0.22,
    "glass": 0.335,
    "chime": -0.06,
    "wood": 0.14,
}


class Mix:
    def __init__(self, duration, seed):
        self.rng = np.random.default_rng(seed)
        self.dry = np.zeros((round(duration * RATE), 2), np.float32)
        self.send = np.zeros_like(self.dry)
        self.events = []

    def put(self, at, samples, level, pan=0.0, room=0.21):
        begin = round(at * RATE)
        offset = max(0, -begin)
        begin = max(0, begin)
        stop = min(len(self.dry), begin + len(samples) - offset)
        if stop <= begin:
            return
        theta = (np.clip(pan, -1.0, 1.0) + 1.0) * pi / 4
        v = (level * samples[offset : offset + stop - begin])[:, None] * np.array(
            [np.cos(theta), np.sin(theta)]
        )
        self.dry[begin:stop] += v
        if room:
            self.send[begin:stop] += v * room

    def note(self, at, key, duration, kind, volume, pan=None, slur=False, room=None):
        if kind in ("harp", "pizz"):
            a = pluck(self.rng, key, kind, duration, volume)
        elif kind in ("glass", "chime", "wood"):
            a = struck(key, kind, duration)
        else:
            a = wind(self.rng, key, kind, duration, volume, slur)
        if pan is None:
            pan = PAN[kind] + self.rng.uniform(-0.056, 0.056)
        if room is None:
            room = 0.21 if kind in ("pizz", "wood") else 0.34
        self.put(at, a, volume * self.rng.uniform(0.929, 1.066), pan, room)
        self.events.append((round(at, 4), int(key), kind))

    def finish(self, decay=1.76):
        return self.dry + space(self.rng, self.send, decay)
