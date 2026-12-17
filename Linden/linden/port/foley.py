"""Sound cues computed on the passenger timeline, at final sample rate."""

from __future__ import annotations

from math import tau

import numpy as np

from ..ensemble import Mix, curve, noise, phase, ramp, seconds
from .travel import Trip, accelerate


def clack(mix, at, f, level, pan, ring=0.063, sharp=0.8):
    rng = mix.rng
    t = seconds(0.48)
    burst = noise(rng, len(t), 675.0, 6980.0) * 0.27 * sharp * np.exp(-t / 0.008)
    for a, r, q in [
        (1.0, 1.0, 1.0),
        (0.31, 1.61, 0.7),
        (0.23, 3.14, 0.61),
        (0.31, 2.17, 0.45),
        (0.16, 5.66, 0.23),
    ]:
        mul = rng.uniform(0.99, 1.01)
        burst += a * np.sin(t * tau * f * r * mul) * np.exp(-t / (ring * q))
    mix.put(at, burst * ramp(t, 0.0, 0.0014), level, pan, 0.32)


def footsteps(mix, steps):
    # The walking pose advances 1.17 gait units per voxel. Each foot
    # travels half a gait cycle between lifts and lands on alternating beats.
    times = []
    paths = [(4.23, 7.70), (13.55, 17.35), (18.78, 26.47), (31.87, 39.30)]
    rng = mix.rng
    for j, ((a, b), dist) in enumerate(zip(paths, steps, strict=True)):
        t = np.linspace(a, b, 4096)
        speed = accelerate(t, a, b) * dist * 1.17
        total = np.arange(2.5, speed[-1], 6.0)
        onsets = np.interp(total, speed, t)
        for k, u in enumerate(onsets):
            bright = u < 7.65 or 32.4 < u < 35.4
            level = np.interp(
                u,
                [4.23, 5.0, 8.0, 13.0, 15.0, 18.6, 21.8, 22.33, 26.5, 31.9, 35.0, 37.0, 39.3],
                [0.054, 0.095, 0.074, 0.083, 0.11, 0.119, 0.106, 0.012, 0.013, 0.083, 0.075, 0.12, 0.066],
            )
            level *= rng.uniform(0.67, 1.17)
            pan = 0.126 if k % 2 else -0.126
            f = (131 if bright else 186) * rng.uniform(0.93, 1.17)
            clack(mix, u, f, level, pan, ring=0.032 if bright else 0.022, sharp=0.89)
            clack(mix, u + 0.04, f * 1.6, 0.36 * level, pan, ring=0.014, sharp=0.62)
            times.append(float(u))
    return times


def paper(mix, at, length, pan, level):
    rng = mix.rng
    t = seconds(length)
    n = noise(rng, len(t), 1890.0, 6830.0)
    amp = ramp(t, 0, length * 0.147) * ramp(t, length, 0.56 * length)
    amp *= 0.35 + 0.92 * np.abs(noise(rng, len(t), 38.0, 184.0))
    mix.put(at, amp * n, level * 0.176, pan, 0.14)
    v = noise(rng, len(t), 421.0, 1710.0)
    mix.put(at, amp * v, level * 0.28, pan, 0.13)


def cable(mix):
    # A toothed wheel follows the same accelerating and braking profile as
    # the lift, with a quieter high partial passing twice per tooth.
    t = seconds(5.5)
    x = accelerate(t, 0.0, 5.12, 1.18)
    v = ramp(t, 0.0, 1.17) * ramp(t, 5.12, 3.92)
    z = tau * (x * 285 + t * 31)
    w = 0.59 * np.sin(z) + 0.21 * np.sin(2 * z + 0.4) + 0.217 * np.sin(4 * z + 0.16)
    w += 0.125 * np.sin(7 * z + 0.2 * np.sin(7.0 * t))
    w *= 0.8 + 0.205 * np.sin(x * tau * 21)
    w += 0.36 * noise(mix.rng, len(t), 68.0, 253.0)
    mix.put(8.02, w * v, 0.139, 0.11, 0.28)
    rub = noise(mix.rng, len(t), 1460, 4250) * v * (0.5 + 0.5 * np.sin(x * tau * 42)) ** 7
    mix.put(8.02, rub, 0.022, -0.34, 0.162)
    for k in np.arange(1, 20):
        u = 8.02 + np.interp(k / 20.0, x, t)
        clack(mix, u, 237.0, 0.031, 0.39, 0.029)
    for u in [8.02, 13.14]:
        clack(mix, u, 103, 0.256, 0.24)
        clack(mix, u + 0.07, 319, 0.086, -0.2)
    mix.note(13.17, 81, 1.11, "chime", 0.168, -0.26)


def platform(mix):
    rng = mix.rng
    for a, b in [(27.28, 31.51), (39.82, 43.36)]:
        t = seconds(b - a)
        k = t / (b - a)
        v = ramp(t, 0.0, 0.22) * ramp(t, t[-1], t[-1] - 0.34)
        creak = phase(66.0 + 108.0 * k + 4.1 * np.sin(k * 63.0) + 1.74 * np.sin(k * 151.0))
        y = 0.52 * np.sin(creak) + 0.146 * np.sin(2.017 * creak) + 0.03 * np.sin(5.13 * creak)
        y += 0.71 * noise(rng, len(t), 84.0, 319.0)
        rhythm = abs(np.sin(k * tau * 14.0)) ** 6
        mix.put(
            a,
            (y * (0.63 + rhythm * 0.46) + 0.26 * noise(rng, len(t), 850.0, 2600.0) * rhythm) * v,
            0.064,
            0.28,
            0.220,
        )
        for j in np.linspace(0.13, t[-1] - 0.045, 19):
            clack(mix, a + j, rng.uniform(267, 322), rng.uniform(0.032, 0.063), -0.24, 0.041, 0.63)
        for dt, q in [(0.006, 0.273), (0.064, 0.226), (0.187, 0.096)]:
            clack(mix, b + dt, 91 + dt * 111, q, -0.18, 0.093, 1.0)
        clack(mix, a, 270, 0.125, 0.15)
    mix.note(27.0, 74, 1.21, "chime", 0.164, 0.27)
    mix.note(27.22, 81, 1.12, "glass", 0.103, 0.20)
    mix.note(43.54, 69, 2.02, "chime", 0.295, -0.31)
    mix.note(43.77, 76, 2.16, "chime", 0.214, -0.27)


def hull(mix):
    # The beat is tied to angle, becoming quicker as the propeller turns.
    for a, b, amplitude, pan in [(18.77, 27.94, 0.082, 0.36), (42.61, 50.5, 0.112, -0.33)]:
        t = seconds(b - a)
        arrival, _, theta = Trip.dock(t + a)
        bass = phase(51.0 + 22 * arrival)
        w = noise(mix.rng, len(t), 37.0, 186.0)
        w += 0.284 * noise(mix.rng, len(t), 270, 700)
        throb = 0.55 + 0.45 * np.sin(4 * theta) ** 2
        v = ramp(t, 0.0, 2.8) * ramp(t, t[-1], t[-1] - 2.7)
        w = throb * (0.44 * np.sin(bass) + 0.193 * np.sin(2 * bass) + 0.716 * w)
        mix.put(a, w * v, amplitude, pan, 0.148)


def surface(mix):
    rng = mix.rng
    levels = [
        (0, 0.651),
        (2.0, 1.0),
        (4.0, 0.74),
        (7.0, 0.53),
        (13.0, 0.057),
        (14.0, 0.0),
        (19.0, 0.0),
        (22.0, 0.05),
        (23.1, 0.24),
        (26.5, 0.104),
        (30.0, 0.063),
        (33.0, 0.175),
        (36.0, 0.047),
        (38.0, 0.0),
        (41.0, 0.22),
        (47.0, 0.396),
        (50.5, 0.13),
    ]
    for channel in (-0.78, 0.78):
        t = seconds(50.5)
        env = curve(t, levels)
        wind = noise(rng, len(t), 457.0, 1970.0) * 0.37 + noise(rng, len(t), 178.0, 725.0) * 0.69
        wind += 0.21 * noise(rng, len(t), 2380.0, 7299.0)
        wind *= 1.0 + 0.114 * np.sin(5.34 * t + channel) + 0.127 * np.sin(2.23 * t - channel)
        mix.put(0, wind * env, 0.0476, channel, 0.0)
    # Lapping against a timber quay. A small distribution of rising
    # bubble frequencies supplies detail without a repeating wave sample.
    for _ in range(251):
        t = seconds(0.133)
        f = np.exp(rng.uniform(np.log(326), np.log(1830)))
        p = phase(f * (0.94 + 0.268 * ramp(t, 0.0, 0.076)))
        tone = np.sin(p) * np.exp(-t / rng.uniform(0.009, 0.031)) * ramp(t, 0.0, 0.0032)
        u = rng.uniform(0.0, 9.71)
        gain = float(np.interp(u, *np.array(levels).T))
        mix.put(u, tone, gain * rng.uniform(0.009, 0.047), rng.uniform(-1.0, 1.0), 0.037)
    for u, side in [(0.61, 0.52), (3.47, -0.45), (9.77, 0.77), (20.22, -0.53), (46.47, 0.53)]:
        for shift, rate in [(0, 1.0), (0.089, 0.91), (0.191, 1.04), (0.48, 0.84)]:
            t = seconds(0.104)
            pitch = rate * curve(t, [(0.0, 1380), (0.023, 1950), (0.043, 2280), (0.09, 1780)])
            v = ramp(t, 0.0, 0.031) * ramp(t, 0.102, 0.032)
            mix.put(u + shift, v * np.sin(phase(pitch)), 0.022 * rng.uniform(0.57, 1.2), side, 0.34)


def effects(distances):
    mix = Mix(50.5, 5011)
    surface(mix)
    times = footsteps(mix, distances)
    cable(mix)
    hull(mix)
    platform(mix)
    # Paper comes out of the hatch, turns in the hand and lands in the
    # captain's book. Keep the same two pitches in opposite order.
    for u, t, q in [
        (17.28, 0.241, 0.083),
        (17.61, 0.204, 0.112),
        (18.139, 0.304, 0.095),
        (38.21, 0.264, 0.079),
        (38.75, 0.45, 0.071),
        (39.483, 0.18, 0.117),
    ]:
        paper(mix, u, t, -0.18, q)
    for u, f in [(17.25, 340.0), (17.41, 213.0), (39.68, 197.0)]:
        clack(mix, u, f, 0.139, 0.14, 0.06, 0.73)
    for u, key in [(17.52, 81), (17.71, 86), (39.61, 86), (39.796, 81)]:
        mix.note(u, key, 0.94, "glass", 0.151, 0.204)
    return mix, times
