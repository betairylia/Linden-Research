"""A little round for the Koi. Six eighth notes per bar, 25 bars."""

from __future__ import annotations

from .ensemble import Mix

# Each chord gives a bass, a moving bass and the four strings of a harp.
VOICES = {
    "D": (38, 45, 54, 57, 62, 64),
    "AC": (37, 45, 52, 57, 61, 64),
    "Bm": (35, 42, 50, 54, 57, 62),
    "G": (31, 38, 50, 55, 59, 64),
    "GA": (33, 40, 50, 55, 59, 62),
    "A": (33, 40, 52, 55, 61, 64),
    "DF": (30, 38, 50, 54, 57, 64),
    "Em": (40, 47, 55, 59, 62, 66),
    "AG": (31, 40, 52, 57, 61, 64),
    "F": (30, 37, 52, 57, 61, 66),
    "B": (35, 42, 51, 57, 59, 66),
    "C": (36, 43, 52, 55, 59, 62),
    "GB": (35, 43, 50, 55, 59, 62),
    "E": (40, 47, 52, 56, 59, 62),
    "Am": (33, 40, 52, 55, 60, 64),
}
# Notes are chromatic pitches, lengths in eighths. A negative length rests.
# Each phrase has a destination in the footage, including the silence
# around the ticket handover and the echo after the mooring line releases.
CHART = [
    ("D", 0.64, "flute", [-3, (69, 1), (74, 1), (76, 1)]),
    ("AC", 0.72, "flute", [(78, 2), (76, 1), (73, 2), (69, 1)]),
    ("Bm", 0.76, "reed", [(71, 2), (74, 1), (78, 1.5), (76, 0.5), (74, 1)]),
    ("G", 0.64, "reed", [(71, 2.5), -0.5, (67, 1), (69, 1), (71, 1)]),
    ("G", 0.83, "flute", [(74, 2), (71, 1), (78, 2), (79, 1)]),
    ("A", 0.94, "flute", [(81, 2.5), (83, 0.5), (81, 1), (76, 1), (73, 1)]),
    ("DF", 0.74, "flute", [(74, 4), -2]),
    ("Bm", 0.54, "reed", [(66, 1), (69, 0.5), (71, 1.5), (74, 2), (69, 1)]),
    ("Em", 0.45, "reed", [(67, 1), (66, 1), (64, 1), (66, 2), -1]),
    ("GA", 0.43, "glass", [-1, (64, 1), (69, 1), (71, 2), -1]),
    ("G", 0.63, "flute", [-1, (71, 1), (74, 1), (78, 2), (74, 1)]),
    ("AG", 0.95, "flute", [(76, 1), (81, 4), (79, 1)]),
    ("F", 0.96, "flute", [(78, 2), (73, 1), (76, 2), (73, 1)]),
    ("Bm", 0.78, "flute", [(74, 3.5), (71, 0.5), (69, 1), (66, 1)]),
    ("Em", 0.64, "reed", [(67, 1), (71, 1), (74, 1), (76, 2), (74, 1)]),
    ("A", 0.72, "reed", [(73, 2), (71, 1), (69, 2), -1]),
    ("D", 0.76, "glass", [(69, 1), (74, 1), (76, 1), (78, 1.5), (76, 0.5), (74, 1)]),
    ("C", 0.78, "reed", [(72, 2), (71, 1), (67, 2), (64, 1)]),
    ("GB", 0.52, "reed", [(62, 1.5), (67, 1.5), (71, 1.5), (69, 0.5), (67, 1)]),
    ("A", 0.43, "glass", [(69, 2), (64, 1), -3]),
    ("G", 0.63, "flute", [(67, 1), (69, 1), (71, 1), (74, 2), (78, 1)]),
    ("GA", 0.78, "flute", [(76, 2), (78, 1), (79, 1), (81, 2)]),
    ("DF", 0.98, "flute", [(86, 2.5), (83, 0.5), (81, 1), (78, 1), (76, 1)]),
    ("A", 0.92, "flute", [(76, 1.5), (74, 0.5), (73, 1), (71, 1), (69, 1), (73, 1)]),
    ("D", 0.73, "flute", [(74, 3.8), -2.2]),
]


def melody(band: Mix, bar, e, volume, kind, line, pan=None):
    step = 0.0
    for k, tok in enumerate(line):
        if isinstance(tok, tuple):
            key, n = tok
            v = volume * (0.77 if n < 1.0 else 0.92 if step % 3 else 1.02)
            hold = 0.82 if kind in ("glass", "wood") else (0.8 if n == 1.0 else 0.936)
            time = bar * 2 + step / 3 + band.rng.uniform(-0.012, 0.014)
            band.note(time, key, max(0.13, n * hold / 3), kind, v * e, pan=pan, slur=k > 0)
        else:
            n = -tok
        step += n
    if abs(step - 6) > 1e-6:
        raise ValueError(f"Incomplete bar {bar}")


def song():
    band = Mix(50.5, 21040)
    rng = band.rng
    for j, (harmony, e, kind, line) in enumerate(CHART):
        time = 2 * j
        bass, fifth, *chord = VOICES[harmony]
        melody(band, j, e, 0.282 if kind != "glass" else 0.247, kind, line)
        # The arpeggio turns around on bar two, leaving the melody room
        # above the three bells. In the cabin only a few strings answer.
        pattern = [0, 1, 2, 3, 1, 2] if j % 2 == 0 else [0, 2, 3, 1, 3, 2]
        if j in (4, 5, 10, 11, 12, 20, 21, 22):
            pattern = [0, 1, 3, 2, 1, 3]
        if j in (0, 6, 8, 9, 13, 16, 18, 19, 24):
            pattern = [0, 1, 2, -1, 1, -1] if j != 24 else [0, 1, 3, 2, -1, -1]
        for k, v in enumerate(pattern):
            if v < 0:
                continue
            on = time + k / 3 + rng.uniform(-0.008, 0.014)
            band.note(on, chord[v], 0.69 if k % 3 else 1.15, "harp", e * (0.266 if k % 3 == 0 else 0.198))
            if j in (2, 3, 7, 14, 15, 16, 17) and k in (1, 4):
                band.note(on + 0.018, chord[2], 0.166, "wood", 0.084 * e, 0.41)
        for beat, key in [(0, bass), (1, fifth)]:
            if beat and j in (0, 3, 6, 8, 9, 13, 19, 24):
                continue
            band.note(time + beat + 0.007, key, 0.66, "pizz", (0.529 if not beat else 0.35) * e)
        if j in (1, 4, 5, 6, 10, 11, 12, 13, 17, 20, 21, 22, 23, 24):
            # Inner voices move in contrary motion under the rising tune.
            for k, idx in enumerate([1, 2]):
                at = time + (0.36 if j in (4, 10, 20) else 0.014) + k * 0.043
                band.note(
                    at, chord[idx], 1.88 - (at - time), "bow", (0.079 + 0.018 * k) * e, [-0.37, 0.47][k]
                )
        if j in (4, 5, 11, 12, 13, 21, 22, 23, 24):
            band.note(time + 0.03, bass + 12, 1.88, "bow", 0.127 * e, -0.225)
    # A high answering figure passes from glass to wood, then over the sea.
    for bar, kind, line in [
        (1, "glass", [-3, (81, 1), (76, 1), (73, 1)]),
        (2, "glass", [(78, 2), -4]),
        (4, "reed", [(59, 2), (62, 1), (66, 1.5), (64, 0.5), (62, 1)]),
        (5, "reed", [(61, 3), (64, 1), (67, 1), (69, 1)]),
        (6, "glass", [-1, (81, 1), (78, 1), (74, 1), (69, 2)]),
        (11, "reed", [(64, 2), (67, 1), (69, 2), (73, 1)]),
        (12, "reed", [(69, 3), (66, 2), (64, 1)]),
        (13, "glass", [-2, (78, 1), (81, 1), (83, 1), (86, 1)]),
        (14, "glass", [(83, 2), -4]),
        (15, "flute", [-3, (73, 1), (76, 1), (79, 1)]),
        (16, "flute", [(78, 3), -3]),
        (20, "glass", [-3, (74, 1), (78, 1), (81, 1)]),
        (21, "glass", [(83, 2), (81, 1), (79, 2), (76, 1)]),
        (22, "reed", [(69, 2), (66, 1), (64, 2), (62, 1)]),
        (23, "reed", [(61, 1), (64, 1), (67, 1), (69, 2), (67, 1)]),
        (24, "reed", [(66, 3), -3]),
    ]:
        melody(band, bar, 1.0, 0.085 if kind != "reed" else 0.137, kind, line, pan=0.32)
    for j, notes in [
        (3, [59, 62, 67]),
        (10, [59, 66, 67, 71, 74, 78]),
        (21, [57, 62, 64, 67, 71, 76, 81, 83]),
        (23, [57, 61, 64, 67, 69, 73, 76, 81]),
    ]:
        for k, key in enumerate(notes):
            band.note(
                (j + 1) * 2.0 - (len(notes) - k) * 0.077,
                key,
                0.56,
                "harp",
                0.104 + 0.009 * k,
                -0.53 + 0.76 * k / len(notes),
            )
    for u, key, g in [
        (0.03, 86, 0.15),
        (0.34, 81, 0.12),
        (0.68, 78, 0.089),
        (8.01, 86, 0.10),
        (22.25, 88, 0.101),
        (44.0, 86, 0.128),
        (48.04, 86, 0.186),
        (48.69, 81, 0.105),
        (49.034, 86, 0.093),
    ]:
        band.note(u, key, 1.88, "glass", g)
    return band
