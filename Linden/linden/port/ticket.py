"""An engraved return coupon carried between the terminal and the cabin."""

import numpy as np

from ..actors import Body, rotation
from ..ink import Patch
from ..palette import palette
from .travel import ease

PITCH = 0.083


def coupon(number):
    """Each cell of the paper relief is a fraction of an architectural voxel."""
    if number < 0 or number > 99:
        raise ValueError("Two-digit berth number expected")
    x, z = np.ogrid[-38:39, -17:18]
    c = np.full((77, 35), 119, np.uint8)
    c[(abs(x) > 35) | (abs(z) > 14)] = 74
    c[(abs(x) == 36) | (abs(z) == 15)] = 105
    c[((abs(x) == 33) & (abs(z) < 13)) | ((abs(z) == 12) & (abs(x) < 34))] = 106
    c[(abs(x) + abs(z) >= 53) | ((abs(x) > 35) & (abs(z) < 3))] = 0
    c[(x == 7) & (z % 3 == 0)] = 75
    c[(x >= 11) & (x <= 31) & (abs(z) <= 10)] = 72
    c[(x >= 11) & (x <= 31) & (abs(z) >= 8) & (abs(z) <= 10)] = 74
    for k in [-1, 1]:
        c[(x >= 12) & (x <= 30) & (z == 9 * k) & (x % 4 == 1)] = 107
    for i, digit in enumerate(f"{number:02}"):
        bits = [0x7B6F, 0x2C97, 0x73E7, 0x73CF, 0x5BC9, 0x79CF, 0x79EF, 0x7249, 0x7BEF, 0x7BCF][int(digit)]
        for j in range(15):
            if bits & (1 << (14 - j)):
                left = 38 + 14 + 9 * i + 2 * (j % 3)
                top = 17 + 5 - 2 * (j // 3)
                c[left : left + 2, top - 1 : top + 1] = 107
    # A koi under a crescent, swimming through two waves.
    for k in [0, 1, 2]:
        wave = np.sin((x + 2 * k) / 2.86) * 1.4
        c[(x >= -31) & (x <= 5) & (abs(z + 6 + 2 * k - wave) < 0.6)] = 75 + k
    r = np.hypot(x + 13, z - 1)
    c[(r < 10) & (np.hypot(x + 10, z - 2) > 9)] = 106
    c[(x >= -26) & (x <= -17) & (abs(z - 1) < (-x - 15) * 0.70) & (abs(z - 1) > (-x - 22) * 0.96)] = 83
    for side in (-1, 1):
        c[(x >= -18) & (x <= -11) & ((z - 1) * side >= 2) & ((z - 1) * side <= 5 - 0.54 * (x + 14))] = 105
    fish = ((x + 11) / 10.6) ** 2 + ((z - 1) / 4.78) ** 2 < 1
    c[fish] = 84
    c[fish & (z < -1)] = 114
    c[fish & (z > 2)] = 82
    c[fish & (abs(x + 12 + 0.18 * (z - 2) ** 2) < 2)] = 106
    c[fish & (abs(x + 7 + 0.12 * (z - 1) ** 2) < 1.46)] = 118
    c[np.hypot(x + 4, z - 2) < 1.97] = 41
    c[35, 20] = 131
    for a, b in [(-27, 9), (-2, 9), (1, 6), (4, 4), (-30, -4)]:
        c[(abs(x - a) + abs(z - b)) < 2] = 105
        c[38 + a, 17 + b] = 130
    data = np.repeat(c[:, None, :], 2, axis=1)
    return Patch(np.array([-38, 0, -17]), data)


def receive(t):
    """Height, tilt and forward reach, in a customer's local frame."""
    turn = ease(t, 17.32, 17.85)
    collect = ease(t, 18.11, 18.68)
    raise_ = ease(t, 17.24, 17.76)
    return (
        -4.4 * turn - 5.4 * collect,
        14.13 + 2.80 * raise_ - 7.3 * collect**1.75,
        -1.57 + 1.47 * turn - 0.18 * collect,
    )


def record(t):
    u = ease(t, 38.7, 39.7)
    show = ease(t, 38.14, 38.73)
    return (
        -5.6 * (1 - u) - 1.4 * (1 - show),
        12.16 + 3.76 * (1 - u) - 7.7 * (1 - show) + 1.25 * np.sin(np.pi * u),
        -0.39 - 1.18 * u,
    )


def paper(w, terminal, times, trip):
    body = Body.make(w, coupon(terminal.route.hall), palette("iris"))
    k = terminal.hall.kiosks["tickets"]
    zone = terminal.pivot + k["center"]
    desk = terminal.dock.vehicle.flight.ship.kit[1]
    book = terminal.dock.offset + desk["socket"] + np.array([-2, -1, 0])
    pos = np.zeros((len(times), 3))
    tilt, yaw = np.zeros((2, len(times)))
    for j, t in enumerate(times):
        if t < 18.6:
            face = k["face"]
            yaw[j] = np.arctan2(-face[0], face[1])
            reach, z, tilt[j] = receive(t)
            pos[j] = zone + np.r_[face * reach, z - 0.5]
        elif t < 38.14:
            # Stowed in inventory.
            pos[j] = [-4096, 0, 0]
        else:
            reach, z, tilt[j] = record(t)
            depart = terminal.dock.length * ease(t, 43.57, 49.5)
            carry = trip.at(t)[0][1] + 5.5 - book[1]
            reach = carry + (reach - carry) * ease(t, 38.67, 39.42)
            pos[j] = book + [1.1 * (1 - ease(t, 38.8, 39.6)), reach + depart, z - 0.5]
    return body.path(pos, rotation(0, tilt) @ rotation(2, yaw), pitch=PITCH)
