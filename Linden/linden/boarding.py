"""Continuous trajectories of a real vessel and drawbridge on the voxel stage."""

from __future__ import annotations

import numpy as np

from .actors import Body, rotation
from .docking import Landing
from .palette import palette
from .turning import sparsify


def cruise(moor: Landing, stage, arrival, release, angles):
    """Return actor tracks and the remaining short cable/portcullis edits.

    arrival and release are separate coefficients so the gate can stay down
    indefinitely, or a passenger can exit before the departure sequence.
    """
    a, k, t = np.broadcast_arrays(arrival, release, angles)
    if a.ndim != 1 or (a < 0).any() or (k < 0).any() or (a > 1).any() or (k > 1).any():
        raise ValueError("Expected normalized arrival and gate timing arrays")
    if ((a < 1.0) & (k > 0.0)).any():
        raise ValueError("Close the gate before moving the ship")
    craft = moor.vehicle
    table = craft.flight.material()
    body = Body.make(stage, craft.parts, table)
    rotor = Body.make(stage, craft.rotor.initial, table)
    pier = palette(moor.theme)
    plank = moor.board
    board = Body.make(stage, plank.panel, pier)
    bank = stage.add(pier)
    at = np.broadcast_to(moor.offset, (len(t), 3)).astype(float).copy()
    at[:, 1] += moor.length * (1.0 - a)
    opening, lift = np.array([plank.phase(j) for j in k]).T
    tracks = [
        body.path(at),
        rotor.path(at, rotation(0, t), pivot=craft.rotor.center),
        board.path(moor.spindle, rotation(0, np.pi * 0.5 * (1.0 - opening))),
    ]

    def edits():
        for u, v in zip(opening, lift):
            slider, tint = sparsify(plank.grille(v))
            cords, color = sparsify(plank.cables(u))
            yield (
                np.vstack([slider, cords]) + moor.spindle,
                np.concatenate([tint, color]).astype("u2") + bank * 256,
            )

    return tracks, edits()


def advance(t):
    """Close and land before allowing a passenger through the ticket barrier."""
    t = np.asarray(t)
    u = np.clip(t / 0.52, 0.0, 1.0)
    d = np.clip((np.asarray(t) - 0.555) / 0.405, 0.0, 1.0)
    a = u * u * (3.0 - 2.0 * u)
    open_ = d * d * (3.0 - 2.0 * d)
    angle = 2 * np.pi * (u * (2.0 - u) * 2.35 + 0.31 * t)
    return a, open_, angle
