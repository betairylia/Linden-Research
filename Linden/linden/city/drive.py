"""Take down the mill wheel for a spin without changing its support loads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..actors import Body
from ..world import World
from .commission import shape, space
from .windmill import Wind


@dataclass
class Drive:
    wheel: Body
    wind: Wind
    audit: dict

    def path(self, radians):
        t = np.atleast_1d(radians)
        turn = Rotation.from_rotvec(self.wind.axis * t[:, None]).as_matrix()
        return self.wheel.path([0.0, 0.0, 0.0], turn.transpose(0, 2, 1), pivot=self.wind.hub)


def polar(p, wind):
    q = p - wind.hub
    depth = q @ wind.axis
    radius = np.linalg.norm(q - depth[:, None] * wind.axis, axis=1)
    return radius, abs(depth)


def unship(town):
    """Rebuild the hidden metal axle, only under pixels of the resting wheel.

    All streets, hinges and tree limbs were placed with the mill attached.
    After detachment the object can move without leaving a gap in the pin.
    """
    (work,) = (k for k in town.works if k.facts["kind"] == "Mint")
    stage = town.stage
    site = town.streets[work.district]
    wind = work.wind()
    patch = wind.wheel().finish()
    part = patch.a != 0
    frozen = patch.read(stage)
    if not np.array_equal(frozen[part], 256 * work.bank + patch.a[part].astype("u2")):
        raise ValueError("Something is covering the resting wheel")
    pin = World(stage.size)
    pin.banks = stage.banks.copy()
    pen, _ = shape(site, "Mint", work.rise, True)
    fixed = pen.finish()
    fixed.low += site.o
    fixed.place(pin, work.bank)
    restored = patch.read(pin)
    fixed_touch = np.logical_and(part, restored > 0)
    if not fixed_touch.any():
        raise ValueError("Axle does not reach the rotor")
    state = frozen.copy()
    state[part] = restored[part]
    stage.stamp(state, patch.low, None, "overwrite")
    swept = space(stage, wind)
    # The union of vanes stays in a fixed cylinder on every turn. Include
    # half the body diagonal of both the moving and stationary voxels.
    r, z = polar(np.argwhere(part) + patch.low, wind)
    half = 0.5 * np.sqrt(3.0)
    outer = r + 2 * half > 21.5
    radius = float(r.max() + 2 * half)
    depth = float(z[outer].max() + 2 * half)
    pin_r, _ = polar(np.argwhere(fixed_touch) + patch.low, wind)
    coverage = radius <= wind.radius + 6.71 and depth <= 11.54
    info = dict(
        axle=int(fixed_touch.sum()),
        axle_radius=float(pin_r.max()),
        material=int(part.sum()),
        swept=swept,
        covered=bool(coverage),
        outer_radius=radius,
        half_depth=depth,
    )
    body = Body.make(stage, patch, stage.banks[work.bank])
    return Drive(body, wind, info)
