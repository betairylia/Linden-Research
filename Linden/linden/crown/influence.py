"""Exact superposition of load cases on a fixed linear crown model."""

import numpy as np


class Influence:
    """Solve once per force pattern. Combine signed forces before taking norms."""

    def __init__(self, net, radius, demand, patterns):
        self.radius = np.array(radius)
        r = self.radius[:, None]
        self.area = np.pi * r**2
        a = (radius / 10.0) ** 2
        matrix = net.axial * a[:, None, None] + net.rotary * (a * a)[:, None, None]
        axis = (net.xyz[net.links[:, 1]] - net.xyz[net.links[:, 0]]) / net.length[:, None]
        rows = []
        for f in patterns:
            state = net.evaluate(radius, demand, f)
            force = np.einsum("ijk,ik->ij", matrix, state.u.ravel()[net.ends]).reshape(-1, 2, 6)
            axial = np.einsum("ijk,ik->ij", force[:, :, :3], axis)
            moment = np.cross(force[:, :, 3:], axis[:, None, :])
            rows.append(np.concatenate([axial[..., None], 4.0 * moment / r[..., None]], axis=2))
        self.series = np.array(rows) / self.area[None, :, :, None]

    def peak(self, amplitudes, chunk=128):
        return self.profile(amplitudes, chunk).max(axis=-1)

    def profile(self, amplitudes, chunk=128):
        amplitudes = np.asarray(amplitudes, float)
        shape = amplitudes.shape[:-1]
        data = amplitudes.reshape(-1, amplitudes.shape[-1])
        n = len(self.series)
        if data.shape[1] != n:
            raise ValueError("One coefficient per force pattern required")
        output = np.empty((len(data), len(self.radius)))
        for first in range(0, len(data), chunk):
            v = data[first : first + chunk]
            load = (v @ self.series.reshape(n, -1)).reshape(len(v), -1, 4)
            bend = load[:, :, 1:]
            stress = abs(load[:, :, 0]) + np.sqrt(np.einsum("ijk,ijk->ij", bend, bend))
            output[first : first + len(v)] = np.max(stress.reshape(len(v), -1, 2), axis=2)
        return output.reshape((*shape, len(self.radius)))
