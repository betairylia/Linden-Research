"""A thin search graph in the *exterior air* of the finished sculpture.

A 3-voxel broad phase sees the building, bark and cliffs together. All final
contacts are queried again at the output resolution. A portal and a moving
part advertise protected volumes, independent of their color or visibility.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .volume import N, norm, unit


STEP = 3
SIZE = N // STEP


def blocks(occupied):
    """Conservative occupancy. Every occupied cell contributes."""
    a = occupied.reshape(SIZE, STEP, SIZE, STEP, SIZE, STEP)
    return a.max(5).max(3).max(1)


def coords(points):
    return tuple(np.clip(np.rint((np.asarray(points) - 1) / STEP).astype(int), 0, SIZE - 1).T)


def clearance(b):
    doors = np.zeros((SIZE,) * 3, bool)

    def reserve(q):
        doors[coords(q)] = True

    if "entry" in b.details:
        x, y, nx, ny = b.details["entry"]
        q = np.arange(-3, 26, 2)
        reserve(np.c_[x + nx * q, y + ny * q, np.full(len(q), b.plan.z + 10)])
    approach = b.details.get("approach")
    if approach:
        reserve(np.asarray(approach) + [0.0, 0.0, 10.0])
    lift = b.details.get("lift")
    if lift:
        p = np.array(lift["walk"])
        reserve(np.c_[p, np.full(len(p), lift["high"] + 10)])
        x = lift["x"]
        y = lift["y"]
        lo = np.array([min(x - 16, lift["return_x"] - 6), y - 13, lift["low"] - 4])
        hi = np.array([max(x + 16, lift["return_x"] + 6), y + 13, lift["apex"]])
        doors[tuple(slice(i // STEP, j // STEP + 1) for i, j in zip(lo, hi))] = True
    return nd.maximum_filter(doors, size=(7, 7, 9))


def support_ink(a):
    """Leaves cannot support a woody leader. Keep the tree's own bark."""
    lut = np.zeros(256, np.uint8)
    lut[1:110] = 1
    lut[128:133] = 1
    lut[140:160] = 2
    lut[160:170] = 3
    lut[91:100] = 4
    lut[111:120] = 4
    lut[128:133] = 4
    lut[220:235] = 4
    return lut[a]


def daylight(b):
    """A shallow prism normal to each measured window, open to the sky."""
    mask = np.zeros((SIZE,) * 3, bool)
    d, u, h = np.mgrid[3:21:2, -6:7:2, 8:24:2].reshape(3, -1)
    for x, y, z, nx, ny, *_ in b.details.get("openings", []):
        points = np.c_[x + nx * d - ny * u, y + ny * d + nx * u, z + h + d * 0.26]
        mask[coords(points)] = True
    return mask


def local_contact(points, solid, radius=7):
    """Nearest occupied voxel for the small set of actual stem samples."""
    around = np.mgrid[-radius : radius + 1, -radius : radius + 1, -radius : radius + 1].reshape(3, -1).T
    points = np.asarray(points, dtype="f")
    nearest = np.empty((len(points), 3), "f")
    for i in range(0, len(points), 160):
        group = points[i : i + 160]
        voxel = np.rint(group).astype(int)[:, None, :] + around
        np.clip(voxel, 0, N - 1, out=voxel)
        valid = solid[tuple(voxel.transpose(2, 0, 1))] > 0
        diff = (voxel - group[:, None, :]).astype("f")
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        d2[~valid] = 1e8
        best = voxel[np.arange(len(group)), d2.argmin(1)]
        best[~valid.any(1)] = np.rint(group[~valid.any(1)]).astype(int) - [0, 0, radius + 1]
        nearest[i : i + len(group)] = best
    return nearest, norm(points - nearest)


@dataclass
class Surface:
    points: np.ndarray
    material: np.ndarray
    keep: np.ndarray
    windows: np.ndarray
    solid: np.ndarray
    normal: np.ndarray
    graph: csr_matrix
    light: np.ndarray
    portal: np.ndarray

    @classmethod
    def read(cls, b, rng, protect=True):
        a = b.canvas.a
        support = support_ink(a)
        coarse = blocks(support)
        fixed = coarse > 0
        exterior = ~nd.binary_fill_holes(fixed)
        proximity, which = nd.distance_transform_edt(~fixed, return_indices=True)
        area = exterior & (proximity < 2.05)
        portal = clearance(b)
        windows = nd.maximum_filter(coarse == 4, size=3)
        view = daylight(b)
        # Remove the occupied passenger envelope from *both* stages.
        area &= ~portal
        area[[0, -1], :, :] = False
        area[:, [0, -1], :] = False
        area[:, :, [0, -1]] = False
        grid = np.column_stack(np.nonzero(area))
        x, y, z = grid.T
        nearest = which[:, x, y, z].T
        family = coarse[tuple(nearest.T)]
        xyz = (grid * STEP + 1).astype("f")
        # Estimate light by open columns and shallow outward normals.
        sky = np.maximum.accumulate(fixed[:, :, ::-1], axis=2)[:, :, ::-1]
        direct = (~sky[x, y, z]).astype("f")
        smooth = nd.gaussian_filter(proximity.astype("f"), 1.31)
        normals = unit(np.column_stack([d[x, y, z] for d in np.gradient(smooth)]))
        light = direct * 0.48 + np.clip(normals @ np.array([0.31, -0.84, 0.69]), 0.0, 1) * 0.52
        # The field meanders at different scales. Window and ground costs
        # divert branches without prescribing their coordinates.
        phase = rng.uniform(0.0, 6.28, 3)
        t = np.sin(0.119 * xyz[:, 0] - 0.091 * xyz[:, 1] + 0.095 * xyz[:, 2] + phase[0])
        t += np.cos(0.095 * xyz[:, 1] + 0.207 * xyz[:, 0] + 0.032 * xyz[:, 2] + phase[1])
        t += np.sin(0.112 * xyz[:, 1] + 0.123 * xyz[:, 2] + phase[2])
        cost = 1.0 + 0.197 * t + 0.28 * (proximity[tuple(grid.T)] - 1)
        cost += 0.25 * (family == 2) - 0.105 * (family == 3)
        if protect:
            buffer = nd.maximum_filter(windows, size=3)
            cost += 0.75 * buffer[x, y, z] + 1.26 * (family == 4) + 12.0 * windows[x, y, z]
            if protect != "near":
                cost += 5.4 * view[x, y, z]
        # A directed graph permits limited downward reach around an overhang.
        edges = cKDTree(grid).query_pairs(1.738, output_type="ndarray")
        i, j = edges.T
        diff = grid[j] - grid[i]
        length = norm(diff)
        avg = 0.5 * (cost[i] + cost[j]) * length
        climb = 0.44 * diff[:, 2]
        twist = 0.115 * (diff[:, 1] * normals[i, 0] - diff[:, 0] * normals[i, 1])
        weight = np.maximum(0.15, np.r_[avg - climb + twist, avg + climb - twist])
        graph = csr_matrix((weight, (np.r_[i, j], np.r_[j, i])), shape=(len(grid), len(grid)))
        return cls(
            xyz,
            family,
            portal | windows | (view & (protect != "near")) if protect else portal,
            windows,
            support,
            normals,
            graph,
            light,
            portal,
        )

    def roots(self, b, n, rng):
        p = self.points
        floor = b.plan.z
        # The first anchor can be on bark or a real stone ledge, far below
        # the front door. Later choices are separated on the occupied shore.
        candidate = (self.material != 4) & (p[:, 2] > 7) & (p[:, 2] < floor + 8)
        candidate &= ~self.windows[coords(p)]
        candidate &= (p[:, 1] < 264) & (abs(p[:, 0] - 192) < 165)
        wood = self.material == 3
        host = b.plan.site == "elder"
        home = np.array(b.details.get("entry", [192, 114]))[:2]
        options = np.flatnonzero(candidate)
        if not len(options):
            return []
        choice = []
        for k in range(n):
            if host and k == 0:
                merit = 5 * wood + 0.4 * self.light - np.abs(p[:, 2] - floor * 0.38) * 0.021
            elif b.plan.method == "crag":
                merit = (
                    (self.material == 2) * 1.31 - np.abs(p[:, 2] - floor * 0.61) * 0.011 + self.light * 0.35
                )
            else:
                merit = (self.material == 1) * 1.8 + self.light * 0.52 - np.abs(p[:, 2] - floor) * 0.045
            merit -= (p[:, 1] - 83) * 0.013
            merit -= abs(norm(p[:, :2] - home) - 63) * 0.007
            merit += rng.uniform(0, 0.68, len(p))
            if choice:
                dist = norm(p[:, None, :] - p[choice]).min(1)
                merit += np.minimum(1.0, dist / 124)
                merit -= np.maximum(0.0, 73.0 - dist) * 0.12
            v = options[merit[options].argmax()]
            if choice and dist[v] < 40:
                break
            choice.append(int(v))
        return choice

    def fan(self, root, seed, others, branches, targets=None):
        """Competitive attractors along the reachable surface. Reuse parents."""
        p = self.points
        rng = np.random.default_rng(seed)
        price, pred = dijkstra(self.graph, directed=True, indices=root, return_predecessors=True)
        if targets is not None:
            # Follow the original attractors with a different weighting, even
            # if that means taking a long detour over a lintel.
            used = {root}
            paths = []
            for tip in targets:
                q = tip
                chain = [q]
                while q not in used:
                    q = int(pred[q])
                    if q < 0:
                        raise ValueError("an anchor changed between paired trials")
                    chain.append(q)
                used.update(chain)
                if len(chain) >= 3:
                    paths.append(np.array(chain[::-1]))
            return paths
        dist = norm(p - p[root])
        h = p[:, 2] - p[root, 2]
        effective = dist / np.maximum(1, price * STEP)
        # Tips prefer sunny ridges reached with little wasted length.
        valid = np.isfinite(price) & (dist > 34) & (self.material == 1) & (price < 316)
        valid &= ~self.windows[coords(p)]
        options = np.flatnonzero(valid)
        if len(options) < 12:
            return []
        pool = rng.choice(options, min(5300, len(options)), replace=False)
        used = np.zeros(len(p), bool)
        used[root] = True
        results = []
        base = p[root]
        towards = rng.choice([1, -1])
        spread = rng.uniform(50.0, 132.0)
        for j in range(branches):
            chosen = p[pool]
            target = rng.uniform(0.32, 0.88) if j else 1.0
            dx = chosen[:, 0] - base[0]
            drift = towards * spread * rng.uniform(0.43, 1.18) if j % 3 != 1 else -towards * spread * 0.45
            score = -abs(h[pool] - h[options].max() * target) * 0.012
            score -= abs(dx - drift) * 0.008
            score += self.light[pool] * 0.51 + np.clip(effective[pool], 0.1, 1.34) * 0.56
            score -= np.maximum(0.0, chosen[:, 1] - base[1] - 52) * 0.011
            score -= np.maximum(0.0, price[pool] - 131) * 0.015
            score += rng.uniform(-0.36, 0.36, len(score))
            if others:
                gap = norm(chosen[:, None, :] - np.array(others)).min(1)
                score -= np.maximum(0.0, 57 - gap) * 0.041
            for i in np.argsort(-score)[:190]:
                tip = int(pool[i])
                node = tip
                ids = [node]
                while not used[node]:
                    node = int(pred[node])
                    if node < 0:
                        break
                    ids.append(node)
                if len(ids) < 8 or (j > 0 and len(ids) > 94):
                    continue
                ids = ids[::-1]
                others.append(p[tip])
                used[ids] = True
                results.append(np.asarray(ids))
                break
        return results
