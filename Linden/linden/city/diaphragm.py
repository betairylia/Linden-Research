"""Share each platform's force and moment across its actual bearing pins."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..crown.flow import Network


def offset(delta):
    """Move a small rotation at the reference point to an offset pin."""
    x, y, z = delta
    t = np.eye(6)
    t[:3, 3:] = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    return t


class Diaphragm(Network):
    """A rigid platform as an upper limit on how much its beams share.

    Each pin can translate and rotate. Pins on one platform move together
    about the same reference point even when their heights differ. Roots
    remain independent. The hydraulic graph never includes these links.
    """

    def __init__(self, xyz, links, roots, platforms):
        super().__init__(xyz, links, roots)
        self.platforms = tuple(np.asarray(ids, int) for ids in platforms)
        follower = {}
        assigned = set()
        for ids in self.platforms:
            if not len(ids) or ids.min() < 0 or ids.max() >= self.n:
                raise ValueError("Invalid platform")
            for a in ids:
                if a in assigned or a in self.roots:
                    raise ValueError("Every pin must belong to just one free platform")
                assigned.add(a)
            for b in ids[1:]:
                follower[b] = ids[0]
        free = np.array([i for i in self.free if i not in follower])
        address = np.full(self.n, -1, int)
        address[free] = np.arange(len(free))
        rows = (6 * free[:, None] + np.arange(6)).ravel().tolist()
        cols = list(range(len(rows)))
        weights = [1.0] * len(rows)
        for node, master in follower.items():
            transform = offset(self.xyz[node] - self.xyz[master])
            i, j = np.nonzero(transform)
            rows.extend(node * 6 + i)
            cols.extend(address[master] * 6 + j)
            weights.extend(transform[i, j])
        self.move = coo_matrix((weights, (rows, cols)), shape=(self.n * 6, len(free) * 6)).tocsc()

    def displacement(self, k, f):
        m = self.move
        effective = (m.T @ k @ m).tocsc()
        grouped = m.T @ f.ravel()
        return m @ splu(effective).solve(grouped)
