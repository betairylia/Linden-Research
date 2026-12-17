"""A small bronze carillon on a timber yoke, in the same socket as the other trades."""

from functools import lru_cache

from ..brief import Fixture
from ..fixtures import Block


@lru_cache(maxsize=1)
def chimes():
    p = Block(Fixture("编钟", 15, 7, 32))
    for sign in [-1, 1]:
        x = sign * 13
        p.box(x - 2, -6, 0, x + 2, 6, 2, 43)
        p.box(x - 1, -2, 1, x + 1, 2, 29, 45)
        for h in [4, 9, 20, 27]:
            p.box(x - 2, -2, h, x + 2, 2, h, 105)
        p.oval(x, 0, 29, 2.0, 2.0, 2.0, 106)
    p.box(-15, -2, 25, 15, 2, 27, 43)
    p.box(-15, -2, 28, 15, 2, 28, 105)
    p.box(-13, -1, 5, 13, 1, 6, 44)
    p.box(-12, -2, 5, 12, 2, 5, 104)
    for i, x in enumerate([-7, 0, 7]):
        z = 11 + i * 2
        p.box(x, 0, z, x, 0, 25, 44)
        for dz, r, c in [(0, 3.3, 106), (1, 3.0, 104), (3, 2.53, 105), (5, 2.3, 104), (7, 1.6, 105)]:
            p.oval(x, 0, z + dz, r, r, 1.5, c)
        p.oval(x, 0, z - 2, 1.5, 1.5, 1.5, 106)
        p.box(x, -3, z + 1, x, -2, z + 4, 105)
        p.oval(x, -2.2, z + 4, 1.23, 1.22, 1.23, 131)
    p.box(-11, -5, 6, -10, 0, 6, 44)
    p.box(9, -5, 6, 10, 0, 6, 44)
    p.box(-11, -5, 7, 10, -4, 8, 45)
    for x in [-7, 0, 7]:
        p.box(x - 1, -6, 8, x + 1, -4, 9, 106)
    return p.a
