import unittest

import numpy as np

from linden.city.diaphragm import Diaphragm, offset
from linden.crown.flow import Network


class PlatformTest(unittest.TestCase):
    def test_motion_at_offset_pin(self):
        d = np.array([4.3, -3.0, 6.0])
        u = np.array([2.0, 4.0, -3.0, 0.1, -0.3, 0.06])
        q = offset(d) @ u
        np.testing.assert_allclose(q[:3], u[:3] + np.cross(u[3:], d))
        np.testing.assert_allclose(q[3:], u[3:])

    def test_balanced_and_off_center(self):
        xyz = np.array([[-40.0, 0, 0], [40.0, 0, 0], [-40.0, 0, 80], [40.0, 0, 80]])
        links = [(0, 2), (1, 3)]
        net = Diaphragm(xyz, links, [0, 1], [[2, 3]])
        loose = Network(xyz, links, [0, 1])
        load = np.zeros((4, 6))
        load[2, 2] = -100
        load[2, 4] = 4000
        request = [0, 0, 1, 0]
        r = [12.0, 12.0]
        a = net.evaluate(r, request, load)
        b = loose.evaluate(r, request, load)
        np.testing.assert_allclose(a.reaction[:2, 2], 50.0, atol=1e-7)
        np.testing.assert_allclose(a.u[2], a.u[3], atol=1e-7)
        np.testing.assert_allclose(a.flux, b.flux)
        self.assertLess(a.strain, b.strain)
        # Transfer the very same load and moment to the opposite pin.
        load[2, :] = 0
        load[3, 2] = -100
        load[3, 4] = -4000
        c = net.evaluate(r, request, load)
        np.testing.assert_allclose(a.u, c.u, atol=1e-8)
        load[3, 4] = 0
        d = net.evaluate(r, request, load)
        self.assertGreater(d.reaction[1, 2], d.reaction[0, 2])
        self.assertAlmostEqual(d.reaction[:, 2].sum(), 100.0, places=6)


if __name__ == "__main__":
    unittest.main()
