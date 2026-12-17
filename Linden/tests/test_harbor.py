"""The checked voyage includes both moving vehicles, lighting, and plant growth."""

from unittest import TestCase

import numpy as np

from linden.port.harbor import Harbor
from linden.port.terminal import Terminal
from studies.ports import options


class BeneathTheCrown(TestCase):
    def test_jetty_car_and_folding_pitch(self):
        route, style = options(3)
        t = Terminal(route)
        old = Harbor.build(3, habit=style, terminal=t, guarded=False)
        self.assertGreater(t.lift.check(old.stage)["motion"], 0)
        del old
        harbor = Harbor.build(3, habit=style, terminal=t)
        audit = harbor.audit(rotations=8)
        self.assertEqual(audit["lift"]["motion"], 0)
        self.assertEqual(audit["lift"]["passenger"], 0)
        self.assertEqual(audit["skiff"]["state"], "clear")
        self.assertTrue(all(audit["steps"].values()))
        self.assertFalse(any(audit["clearance"].values()))
        self.assertTrue(audit["dock"]["open"]["returnSteps"])
        self.assertIsNone(audit["dock"]["lowered"]["steps"])
        roots = audit["roots"]
        self.assertGreater(roots["anchored"], roots["planar"])
        self.assertEqual(roots["tips"], roots["anchored"] + roots["unavailable"])
        np.testing.assert_allclose(harbor.host.net.wood(harbor.host.initial), audit["plants"]["volume"])
        show = harbor.display()
        self.assertEqual(len(show.pieces()), 1)
        self.assertEqual(audit["rocks"]["lost"], 0)
        self.assertFalse(audit["overlap"]["wood"])
