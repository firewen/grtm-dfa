"""Decision tests: inspect components, not just a cancelling spectral ratio."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grtm import changes, hv, relative, NODE_TOL, ETA_TOLS


class Criteria(unittest.TestCase):
    def test_ratio_cancellation_does_not_pass_components(self):
        old=[-1.,-2.,-3.]
        new=[-2.,-4.,-6.]
        delta=changes(new,old,[0.,0.,0.])
        self.assertEqual(delta[2],0.)
        self.assertGreater(max(delta),NODE_TOL)

    def test_surface_can_hide_body_error(self):
        delta=changes([-1.1,-1.,-1.],[-1.,-1.,-1.],[-1000.]*3)
        self.assertGreater(delta[0],ETA_TOLS[0])
        self.assertLess(delta[1],ETA_TOLS[1])

    def test_horizontal_factor(self):
        self.assertAlmostEqual(hv([-1.,-1.,-4.]),1.)

    def test_zero_reference(self):
        self.assertEqual(relative([0.],[0.]),0.)
        self.assertEqual(relative([1.],[0.]),float('inf'))

    def test_invalid_ratio(self):
        with self.assertRaises(ValueError):
            hv([-1.,-1.,0.])


if __name__=='__main__':
    unittest.main()
