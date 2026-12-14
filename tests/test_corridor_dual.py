"""Check readout constraints and cross-stage result tables independently."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from corridor_dual import Balls
    from corridor_report import check_counts,check_eval


class ReadoutBallTests(unittest.TestCase):
    def test_metric_and_correction(self):
        inv = np.diag([1.,4.])
        h = np.ones(2)
        y = np.zeros(2)
        pool = Balls(inv)
        for _ in range(2):
            pool.add(h,y,1.)
        self.assertEqual(len(pool.cuts),1)
        w = np.array([[3.,4.],[0.,0.]])
        pool.sweep(w)
        np.testing.assert_allclose(w,[[2.52,3.36],[-1.92,-2.56]])
        self.assertAlmostEqual(np.linalg.norm(h@w-y),1.)
        self.assertAlmostEqual(pool.sweep(w),0.)
        with self.assertRaises(ValueError):
            pool.add(np.zeros(2),y,.5)

    def test_two_intersecting_balls(self):
        # From (0,3), the closest point common to both unit balls is their upper intersection.
        pool = Balls(np.eye(1))
        for cx in (-.6,.6):
            pool.add(np.ones(1),np.array([cx,0.]),1.)
        w = np.array([[0.,3.]])
        for _ in range(150):
            pool.sweep(w)
        np.testing.assert_allclose(w,[[0.,.8]],atol=1.e-9)


class CorridorResultTests(unittest.TestCase):
    def test_intersection_population(self):
        r = dict(n=80,K=8,active=50,owned=48,locked=42,far=2,above=31,cross=42,
                 used=8,top=20,shared=7,median=1,p90=2,sep50=0.,sep90=.1,worst=.3,gap50=2,gap90=8)
        check_counts(r,8)
        for bad in (dict(used=9),dict(locked=49),dict(far=32),dict(cross=51),dict(sep90=.31)):
            with self.assertRaises(ValueError):
                check_counts(dict(r,**bad),8)

    def test_seam_union_and_coverage(self):
        r = dict(n=100,K=8,d=2,soft_check=0.,noisy_check=0.,valid=10,failed=5,outside=3,
                 inaccurate=3,brackets=11,interrupted=1,uncovered=1,bad_top=3,bad_member=4,
                 support=130,overlap=30,worst_member=.2,worst_top=.1,eq_error=0.)
        check_eval(r,8)
        for bad in (dict(uncovered=4),dict(failed=7),dict(noisy_check=.5),dict(valid=11)):
            with self.assertRaises(ValueError):
                check_eval(dict(r,**bad),8)


if __name__=='__main__':
    unittest.main()
