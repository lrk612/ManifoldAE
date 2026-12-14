"""Probe nested time grids with known corners and analytic dense trajectories."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import trust_density as density


class MeasureTests(unittest.TestCase):
    def check_corners(self,t,parts,expected):
        # Remove one time sample per row. Only the four selected samples matter.
        x = torch.zeros(130,2,65,1,dtype=torch.double)
        x[:,1] = 1.
        inside = ~torch.eye(130,dtype=torch.bool).view(130,2,65)
        full,bad,clean = density.measure(x,0.*x,inside,x.new_tensor(t).repeat(130,1),1.,parts)
        self.assertEqual(torch.where(~full)[0].tolist(),[*expected[0],*[65+i for i in expected[1]]])
        self.assertFalse(bad.any())
        torch.testing.assert_close(full,clean)

    def test_nested_grids_choose_each_side_independently(self):
        for parts,a,b in [(1,(0,64),(0,64)),(2,(0,32),(32,64)),(4,(0,16),(48,64)),
                          (8,(8,16),(48,56)),(16,(12,16),(52,56)),
                          (32,(12,14),(52,54)),(64,(13,14),(53,54))]:
            with self.subTest(parts=parts):
                self.check_corners([.207,.834],parts,(a,b))

    def test_root_at_a_grid_node_uses_right_interval_except_at_end(self):
        self.check_corners([.25,.75],4,((16,32),(48,64)))
        self.check_corners([0.,1.],64,((0,1),(63,64)))
        with self.assertRaisesRegex(ValueError,'Non-nested'):
            self.check_corners([.1,.9],3,())

    def test_strict_secants_and_point_thresholds_with_partial_support(self):
        x = torch.tensor([[[0.,0.],[0.,1.]],[[.125,0.],[1.,1.]]],dtype=torch.double)
        x = x.repeat(8,1,1,1)
        r = torch.zeros_like(x)
        r[:,0,0,1] = .125  # ratio exactly 1, point error exactly .05 at unit=.4
        r[1,0,0,1] -= 2.**-40
        r[2,:,:,1] = .125+2.**-40  # all four point errors high, zero secant error
        inside = torch.ones(x.shape[:-1],dtype=torch.bool)
        inside[3,0,0] = False       # hides the only violated pair
        inside[4,0,1] = False       # leaves the violated pair observable
        x[5,1,0,0] = 1.e-12        # distance threshold is strict
        x[6,1,0,0] = 1.001e-12
        inside[7] = False
        full,bad,clean = density.measure(x,r,inside,x.new_full((8,2),.5),.4,1)
        self.assertEqual(torch.where(full)[0].tolist(),[0,1,2,6])
        self.assertEqual(torch.where(bad)[0].tolist(),[0,4,6])
        self.assertEqual(torch.where(clean)[0].tolist(),[1])

    def test_every_cross_pair_can_be_the_only_violation(self):
        x = torch.tensor([[[0.],[2.]],[[.125],[4.]]],dtype=torch.double)
        r = torch.zeros_like(x)
        r[0,0] = .125
        inside = torch.ones(1,2,2,dtype=torch.bool)
        for i in (0,1):
            for j in (0,1):
                values = [torch.stack([v[0].roll(i,0),v[1].roll(j,0)])[None] for v in (x,r)]
                args = (*values,inside,x.new_tensor([[.2,.7]]),.4,1)
                self.assertEqual([bool(v) for v in density.measure(*args)],[True,True,False])
                values[1].fill_(.125)
                self.assertEqual([bool(v) for v in density.measure(*args)],[True,False,True])


class PathsTests(unittest.TestCase):
    def test_observed_endpoints_and_unrounded_interiors_across_runs(self):
        times = np.arange(4)*.01
        def run(k):
            return SimpleNamespace(sol=lambda t:np.stack([k+t,k-t*t,.7+t**3]))
        runs = [run(1.),run(4.)]
        center,scale = np.array([.21,.32,.43]),np.array([2.,3.,4.])
        proj = torch.tensor([[1.,2.,0.,1.],[0.,1.,0.,-1.],[2.,1.,1.,0.]],dtype=torch.double)
        orbit = runs,center,scale,proj
        raw = np.concatenate([q.sol(times).T for q in runs])
        points = torch.from_numpy(((raw-center)/scale).astype(np.float32)).double()@proj
        left = torch.tensor([[0,5],[6,2],[5,1]])
        with patch.object(density,'TIMES',times):
            x = density.paths(orbit,points,left,64)
            self.assertTrue(torch.equal(x[:,:,0],points[left]))
            self.assertTrue(torch.equal(x[:,:,-1],points[left+1]))
            for a in range(len(left)):
                for b in range(2):
                    k,f = divmod(int(left[a,b]),len(times))
                    t = np.linspace(times[f],times[f+1],65)
                    exact = torch.from_numpy((runs[k].sol(t).T-center)/scale)@proj
                    self.assertFalse(torch.equal(exact[0],points[left[a,b]]))
                    torch.testing.assert_close(x[a,b,1:-1],exact[1:-1],atol=1.e-14,rtol=1.e-14)
            with self.assertRaises(AssertionError):
                density.paths(orbit,points+.01,left,64)


if __name__=='__main__':
    unittest.main()
