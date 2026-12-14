"""Geometry of decoder-informed displacements and crossing diagnostics."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from braid_project import direction,projected
    from braid_report import check_shift
    from braid_bank import nearest,windows


class Advice(unittest.TestCase):
    def setUp(self):
        self.B = torch.tensor([[[2.,0.],[0.,3.],[0.,0.]]],dtype=torch.double)
        self.W = torch.tensor([[[1.,2.],[0.,1.]]],dtype=torch.double)
        self.a = torch.tensor([[1.,0.]],dtype=torch.double)

    def test_change_of_coordinates(self):
        # dz=(1,1), hence dz W=(1,3). B W^{-T} e1=(2,-6,0).
        dx = self.B.new_tensor([[2.,3.,4.]])
        v,p,l = projected(self.B,dx,self.W,self.a)
        torch.testing.assert_close(v,v.new_tensor([[0.,3.]]))
        self.assertAlmostEqual(float(p),13/29)
        self.assertAlmostEqual(float(l),13/29-14**2/(40*29))
        w,q,t = projected(self.B,-dx,self.W,-self.a)
        torch.testing.assert_close(w,-v)
        torch.testing.assert_close(q,p)
        torch.testing.assert_close(t,l)

    def test_no_lateral_information(self):
        for delta in ([0.,0.,0.],[2.,-6.,0.],[0.,0.,.1]):
            v,_,l = projected(self.B,self.B.new_tensor([delta]),self.W,self.a)
            torch.testing.assert_close(v,torch.zeros_like(v))
            torch.testing.assert_close(l,torch.zeros_like(l))

    def test_rank_deficiency(self):
        self.B[:,:,1].zero_()
        with self.assertRaises(ValueError):
            projected(self.B,self.B.new_zeros(1,3),self.W,self.a)

    def test_orientations_cancel(self):
        v = torch.tensor([[[0.,-2.],[0.,2.]],[[0.,1.],[0.,3.]]])
        b,c = direction(v,torch.full((2,2),.25))
        torch.testing.assert_close(b,torch.tensor([[0.,0.],[0.,1.]]))
        torch.testing.assert_close(c,torch.tensor([0.,.25]))

    def test_neighbor_pool(self):
        x = torch.arange(17.).view(-1,1)
        ids = torch.arange(len(x))
        pairs = nearest(x,ids,4,block=5)
        self.assertTrue(((pairs[:,1]-pairs[:,0])>=2).all())
        self.assertEqual(len(pairs),len(pairs.unique(dim=0)))
        torch.testing.assert_close(pairs,nearest(x,ids,4,block=17))

    def test_same_coordinate_crossing_at_different_clock_times(self):
        x = torch.tensor([[[[0.,0.],[1.,0.]],[[.5,.1],[1.5,.1]]]])
        z = torch.tensor([[[[0.,0.],[1.,.2]],[[.5,.15],[1.5,.15]]]])
        good,_,_,_,_,_,marked = windows(x,z,1.)
        self.assertTrue(bool(good))
        self.assertTrue(bool(marked[0,2]))
        self.assertFalse(bool(windows(x,x,1.)[-1][0,2]))

    def test_newly_marked_are_not_counted_as_survivors(self):
        r = dict(n=12,before=10,after=11,roots=15,marked=5,remaining=6,eliminated=3,
                 lost=6,new=7,adjacent=4)
        check_shift(r)
        for field,val in [('new',8),('remaining',1),('eliminated',6),('adjacent',7)]:
            with self.assertRaises(ValueError):
                check_shift(dict(r,**{field:val}))


if __name__=='__main__':
    unittest.main()
