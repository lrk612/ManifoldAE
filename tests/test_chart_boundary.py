"""Check chart switches at sampled endpoints and at interpolated gate ties."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_boundary import interpolate,locate,probe,segments


def model(offset):
    # The first two experts tie at x=0. A positive second coordinate hides the tie.
    base = SimpleNamespace(encode=lambda x,t:x/t,decode=lambda f:f)
    def gate(h):
        x,y = h.T
        return torch.stack((-x,x,y),1)
    def right(h):
        x,y = h.T
        return torch.stack((x+offset(x),y),1),h
    moe = SimpleNamespace(gate=gate,experts=[lambda h:(h,h),right,None])
    return SimpleNamespace(autoencoder=base,moe=moe)


class ChartBoundaryTests(unittest.TestCase):
    def test_hermite_uses_velocities_within_each_track(self):
        paths = torch.tensor([[1.,3.,8.,9.],[100.,98.,97.,120.]],dtype=torch.double)[...,None]
        data = segments(paths,torch.arange(2).repeat_interleave(3),torch.arange(3).repeat(2))
        x,y,u,v = data
        self.assertEqual(u.flatten().tolist(),[2.,3.5,3.,-2.,-1.5,11.])
        self.assertEqual(v.flatten().tolist(),[3.5,3.,1.,-1.5,11.,23.])
        torch.testing.assert_close(interpolate(data,0.,'hermite'),(x,u))
        torch.testing.assert_close(interpolate(data,1.,'hermite'),(y,v))
        p,d = interpolate(data,.5,'hermite')
        torch.testing.assert_close(p,(x+y)/2+(u-v)/8)
        def at(t):
            return interpolate(data,t,'hermite')[0]
        torch.testing.assert_close(d,(at(.500001)-at(.499999))/2.e-6,rtol=1.e-7,atol=1.e-8)

    def test_reversed_bracket_and_unit_tangent(self):
        x = torch.tensor([[1.,-7.]],dtype=torch.double)
        d = x.new_tensor([[-3.,4.]])
        data = x,x+d,d,d
        gate = model(lambda t:t).moe.gate
        p,v,ok,error = locate(gate,data,torch.tensor([[1,0]]),'line')
        self.assertTrue(bool(ok[0]))
        self.assertLess(error,1.e-8)
        torch.testing.assert_close(p,x+d/3)
        torch.testing.assert_close(v,d/5)
        with self.assertRaises(ValueError):
            locate(gate,data,torch.tensor([[0,1]]),'line')

    def test_endpoint_categories_and_obscured_tie(self):
        # Consecutive runs would induce spurious reverse switches if flattened.
        paths = torch.tensor([
            [[-.20,-1.],[.05,-1.]],   # only the non-owner fails, inside the chart
            [[-.25,-1.],[.05,-1.]],   # gap exactly .5 lies outside the open chart
            [[-.04,-1.],[.18,-1.]],   # owner fails
            [[-.40,.25],[.40,.25]],   # third expert wins at the equality
            [[-.05,-1.],[.05,-1.]]],dtype=torch.double)
        rows = list(probe({'base':model(lambda t:.4*t)},paths,math.sqrt(2)))
        self.assertEqual([r['policy'] for r in rows],['line','hermite'])
        expected = dict(switches=5,inside=3,fail=4,fail_inside=3,only_outside=1,
                        failed_owner=2,valid=4,interrupted=1,interrupted_fail=1,
                        endpoint_only=3,tie_fail=0,both_failed=0,tie_only=0)
        for row in rows:
            self.assertEqual({k:row[k] for k in expected},expected)
            self.assertAlmostEqual(row['side_max'],.16)
            self.assertAlmostEqual(row['tie_gap_max'],0.)
            # The speed-normalized derivative jump is independent of step length.
            self.assertAlmostEqual(row['velocity_gap_max'],.4)
            self.assertAlmostEqual(row['velocity_error_max'],.4)

    def test_endpoint_checks_can_miss_an_interior_seam(self):
        paths = torch.tensor([[[-1.,-1.],[1.,-1.]]],dtype=torch.double)
        nets = {'base':model(lambda x:x*0),'bump':model(lambda x:.08*(1-x.square()))}
        rows = list(probe(nets,paths,math.sqrt(2)))
        self.assertEqual(len(rows),4)
        for row in rows:
            bump = row['tag']=='bump'
            self.assertEqual(row['fail'],0)
            self.assertEqual(row['tie_only'],int(bump))
            self.assertAlmostEqual(row['tie_gap_max'],.08 if bump else 0.)
            self.assertAlmostEqual(row['velocity_gap_max'],0.)
