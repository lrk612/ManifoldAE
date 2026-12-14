"""Checks of the scalar chart gradient in a known tangent frame."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from normal_probe import measure
    from normal_path import segment


class Branch(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.encoder = nn.Linear(3,1,bias=False,dtype=torch.double)
        with torch.no_grad():
            self.encoder.weight.copy_(w)

    def forward(self,h):
        return h,self.encoder(h)


def model(w):
    encoder = SimpleNamespace(encode=lambda x,t:x/t)
    # Anchor and test owners can differ. The first chart has zero gradient.
    moe = SimpleNamespace(gate=lambda h:torch.stack((.1-h[:,1],h[:,1]),1),
                          experts=[Branch(torch.zeros_like(w)),Branch(w)])
    return SimpleNamespace(autoencoder=encoder,moe=moe)


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.chain = torch.zeros((6,3),dtype=torch.double)
        self.chain[:,0] = torch.arange(6)*2.
        self.w = torch.tensor([2.,3.,4.],dtype=torch.double)

    def test_tangent_normal_and_steps(self):
        # Offset 0.25 along tangent, 0.5 along y, no z.
        x = self.chain + self.chain.new_tensor([.25,.5,0.])
        net = model(self.w)
        r = measure(net,self.chain,x,.5)
        self.assertEqual((r['ends'],r['changed'],r['distinct']),(2,6,6))
        for key,expected in dict(tangent=4.,normal=10.,ratio=2.5,xstep=1.,zstep=4.,
                                 zgap=2.,zgap_steps=.5,perp_steps=.25,linear_t_steps=.125,
                                 linear_n_steps=.375,remainder_steps=0.).items():
            self.assertAlmostEqual(r[key+'_median'],expected)
            self.assertAlmostEqual(r[key+'_p95'],expected)
        self.assertTrue(all(e.encoder.weight.grad is None for e in net.moe.experts))
        rev = measure(net,self.chain.flip(0),x,2.)
        self.assertAlmostEqual(rev['ratio_median'],2.5)
        self.assertAlmostEqual(rev['xgap_steps_median'],r['xgap_steps_median'])

    def test_collapsed_chart_not_counted_as_stable(self):
        r = measure(model(self.w),self.chain,self.chain,.5)
        self.assertEqual((r['zero_t'],r['zero_step']),(6,6))
        self.assertIsNone(r['ratio_median'])
        self.assertIsNone(r['zgap_steps_p95'])

    def test_segment_uses_projected_code_owner_and_gradient(self):
        class Curved(nn.Module):
            def forward(self,x):
                return 2*x[:,:1]+x[:,1:2].square()
        net = model(self.w)
        net.moe.experts[1].encoder = Curved()
        chain = self.chain.new_tensor([[0.,0.,0.],[0.,2.,0.],[4.,2.,0.]])
        x = chain.new_tensor([[.4,.5,0.]]).repeat(67,1)
        vertex = measure(net,chain,x,1.)
        self.assertEqual((vertex['ends'],vertex['changed'],vertex['zero_t']),(67,67,67))
        self.assertAlmostEqual(vertex['zgap_median'],1.05)
        projected = measure(net,chain,x,1.,location=segment(chain,x))
        self.assertEqual((projected['ends'],projected['changed'],projected['distinct']),(0,0,1))
        for key,v in dict(xgap=.4,xstep=2.,zgap=.8,zstep=4.,tangent=1.,normal=2.,
                          linear_t_steps=0.,linear_n_steps=.2,remainder_steps=0.).items():
            self.assertAlmostEqual(projected[key+'_median'],v)

    def test_repeated_points_do_not_define_a_direction(self):
        with self.assertRaises(ValueError):
            measure(model(self.w),self.chain[:1].repeat(2,1),self.chain,.5)

    def test_closest_sample_may_be_on_the_other_turn(self):
        a = self.chain.new_tensor([[-2.,0.],[2.,0.],[2.,1.],[0.,1.]])
        x = self.chain.new_tensor([[0.,.1],[3.,-.2]])
        v,j,t,d = segment(a,x)
        self.assertEqual((int(v[0]),int(j[0])),(3,0))
        torch.testing.assert_close(t[0],x.new_tensor(.5))
        torch.testing.assert_close(d,x.new_tensor([.1,1.04**.5]))
        with self.assertRaises(ValueError):
            segment(a[:1].expand(2,-1),x)


if __name__=='__main__':
    unittest.main()
