"""Transverse order penalties and the selection of previously ordered windows."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from braid_cover import assess,signed
    from braid_guard import safeguard
    from braid_loss import penalty,prepare,samples,transverse


class Order(unittest.TestCase):
    def test_magnitude_alone_can_miss_a_flip(self):
        w = torch.tensor([[[0.,1.],[0.,-1.],[0.,1.]],[[0.,-1.],[0.,-1.],[0.,-1.]]])
        m = torch.ones(2,3)
        torch.testing.assert_close(penalty(w,m,'norm'),torch.zeros(2))
        for v in (w,-w,w.flip(1),w.flip(2)):
            torch.testing.assert_close(penalty(v,m,'side'),torch.tensor([4/3,0.]))

    def test_gradient_corrects_only_the_offending_sample(self):
        w = torch.tensor([[[0.,2.],[0.,-.5],[0.,1.]]],requires_grad=True)
        loss = penalty(w,torch.ones(1,3),'side')
        loss.backward()
        torch.testing.assert_close(w.grad,torch.tensor([[[0.,0.],[0.,-1.],[0.,0.]]]))

    def test_degenerate_margin_and_invalid_input(self):
        w = torch.zeros(1,3,2,requires_grad=True)
        m = torch.tensor([[0.,.0002,.0004]])
        loss = penalty(w,m,'side')
        self.assertAlmostEqual(loss.item(),1.25/3)
        loss.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        for args in ((w[:,:,:1],m,'side'),(w,m[:,:1],'side'),(w,m,'unknown')):
            with self.assertRaises(ValueError):
                penalty(*args)

    def test_preserve_uses_half_gap_capped_by_margin(self):
        w = torch.tensor([[[0.,-1.],[0.,-8.]]])
        old,direction = signed(w)
        torch.testing.assert_close(old,torch.tensor([[1.,8.]]))
        torch.testing.assert_close(direction,torch.tensor([[0.,-1.]]))
        margin = torch.full_like(old,2.)
        z = torch.tensor([[[0.,-.5],[0.,-2.]]])
        self.assertEqual(safeguard(z,direction,margin,old,False).item(),0.)
        self.assertAlmostEqual(safeguard(z,direction,margin,old,True).item(),.75**2/2)
        # Reversing both sides keeps magnitudes but violates the original sign.
        self.assertAlmostEqual(safeguard(-z,direction,margin,old,False).item(),(.5**2+4)/2)


def linear_expert(scale):
    layers = nn.Sequential(nn.Linear(2,2),nn.Identity(),nn.Linear(2,2))
    with torch.no_grad():
        for i in (0,2):
            layers[i].bias.zero_()
            layers[i].weight.copy_(torch.eye(2))
        layers[0].weight.mul_(scale)
    return SimpleNamespace(encoder=layers)


class Sampling(unittest.TestCase):
    def setUp(self):
        self.net = SimpleNamespace(autoencoder=SimpleNamespace(encode=lambda x,t:x/t),
                                   moe=SimpleNamespace(experts=[linear_expert(1.),linear_expert(2.)]))
        # The fourth candidate has opposite endpoint signs, the fifth touches zero.
        a = torch.tensor([[0.,0.],[0.,.02],[0.,-.1],[0.,.01],[0.,.01],[0.,0.]],dtype=torch.double)
        b = a.clone()
        b[:,0] = 1.
        b[4:,1] = -.01
        self.data = (a,b,b-a,b-a)
        self.pool = dict(pair=torch.tensor([[0,1],[0,2],[0,3],[0,4],[0,5]]),
                         k=torch.tensor([0,1,1,0,0]),
                         axis=torch.tensor([[1.,0.]]).expand(5,2),
                         t=torch.linspace(0.,1.,5,dtype=torch.double).expand(5,2,5),
                         marked=torch.tensor([False,False,True,False,False]),
                         transform=torch.tensor([[[1.,0.],[0.,1.]],[[1.,0.],[3.,4.]]]))

    def test_hermite_at_independent_edge_times(self):
        a,b = torch.zeros(2,1),torch.ones(2,1)
        d = torch.tensor([[3.],[2.]])
        t = torch.tensor([[[0.,.5,1.],[.25,.75,1.]]])
        p = samples((a,b,a,d),torch.tensor([[0,1]]),t)
        torch.testing.assert_close(p[0,0,:,0],t[0,0]**3)
        torch.testing.assert_close(p[0,1,:,0],t[0,1]**2)

    def test_per_chart_whitening_before_normal_projection(self):
        bank = dict(group=self.pool,transform=self.pool['transform'])
        args = prepare(self.net,self.data,bank,'group',1.)
        w = transverse(self.net,*args)
        torch.testing.assert_close(args[3][:2],torch.tensor([[.004],[.01]]).expand(2,5))
        torch.testing.assert_close(w[:2],torch.tensor([[0.,.02],[0.,-.8]])[:,None].expand(2,5,2))

    def test_exclude_flagged_reversed_and_touching(self):
        ix,ratio = assess(self.net,self.data,1.,self.pool)
        self.assertEqual(ix.tolist(),[0,1])
        torch.testing.assert_close(ratio,torch.tensor([5.,80.]))
