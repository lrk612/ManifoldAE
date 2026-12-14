"""Piecewise linear contacts and paired sampling."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from separator_budget import distances
    from separator_contact import Contact,half_edges
    from separator_geom import axis,gap


class ContactTests(unittest.TestCase):
    def test_geometry_at_minimum(self):
        g = torch.Generator().manual_seed(468)
        x,y = torch.randn(2,64,2,3,4,dtype=torch.double,generator=g)
        pick,cost,span = distances(x,y,witness=True)
        a = half_edges(y,pick)
        n,d = axis(a)
        torch.testing.assert_close(d,cost)
        torch.testing.assert_close(gap(a,n),cost)
        torch.testing.assert_close(cost/span,distances(x,y)[:,2])
        self.assertEqual(pick.unique().tolist(),[0,1,2,3])

    def test_midpoint_reused_by_both_sides(self):
        vals = torch.arange(6.).view(1,2,3,1).expand(4,-1,-1,-1)
        out = half_edges(vals,torch.arange(4))
        self.assertEqual(out.squeeze(-1).tolist(),[[[0,1],[3,4]],[[0,1],[4,5]],[[1,2],[3,4]],[[1,2],[4,5]]])

    def test_paired_sampling_updates_the_shared_decoder(self):
        cfg = SimpleNamespace(steps=10,seed=2,batch=128)
        x = torch.arange(612.,dtype=torch.double).reshape(102,3,2)/6
        pair = torch.stack([torch.arange(100),torch.arange(100)+2],1)
        k = torch.arange(100)%2
        n = torch.tensor([[1.,0.]]).expand(100,-1)
        bank = (x,x,pair,k,n,torch.ones(100),torch.arange(100)%4,torch.tensor([17]))
        wide,rare,protect = [Contact(bank,m,1.,cfg) for m in ('wide','rare','protect')]
        torch.testing.assert_close(rare.tape,protect.tape)
        torch.testing.assert_close(wide.tape[:,::2],rare.tape[:,::2])
        self.assertTrue((rare.tape[:,1::2]==17).all())
        alpha = torch.tensor(.05,requires_grad=True)
        net = SimpleNamespace(autoencoder=SimpleNamespace(decode=lambda z:z*alpha),moe=None)
        def experts(m,h):
            return h[:,None].expand(-1,2,-1),None
        with patch.dict(Contact.draw.__globals__,experts=experts):
            a,b = rare(net),protect(net)
            self.assertGreater(float(b),float(a))
            (b-a).backward()
            self.assertLess(float(alpha.grad),0.)


if __name__=='__main__':
    unittest.main()
