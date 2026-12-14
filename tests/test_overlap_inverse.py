"""Differential fitting and ordered target support."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from compact_model import features
    from overlap_inverse import solve,frequency
    from overlap_residual import slack,split
    from overlap_return import Return


class OverlapInverseTests(unittest.TestCase):
    def test_return_uses_only_z(self):
        # phi(psi(z))=.75 z. The exact inverse has output z/.75.
        shared = torch.nn.Identity()
        encoder = torch.nn.Linear(2,2,bias=False).double()
        encoder.weight.data.copy_(torch.eye(2)*(.75/8))
        z = torch.tensor([[.1,-.2],[.5,.125]],dtype=torch.double)
        model = Return(encoder,torch.nn.Identity(),shared,2.,0)
        torch.testing.assert_close(model(z),z)
        model.steps = 3
        torch.testing.assert_close(model(z),z*(1+.25+.25**2+.25**3))
        derivative = torch.func.jvp(model,(z,),(z,))[1]
        torch.testing.assert_close(derivative,model(z))
        model.radius = .01
        self.assertTrue(((model(z)-z).norm(dim=1)<=.0200001).all())

    def test_tangent_and_normal(self):
        b = torch.tensor([[[0.,1.],[0.,0.],[1.,0.]]])
        t,n = split(torch.tensor([[4.,-1.,2.]]),b)
        torch.testing.assert_close(t,torch.tensor([[4.,0.,2.]]))
        torch.testing.assert_close(n,torch.tensor([[0.,-1.,0.]]))

    def test_open_domain_and_ties(self):
        s = torch.tensor([[3.,3.,1.],[2.,1.5,0.],[2.,0.,1.25]])
        m = slack(s,torch.tensor([1,1,2]))
        torch.testing.assert_close(m,torch.tensor([.5,0.,-.25]))
        self.assertEqual((m>0).tolist(),[True,False,False])

    def test_nested_frequencies(self):
        w = torch.arange(21,dtype=torch.double).view(3,7)
        a = frequency(w,8)
        torch.testing.assert_close(a[:,:7],w)
        torch.testing.assert_close(a,frequency(w,8))
        self.assertFalse(torch.equal(a,frequency(w,7)))

    def test_derivative_fit_vs_stacked_system(self):
        rng = torch.Generator().manual_seed(843)
        def rand(*shape):
            return torch.randn(*shape,generator=rng,dtype=torch.double)
        f,x,w = rand(44,3),rand(44,5),rand(3,7)
        v,b,r = rand(44,2,3),rand(44,2,5),rand(44).abs()
        gap = rand(44).abs()
        both = torch.arange(44)%3==1
        for jet in (False,True):
            for focus in (False,True):
                result = solve((f,x,gap,v,b,r,both),w,jet,focus)
                decay = (gap-.5).clamp_min(0.)
                weight = ((1.e-7+(-16*decay).exp())*(1.+3.*both) if focus else
                          1.e-4+.9999*(-4*decay).exp()).sqrt()[:,None]
                design,target = [features(f,w)*weight],[x*weight]
                if jet:
                    scale = weight*r[:,None]*.25/(2**.5)
                    for j in range(2):
                        a = f@w
                        da = v[:,j]@w
                        deriv = torch.cat((a.cos()*da,-a.sin()*da,v[:,j],torch.zeros_like(r[:,None])),1)
                        design.append(scale*deriv)
                        target.append(scale*b[:,j])
                width = result.shape[0]
                design.append(torch.eye(width,dtype=w.dtype)*1.e-7**.5)
                target.append(w.new_zeros(width,x.shape[1]))
                expected = torch.linalg.lstsq(torch.cat(design),torch.cat(target)).solution
                torch.testing.assert_close(result,expected,rtol=1.e-7,atol=1.e-8)
