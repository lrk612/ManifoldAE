"""Validate local second derivatives, Hessian domination and unmodified soft decoding."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import metric_step as ms
    from step_eval import explicit,same_cover
    from verify import encode


class MetricTests(unittest.TestCase):
    def test_nested_derivatives(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            branch = nn.Sequential(nn.Linear(2,3),nn.Softplus(3.),nn.Linear(3,4)).double()
            head = nn.Sequential(nn.Softplus(.7),nn.Linear(4,5)).double()
            z = torch.randn(16,2,dtype=torch.double)
        y,B,H = ms.jet(branch,head,z)
        def decode(u):
            return head(branch(u))
        self.assertTrue(torch.equal(y,decode(z)))
        torch.testing.assert_close(B,torch.func.vmap(torch.func.jacrev(decode))(z))
        torch.testing.assert_close(H,torch.func.vmap(torch.func.hessian(decode))(z),atol=1.e-9,rtol=1.e-8)

    def test_curvature_energies_dominate_the_signed_term(self):
        g = torch.Generator().manual_seed(33)
        for d in (1,2,3):
            noise = lambda *s:torch.randn(*s,generator=g,dtype=torch.double)
            B,r,T = noise(20,4,d),noise(20,4),noise(20,4,d,d)
            H = .5*(T+T.mT)
            M = B.mT@B
            reg = .01*M.diagonal(dim1=1,dim2=2).mean(1)+1.e-12
            M = M+reg[:,None,None]*torch.eye(d,dtype=B.dtype)
            C = (H*r[:,:,None,None]).sum(1)
            L = torch.linalg.inv(torch.linalg.cholesky(M))
            exact = ms.temper(B,H,r,'contract')
            bound = ms.temper(B,H,r,'envelope')
            torch.testing.assert_close(exact,(1.+(L@C@L.mT).square().sum((1,2))).sqrt())
            self.assertTrue((bound>=exact-1.e-10).all())
            self.assertTrue((torch.linalg.eigvalsh(exact[:,None,None]*M-C)>0.).all())
            torch.testing.assert_close(ms.temper(B,H,r*0,'contract'),torch.ones_like(exact))

    def test_switch_derivative_includes_change_of_damping(self):
        from test_curvature_step import CurvatureTests
        data = CurvatureTests()
        data.setUp()
        models = ms.variants(data.ref)
        x = data.x[::4]
        same_cover(models,x,.65)
        for name,model in models.items():
            explicit(model,x,.65)
            if name in ('base','second'):
                continue
            for e in model.moe.experts:
                def rec(v):
                    h = encode(model,v)
                    return model.autoencoder.decode(e.decoder(e.encoder(h)))
                v = x.roll(1,1)
                _,deriv = torch.func.jvp(rec,(x,),(v,))
                ref = (rec(x+1.e-5*v)-rec(x-1.e-5*v))/2.e-5
                torch.testing.assert_close(deriv,ref,atol=1.e-8,rtol=1.e-6)


if __name__=='__main__':
    unittest.main()
