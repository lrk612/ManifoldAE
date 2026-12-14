"""Damping, locality and fallback of the guarded implicit inverse."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import implicit_guard
    from implicit_check import Projected
    from implicit_fit import fit
    from implicit_guard import Local,Trust,guarded,weight


class ImplicitGuardTests(unittest.TestCase):
    def test_invalid_scale(self):
        for value in (0.,-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                weight(torch.zeros(1,2),value)
            with self.assertRaises(ValueError):
                guarded(None,None,None,None,'cpu',scale=value)

    def test_damped_circle_jacobian(self):
        t = torch.arange(128,dtype=torch.double)*(2*torch.pi/128)
        x = torch.stack((t.cos(),t.sin()),1)
        level,row = fit(x,1,damping=.02)
        # The unit coefficient vector represents (x^2+y^2-1)/sqrt(3).
        g2 = 4./3.
        floor = 1.e-12+.02**2*g2
        self.assertAlmostEqual(row['floor'],floor,places=12)
        self.assertAlmostEqual(level.floor,floor,places=12)
        radial = x[:4]
        tangent = torch.stack((-radial[:,1],radial[:,0]),1)
        project = lambda u:level(u,steps=1)
        _,n = torch.func.jvp(project,(radial,),(radial,))
        _,b = torch.func.jvp(project,(radial,),(tangent,))
        expected = 1.-g2/(1.001*g2+floor)
        torch.testing.assert_close(n,expected*radial,rtol=0.,atol=1.e-11)
        torch.testing.assert_close(b,tangent,rtol=0.,atol=1.e-11)

    def test_trust_uses_projection_displacement_per_point(self):
        h = torch.tensor([[0.,0.],[.3,.4],[1.,0.]],dtype=torch.double)
        y = 2*h
        w = h.new_tensor([[1.],[.5],[1./65]])
        torch.testing.assert_close(weight(-y,1.),w)
        model = Trust(lambda u:2*u,torch.zeros_like,1.)
        actual,dy = torch.func.jvp(model,(h,),(h,))
        torch.testing.assert_close(actual,y*(1-w))
        torch.testing.assert_close(dy,y*(1-w+6*w*(1-w)))

    def test_local_reuses_initial_trust_and_differentiates_it(self):
        # The round trip returns u/2. At z=1 the first trust is 1/2,
        # so every update follows u_next=z+u/4 without clipping.
        model = Local(lambda x:x/16,nn.Identity(),nn.Identity(),1.,3,.5)
        z = torch.ones(1,1,dtype=torch.double)
        y,v = torch.func.jvp(model,(z,),(z,))
        a = .25
        g = 1+a+a*a+a**3
        self.assertAlmostEqual(y.item(),g)
        self.assertAlmostEqual(v.item(),g-.75*(1+2*a+3*a*a))
        model.steps = 0
        torch.testing.assert_close(model(z),z)

    def test_local_clipping_join_and_decay(self):
        model = Local(torch.zeros_like,nn.Identity(),nn.Identity(),1.,1,1.)
        z = torch.tensor([[0.],[1.-1.e-7],[1.],[1.+1.e-7],[10.]],dtype=torch.double)
        y,v = torch.func.jvp(model,(z,),(torch.ones_like(z),))
        self.assertTrue(torch.isfinite(v).all())
        self.assertAlmostEqual(v[0].item(),2.)
        self.assertAlmostEqual(y[2].item(),1.5)
        self.assertLess(float(v[1:4].abs().max()),2.e-6)
        self.assertAlmostEqual(y[-1].item(),10.+(1.+torch.tanh(z[-1]-1).item())/(1.+10**6))

    def test_guarded_fallback_and_shared_projection(self):
        for enabled in (False,True):
            with self.subTest(enabled=enabled):
                original = nn.Identity()
                dec = Projected(original,nn.Identity()) if enabled else original
                teachers = [SimpleNamespace(decoder=SimpleNamespace(radius=r)) for r in (.2,.3)]
                source = SimpleNamespace(autoencoder=SimpleNamespace(dec=dec),
                                         moe=SimpleNamespace(experts=teachers))
                experts = [SimpleNamespace(encoder=nn.Identity(),decoder=nn.Identity()) for _ in teachers]
                old = [e.decoder for e in experts]
                model = SimpleNamespace(autoencoder=SimpleNamespace(dec=None),
                                        moe=SimpleNamespace(experts=experts))
                with patch.object(implicit_guard,'build',return_value=model):
                    result = guarded(None,None,None,None,'cpu',steps=3,scale=.5,source=source)
                shared = result.autoencoder.dec
                if not enabled:
                    self.assertIs(shared,original)
                    for e,d in zip(experts,old):
                        self.assertIs(e.decoder,d)
                    continue
                self.assertIsInstance(shared,Trust)
                self.assertIs(shared.decoder,original)
                self.assertAlmostEqual(shared.limit,.025)
                for e,d,t in zip(experts,old,teachers):
                    local = e.decoder
                    self.assertIsInstance(local,Local)
                    self.assertIs(local.shared,shared)
                    self.assertIs(local.encoder,e.encoder)
                    self.assertIs(local.decoder,d)
                    self.assertEqual((local.radius,local.scale,local.steps),(t.decoder.radius,.5,3))


if __name__=='__main__':
    unittest.main()
