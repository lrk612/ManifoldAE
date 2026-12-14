"""Validate local graph evaluation independently of the factorized implementation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import shared_surface as ss
    from surface_replay import layout
    from surface_window import compare
    from step_eval import explicit,same_cover
    from verify import encode


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(31)
        u,v = torch.rand((2,180),generator=g,dtype=torch.double).unbind()
        self.x = torch.stack((u,v,u*v+.3*v.square(),u.square()+v),1)
        self.basis,self.fit = ss.fit(self.x,2,count=18,k=24)

    def test_factoring_and_full_derivative(self):
        for use_graph in [True,False]:
            f = ss.Surface(self.basis,use_graph)
            x = self.x[::9]+.015
            local = (x-f.mean)/f.radius
            offset = local[:,None]-f.c[None]
            weights = (-.5*(offset/f.width).square().sum(2)).exp()
            weights = weights/(weights.sum(1,keepdim=True)+torch.exp(x.new_tensor(-8.)))
            q = (offset.unsqueeze(-2)@f.Q).squeeze(-2)
            y = f.c[None]+(q.unsqueeze(-2)@f.Q.mT).squeeze(-2)
            if use_graph:
                A = ss.features(q/f.length[None,:,None])
                y += (A.unsqueeze(-2)@f.W).squeeze(-2)
            delta = (weights[:,:,None]*(y-local[:,None])).sum(1)
            expected = x+f.radius*delta/(1.+delta.square().sum(1,keepdim=True)/.05**2).sqrt()
            torch.testing.assert_close(f(x),expected)
            v = x.roll(1,1)
            _,deriv = torch.func.jvp(f,(x,),(v,))
            fd = (f(x+v*1.e-6)-f(x-v*1.e-6))/2.e-6
            torch.testing.assert_close(deriv,fd,atol=1.e-8,rtol=1.e-6)
            self.assertLessEqual(float((f(x)-x).norm(dim=1).max()),.05*f.radius)
            torch.testing.assert_close(f(x+1.e3),x+1.e3)

    def test_trimming_and_matched_mass(self):
        with self.assertRaises(ValueError):
            ss.Surface(self.basis,True,'other')
        x = self.x[::8]+.01
        local = (x-self.basis['mean'])/self.basis['radius']
        c = self.basis['c']
        radius = self.basis['cutoff']
        distances = torch.cdist((self.x-self.basis['mean'])/self.basis['radius'],c)
        torch.testing.assert_close(radius,distances.kthvalue(24,dim=0).values)
        d = torch.cdist(local,c)
        kernel = (-.5*(d/self.basis['width']).square()).exp()
        active = kernel*(1.-(d/radius).square()).clamp_min(0.).pow(3)
        mass = active.sum(1,keepdim=True)
        for mode in ('scaled','trimmed'):
            f = ss.Surface(self.basis,True,mode)
            w = active/(.25+mass)
            if mode=='scaled':
                w = kernel/kernel.sum(1,keepdim=True)*mass/(.25+mass)
            else:
                self.assertTrue((w[d>=radius]==0).all())
            q = ((local[:,None]-c).unsqueeze(-2)@f.Q).squeeze(-2)
            A = ss.features(q/f.length[None,:,None])
            y = c+(q.unsqueeze(-2)@f.Q.mT).squeeze(-2)+(A.unsqueeze(-2)@f.W).squeeze(-2)
            delta = (w[:,:,None]*(y-local[:,None])).sum(1)
            expected = x+f.radius*delta/(1.+delta.square().sum(1,keepdim=True)/.05**2).sqrt()
            torch.testing.assert_close(f(x),expected)
            v = x.roll(1,1)
            _,deriv = torch.func.jvp(f,(x,),(v,))
            fd = (f(x+v*1.e-6)-f(x-v*1.e-6))/2.e-6
            torch.testing.assert_close(deriv,fd,atol=1.e-8,rtol=1.e-6)
            torch.testing.assert_close(f(x+3.),x+3.,rtol=0.,atol=0.)

    def test_rigid_motion_and_global_scale(self):
        g = torch.Generator().manual_seed(132)
        O = torch.linalg.qr(torch.randn((4,4),generator=g,dtype=torch.double))[0]
        change = lambda x:3.2*x@O+.3
        basis,_ = ss.fit(change(self.x),2,count=18,k=24)
        for q in (True,False):
            a,b = ss.Surface(self.basis,q),ss.Surface(basis,q)
            torch.testing.assert_close(change(a(self.x)),b(change(self.x)),atol=1.e-9,rtol=1.e-9)
        with self.assertRaises(ValueError):
            ss.fit(torch.ones_like(self.x),2)

    def test_only_the_decoded_point_is_used(self):
        from test_curvature_step import CurvatureTests
        test = CurvatureTests()
        test.setUp()
        ref,x = test.ref,test.x
        models,_ = ss.compare(ref,x)
        same_cover(models,x,.65)
        windowed,stats = compare(ref,x)
        self.assertGreaterEqual(stats[0]['majority'],stats[0]['uncovered'])
        self.assertTrue(0<=stats[0]['retained']<=1)
        models.update(windowed)
        same_cover(models,x,.65)
        for tag in ('plane','quadratic','scaled','trimmed'):
            m = models[tag]
            explicit(m,x,.65)
            t = torch.linspace(.65,.99,len(x),dtype=x.dtype)[:,None]
            replay = layout(m,t*x,t)
            self.assertEqual(replay['grouped'],0.)
            self.assertLess(replay['noisy_check'],1.e-10)
            for e,a in zip(m.moe.experts,ref.moe.experts):
                f,z = e(encode(m,x))
                torch.testing.assert_close(z,a.encoder(encode(ref,x)))
                torch.testing.assert_close(m.autoencoder.decode(f),
                    m.autoencoder.layer(ref.autoencoder.decode(a.decoder(z))))


if __name__=='__main__':
    unittest.main()
