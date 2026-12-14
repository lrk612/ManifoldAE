"""Time derivatives and local least-squares objectives of nonlinear chart maps."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import jet_fit as jet
    from edge_fit import Shift


class JetFitTests(unittest.TestCase):
    def setUp(self):
        x = torch.tensor([[0.,.3],[.3,-.2],[.5,.5],[1.,-.1],[1.4,-.6],
                          [1.7,.2],[2.2,.7],[2.3,-.3],[2.9,.5]],dtype=torch.double)
        self.x,self.unit = x,.83
        self.ids = torch.arange(len(x)-1)
        self.mid,self.vel = .5*(x[1:]+x[:-1]),x.diff(dim=0)
        self.basis = dict(c=x[[2,4,6,8]],w=x.new_tensor([.8,.6,.5,1.]))

        def linear(weight):
            with torch.random.fork_rng(devices=[]):
                layer = nn.Linear(2,2,bias=False).double()
            layer.weight = nn.Parameter(x.new_tensor(weight),requires_grad=False)
            return layer
        private = nn.Sequential(linear([[1.,-.3],[.2,.8]]),nn.Softplus(beta=1.3))
        shared = nn.Sequential(linear([[.9,.2],[-.3,.7]]))
        def encoder(h):
            a,b = h[:,:2].unbind(1)
            return torch.stack([1.2*a+.04*b*b,.7*b+.05*a*b],1)
        encoder.shared = shared
        self.expert = SimpleNamespace(encoder=encoder,decoder=private)
        ae = SimpleNamespace(encode=lambda q,t:torch.cat([q/t,t],1),decode=shared)
        gate = lambda h:torch.stack([h[:,0],torch.zeros_like(h[:,0])],1)
        self.net = SimpleNamespace(autoencoder=ae,moe=SimpleNamespace(gate=gate,experts=[self.expert]))

    def test_geometry_along_motion_and_flat_overlap(self):
        x = self.x
        dx = torch.stack([x[:,1]+.1,.2-x[:,0]],1)
        (z,A),(dz,dA) = jet.geometry(self.net,0,x,dx,**self.basis)
        c,w = self.basis.values()
        def design(q):
            t = ((q[:,:1]-.5)/2).clamp(0.,1.)
            radial = torch.exp(-.5*(q[:,None]-c).square().sum(2)/w.square())
            return t.square()*(3.-2.*t)*radial
        torch.testing.assert_close(z,self.expert.encoder(x))
        torch.testing.assert_close(A,design(x))
        # The third row lies exactly on the margin. Check its derivative analytically.
        self.assertEqual(int(A[:3].count_nonzero()+dA[:3].count_nonzero()),0)
        eps = 1.e-5
        for value,fn in ((dz,self.expert.encoder),(dA,design)):
            num = (fn(x+eps*dx)-fn(x-eps*dx))/(2*eps)
            torch.testing.assert_close(value[3:],num[3:],atol=1.e-9,rtol=1.e-8)
        self.assertGreater(float(dA.norm()),.1)

    def test_nonlinear_inverse_and_moving_frame_by_central_differences(self):
        z,dz = self.mid,self.vel
        (y,T),(dy,dT) = jet.derivative(self.expert,z,dz)
        def decode(q):
            return self.net.autoencoder.decode(self.expert.decoder(q))
        frame = torch.func.vmap(torch.func.jacrev(decode))
        eps = 1.e-5
        for actual,delta,fn in ((y,dy,decode),(T,dT,frame)):
            torch.testing.assert_close(actual,fn(z))
            num = (fn(z+eps*dz)-fn(z-eps*dz))/(2*eps)
            torch.testing.assert_close(delta,num,atol=1.e-10,rtol=1.e-8)
        self.assertGreater(float(dT.norm()),.1)

    @torch.no_grad()
    def fits(self,n=None):
        return list(jet.fit(self.net,0,self.x,self.ids[:n],self.mid[:n],
                            self.vel[:n],self.unit,self.basis))

    def test_fit_matches_explicit_linearization_and_nonlinear_replay(self):
        net,x,unit = self.net,self.x,self.unit
        enc,dec = self.expert.encoder,self.expert.decoder
        _,W = jet.normalize(x,enc(x))
        W = W*unit
        # With eight edges, all non-adjacent pairs fit in the neighborhood budget.
        i,j = torch.where((self.ids[:,None]-self.ids).abs()>1)
        zero = x.new_zeros(len(self.basis['c']),2)

        def residual(coef):
            shift = Shift(enc,**self.basis,coef=coef,gate=net.moe.gate,index=0)
            def predict(q):
                u = shift(jet.encode(net,q))
                return (u-enc(q))@W,u@W,net.autoencoder.decode(dec(u))
            drift,_,y = predict(x)
            _,(du,motion,rate) = torch.func.jvp(predict,(self.mid,),(self.vel,))
            def scaled(v):
                return v.flatten()/len(v)**.5
            return dict(change=.1**.5*scaled(drift),velocity=.5**.5*scaled(du),
                        ridge=1.e-5**.5*(coef@W).flatten(),field=scaled(motion[i]-motion[j]),
                        tangent=unit*scaled(rate-self.vel),error=unit*scaled(y-x))

        initial = residual(zero)
        jac = torch.func.jacrev(residual)(zero)
        fits = self.fits()
        self.assertEqual([t for t,_,_ in fits],['base','field','tangent','coupled','anchor'])
        for tag,state,row in fits:
            with self.subTest(tag=tag):
                self.assertEqual(row['neighbors'],len(i))
                coef = state['coef']
                updated = residual(coef)
                for key,metric in [('field','variation'),('tangent','tangent'),('error','error')]:
                    self.assertAlmostEqual(float(updated[key].norm()),row[metric],places=11)
                if tag=='base':
                    torch.testing.assert_close(coef,zero)
                    continue
                keys = ['change','velocity','ridge']
                if tag!='tangent':
                    keys.append('field')
                if tag!='field':
                    keys.append('tangent')
                if tag=='anchor':
                    keys.append('error')
                J = torch.cat([jac[key].flatten(1) for key in keys])
                b = torch.cat([initial[key] for key in keys])
                expected = torch.linalg.lstsq(J,-b).solution
                torch.testing.assert_close(coef.flatten(),expected,atol=1.e-10,rtol=1.e-9)
                self.assertLess(float((J@coef.flatten()+b).norm()),float(b.norm()))

    def test_degenerate_training_support_and_empty_graph(self):
        with self.assertRaisesRegex(ValueError,'No complete time edges'):
            self.fits(0)
        for _,state,row in self.fits(1):
            self.assertEqual((row['neighbors'],row['variation']),(0,0.))
            self.assertTrue(torch.isfinite(state['coef']).all())
        self.x = torch.zeros_like(self.x)
        with self.assertRaisesRegex(ValueError,'full-rank'):
            self.fits()

    def test_all_overlap_prohibits_any_correction(self):
        self.net.moe.gate = lambda h:h.new_zeros(len(h),2)
        fits = self.fits()
        for _,state,row in fits:
            self.assertEqual(int(state['coef'].count_nonzero()),0)
            self.assertEqual((row['drift'],row['change']),(0.,0.))
            for key in ('error','variation','tangent'):
                self.assertEqual(row[key],fits[0][2][key])


if __name__=='__main__':
    unittest.main()
