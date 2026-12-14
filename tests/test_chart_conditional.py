"""Independent checks of local conditional losses on synthetic training clouds."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_conditional import TAGS,conditional,moments,penalty
    from chart_noise import response
    from chart_tracks import archive,variants
    from core.model import MoE_AE
    from patch_model import Model


class Clean(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,f):
        return f.square()


class ChartConditionalTests(unittest.TestCase):
    def test_weighted_velocity_decomposes_after_nonlinear_decoding(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            net = Model(Clean(),MoE_AE(2,1,2)).double()
            x,eps = torch.randn(2,12,2,dtype=torch.double)
        parts = response(net,x,eps,.5)
        torch.testing.assert_close(parts[:,:3].sum(1),parts[:,3])
        torch.testing.assert_close(parts[:,3]+parts[:,4],parts[:,5])
        self.assertGreater(float(parts[:,4].detach().sum()),0.)
        self.assertLess(float(parts[:,7].detach().max()),1.e-12)
        for i,sign in enumerate((1.,-1.)):
            h = x+sign*eps/99.
            y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
            target = (net.moe.gate(h).softmax(1)*((y-x[:,None])*100.).square().mean(2)).sum(1)
            torch.testing.assert_close(parts.chunk(2)[i][:,5],target)

    def test_moments_are_local_and_translation_invariant(self):
        x = torch.tensor([[0.,3.],[2.,1.],[1.,4.],[8.,0.]],dtype=torch.double)
        z = x.new_tensor([[2.],[0.],[4.],[6.]])
        ids = torch.tensor([[0,1],[2,3]])
        # For two points, each covariance is a quarter of the difference product.
        expected = (x.new_ones(2,1,1),x.new_tensor([[[-1.,1.]],[[3.5,-2.]]]),
                    x.new_tensor([2.,16.25]))
        torch.testing.assert_close(moments(x,z,ids),expected)
        torch.testing.assert_close(moments(x+x.new_tensor([9.,-2.]),z+13,ids),expected)

    def test_normal_equations_against_explicit_first_order_loss(self):
        rng = torch.Generator().manual_seed(51)
        def draw(*shape):
            return torch.randn(*shape,dtype=torch.double,generator=rng)
        x,z = draw(7,3),draw(7,2)
        ids = torch.tensor([[0,1,3,6],[1,2,3,4],[2,5,4,0]])
        dA,dy = draw(3,2,4),draw(3,2,3)
        weights = x.new_tensor([1.,0.,.15])
        dx = x[ids]-x[ids].mean(1,keepdim=True)
        dz = z[ids]-z[ids].mean(1,keepdim=True)
        for J in (x.new_zeros(3,2,3),draw(3,2,3)):
            G,H,_ = conditional(dA,dy,moments(x,z,ids),weights,2.,J@J.mT)
            # Six symmetric samples have exactly zero mean and covariance JJ^T.
            noise = 3**.5*torch.cat((J.mT,-J.mT),1)
            noisy = dz[:,:,None,:]+noise[:,None,:,:]
            W = draw(4,3).requires_grad_()
            slope = dy+dA@W
            residual = dx[:,:,None,:]-noisy@slope[:,None]
            mse = residual.square().sum(-1).mean((1,2))
            energy = dx.square().sum(-1).mean(1)
            loss = .5*(.025*2.)**2*(weights*mse/energy).sum()
            grad, = torch.autograd.grad(loss,W)
            torch.testing.assert_close(G@W-H,grad,atol=1.e-12,rtol=1.e-10)

    def test_rank_deficiency_and_explained_fraction(self):
        t = torch.tensor([[-1.],[1.]],dtype=torch.double)
        z = torch.cat((t,2*t),1)
        ids = torch.tensor([[0,1]])
        def fit(x,codes,noise=0.):
            return conditional(t.new_ones(1,2,1),t.new_zeros(1,2,1),
                               moments(x,codes,ids),t.new_ones(1),1.,noise)
        # The unique nonzero code variance is 5. Unit isotropic noise adds 1.
        self.assertAlmostEqual(fit(t,z)[2]['explained'],1.)
        stats = fit(t,z,torch.eye(2,dtype=t.dtype))[2]
        self.assertAlmostEqual(stats['explained'],5/6)
        self.assertAlmostEqual(stats['p05'],5/6)
        G,H,zero = fit(t,0*z)
        self.assertEqual(zero['explained'],0.)
        self.assertEqual(float(G.norm()+H.norm()),0.)
        with self.assertRaises(ValueError):
            fit(0*t,z)

    def test_penalty_uses_whitened_neighbors_and_encoder_noise(self):
        x = torch.randn(40,2,dtype=torch.double,generator=torch.Generator().manual_seed(71))
        E = x.new_tensor([[.3,1.],[-.4,.5]])
        z,w = x@E,x.new_ones(len(x))
        def design(u):
            return torch.cat((u,u.prod(1,keepdim=True)),1)
        expert = SimpleNamespace(encoder=lambda u:u@E,decoder=lambda u:2*u)
        local = SimpleNamespace(origin=z.mean(0),precondition=x.new_tensor([[10.,0.],[0.,1.]]),design=design)
        result = penalty(SimpleNamespace(autoencoder=Clean()),expert,local,x,z,w,1.)
        def nearest(u):
            dist = (u[:,None]-u[None]).square().sum(2)
            return dist.fill_diagonal_(torch.inf).argsort(1)[:,:32]
        obs,code = nearest(x),nearest(z@local.precondition)
        self.assertFalse(torch.equal(obs.sort(1).values,code.sort(1).values))
        I = torch.eye(2,dtype=x.dtype).expand(len(x),2,2)
        dA = torch.cat((I,z.flip(1).unsqueeze(2)),2)
        dy = torch.diag_embed(8*z)
        for key,idx in [('obs_cov',obs),('code_cov',code),('noise_cov',code)]:
            noise = (.01/.99)**2*(E.T@E) if key=='noise_cov' else 0.
            target = conditional(dA,dy,moments(x,z,idx),w,1.,noise)
            torch.testing.assert_close(result[key],target,atol=1.e-11,rtol=1.e-9)
        self.assertLess(result['noise_cov'][2]['explained'],result['code_cov'][2]['explained'])

    def test_track_variants_register_all_three_penalties(self):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,2,2).double()
        moe.gate = nn.Identity()
        for e in moe.experts:
            e.encoder,e.decoder = nn.Identity(),nn.Identity()
        t = torch.linspace(-1.,1.,24,dtype=torch.double)
        x = torch.stack((t,.1*t.cos()),1)
        models,log = variants(Model(Clean(),moe),x,archive(x,[x[None]]),penalty=penalty,tags=TAGS)
        self.assertEqual(set(models),{'base','obs_cov','code_cov','noise_cov'})
        self.assertEqual(len(log),6)
        for row in log:
            self.assertGreater(row['centers'],0)
            self.assertGreater(row['explained'],0.)
            self.assertTrue(0. <= row['p05'] <= 1.+1.e-10)
