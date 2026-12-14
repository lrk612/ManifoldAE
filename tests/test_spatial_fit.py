"""Calibration changes decoded observations while retaining the learned charts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import chart_regression
    from core.model import MoE_AE
    from patch_model import Model
    from spatial_fit import Scaled,basis,fit,install,overlap_caps
    from spatial_transfer import build


class Line(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return torch.stack((h[:,0],h[:,1].relu()),1)


class SpatialFitTests(unittest.TestCase):
    def setUp(self):
        u = torch.linspace(-1.,1.,48,dtype=torch.double)
        self.x = torch.stack((u,.03+.015*u),1)

    @torch.no_grad()
    def network(self,K=2):
        # Logits (u,0) switch once. Optional third chart has no training support.
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(2,1,K).double()
            moe.gate = nn.Linear(2,K).double()
            moe.gate.weight.zero_()
            moe.gate.weight[0,0] = 1.
            moe.gate.bias.copy_(self.x.new_tensor([0.,0.,-2.])[:K])
            for k,e in enumerate(moe.experts):
                e.encoder = nn.Linear(2,1,bias=False).double()
                e.encoder.weight.copy_(self.x.new_tensor([[1.,0.]]))
                e.decoder = nn.Sequential(nn.Linear(1,2)).double()
                e.decoder[0].weight.copy_(self.x.new_tensor([[1.],[0.]]))
                e.decoder[0].bias.copy_(self.x.new_tensor([0.,.08 if k==0 else -.08]))
        return Model(Line(),moe).eval().requires_grad_(False)

    def correction(self,sign):
        c = self.x.new_tensor([[-.45],[.45]])
        coef = c.new_zeros(2,2,2)
        coef[:,0,1] = sign*.08
        return chart_regression.Regression(c.new_zeros(1),c.new_ones(1,1),c,
                                           c.new_full((2,),.65),coef,1)

    def test_jvp_includes_step_gradient(self):
        layer = self.correction(1.)
        layer.origin.fill_(.12)
        layer.precondition.fill_(1.4)
        layer.r[1] = .4
        beta = self.x.new_tensor([.1,.9])
        z = self.x[10:39:7,:1]
        v = torch.ones_like(z)
        y,dy = torch.func.jvp(Scaled(layer,beta),(z,),(v,))
        delta,derivative = torch.func.jvp(layer,(z,),(v,))
        u = (1.4*(z-.12)-layer.c.T)/layer.r
        weights = (-.5*u.square()).softmax(1)
        a = (weights@beta)[:,None]
        da = (weights*(beta-a)*(-1.4*u/layer.r)).sum(1,keepdim=True)
        self.assertGreater(float((da*delta).abs().max()),.01)
        torch.testing.assert_close(y,a*delta)
        torch.testing.assert_close(dy,a*derivative+da*delta)

    def test_overlap_reserves_half_of_smaller_positive_margin(self):
        def sites(u):
            v = self.x.new_tensor(u)
            return torch.stack((v,0*v),1)
        x = sites([.125,.25,.125,.5,.125,.125])
        y = sites([.25,.125,.6,.125,-.125,.125])
        d = sites([.5,.5,.5,.5,-1.,.25])
        caps,check = overlap_caps(self.network(),x,x,y,d,0)
        # Chart 1 has margin .5-max(u,0). The third point was already lost,
        # the fourth is on the boundary and the fifth moves toward chart 1.
        expected = x.new_tensor([.25*.999,.5*.999,1.,1.,1.,.75*.999])
        torch.testing.assert_close(caps,expected)
        self.assertEqual(check(caps),(5,1,0,0))
        self.assertEqual(check(torch.ones_like(caps)),(5,1,2,3))

    def check_routing_and_decode(self,ref,models):
        dtype = next(ref.parameters()).dtype
        t = self.x.new_tensor([[.7],[.95],[.99]],dtype=dtype)
        u = self.x.new_tensor([[-.71,.02],[.04,.07],[.69,-.1]],dtype=dtype)
        h = ref.autoencoder.encode(t*u,t)
        logits = ref.moe.gate(h)
        p = logits.softmax(1)[:,:,None]
        for tag in ('constant','local','protected'):
            net = models[tag]
            v = net.autoencoder.encode(t*u,t)
            torch.testing.assert_close(v,h)
            torch.testing.assert_close(net.moe.gate(v),logits)
            decoded,features = [],[]
            for old,e in zip(ref.moe.experts,net.moe.experts):
                f,z = e(v)
                torch.testing.assert_close(z,old.encoder(h))
                decoded.append(net.autoencoder.decode(f))
                features.append(f)
            expected = (p*torch.stack(decoded,1)).sum(1)
            mixed = net.autoencoder.decode((p*torch.stack(features,1)).sum(1))
            self.assertGreater(float((expected-mixed).abs().max()),.01)
            torch.testing.assert_close(net(t*u,t),(expected,p))

    def test_fit_uses_both_sides_of_tie_and_learns_local_steps(self):
        ref = self.network()
        adjusted = chart_regression.install(ref,[self.correction(-1.),self.correction(1.)],2)
        weights,rows = fit(ref,adjusted,self.x,[self.x[None]])
        self.assertEqual(len(rows),6)
        for row in rows:
            self.assertEqual((row['n'],row['ties']),(36,1))
            self.assertEqual(row['reserve_fail'],0)
        for k,beta in enumerate(weights['local']):
            self.assertGreater(float((beta[0]-beta[1]).abs()),.1)
            loss = {r['tag']:r['after'] for r in rows if r['expert']==k}
            self.assertLess(loss['local'],loss['constant'])
        self.check_routing_and_decode(ref,install(adjusted,weights))

    def test_transfer_preserves_empty_expert(self):
        # The transferred network runs in fp32, while fitting uses fp64.
        ref = self.network(3).float()
        x = self.x.float()
        models,rows = build(ref,x)
        empty = [r for r in rows if r['expert']==2]
        self.assertEqual(len(empty),3)
        for row in empty:
            self.assertEqual((row['n'],row['centers']),(0,0))
            layer = models[row['tag']].moe.experts[2].decoder.correction
            z = x[:,:1]
            torch.testing.assert_close(basis(layer.layer,z),torch.ones_like(z).double())
            torch.testing.assert_close(layer(z),torch.zeros_like(x))
        for row in rows:
            if row['expert']<2:
                self.assertGreater(row['centers'],0)
                self.assertLess(row['after'],row['before'])
        self.check_routing_and_decode(ref,models)


if __name__=='__main__':
    unittest.main()
