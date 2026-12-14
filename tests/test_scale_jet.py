"""Independent checks of the frozen-source transition loss."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from chart_conditional import penalty as conditional
    from chart_tracks import archive,variants
    from core.model import MoE_AE
    from patch_model import Model
    from scale_jet import TAGS,terms


class Clean(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h+.3*h.square()


class ScaleJetTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(14)
            moe = MoE_AE(3,2,3)
            moe.gate = nn.Identity()
            for e in moe.experts:
                e.encoder = nn.Sequential(nn.Linear(3,2),nn.Tanh())
                e.decoder = nn.Sequential(nn.Linear(2,3),nn.Softplus())
        self.net = Model(Clean(),moe).double().requires_grad_(False)
        # Two training trajectories with owners 0,1,2 and 2,0,1.
        self.x = torch.tensor([[.3,.2,.1],[.1,.4,.2],[.1,.2,.4],
                               [.2,.1,.3],[.3,.1,.2],[.2,.3,.1]],dtype=torch.double)
        self.data = archive(self.x,[self.x.reshape(2,3,3)])
        self.local = SimpleNamespace(origin=self.x.new_zeros(2),
            precondition=torch.eye(2,dtype=self.x.dtype),
            design=lambda z:torch.cat((z,z.prod(1,keepdim=True)),1))

    def test_normal_equations_match_composite_autograd(self):
        x,target = self.x,self.net.moe.experts[1]
        args = self.net,target,self.local,x,target.encoder(x),x.new_full((len(x),),5.),2.
        G,H,meta = conditional(*args)['noise_cov']
        previous = copy.deepcopy(self.net)
        for e in previous.moe.experts:
            e.decoder[0].weight.mul_(1.6)
            e.encoder[0].bias.add_(2.)  # Only the supplied decoder should be used.
        for src in (None,previous):
            teacher = self.net if src is None else src
            result = terms(self.net,self.data,src)(*args)
            torch.testing.assert_close(result['noise_cov'][:2],(G,H))
            W = x.new_tensor([[.1,-.5,.2],[-.4,.7,.5],[.3,.6,-.4]]).requires_grad_()
            value,slope = 0.,0.
            # Chart 1 receives edges 0→1, 2→1 and 0→1. Frame 1 occurs twice.
            for i,t in [(0,0),(0,1),(2,1),(2,2),(0,4),(0,5)]:
                code = self.net.moe.experts[i].encoder(x[t])
                def decode(z):
                    return teacher.autoencoder.decode(teacher.moe.experts[i].decoder(z))
                def residual(z):
                    y = decode(z)
                    u = target.encoder(y)
                    a = self.local.design(u[None])[0]
                    return self.net.autoencoder.decode(target.decoder(u))+a@W-y
                jac = torch.autograd.functional.jacobian
                value = value+residual(code).square().sum()
                slope = slope+jac(residual,code,create_graph=True).square().sum()/jac(decode,code).square().sum()
            for tag,loss in [('transfer',value),('tangent',value+(.025*2.)**2*slope)]:
                A,B,info = result[tag]
                grad, = torch.autograd.grad(4*loss/2,W,retain_graph=True)
                torch.testing.assert_close((A-G)@W-(B-H),grad,atol=1.e-11,rtol=1.e-9)
                self.assertEqual(info['jet_points'],6)
                self.assertEqual(info['explained'],meta['explained'])
                self.assertEqual(info,result['noise_cov'][2])

    def test_no_switch_and_degenerate_source(self):
        x,e = self.x,self.net.moe.experts[1]
        args = self.net,e,self.local,x,e.encoder(x),x.new_ones(len(x)),1.
        pts,old,links = self.data
        out = terms(self.net,(pts,old,links[:0]))(*args)
        self.assertEqual(out['tangent'][2]['jet_points'],0)
        torch.testing.assert_close(out['tangent'],out['noise_cov'])
        src = copy.deepcopy(self.net)
        src.moe.experts[0].decoder[0].weight.zero_()
        with self.assertRaisesRegex(ValueError,'degenerate source'):
            terms(self.net,self.data,src)(*args)

    def test_all_targets_and_both_endpoints(self):
        pool = archive(self.x,[self.x.reshape(2,3,3)])
        models,log = variants(self.net,self.x,pool,penalty=terms(self.net,pool),tags=TAGS)
        self.assertEqual(set(models),{'base',*TAGS})
        self.assertEqual(len(log),9)
        for tag in TAGS:
            group = [r for r in log if r['tag']==tag]
            self.assertEqual(sum(r['jet_points'] for r in group),4*pool[2].size(0))
            for r in group:
                self.assertEqual(r['jet_points'],2*r['switches'])
                self.assertGreater(r['jet_c0'],0.)
                self.assertGreater(r['jet_c1'],0.)
