"""Segment-wide gate bounds, narrow overlaps and finite coordinate returns."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from core.model import BottleneckNet,ManifoldRouter,MoE_AE
    from patch_model import Model
    from return_frame import InverseReturn,attach
    from spatial_segment import activation,certify,inspect,lower_bound
    from verify import encode


class SpatialSegmentTests(unittest.TestCase):
    def test_activation_encloses_both_residual_extremes(self):
        c = torch.tensor([0.,-1.,1.,.75,12.],dtype=torch.double)
        v = c.new_tensor([1.,.3,-.7,.5,2.])
        r = c.new_tensor([.2,.3,.4,.6,.01])
        t = torch.linspace(-1.,1.,129,dtype=c.dtype)[:,None]
        for layer in (nn.ReLU(),nn.Softplus(beta=2.,threshold=1.5)):
            y,w,e = activation(layer,c,v,r)
            for err in (-r,r):
                actual = layer(c+t*v+err)
                self.assertTrue(((actual-y-t*w).abs()<=e+1.e-13).all())
        with self.assertRaises(TypeError):
            activation(nn.Tanh(),c,v,r)

    def test_full_encoder_and_router_against_dense_samples(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(5)
            base = BottleneckNet(2,3,5,2)
            base.encoder[1] = nn.Softplus(beta=3.)
            moe = MoE_AE(3,1,3)
            moe.gate = ManifoldRouter(3,3,4)
            net = Model(base,moe).double().eval().requires_grad_(False)
            c,v = torch.randn(2,12,2,dtype=torch.double)
        target = torch.arange(len(c))%3
        t = torch.linspace(-1.,1.,257,dtype=c.dtype)[:,None,None]
        x = (c+t*v).flatten(0,1)
        logits = moe.gate(encode(net,x)).reshape(len(t),len(c),3)
        gap = logits.amax(2)-logits[:,torch.arange(len(c)),target]-.5
        low = lower_bound(net,c,v,target)
        self.assertTrue((low<=gap.amin(0)+1.e-12).all())
        torch.testing.assert_close(lower_bound(net,c,0*v,target),gap[len(t)//2],atol=1.e-8,rtol=0.)

    @torch.no_grad()
    def notch(self):
        # The logits are (128*|x-11/32|, 0). The second expert's support
        # has width 1/128, strictly between two neighboring 1/16 probes.
        with torch.random.fork_rng(devices=[]):
            base = BottleneckNet(1,1,2,1)
            base.encoder = nn.Sequential(nn.Linear(2,1,bias=False))
            base.decoder = nn.Sequential(nn.Linear(1,1))
            moe = MoE_AE(1,1,2)
            gate = moe.gate = ManifoldRouter(1,2,2)
            net = Model(base,moe).double().eval().requires_grad_(False)
        base.encoder[0].weight[0] = torch.tensor([1./.99,0.],dtype=torch.double)
        base.decoder[0].weight.zero_()
        base.decoder[0].bias.zero_()
        gate.query_net[0].weight[:,0] = torch.tensor([1.,-1.])
        gate.query_net[0].bias.copy_(torch.tensor([-11/32,11/32]))
        gate.query_net[2].weight.copy_(torch.eye(2))
        gate.query_net[2].bias.zero_()
        gate.expert_embeddings[0].fill_(128.)
        gate.expert_embeddings[1].zero_()
        gate.scale = 1.
        return net

    def test_subdivision_finds_entrance_missed_by_grid(self):
        net = self.notch()
        other = copy.deepcopy(net)
        other.autoencoder.decoder[0].bias.fill_(1.)
        x = torch.tensor([[11/32]],dtype=torch.double)
        rows = list(inspect(net,dict(base=net,noise_cov=other),x))
        info,(idx,a,b,target) = rows[0]
        self.assertEqual(info,dict(source=0,ordered=1,old=1,missed=1))
        self.assertEqual((idx.item(),target.item()),(0,1))
        self.assertEqual(rows[1][0]['missed'],0)
        ok,_,_,_,witness,left = certify(net,a,b,target,depth=3)
        self.assertFalse(ok.item())
        self.assertEqual(witness.item(),-1.)
        self.assertGreater(left.item(),0)
        ok,low,_,level,witness,left = certify(net,a,b,target,depth=4)
        self.assertFalse(ok.item())
        self.assertEqual((low.item(),level.item(),witness.item(),left.item()),(0.,4,11/32,0))
        with self.assertRaises(ValueError):
            list(inspect(net,dict(base=net,noise_cov=other),0*x))

    def test_exclusion_boundary_and_inside_in_one_batch(self):
        edge = 11/32+1/256
        a = torch.tensor([[.25],[edge],[.5]],dtype=torch.double)
        b = a.new_tensor([[0.],[edge],[1.]])
        target = torch.tensor([1,1,0])
        ok,low,leaves,level,witness,left = certify(self.notch(),a,b,target,depth=3)
        self.assertEqual(ok.tolist(),[True,False,False])
        self.assertAlmostEqual(low[0].item(),128*(11/32-.25)-.5)
        self.assertEqual(leaves.tolist(),[1,0,0])
        self.assertEqual(level.tolist(),[0,3,0])
        self.assertEqual(witness.tolist(),[-1.,-1.,.5])
        self.assertEqual(left.tolist(),[0,8,0])


class Line(nn.Module):
    def encode(self,x,t):
        return x/t

    def decode(self,h):
        return h


class InverseReturnTests(unittest.TestCase):
    def test_finite_geometric_sum_and_return_diagnostics(self):
        with torch.random.fork_rng(devices=[]):
            moe = MoE_AE(1,1,2)
            moe.gate = nn.Linear(1,2)
            for e in moe.experts:
                e.encoder = nn.Identity()
                e.decoder = nn.Linear(1,1,bias=False)
        net = Model(Line(),moe).double().eval().requires_grad_(False)
        moe.gate.weight.zero_()
        moe.gate.bias.zero_()
        for e,c in zip(moe.experts,(.25,.5)):
            e.decoder.weight.fill_(1.-c)
        x = torch.tensor([[-.75],[0.],[.5]],dtype=torch.double)
        for steps in (0,1,2):
            adapted,rows = attach(net,x,steps)
            for k,c in enumerate((.25,.5)):
                # The unsaturated update is u <- z+c*u and the final decoder is (1-c)*u.
                y,dy = torch.func.jvp(adapted.moe.experts[k].decoder,(x,),(torch.ones_like(x),))
                error = c**(steps+1)
                torch.testing.assert_close(y,(1.-error)*x)
                torch.testing.assert_close(dy,torch.full_like(x,1.-error))
                self.assertAlmostEqual(rows[k]['radius'],1.5*c)
                self.assertAlmostEqual(rows[k]['return_max'],.75*error)
                self.assertAlmostEqual(rows[k]['derivative_max'],error)
                self.assertEqual(rows[k]['noncontracting'],0)
                torch.testing.assert_close(net.moe.experts[k].decoder(x),(1.-c)*x)
        with self.assertRaises(ValueError):
            attach(net,x,3)

    def test_radial_and_tangential_derivatives_after_clipping(self):
        # phi=0, psi=identity, so delta=z. The unit sphere is the clipping join.
        model = InverseReturn(lambda z:0*z,nn.Identity(),Line(),1.,1)
        z = torch.tensor([[0.,0.],[1.,0.],[3.,4.]],dtype=torch.double)
        v = z.new_tensor([[.3,.7],[1.,-3.],[2.,-1.]])
        y,dy = torch.func.jvp(model,(z,),(v,))
        torch.testing.assert_close(y[:2],2*z[:2])
        torch.testing.assert_close(dy[:2],2*v[:2])
        axis = z[2]/5
        radial = (v[2]@axis)*axis
        tangent = v[2]-radial
        t = z.new_tensor(4.).tanh()
        torch.testing.assert_close(y[2],z[2]+(1+t)*axis)
        torch.testing.assert_close(dy[2],v[2]+(1-t*t)*radial+(1+t)/5*tangent)


if __name__=='__main__':
    unittest.main()
