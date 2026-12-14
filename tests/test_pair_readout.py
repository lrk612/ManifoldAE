"""Check coordinate and bounded readouts on tiny synthetic charts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from pair_kernel import Kernel,readout
    from pair_model import Shared
    from pair_slope import Coordinates,solve
    from core.model import MoE_AE
    from patch_model import Model


class PairReadoutTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(43)

    def test_coordinate_fit_against_stacked_least_squares(self):
        a = torch.tensor([[1.,0.],[1.,1.],[1.,2.],[1.,3.],[1.,100.]],dtype=torch.double)
        y = a.new_tensor([[0.],[0.],[.1],[2.],[-100.]])
        w = a.new_tensor([1.,2.,3.,4.,0.])
        nbr = torch.tensor([[1],[2],[3],[0],[2]])
        # Row four is outside the chart. The allowed edges have lengths
        # 0, .1, 1.9, 2. The lower quartile of the positive lengths is 1.
        root = (w[:4,None]/10).sqrt()
        x,b = a[:4]*root,y[:4]*root
        reg = torch.eye(2,dtype=a.dtype)*(.03*x.square().sum()/2).sqrt()
        for strength in (0.,.5):
            edge = (strength*a.new_tensor([1.,2.,3.,1.])/7).sqrt()/a.new_tensor([1.,1.,1.9,2.])
            dx,dy = [(v[:4]-v[:4].roll(-1,0))*edge[:,None] for v in (a,y)]
            expected = torch.linalg.lstsq(torch.cat([x,reg,dx]),
                                          torch.cat([b,y.new_zeros(2,1),dy])).solution
            torch.testing.assert_close(solve(a,y,w,nbr,strength,ridge=.03),expected)

    def test_quadratic_features_use_last_channels_only(self):
        h = torch.randn(6,64)
        features = nn.Linear(64,3)
        linear,quad = (Coordinates(features,q) for q in (False,True))
        x = torch.cat((features(h),torch.ones_like(h[:,:1])),1).double()
        torch.testing.assert_close(linear.design(h),x)
        q = h[:,32:].double()
        products = torch.stack([q[:,i]*q[:,j] for i in range(32) for j in range(i,32)],1)
        torch.testing.assert_close(quad.design(h),torch.cat((x,products),1))
        quad.W = torch.zeros(4+528,1,dtype=torch.double)
        quad.W[[3,5,-1],0] = 1.
        torch.testing.assert_close(quad(h), (1+q[:,0]*q[:,1]+q[:,-1].square()).float()[:,None])

    def test_bounded_decoder_ridge_and_far_field(self):
        f = torch.tensor([[0.],[2.],[0.],[2.]])
        y = torch.tensor([[0.,1.],[1.,3.],[2.,1.],[3.,3.]])
        dec = Kernel(f,y)
        # Two distinct centers at distance two give both kernels width one.
        a = torch.exp(-.5*(f.double()-f.new_tensor([0.,2.])).square())
        a = a/(.05+a.sum(1,keepdim=True))
        reg = torch.eye(2,dtype=a.dtype)*(.001*a.square().sum()/2).sqrt()
        coef = torch.linalg.lstsq(torch.cat([a,reg]),torch.cat([y.double(),a.new_zeros(2,2)])).solution
        torch.testing.assert_close(dec(f),(a@coef).float())
        torch.testing.assert_close(dec(f+1000),torch.zeros_like(y))

    @torch.no_grad()
    def test_readout_keeps_codes_and_decodes_before_mixing(self):
        x = torch.tensor([[2.,4.],[2.,5.],[2.,6.],[2.,7.]])
        p = SimpleNamespace(raw=x,order=torch.tensor([2,0,3,1]),early=nn.Identity(),
                            mean=x.new_tensor([2.,5.5]),radius=x.new_tensor(2.),
                            axes=torch.eye(2).flip(1),axes0=torch.eye(2))
        p.a = ((x-p.mean)@p.axes)/p.radius
        base = Shared(p,'input',nn.Identity())
        moe = MoE_AE(2,1,2)
        moe.gate = nn.Linear(2,2,bias=False)
        moe.gate.weight.copy_(x.new_tensor([[2.,0.],[-2.,0.]]))
        for k,e in enumerate(moe.experts):
            e.encoder,e.decoder = nn.Linear(2,1,bias=False),nn.Linear(1,2)
            e.encoder.weight.copy_(x.new_tensor([[1.,0.]]))
            e.decoder.weight.copy_(x.new_tensor([[1.],[0.]]))
            e.decoder.bias.copy_(x.new_tensor([0.,4.*k]))
        net = Model(base,moe)
        t = x.new_full((len(x),1),.99)
        h = base.encode(t*x,t)
        f,g = moe.expert_outputs(h)
        codes = [e.encoder(h) for e in moe.experts]
        readout(net,p)
        # The outer samples have one candidate each, both inner samples have two.
        expected = torch.cat([f[1:,0],f[:3,1]])
        torch.testing.assert_close(base.dec.centers,torch.unique(expected,dim=0))
        target = torch.cat([p.a[1:],p.a[:3]])
        torch.testing.assert_close(base.dec.W,Kernel(expected,target).W)
        torch.testing.assert_close([e.encoder(h) for e in moe.experts],codes)
        torch.testing.assert_close(moe.expert_outputs(h),(f,g))
        y,weights = net(t*x,t)
        decoded = torch.stack([base.decode(v) for v in f.unbind(1)],1)
        torch.testing.assert_close(weights,g.unsqueeze(2))
        torch.testing.assert_close(y,(decoded*weights).sum(1))
        self.assertGreater((y-base.decode((f*weights).sum(1))).abs().max(),1.e-3)


if __name__=='__main__':
    unittest.main()
