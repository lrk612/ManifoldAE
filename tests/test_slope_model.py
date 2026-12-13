"""Check decoder deformation and finite constraints at fixed chart coordinates."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import slope_model
    from core.model import MoE_BottleneckNet
    from lift_model import Lifted,design
    from step_probe import distinct


class SlopeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state,torch.random.get_rng_state())
        torch.default_generator.manual_seed(83)
        self.z = torch.randn(4,2,dtype=torch.double)
        self.decoder = nn.Sequential(nn.Linear(2,3),nn.Softplus()).double()
        self.c = self.z.new_tensor([[0.,1.,0.],[1.,0.,1.],[.3,.2,.6]])
        self.width = self.z.new_tensor([.7,1.,.5])
        shared = self.z.new_tensor([[1.,0.,1.],[0.,2.,0.],[1.,1.,0.]])
        self.T = torch.vmap(torch.func.jacrev(lambda z:shared@self.decoder(z)))(self.z)

    def test_derivative_in_decoder_metric(self):
        def kernels(z):
            return design(self.decoder(z)[None],self.c,self.width)[0]
        J = torch.vmap(torch.func.jacrev(kernels))(self.z)
        B = slope_model.derivative(self.z,self.decoder,self.T,self.c,self.width)
        # Compare inner products independently of the selected eigenvector signs.
        torch.testing.assert_close(B@B.mT,J@torch.linalg.solve(self.T.mT@self.T,J.mT))

    def test_change_of_coordinates_preserves_deformation(self):
        transform = self.z.new_tensor([[2.,.8],[-.3,.5]])
        new = copy.deepcopy(self.decoder)
        with torch.no_grad():
            new[0].weight.copy_(self.decoder[0].weight@transform)
        q = torch.linalg.solve(transform,self.z.T).T
        B = slope_model.derivative(self.z,self.decoder,self.T,self.c,self.width)
        C = slope_model.derivative(q,new,self.T@transform,self.c,self.width)
        W = torch.randn(3,5,dtype=torch.double)
        torch.testing.assert_close(torch.linalg.matrix_norm(W.T@B),torch.linalg.matrix_norm(W.T@C))

    def test_distinct_decoders_do_not_reuse_probes(self):
        net = MoE_BottleneckNet(2,3,intrinsic_dim=1,n_experts=2)
        models = dict(base=net,other=copy.deepcopy(net))
        models['other'].autoencoder.decoder = nn.Linear(3,2)
        self.assertEqual([key for _,_,key in distinct(models,reuse=False)],list(models))

    @torch.no_grad()
    def test_protect_accounts_for_existing_decoder(self):
        net = MoE_BottleneckNet(1,1,intrinsic_dim=1,n_experts=1).double()
        e = net.moe.experts[0]
        e.encoder,e.decoder = nn.Identity(),nn.Identity()
        base = net.autoencoder
        base.decoder = nn.Linear(1,1).double()
        base.decoder.weight.fill_(1.)
        base.decoder.bias.fill_(.01)
        x = self.z.new_tensor([[-1.],[0.],[.01],[1.]])
        W = x.new_tensor([[.04],[.01],[-.01],[0.]])
        net.autoencoder = Lifted(base,x,x.new_full((4,),.001),W)
        # The first sample violates the radius, the middle pair the secant bound.
        with patch.object(slope_model,'encode',lambda model,pts:pts):
            info = slope_model.protect(net,x,torch.eye(4,dtype=torch.double))
        self.assertEqual(info['remaining'],0)
        self.assertEqual(info['active'],2)
        r = net.autoencoder.decode(x)-x
        self.assertLess(r.abs().max(),.05*x.std(unbiased=False))
        self.assertLess((r[1]-r[2]).abs().item(),.01)
        self.assertGreater(r[0].item(),.03)


if __name__=='__main__':
    unittest.main()
